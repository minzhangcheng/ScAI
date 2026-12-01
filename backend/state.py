"""Global in-memory state for backend sessions, workflows, and tasks.

Centralizes the dicts/locks that multiple modules (main, services, tasks,
routes) must share, to avoid circular imports.
"""
import asyncio
import time
from typing import Any, Dict, Optional


# In-memory session store: session_id -> AnalysisState
sessions: Dict[str, Any] = {}

# Running workflow instances: session_id -> SingleCellAnalysisWorkflow
workflows: Dict[str, Any] = {}

# Standalone partial-report workflow instances. These are intentionally
# separate from ``workflows`` because they must not make a WebSocket reconnect
# look like a graph analysis is running, but deletion still needs an ownership
# handle until every resource has closed.
report_workflows: Dict[str, Any] = {}

# Background run tasks: session_id -> asyncio.Task
_run_tasks: Dict[str, Any] = {}

# Sessions currently being initialized (prevents concurrent workflow creation).
initializing_sessions: set = set()
# Identity owners for producer-created initialization markers. A restore/test
# may still install a set-only marker; producer cleanup must never clear one it
# did not claim.
initializing_session_owners: Dict[str, object] = {}


def claim_initializing_session(session_id: str) -> object:
    """Install and return an identity token for one initialization owner."""
    token = object()
    initializing_sessions.add(session_id)
    initializing_session_owners[session_id] = token
    return token


def release_initializing_session(
    session_id: str,
    token: object | None = None,
) -> bool:
    """Clear an initialization marker unconditionally or by exact ownership."""
    if token is not None and initializing_session_owners.get(session_id) is not token:
        return False
    initializing_sessions.discard(session_id)
    initializing_session_owners.pop(session_id, None)
    return True

# Lock for protecting concurrent access to the dicts above.
state_lock: asyncio.Lock = asyncio.Lock()

# Per-session locks for finer-grained save/evict operations.
session_locks: Dict[str, asyncio.Lock] = {}

# Per-session serialization for durable gate-answer receipts.  Acceptance,
# withdrawal, application and the competing gate expiry all take the same
# short lock, so a consumer can never observe a receipt that is not on disk
# yet.  It is always acquired *before* the session lock (which the state-sync
# callback takes) to keep one lock order across routes and workflow nodes.
receipt_locks: Dict[str, asyncio.Lock] = {}

# Last time each session was accessed, used by cache eviction.
session_access_times: Dict[str, float] = {}

# Last save time per session (save throttle).
last_save_times: Dict[str, float] = {}


def get_session_lock(session_id: str) -> asyncio.Lock:
    """Return the asyncio.Lock for a session, creating it on first use.

    Used to serialize mutating route handlers (read-modify-save) and the
    WebSocket workflow create-or-observe decision so concurrent calls cannot
    lose updates or both create a duplicate workflow (P1-8/P1-9).

    Safe under asyncio: the dict check + insert below contains no `await`,
    so the operation is atomic w.r.t. other coroutines on the same loop.
    """
    if session_id not in session_locks:
        from backend.utils.lock_order import workflow_lock

        session_locks[session_id] = workflow_lock("session")
    return session_locks[session_id]



def get_receipt_lock(session_id: str) -> asyncio.Lock:
    """Return the per-session gate-receipt serialization lock.

    The dict check + insert contains no ``await``, so it is atomic on one
    event loop, the same contract as :func:`get_session_lock`.
    """
    if session_id not in receipt_locks:
        from backend.utils.lock_order import workflow_lock

        receipt_locks[session_id] = workflow_lock("receipt")
    return receipt_locks[session_id]


def release_session_lock_slot(session_id: str) -> None:
    """Drop a session's lock entries once the session is destroyed.

    Best-effort: callers should invoke this only when no coroutine still
    holds the lock (i.e. after session cleanup paths). Missing keys are
    silently ignored.
    """
    session_locks.pop(session_id, None)
    receipt_locks.pop(session_id, None)


def touch_access_time(session_id: str) -> None:
    """Record current time as last access (callers hold state_lock)."""
    session_access_times[session_id] = time.time()


# Current system config (set via /api/config).
# Avoids circular import with backend.config.SystemConfig.
system_config: Dict[str, Optional[Any]] = {"current": None}

# WebSocket connections per session (managed by the websocket endpoint).
# Exposed here to avoid circular imports with routes that need to check/modify.
websockets: Dict[str, Any] = {}

# Export lifecycle records keyed by one-shot token. Records cover building,
# ready, streaming, and cleanup-failed phases so deletion can drain every
# producer before allowing a same-ID generation to be created.
prepared_exports: Dict[str, Dict[str, Any]] = {}
prepared_exports_lock: asyncio.Lock = asyncio.Lock()

# Import jobs for background tar.gz extraction: import_id -> {"status": str, ...}
import_jobs: Dict[str, dict] = {}
import_jobs_lock: asyncio.Lock = asyncio.Lock()

# Inline ZIP/JSON imports block the event loop while extracting, then register
# their request task here before the first persistence await. Account cleanup
# uses the handle only to distinguish a live producer from a crash leftover;
# cooperative lifecycle cancellation remains the actual stop mechanism.
import_generation_tasks: Dict[str, asyncio.Task] = {}

# Account deletion is a one-way revocation boundary. Import routes consult this
# before claiming a new lifecycle generation so a request authenticated just
# before revocation cannot publish an orphan after the final inventory scan.
users_pending_deletion: set[str] = set()

# Chat delegation tracking: session_id → background delegation task
chat_tasks: Dict[str, asyncio.Task] = {}

# Lock for protecting chat task concurrent access
chat_task_lock: asyncio.Lock = asyncio.Lock()

# Chat sandboxes: session_id → sandbox for active chat (delegation/figure gen)
chat_sandboxes: Dict[str, Any] = {}

# WebSocket monitor tasks (for cancellation on reconnect): session_id -> monitor task
_monitor_tasks: Dict[str, asyncio.Task] = {}

# WebSocket connections for report generation: session_id -> WebSocket
report_websockets: Dict[str, Any] = {}

# Lock for protecting concurrent access to report_websockets
report_ws_lock: asyncio.Lock = asyncio.Lock()

# Detailed report generation state: session_id -> report dict
detailed_reports: Dict[str, Any] = {}

# Tracked background detailed-report producers. Unlike the process-local
# pending marker, these task handles let deletion cancel and await the writer
# before removing a session tree or permitting same-ID reuse.
detailed_report_tasks: Dict[str, asyncio.Task] = {}


def _has_live_analysis_task(session_id: str) -> bool:
    """Whether the analysis graph task for this session is still running.

    Deliberately narrower than :func:`has_live_session_task`: a standalone
    chat or report producer is not a consumer of an analysis gate answer, and
    treating it as one made a received answer look applied to the UI while no
    graph would ever consume it.
    """
    task = _run_tasks.get(session_id)
    return task is not None and not task.done()


def has_live_session_task(session_id: str) -> bool:
    """Whether any registry holds an unfinished task for this session.

    These task registries plus an incomplete standalone report workflow are the
    complete set of places a session's work can be executing, so a caller asking
    "is anything running here?" must consult all of them.
    """
    from backend.services.workflow_runner import _report_tasks  # local: cycle

    if session_id in report_workflows:
        return True
    for registry in (
        _run_tasks,
        _report_tasks,
        chat_tasks,
        detailed_report_tasks,
    ):
        task = registry.get(session_id)
        if task is not None and not task.done():
            return True
    return False


def workflow_closing_task(workflow):
    """Return the task that still owns cleanup, including the reservation gap."""
    if workflow is None or getattr(workflow, "_close_complete", False) is True:
        return None
    for name in ("_host_answer_retirement", "_close_retry_task", "_close_task"):
        task = getattr(workflow, name, None)
        if isinstance(task, asyncio.Future) and not task.done():
            return task
    return None


def workflow_consumer_is_active(workflow) -> bool:
    """Whether a registry entry is a live consumer of a gate answer.

    ``workflows`` membership alone is not proof: the WebSocket route publishes
    the workflow object before it creates the task that drives it, and a route
    that dies in that window leaves an object that will never consume an
    answer.  An initialized graph (or the live analysis task/initialization
    marker) is the evidence that a consumer exists.  A standalone chat or
    report producer is not a consumer of an analysis gate.
    """
    if workflow is None or workflow_closing_task(workflow) is not None:
        return False
    if getattr(workflow, "_restore_superseded", False) is True:
        return False
    if getattr(workflow, "_close_complete", False) is True:
        return False
    if not hasattr(workflow, "compiled_graph"):
        # Lightweight owners (route/test harnesses) do not model the
        # initialize step; a registered object is the consumer.
        return True
    if getattr(workflow, "compiled_graph", None) is not None:
        return True
    session_id = str(getattr(workflow, "session_id", "") or "")
    if not session_id:
        return False
    return (
        _has_live_analysis_task(session_id)
        or session_id in initializing_sessions
    )


def session_gate_consumer_state(session_id: str) -> str:
    """Distinguish an owner releasing its resources from one driving the graph."""
    workflow = workflows.get(session_id)
    closing = workflow_closing_task(workflow)
    if closing is None:
        if (workflow_consumer_is_active(workflow) or _has_live_analysis_task(session_id)
                or session_id in initializing_sessions):
            return "live"
        return "no_consumer"
    takeover = closing is getattr(workflow, "_host_answer_retirement", None)
    if not takeover:
        from backend.services.restart_intent import active_restart_intent, matching_host_answer
        state = sessions.get(session_id)
        intent = active_restart_intent(state) if state is not None else None
        takeover = bool(intent and intent.host_answer and matching_host_answer(state, intent))
    if not takeover:
        return "no_consumer"
    # The retirement task spans both the first close and any later retries.
    # Shutdown registers a retry only after it fails to release a resource.
    retry = getattr(workflow, "_close_retry_task", None)
    if isinstance(retry, asyncio.Future) and not retry.done():
        return "cleanup_pending"
    return "takeover_closing"


def session_has_live_gate_consumer(session_id: str) -> bool:
    return session_gate_consumer_state(session_id) == "live"
