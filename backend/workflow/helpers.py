"""Pure helper functions for the workflow — no side effects, no class dependencies."""
import ast
import asyncio
import hashlib
import logging
import random
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from ..models.schemas import AgentRoundCache, AgentType, AnalysisState

logger = logging.getLogger(__name__)


class WorkflowTerminatedError(RuntimeError):
    """Raised when the user chooses Terminate at a HITL gate (disabled-agent or
    LLM-failure dialog). Propagates up to the workflow run loop, which aborts the
    analysis gracefully. Defined here (a dependency-free module) so low-level
    modules like retry.py can catch it without importing core.py."""
    pass


class WorkflowSupersededError(RuntimeError):
    """Raised when a snapshot restore has replaced the state this run is built on.

    A restore rewinds the session to an earlier point, so the graph position of
    the run that was in flight is stale by definition — and its checkpointer is
    still bound to the pre-restore database file, which the restore replaced by
    rename. Letting it resume would write the old position back over the
    restored checkpoint.

    Unlike :class:`WorkflowTerminatedError` this must NOT touch session state:
    the restore has already persisted the authoritative state, and overwriting it
    with a terminal status is exactly the corruption we are avoiding. The run
    loop catches this and returns the restored state untouched.
    """
    pass


async def safe_pi_brief(make_awaitable, session_id: str, label: str) -> Optional[str]:
    """Run a PI brief factory, returning a stripped brief or None.

    ``make_awaitable`` is a zero-arg callable that produces the PI brief
    coroutine; it is invoked inside the try so that even attribute/lookup errors
    on the PI agent degrade gracefully. Centralizes the brief-fallback contract
    shared by the annotation and research-round wiring: any empty/whitespace
    output or exception yields None so the caller falls back to the focused topic
    (never the old injection).
    """
    try:
        brief = await make_awaitable()
        brief = (brief or "").strip()
        if not brief:
            logger.info(f"[{session_id}] {label} brief was empty; falling back to focused topic")
            return None
        return brief
    except Exception as e:
        logger.warning(f"[{session_id}] {label} brief generation failed: {e}")
        return None


async def wait_with_skip_time(
    event: asyncio.Event,
    wait_seconds: int,
    session_id: str,
    gate_name: str,
) -> bool:
    """Unified HITL wait gate honoring user-configured `round_wait_seconds`.

    Semantics (same as round-wait):
      -1  manual  → block forever for the event
       0  no-wait → return immediately as if timed out
      >0  countdown → wait `wait_seconds + 60` seconds (60s buffer for client lag),
                     then return as timed out

    Returns:
        True  if the event was signaled (user responded)
        False if timed out / no-wait → caller should apply its default auto-skip action
    """
    if wait_seconds == 0:
        logger.info(f"[{session_id}] {gate_name}: skip time = 0, auto-skipping")
        return False

    loop = asyncio.get_running_loop()
    if wait_seconds == -1:
        logger.info(f"[{session_id}] {gate_name}: manual mode, waiting indefinitely")
        deadline = None
        timeout = None
    else:
        timeout = wait_seconds + 60
        logger.info(f"[{session_id}] {gate_name}: waiting up to {timeout}s (skip time {wait_seconds}s + 60s buffer)")
        deadline = loop.time() + timeout

    if event.is_set():
        return True
    slice_seconds = None
    if deadline is not None:
        slice_seconds = deadline - loop.time()
        if slice_seconds <= 0:
            logger.warning(f"[{session_id}] {gate_name}: timed out after {timeout}s, auto-skipping")
            return False
    try:
        await asyncio.wait_for(event.wait(), timeout=slice_seconds)
        return True
    except asyncio.TimeoutError:
        logger.warning(f"[{session_id}] {gate_name}: timed out after {timeout}s, auto-skipping")
        return False


def reset_unattended_gate_budget(workflow, node_name: str) -> None:
    """Start a fresh unattended-gate episode for ``node_name``.

    The budget counts *consecutive* unanswered gate firings. It is cleared when
    a gate resolves to anything but a retry, but not when the retry succeeds —
    the gate never learns about that. Entering a node, or the retry loop that
    owns a gate, is the caller's statement that whatever failed before is
    settled, so the next failure deserves a full budget. Without this, a run
    that recovers from three separate blips has nothing left for the fourth.
    """
    budget = getattr(workflow, "_unattended_gate_retries", None)
    if isinstance(budget, dict):
        budget.pop(node_name, None)


def _retry_backoff_delay(attempt: int) -> float:
    """Compute exponential backoff delay with jitter (shared by @with_retry and inline retries)."""
    return min(2 ** attempt + random.uniform(0, 1), 30)


# Stage1 keyword set for filtering bioinformatics tasks.
# Stage1 = QC + clustering + annotation ONLY. Condition-level DEG (incl. bulk
# DESeq2/volcano) belongs to Stage2 — see agents.py stage1 phase_instruction
# which explicitly forbids DEG. Do NOT add deseq/bulk/volcano/vst/tmm here.
STAGE1_KEYWORDS = frozenset([
    "qc", "quality", "filter", "normaliz", "cluster", "umap", "pca",
    "dimension", "annotat", "cell type", "doublet", "batch", "harmony",
    "hvg", "preprocess", "load", "inspect", "merg", "integrat",
])


def _has_stage1_keyword(text: str) -> bool:
    """Return True if text mentions a stage1 (exploration) keyword, while
    treating 're-' prefixed forms (re-cluster, re-annotate) as NOT stage1."""
    text_lower = text.lower()
    for kw in STAGE1_KEYWORDS:
        idx = 0
        while True:
            pos = text_lower.find(kw, idx)
            if pos < 0:
                break
            preceding3 = text_lower[max(0, pos - 3):pos]
            if not preceding3.endswith("re-"):
                return True
            idx = pos + len(kw)
    return False

#: How many times one round+stage may be sent back through planning because the
#: executor did not finish cleanly.
#:
#: The entry is stored in AnalysisState.execution_revision_attempts under a
#: lineage/round/stage/logical-task key (legacy "<round>:<stage>" keys are
#: migrated once, conservatively). This bound is load-bearing. The "incomplete" cycle runs
#: bioinformatics_analysis -> planning_dialogue -> user_review_gate ->
#: bioinformatics_analysis and never touches check_convergence, so `max_rounds`
#: cannot end it; the caller holds the only counter. Without one, an execution
#: that fails the same way every attempt re-plans until LangGraph raises
#: GraphRecursionError -- which nothing in backend/ catches -- and the session
#: ends FAILED with no report, having spent a full planning dialogue, a review
#: wait and a fresh executor attempt on each of ~33 cycles.
#:
#: Sized like the executor's own gate family (MAX_MECHANISM, MAX_INTEGRATION
#: and MAX_DECONV are all 2): one retry absorbs a transient failure (gateway
#: flake, model nondeterminism); a second identical failure is deterministic
#: and another attempt buys nothing.
MAX_EXECUTION_REVISION_ATTEMPTS = 2
# Bounded ledger of attempt identities. This is audit/identity state, not a
# second execution budget; the only counter is execution_revision_attempts.
MAX_EXECUTION_ATTEMPT_RECORDS = 64


@dataclass(frozen=True)
class ExecutionRevisionBudget:
    """One resolved execution-revision budget context."""

    key: str
    attempts: int
    limit: int = MAX_EXECUTION_REVISION_ATTEMPTS
    source: str = "current"
    reason: str = ""
    legacy_key: Optional[str] = None
    inherited: bool = False
    attempt_id: Optional[str] = None
    consumed: bool = False

    @property
    def remaining(self) -> int:
        return max(0, int(self.limit) - int(self.attempts))

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "attempts": int(self.attempts),
            "limit": int(self.limit),
            "remaining": self.remaining,
            "exhausted": self.exhausted,
            "source": self.source,
            "reason": self.reason,
            "legacy_key": self.legacy_key,
            "inherited": bool(self.inherited),
            "attempt_id": self.attempt_id,
            "consumed": bool(self.consumed),
        }


def _revision_task_identity(
    analysis_state: Any,
    task_key: Optional[str] = None,
) -> str:
    """Stable logical-task identity that excludes the plan UUID.

    A replacement plan for the same lineage/round/stage/direction is still the
    same logical task, so it must not mint a fresh revision budget. An explicit
    new direction (or caller-supplied task key) is a different task.
    """
    explicit = str(task_key or "").strip()
    if explicit:
        return explicit
    declared = str(getattr(analysis_state, "execution_revision_task_key", "") or "").strip()
    if declared:
        return declared
    direction = str(
        getattr(analysis_state, "current_round_direction", "") or ""
    ).strip()
    if direction:
        return "direction:" + hashlib.sha256(
            direction.encode("utf-8", errors="replace")
        ).hexdigest()[:20]
    return "task"


def execution_revision_budget_key(
    analysis_state: Any,
    planning_stage: Optional[str] = None,
    *,
    task_key: Optional[str] = None,
) -> str:
    """Key revision attempts by session branch + round + stage + logical task."""
    lineage_id = str(
        getattr(analysis_state, "restore_branch_id", None) or "main"
    )
    round_number = int(getattr(analysis_state, "current_round", 0) or 0)
    stage = str(planning_stage or "full")
    return (
        f"{lineage_id}:{round_number}:{stage}:"
        f"{_revision_task_identity(analysis_state, task_key)}"
    )


def _record_revision_note(
    analysis_state: Any,
    *,
    key: str,
    reason: str,
    legacy_key: Optional[str] = None,
    conservative_attempts: Optional[int] = None,
) -> None:
    notes = list(
        getattr(analysis_state, "execution_revision_notes", None) or []
    )
    note = {
        "key": key,
        "reason": str(reason),
        "legacy_key": legacy_key,
        "conservative_attempts": conservative_attempts,
        "recorded_at": datetime.now().isoformat(),
    }
    # The same migration can be observed on every node retry. Keep one durable
    # reason per budget key instead of appending a new copy each time.
    notes = [
        existing for existing in notes
        if not (
            isinstance(existing, dict)
            and existing.get("key") == key
            and existing.get("reason") == note["reason"]
        )
    ]
    analysis_state.execution_revision_notes = (notes + [note])[-16:]


def execution_revision_budget(
    analysis_state: Any,
    planning_stage: Optional[str] = None,
    *,
    task_key: Optional[str] = None,
) -> ExecutionRevisionBudget:
    """Resolve the current budget and migrate an attributable legacy count.

    Legacy keys were ``"<round>:<stage>"`` and carried no lineage or task. An
    unambiguous main-lineage/no-direction context inherits the value exactly.
    Anything else cannot be attributed; the known legacy spend is charged to
    the current context (the conservative remaining allowance) and the reason
    is recorded rather than silently granting a fresh budget.
    """
    key = execution_revision_budget_key(
        analysis_state, planning_stage, task_key=task_key
    )
    attempts_map = dict(
        getattr(analysis_state, "execution_revision_attempts", None) or {}
    )
    if key in attempts_map:
        value = max(0, int(attempts_map.get(key, 0) or 0))
        return ExecutionRevisionBudget(key=key, attempts=value, source="current")

    round_number = int(getattr(analysis_state, "current_round", 0) or 0)
    stage = str(planning_stage or "full")
    legacy_key = f"{round_number}:{stage}"
    if legacy_key not in attempts_map:
        return ExecutionRevisionBudget(key=key, attempts=0, source="default")

    legacy_attempts = max(0, int(attempts_map.get(legacy_key, 0) or 0))
    if legacy_attempts == 0:
        attempts_map[key] = 0
        attempts_map.pop(legacy_key, None)
        analysis_state.execution_revision_attempts = attempts_map
        return ExecutionRevisionBudget(
            key=key,
            attempts=0,
            source="inherited_legacy",
            legacy_key=legacy_key,
            inherited=True,
        )

    lineage_id = str(
        getattr(analysis_state, "restore_branch_id", None) or "main"
    )
    task = _revision_task_identity(analysis_state, task_key)
    attributable = lineage_id == "main" and task == "task"
    if attributable:
        attempts_map[key] = legacy_attempts
        attempts_map.pop(legacy_key, None)
        analysis_state.execution_revision_attempts = attempts_map
        return ExecutionRevisionBudget(
            key=key,
            attempts=legacy_attempts,
            source="inherited_legacy",
            legacy_key=legacy_key,
            inherited=True,
        )

    # The legacy key may hide attempts from another branch or logical task. We
    # cannot attribute them, so the conservative remaining allowance is the
    # ceiling minus the known legacy spend; the reason is recorded so a replay
    # cannot silently receive the full budget again.
    conservative = min(
        MAX_EXECUTION_REVISION_ATTEMPTS,
        max(
            int(attempts_map.get(key, 0) or 0),
            legacy_attempts,
        ),
    )
    reason = (
        "Legacy revision count "
        f"{legacy_key}={legacy_attempts} cannot be attributed to "
        f"lineage={lineage_id!r} task={task!r}; using the conservative "
        f"remaining allowance ({MAX_EXECUTION_REVISION_ATTEMPTS - conservative} "
        "of "
        f"{MAX_EXECUTION_REVISION_ATTEMPTS} left)."
    )
    attempts_map[key] = conservative
    analysis_state.execution_revision_attempts = attempts_map
    _record_revision_note(
        analysis_state,
        key=key,
        reason=reason,
        legacy_key=legacy_key,
        conservative_attempts=conservative,
    )
    return ExecutionRevisionBudget(
        key=key,
        attempts=conservative,
        source="conservative_legacy",
        reason=reason,
        legacy_key=legacy_key,
    )


def _attempt_ledger(analysis_state: Any) -> Dict[str, Dict[str, Any]]:
    ledger = getattr(analysis_state, "execution_attempt_ledger", None)
    if not isinstance(ledger, dict):
        ledger = {}
        analysis_state.execution_attempt_ledger = ledger
    return ledger


def _active_attempt_map(analysis_state: Any) -> Dict[str, str]:
    active = getattr(analysis_state, "execution_attempt_active", None)
    if not isinstance(active, dict):
        active = {}
        analysis_state.execution_attempt_active = active
    return active


def _last_attempt_map(analysis_state: Any) -> Dict[str, str]:
    last = getattr(analysis_state, "execution_attempt_last", None)
    if not isinstance(last, dict):
        last = {}
        analysis_state.execution_attempt_last = last
    return last


def ensure_execution_attempt_id(
    analysis_state: Any,
    planning_stage: Optional[str] = None,
    *,
    task_key: Optional[str] = None,
    attempt_id: Optional[str] = None,
    run_kind: Optional[str] = None,
) -> tuple[str, bool]:
    """Return the stable pre-request attempt id and whether it is new.

    Allocation happens before the next model/executor request. A process
    restart, node retry, or replacement plan sees the in-flight id and reuses
    it; only after the outcome is durably recorded does the next real attempt
    get a new identity.
    """
    if str(run_kind or "ordinary") != "ordinary":
        # Supplementary/chat/figure runs own separate settlement scopes and do
        # not spend the ordinary execution-revision budget.
        return "", False
    budget = execution_revision_budget(
        analysis_state, planning_stage, task_key=task_key
    )
    ledger = _attempt_ledger(analysis_state)
    active = _active_attempt_map(analysis_state)
    requested = str(attempt_id or "").strip()
    if requested:
        record = ledger.get(requested)
        if isinstance(record, dict):
            return requested, False
        ledger[requested] = {
            "attempt_id": requested,
            "ledger_version": 2,
            "budget_key": budget.key,
            "lineage_id": str(
                getattr(analysis_state, "restore_branch_id", None) or "main"
            ),
            "round_number": int(
                getattr(analysis_state, "current_round", 0) or 0
            ),
            "planning_stage": str(planning_stage or "full"),
            "task_key": _revision_task_identity(analysis_state, task_key),
            "status": "allocated",
            "budget_before": budget.attempts,
            "allocated_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
        }
        active[budget.key] = requested
        analysis_state.execution_attempt_active = active
        last = _last_attempt_map(analysis_state)
        last[budget.key] = requested
        analysis_state.execution_attempt_last = last
        return requested, True
    existing_id = str(active.get(budget.key) or "").strip()
    record = ledger.get(existing_id) if existing_id else None
    if existing_id and isinstance(record, dict) and record.get(
        "status"
    ) in {"allocated", "in_flight"}:
        last = _last_attempt_map(analysis_state)
        last[budget.key] = existing_id
        analysis_state.execution_attempt_last = last
        return existing_id, False
    new_id = f"exec_attempt_{uuid.uuid4().hex}"
    ledger[new_id] = {
        "attempt_id": new_id,
        "ledger_version": 2,
        "budget_key": budget.key,
        "lineage_id": str(
            getattr(analysis_state, "restore_branch_id", None) or "main"
        ),
        "round_number": int(
            getattr(analysis_state, "current_round", 0) or 0
        ),
        "planning_stage": str(planning_stage or "full"),
        "task_key": _revision_task_identity(analysis_state, task_key),
        "status": "allocated",
        "budget_before": budget.attempts,
        "allocated_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
    }
    active[budget.key] = new_id
    analysis_state.execution_attempt_active = active
    last = _last_attempt_map(analysis_state)
    last[budget.key] = new_id
    analysis_state.execution_attempt_last = last
    # Bound the ledger by insertion order while retaining active identities.
    if len(ledger) > MAX_EXECUTION_ATTEMPT_RECORDS:
        active_ids = set(active.values())
        keep = list(ledger.keys())[-MAX_EXECUTION_ATTEMPT_RECORDS:]
        ledger = {
            attempt: record for attempt, record in ledger.items()
            if attempt in keep or attempt in active_ids
        }
        analysis_state.execution_attempt_ledger = ledger
    return new_id, True


def begin_execution_request(
    analysis_state: Any,
    attempt_id: Optional[str],
    *,
    step_count: Optional[int] = None,
    dispatch_id: Optional[str] = None,
) -> bool:
    """Mark the attempt as having a request that may be in flight.

    This is written durably before the model/executor request. A process that
    recovers an ``in_flight`` attempt cannot tell whether the request reached
    the provider, so it must ask the user instead of silently resending it.
    The dispatch identity is the durable attribution: a recovered attempt is
    only bound when its dispatch can be proven the same one. A record that is
    already in flight under the same attribution is left untouched, so the
    executor's pre-request call is idempotent with the node's.
    Returns True when the durable record changed.
    """
    attempt = str(attempt_id or "").strip()
    if not attempt:
        return False
    ledger = _attempt_ledger(analysis_state)
    record = dict(ledger.get(attempt) or {})
    if record.get("revision_consumed"):
        return False
    if record.get("status") in {
        "failed", "completed", "abandoned", "failed_replay", "reconciled",
        "cancelled",
    }:
        return False
    target_dispatch = str(dispatch_id or "").strip()
    bound_dispatch = str(record.get("dispatch_id") or "").strip()
    same_in_flight = (
        record.get("status") == "in_flight"
        and record.get("request_status") == "in_flight"
    )
    if same_in_flight:
        if not target_dispatch or bound_dispatch == target_dispatch:
            # Never rewrite the start time of an already-recorded request.
            return False
        if bound_dispatch:
            # The existing attribution is authoritative; it is never
            # overwritten by a different caller.
            return False
    binds_new_dispatch = bool(target_dispatch and not bound_dispatch)
    changed = (
        not same_in_flight
        or binds_new_dispatch
        or record.get("request_step") != step_count
    )
    record.update({
        "attempt_id": attempt,
        "ledger_version": 2,
        "status": "in_flight",
        "request_status": "in_flight",
        "request_step": step_count,
    })
    if binds_new_dispatch:
        # A request prepared without a dispatch gains its attribution when the
        # executor supplies it; an existing attribution is never overwritten.
        record["dispatch_id"] = target_dispatch
    if not same_in_flight or not record.get("request_started_at"):
        record["request_started_at"] = datetime.now().isoformat()
    ledger[attempt] = record
    return changed


def attempt_for_dispatch(
    analysis_state: Any,
    dispatch_id: Optional[str],
    *,
    statuses: tuple = ("allocated", "in_flight"),
) -> Optional[str]:
    """Return the single live attempt bound to ``dispatch_id``.

    The whole ledger is searched, not just the current active pointer, because
    a snapshot restore can inherit an attempt whose budget key no longer
    matches. Ambiguous matches are rejected instead of guessed.
    """
    target = str(dispatch_id or "").strip()
    if not target:
        return None
    matches = []
    for attempt, record in (
        getattr(analysis_state, "execution_attempt_ledger", None) or {}
    ).items():
        if not isinstance(record, dict):
            continue
        if str(record.get("dispatch_id") or "").strip() != target:
            continue
        if str(record.get("status") or "") not in statuses:
            continue
        matches.append(str(attempt or "").strip())
    matches = [item for item in matches if item]
    if len(matches) > 1:
        logger.warning(
            "Execution attempt ledger has %d live attempts for dispatch %s; "
            "attribution is ambiguous",
            len(matches),
            target,
        )
        return None
    return matches[0] if matches else None


def reconcile_pending_execution_request(
    analysis_state: Any,
    planning_stage: Optional[str] = None,
    *,
    task_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Settle an in-flight request whose dispatch proves it was delivered.

    Only records that cannot be attributed to a dispatch keep the ambiguity
    prompt. This mutates the in-memory ledger only; the caller owns the durable
    save and its rollback.
    """
    pending = pending_execution_request(
        analysis_state, planning_stage, task_key=task_key
    )
    if not pending:
        return None
    attempt_id = str(pending.get("attempt_id") or "").strip()
    budget = execution_revision_budget(
        analysis_state, planning_stage, task_key=task_key
    )
    dispatch_id = str(pending.get("dispatch_id") or "").strip()
    if dispatch_id:
        from ..services.execution_cycles import find_dispatch

        dispatch = find_dispatch(analysis_state, dispatch_id)
        if dispatch is None:
            return pending
        dispatch_state = str(getattr(dispatch, "state", "") or "")
        if dispatch_state in {"completed", "failed", "cancelled"}:
            mark_execution_attempt_outcome(
                analysis_state,
                attempt_id,
                status="reconciled",
                failure_category=f"dispatch_{dispatch_state}",
                sources=list(pending.get("sources") or []),
                next_action="settle",
                budget=budget,
            )
            return None
        if dispatch_state == "parked":
            # The request produced a durable park, so it reached execution.
            acknowledge_execution_request(
                analysis_state, attempt_id, next_action="mid_batch_resume"
            )
            return None
        if dispatch_state == "dispatched":
            # The request marker and this state share one forced save, so a
            # still-dispatched record proves no executor request was sent.
            acknowledge_execution_request(
                analysis_state, attempt_id, next_action="redispatch"
            )
            return None
        return pending
    if int(pending.get("ledger_version") or 0) >= 2:
        # Post-0.68.2 direct entry without a dispatch: the request may still
        # have reached the provider, so a person must decide.
        return pending
    from ..services.execution_cycles import dispatch_records
    from ..services.lineage_visibility import record_visible_for_state

    # 0.68.1 records had no dispatch binding. Same round and branch is the
    # widest scope that is still attributable; any executing dispatch in it
    # could be the one this record belongs to, so the prompt is retained.
    candidates = [
        record
        for record in dispatch_records(
            analysis_state,
            round_number=int(pending.get("round_number") or 0),
        )
        if record_visible_for_state(record, analysis_state)
    ]
    if not candidates or any(
        str(getattr(record, "state", "") or "") == "executing"
        for record in candidates
    ):
        return pending
    mark_execution_attempt_outcome(
        analysis_state,
        attempt_id,
        status="reconciled",
        failure_category="legacy_no_dispatch_binding",
        sources=list(pending.get("sources") or []),
        next_action="settle",
        budget=budget,
    )
    return None


def acknowledge_execution_request(
    analysis_state: Any,
    attempt_id: Optional[str],
    *,
    next_action: Optional[str] = None,
) -> bool:
    """Record that a response receipt arrived for the in-flight request."""
    attempt = str(attempt_id or "").strip()
    if not attempt:
        return False
    ledger = _attempt_ledger(analysis_state)
    record = dict(ledger.get(attempt) or {})
    if record.get("status") != "in_flight":
        return False
    record.update({
        "status": "allocated",
        "request_status": "acknowledged",
        "request_acknowledged_at": datetime.now().isoformat(),
    })
    if next_action is not None:
        record["next_action"] = next_action
    ledger[attempt] = record
    return True


def pending_execution_request(
    analysis_state: Any,
    planning_stage: Optional[str] = None,
    *,
    task_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Return the active attempt whose request may have no receipt.

    Only ``in_flight`` is ambiguous. Allocated, acknowledged, and terminal
    records are safe to resume normally.
    """
    key = execution_revision_budget_key(
        analysis_state, planning_stage, task_key=task_key
    )
    attempt = str(
        (getattr(analysis_state, "execution_attempt_active", None) or {}).get(
            key
        )
        or ""
    ).strip()
    if not attempt:
        return None
    record = (
        getattr(analysis_state, "execution_attempt_ledger", None) or {}
    ).get(attempt)
    if not isinstance(record, dict):
        return None
    if record.get("status") != "in_flight":
        return None
    if record.get("revision_consumed"):
        return None
    return dict(record)


def mark_execution_attempt_outcome(
    analysis_state: Any,
    attempt_id: Optional[str],
    *,
    status: str,
    failure_category: Optional[str] = None,
    sources: Optional[List[str]] = None,
    next_action: Optional[str] = None,
    budget: Optional[ExecutionRevisionBudget] = None,
) -> Optional[Dict[str, Any]]:
    """Record one attempt outcome without touching the budget counter."""
    attempt = str(attempt_id or "").strip()
    if not attempt:
        return None
    ledger = _attempt_ledger(analysis_state)
    record = dict(ledger.get(attempt) or {})
    record.update({
        "attempt_id": attempt,
        "status": str(status),
        "failure_category": failure_category,
        "sources": list(dict.fromkeys(str(item) for item in (sources or []))),
        "next_action": next_action,
        "request_status": "settled",
        "updated_at": datetime.now().isoformat(),
    })
    if budget is not None:
        record["budget_key"] = budget.key
        record["budget_after"] = budget.attempts
    ledger[attempt] = record
    return record


def consume_execution_revision_attempt(
    analysis_state: Any,
    planning_stage: Optional[str] = None,
    *,
    task_key: Optional[str] = None,
    attempt_id: Optional[str] = None,
    failure_category: Optional[str] = None,
    sources: Optional[List[str]] = None,
    next_action: Optional[str] = None,
) -> ExecutionRevisionBudget:
    """Spend one execution revision, idempotently per attempt identity.

    This is the only deduction point. A replayed failure reuses its persisted
    attempt id and returns the existing decision without incrementing; the next
    real attempt has a new id and can spend the remaining credit.
    """
    budget = execution_revision_budget(
        analysis_state, planning_stage, task_key=task_key
    )
    attempt = str(attempt_id or "").strip()
    ledger = _attempt_ledger(analysis_state)
    if not attempt:
        attempt = str(
            _active_attempt_map(analysis_state).get(budget.key) or ""
        ).strip()
    record = dict(ledger.get(attempt) or {}) if attempt else {}
    if record.get("revision_consumed"):
        return ExecutionRevisionBudget(
            key=budget.key,
            attempts=budget.attempts,
            source="already_consumed",
            reason="This attempt already spent its revision credit.",
            attempt_id=attempt or None,
            consumed=False,
        )
    if budget.exhausted:
        if attempt:
            mark_execution_attempt_outcome(
                analysis_state,
                attempt,
                status="budget_exhausted",
                failure_category=failure_category,
                sources=sources,
                next_action=next_action or "settle_degraded",
                budget=budget,
            )
        return ExecutionRevisionBudget(
            key=budget.key,
            attempts=budget.attempts,
            source=budget.source,
            reason=budget.reason or "Execution revision ceiling reached.",
            legacy_key=budget.legacy_key,
            inherited=budget.inherited,
            attempt_id=attempt or None,
            consumed=False,
        )
    attempts_map = dict(
        getattr(analysis_state, "execution_revision_attempts", None) or {}
    )
    attempts_map[budget.key] = budget.attempts + 1
    analysis_state.execution_revision_attempts = attempts_map
    spent = ExecutionRevisionBudget(
        key=budget.key,
        attempts=budget.attempts + 1,
        source=budget.source,
        reason=budget.reason,
        legacy_key=budget.legacy_key,
        inherited=budget.inherited,
        attempt_id=attempt or None,
        consumed=True,
    )
    if attempt:
        record.update({
            "revision_consumed": True,
            "budget_before": budget.attempts,
            "budget_after": spent.attempts,
        })
        ledger[attempt] = record
        last = _last_attempt_map(analysis_state)
        last[budget.key] = attempt
        analysis_state.execution_attempt_last = last
        mark_execution_attempt_outcome(
            analysis_state,
            attempt,
            status="failed",
            failure_category=failure_category,
            sources=sources,
            next_action=next_action,
            budget=spent,
        )
        # The old active pointer must not make the next real attempt reuse a
        # terminal failure identity.
        active = _active_attempt_map(analysis_state)
        if active.get(budget.key) == attempt:
            active.pop(budget.key, None)
            analysis_state.execution_attempt_active = active
    return spent


def last_execution_attempt_id(
    analysis_state: Any,
    planning_stage: Optional[str] = None,
    *,
    task_key: Optional[str] = None,
) -> Optional[str]:
    """Return the persisted identity for this budget context, if any.

    Used only when a delivered result does not carry its identity (legacy or
    test payload). Real executor results always carry it; this keeps a replay
    from allocating a second identity for the same delivery.
    """
    key = execution_revision_budget_key(
        analysis_state, planning_stage, task_key=task_key
    )
    active = str(
        (getattr(analysis_state, "execution_attempt_active", None) or {}).get(
            key
        )
        or ""
    ).strip()
    if active:
        return active
    last = str(
        (getattr(analysis_state, "execution_attempt_last", None) or {}).get(
            key
        )
        or ""
    ).strip()
    return last or None


def decide_bioinfo_post_execution(
    planning_stage: str,
    plan_revision_requested: bool,
    result_status: str = "completed",
    incomplete_attempts: int = 0,
) -> str:
    """Decide what _bioinformatics_analysis should do after the agent returns.

    A "paused_for_revision" return is NOT a stage completion: the agent stopped
    partway through the current plan and must resume the SAME plan/stage after
    the revision is approved.

    ``incomplete_attempts`` is how many times this same round+stage has already
    been sent back for an execution-driven revision. At
    ``MAX_EXECUTION_REVISION_ATTEMPTS`` the round settles as degraded instead of
    re-planning again: the statuses that reach this clause -- forced_stop,
    max_steps_reached, error -- are the executor reporting that it already spent
    its own bounded budget and released, so re-running it is the caller
    repeating work the executor has already declared finished.

    The required-figure contract is deliberately NOT a clause here. It is still
    measured and still reaches the PI, as an observation on the round. Replanning
    cannot make a figure the review loop abandoned ("requires upstream
    reanalysis, skipping revision loop", or three revisions without approval)
    become report-eligible, so a refusal on it could never be worked off -- the
    same reasoning that demoted the executor's copy of this check to a
    non-blocking observation.

    Returns one of:
      "revision"        — agent paused mid-plan; keep current stage + current_plan,
                          do not cache the partial result.
      "incomplete"      — execution did not finish cleanly and attempts remain;
                          keep the stage and request one more plan revision.
      "stage1_complete" — stage1 finished, or exhausted its revision budget;
                          advance to stage2.
      "complete"        — stage2/full finished, or exhausted its revision budget.
    """
    if plan_revision_requested:
        return "revision"
    if (
        str(result_status or "").strip().lower() not in ("completed", "partial")
        and incomplete_attempts < MAX_EXECUTION_REVISION_ATTEMPTS
    ):
        return "incomplete"
    if planning_stage == "stage1":
        return "stage1_complete"
    return "complete"


_DIFF_LABELS = {
    'added': '[ADDED]',
    'removed': '[REMOVED]',
    'modified': '[MODIFIED]',
    'unchanged': '',
}


def _diff_plan_steps(prev_steps: List[Dict], curr_steps: List[Dict]) -> Dict[int, str]:
    """Compare steps between two plan versions. Returns {step_id: 'added'|'removed'|'modified'|'unchanged'}."""
    prev_by_id = {s['id']: s for s in prev_steps}
    curr_by_id = {s['id']: s for s in curr_steps}
    diff = {}
    all_ids = set(prev_by_id.keys()) | set(curr_by_id.keys())
    for sid in all_ids:
        if sid in curr_by_id and sid not in prev_by_id:
            diff[sid] = 'added'
        elif sid in prev_by_id and sid not in curr_by_id:
            diff[sid] = 'removed'
        elif sid in curr_by_id and sid in prev_by_id:
            prev = prev_by_id[sid]
            curr = curr_by_id[sid]
            if (prev.get('title') != curr.get('title') or
                prev.get('method') != curr.get('method') or
                prev.get('figure_requirements', []) != curr.get('figure_requirements', []) or
                bool(prev.get('allow_text_only', False)) !=
                bool(curr.get('allow_text_only', False)) or
                prev.get('text_only_reason', '') != curr.get('text_only_reason', '')):
                diff[sid] = 'modified'
            else:
                diff[sid] = 'unchanged'
    return diff


def _get_task_text(t) -> str:
    """Extract searchable text from a task (string or dict)."""
    if isinstance(t, dict):
        return " ".join(str(v) for v in t.values()).lower()
    return str(t).lower()


def prepend_species(text: str, species: str) -> str:
    """Prefix a task/topic string with the analysis species, if both are set.

    No-op when either the species or the text is empty, so callers can apply it
    unconditionally instead of repeating the same guard at each injection site.
    """
    if species and text:
        return f"Species: {species}\n\n{text}"
    return text


def _dict_to_task_text(t: dict) -> str:
    """Render a task/topic dict into a single string, matching keys case-insensitively."""
    lower = {str(k).lower(): v for k, v in t.items()}
    parts: List[str] = []
    for key in ("task", "description", "topic", "name"):
        if key in lower:
            parts.append(str(lower[key]))
            break
    if not parts:
        parts.append(str(t))
    if lower.get("rationale"):
        parts.append(f"(Rationale: {lower['rationale']})")
    if lower.get("recommended_methods"):
        methods = lower["recommended_methods"]
        if isinstance(methods, list):
            parts.append(f"[Methods: {'; '.join(str(m) for m in methods)}]")
        else:
            parts.append(f"[Methods: {methods}]")
    if lower.get("target_readouts"):
        readouts = lower["target_readouts"]
        if isinstance(readouts, list):
            parts.append(f"[Readouts: {'; '.join(str(r) for r in readouts)}]")
        else:
            parts.append(f"[Readouts: {readouts}]")
    return " ".join(parts)


def _normalize_tasks(tasks: list) -> List[str]:
    """Convert task items to strings — LLMs sometimes return dicts (or their repr) instead of plain strings."""
    result = []
    if tasks is None:
        return result
    if isinstance(tasks, (str, dict)):
        tasks = [tasks]
    for t in tasks:
        if isinstance(t, str):
            s = t.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed = ast.literal_eval(s)
                except (ValueError, SyntaxError):
                    parsed = None
                if isinstance(parsed, dict):
                    result.append(_dict_to_task_text(parsed))
                    continue
            result.append(t)
        elif isinstance(t, dict):
            result.append(_dict_to_task_text(t))
        else:
            result.append(str(t))
    return result


# === Per-round agent result cache ===
# Lives in AnalysisState (snapshot-persisted) so a snapshot-restored round can
# short-circuit nodes whose results are already known.

_AgentKey = Union[AgentType, str]


def _key(agent: _AgentKey) -> str:
    return agent.value if isinstance(agent, AgentType) else agent


def cache_hit(analysis_state, agent: _AgentKey) -> Optional[dict]:
    """Return the cached result dict for this agent in the current round, or None on miss/stale."""
    cache = analysis_state.current_round_cache
    if cache is None or cache.round_number != analysis_state.current_round:
        return None
    return cache.results.get(_key(agent))


def cache_store(analysis_state, agent: _AgentKey, result: dict) -> None:
    """Store an agent's canonical node-return dict into the current-round cache."""
    cache = analysis_state.current_round_cache
    if cache is None or cache.round_number != analysis_state.current_round:
        cache = AgentRoundCache(round_number=analysis_state.current_round)
        analysis_state.current_round_cache = cache
    cache.results[_key(agent)] = result


def cache_invalidate(analysis_state, agent: _AgentKey) -> None:
    """Drop a single agent's entry from the current-round cache (no-op if absent)."""
    cache = analysis_state.current_round_cache
    if cache is None:
        return
    cache.results.pop(_key(agent), None)


def build_integration_gate_payload(state: AnalysisState, session_id: str) -> dict:
    """Build the `integration_gate` WebSocket message content.

    Single source for the {cycle, integration_analysis, candidates,
    detailed_report_url} shape emitted at the integration gate.
    """
    reports = getattr(state, "integration_reports", None) or []
    detailed_report_url = (
        f"/api/session/{session_id}/detailed-report/html"
        if getattr(state, "detailed_report_html_path", None) else None
    )
    integration_report_url = (
        f"/api/session/{session_id}/integration-report/html"
        if getattr(state, "integration_report_html_path", None) else None
    )
    return {
        "cycle": getattr(state, "integration_cycle", 0),
        "integration_analysis": reports[-1] if reports else "",
        "candidates": list(getattr(state, "integration_gate_candidates", None) or []),
        "detailed_report_url": detailed_report_url,
        "html_url": integration_report_url,
    }
