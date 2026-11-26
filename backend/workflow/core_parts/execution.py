"""SingleCellAnalysisWorkflow execution method owners."""
from __future__ import annotations

import asyncio
import logging
import math
import os
import uuid

# Both pause locks are acquired under one shared deadline. The kernel dump is
# deliberately outside this bound: once both locks are owned, a slow but
# progressing save must finish rather than be abandoned half way.
PAUSE_LOCK_TIMEOUT_SECONDS = 30.0
_PAUSE_LOCK_TIMEOUT_ENV = "SCAI_PAUSE_LOCK_TIMEOUT_SECONDS"


def _pause_lock_timeout_seconds() -> float:
    """Read the shared pause-lock deadline, defaulting to 30 seconds."""
    raw = os.environ.get(_PAUSE_LOCK_TIMEOUT_ENV, "").strip()
    if not raw:
        return float(PAUSE_LOCK_TIMEOUT_SECONDS)
    try:
        value = float(raw)
    except ValueError:
        logging.getLogger(__name__).warning(
            "%s=%r is not a number of seconds; using %.1fs",
            _PAUSE_LOCK_TIMEOUT_ENV, raw, PAUSE_LOCK_TIMEOUT_SECONDS,
        )
        return float(PAUSE_LOCK_TIMEOUT_SECONDS)
    if not math.isfinite(value) or value <= 0:
        logging.getLogger(__name__).warning(
            "%s=%s is not a finite positive number of seconds; using %.1fs. "
            "An unbounded or zero deadline would never time out (or would "
            "abandon every pause before it started).",
            _PAUSE_LOCK_TIMEOUT_ENV, raw, PAUSE_LOCK_TIMEOUT_SECONDS,
        )
        return float(PAUSE_LOCK_TIMEOUT_SECONDS)
    return value


async def _acquire_pause_lock(lock, deadline: float) -> None:
    """Acquire one pause lock against the shared monotonic deadline.

    The timeout bounds acquisition in the calling task; the caller's kernel save
    is intentionally outside this helper.
    """
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        raise asyncio.TimeoutError
    async with asyncio.timeout(remaining):
        await lock.acquire()


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )


def _pause_gate_snapshot(self) -> dict:
    """Record the cooperative gate before pause() starts closing it.

    A pause that never acquires its locks must put the workflow back exactly
    where it was; otherwise the cleared events leave a durable RUNNING session
    that never advances.
    """
    snapshot = {
        "_pause_event": (
            getattr(getattr(self, "_pause_event", None), "is_set", lambda: True)()
        ),
        "_species_user_response": getattr(self, "_species_user_response", None),
    }
    for name in (
        "_continue_event",
        "_annotation_event",
        "_plan_review_event",
        "_species_event",
    ):
        event = getattr(self, name, None)
        snapshot[name] = event.is_set() if event is not None else None
    return snapshot


def _restore_pause_gate_after_failed_attempt(self, snapshot: dict) -> None:
    """Roll back a pause attempt that never owned both locks.

    The transition event is cleared because it is pause authority: the call
    that set it (the route landing marker or this attempt) failed. The
    cooperative pause event is restored to its pre-attempt state so a running
    analysis continues.
    """
    transition = getattr(self, "_pause_transition_event", None)
    if transition is not None:
        transition.clear()
    if hasattr(self, "_pause_landing"):
        self._pause_landing = False
    if hasattr(self, "_pause_landing_capture"):
        self._pause_landing_capture = None

    pause_event = getattr(self, "_pause_event", None)
    if pause_event is not None:
        if snapshot.get("_pause_event", True):
            pause_event.set()
        else:
            pause_event.clear()

    for name in (
        "_continue_event",
        "_annotation_event",
        "_plan_review_event",
        "_species_event",
    ):
        was_set = snapshot.get(name)
        event = getattr(self, name, None)
        if event is None or was_set is None:
            continue
        if was_set:
            event.set()
        # An event that was clear before the attempt is left alone: a signal
        # that arrived during the failed wait is a real answer, not pause
        # bookkeeping, and must not be discarded by the rollback.

    if "_species_user_response" in snapshot:
        if getattr(self, "_species_user_response", None) is None:
            self._species_user_response = snapshot["_species_user_response"]


async def _ainvoke_durably(graph, value, config):
    """Do not enter the next graph step before its checkpoint is durable."""
    return await graph.ainvoke(value, config, durability="sync")


async def _persist_reconciled_restart_intent(
    self, analysis_state, transaction=None,
) -> bool:
    """Make a repaired §6.5.4 handoff durable before the resume proceeds.

    The repair consumes an intent whose target already committed.  That is a
    real state transition (and, for a technical PAUSED, the write that leaves
    it), so it must reach disk before any checkpoint is resumed.  The caller
    opens the transaction *before* the repair so a refused save restores the
    exact pre-repair intent and status (T2 transaction safeguards).
    """
    from backend.services.state_transaction import (
        StateTransaction, durable_state_commit_confirmed,
    )

    transaction = transaction or StateTransaction(analysis_state)
    try:
        await analysis_state.increment_version()
        await self._send_state_sync(
            analysis_state, "restart_intent_reconciled",
            raise_on_save_error=True,
        )
    except BaseException as exc:
        if durable_state_commit_confirmed(exc):
            return True
        transaction.rollback(exc)
        logger.warning(
            "[%s] The repaired restart handoff could not be persisted; holding",
            getattr(self, "session_id", ""), exc_info=True,
        )
        return False
    return True


async def _latest_failure_state(self, config, fallback):
    """Keep committed results when a later workflow phase fails or stops."""
    from ...state import sessions as live_sessions

    live = live_sessions.get(self.session_id)
    if live is not None and live.status == TaskStatus.STOPPED:
        return live
    try:
        snapshot = await self.compiled_graph.aget_state(config)
        if snapshot and snapshot.values:
            return snapshot.values.get("analysis_state") or fallback
    except Exception:
        logger.warning("[%s] Could not read latest report checkpoint", self.session_id, exc_info=True)
    return fallback


def _restored_terminal_task_status(state: AnalysisState) -> TaskStatus:
    """Return the exact terminal outcome carried through lifecycle RUNNING."""
    payload = dict(getattr(state, "restore_resume_workflow_state", None) or {})
    raw_status = payload.get("terminal_status")
    if raw_status is None:
        current = getattr(state, "status", None)
        raw_status = getattr(current, "value", current)
    return {
        "completed": TaskStatus.COMPLETED,
        "stopped": TaskStatus.STOPPED,
        "failed": TaskStatus.FAILED,
    }.get(str(raw_status or "").lower(), TaskStatus.COMPLETED)


def _has_idle_restore_identity(state) -> bool:
    """Whether an idle/manual restore has a branch to hold.

    ``restore_branch_id`` is the current restore identity and the primary
    signal. ``last_restored_snapshot_id`` is accepted only as a compatibility
    fallback for sessions written before branch identity existed; durable
    origin never determines round arithmetic, plan resets, or cache resets.
    """
    if getattr(state, "restore_branch_id", None):
        return True
    return bool(getattr(state, "last_restored_snapshot_id", None))


def _has_fresh_start_intent(state) -> bool:
    """Whether lifecycle routing explicitly requested a new graph invocation."""
    return getattr(state, "restore_start_intent", None) in {
        "explicit_start",
        "completed_reanalysis",
    }


def _recursion_limit_for(self, analysis_state) -> int:
    """Size one invocation's superstep ceiling from the run's round budget.

    ``max_rounds <= 0`` means "use the configured default", the same resolution
    ``_check_convergence`` applies when it decides whether to stop.
    """
    from ..core import graph_recursion_limit

    rounds = int(getattr(analysis_state, "max_rounds", 0) or 0)
    if rounds <= 0:
        # Resume can reach the graph before __init__ ran (restore dispatch and
        # its tests build the workflow with __new__), so read the config
        # defensively rather than making the ceiling a hard dependency.
        rounds = int(getattr(getattr(self, "config", None), "max_rounds", 0) or 0)
    return graph_recursion_limit(rounds)


async def run(
    self,
    initial_state: AnalysisState,
    thread_id: str
) -> AnalysisState:
    """
    Run the complete workflow

    Args:
        initial_state: Initial analysis state
        thread_id: Thread ID for checkpointing

    Returns:
        Final analysis state
    """
    from backend.services.legacy_state_sanitizer import sanitize_legacy_state

    sanitize_legacy_state(initial_state, workflow_active=True)
    from ..gate_protocol import clear_pause_markers

    # Starting a run is a transition out of any paused generation; stale
    # restart bookkeeping must not make the new run's gates look paused.
    clear_pause_markers(initial_state, self)
    from backend.services.plan_format import ensure_plan_writable

    ensure_plan_writable(initial_state)

    from ...utils.runtime_pairing import refresh_runtime_availability
    refresh_runtime_availability(initial_state)

    # §1d: never run the graph forward on a kernel that is inconsistent with
    # the restored state. Twin of the lifecycle run guard.
    if is_forward_resume_blocked(
        getattr(initial_state, "runtime_restore_status", "complete"),
        coherence=state_runtime_coherence(initial_state),
        recompute_pending=bool(
            getattr(initial_state, "runtime_recompute_pending", False)
        ),
    ):
        logger.warning(
            f"[{self.session_id}] run blocked: runtime_restore_status="
            f"{getattr(initial_state, 'runtime_restore_status', 'complete')!r} "
            f"coherence={state_runtime_coherence(initial_state)!r}; "
            "refusing to start the graph"
        )
        self._set_status(initial_state, TaskStatus.FAILED)
        return initial_state

        return initial_state

    # Guard: terminal restore → no workflow, preserve its exact outcome.
    if (
        initial_state.restore_resume_kind == "terminal"
        and not _has_fresh_start_intent(initial_state)
    ):
        terminal_status = _restored_terminal_task_status(initial_state)
        logger.info(
            f"[{self.session_id}] Terminal restore — preserving "
            f"{terminal_status.value} "
            f"(current_round={initial_state.current_round})"
        )
        from ..gate_protocol import clear_pause_markers

        clear_pause_markers(initial_state, self)
        self._set_status(initial_state, terminal_status)
        self._consume_restore_resume_metadata(initial_state)
        return initial_state

    # Guard: idle restore (branch_id set but no resume kind) → persist only.
    # The session was restored from a manual snapshot with no continuation
    # target; the user must explicitly start analysis from the UI.
    # Exception: restore_start_intent="explicit_start" means the user clicked
    # Start — let the graph run (restore_entry will preserve round/plan).
    if (
        initial_state.restore_resume_kind is None
        and _has_idle_restore_identity(initial_state)
        and not _has_fresh_start_intent(initial_state)
    ):
        logger.info(
            f"[{self.session_id}] Idle restore — no auto-start "
            f"(branch={initial_state.restore_branch_id})"
        )
        # Ensure status reflects the idle state — PAUSED so the UI
        # offers a "Start" / "Resume" button rather than "Analysis running".
        if initial_state.status == TaskStatus.RUNNING:
            self._set_status(initial_state, TaskStatus.PAUSED)
        self._consume_restore_resume_metadata(initial_state)
        return initial_state

    # Store state for settings provider initialization
    self._state = initial_state

    try:
        await self._send_message("status", "Initializing analysis system...")
        await self.initialize()
        logger.info(f"Workflow initialized for session {self.session_id}")
    except Exception as e:
        logger.exception("Failed to initialize workflow")
        await self._send_message("error", f"Initialization failed: {str(e)}")
        self._set_status(initial_state, TaskStatus.FAILED)
        return initial_state

    # Guard: restored wait-state snapshot → continuation, not fresh run.
    if (
        initial_state.restore_resume_kind == "semantic_gate"
        and initial_state.restore_resume_gate in SEMANTIC_WAIT_GATES
        and initial_state.status == TaskStatus.RUNNING
    ):
        return await self.resume_restored_wait_state(initial_state)

    # Guard: graph-node restore → seed workflow state and start graph.
    # This handles the case where a snapshot was taken at a specific graph
    # node boundary. The initial workflow state is built from the restore
    # context so the correct planning stage and round are carried forward.
    if initial_state.restore_resume_kind == "graph_node":
        logger.info(
            f"[{self.session_id}] Graph-node restore — starting graph "
            f"from node {initial_state.restore_resume_node} "
            f"(round={initial_state.current_round})"
        )

    # Create initial workflow state
    workflow_state = self._make_initial_workflow_state(initial_state)

    # Run workflow
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": _recursion_limit_for(self, initial_state),
    }

    # Verify workflow was properly initialized
    if self.compiled_graph is None:
        error_msg = "Workflow not properly initialized - compiled_graph is None"
        logger.error(f"[{self.session_id}] {error_msg}")
        await self._send_message("error", error_msg)
        self._set_status(initial_state, TaskStatus.FAILED)
        return initial_state

    try:
        logger.info(f"Starting workflow execution for {thread_id}")
        final_state = await _ainvoke_durably(
            self.compiled_graph, workflow_state, config,
        )
        logger.info(f"Workflow completed for {thread_id}")
        return final_state["analysis_state"]

    except WorkflowSupersededError as e:
        # Deliberately does NOT touch session state: the restore already
        # persisted the authoritative state, and a terminal status written
        # here would overwrite exactly what the restore just installed.
        logger.info(f"[{self.session_id}] Run superseded by restore: {e}")
        return self._superseded_state(initial_state)

    except WorkflowTerminatedError as e:
        logger.warning(f"[{self.session_id}] Workflow terminated by user: {e}")
        self._set_status(initial_state, TaskStatus.STOPPED)
        initial_state.wait_input_reason = None
        await self._send_state_sync(initial_state, StateSyncChangeType.LLM_RETRY.value)
        return initial_state

    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        logger.error(f"Workflow execution failed: {error_detail}")
        await self._send_message("error", f"Workflow execution failed: {str(e)}")
        self._set_status(initial_state, TaskStatus.FAILED)
        initial_state.add_message(
            AgentType.PI,
            MessageRole.SYSTEM,
            f"Workflow execution failed: {str(e)}"
        )
        return initial_state

async def generate_report(
    self,
    initial_state: AnalysisState,
    thread_id: str
) -> AnalysisState:
    """
    Run only the report generation phase, bypassing analysis rounds.
    Used when a session completed all analysis rounds but was interrupted
    before report generation finished.
    """
    from backend.services.legacy_state_sanitizer import sanitize_legacy_state

    if sanitize_legacy_state(initial_state, workflow_active=True):
        if initial_state.status == TaskStatus.COMPLETED:
            return initial_state

    # §6.5.2 / §6.8.3 (cold_report): bind this report run to exactly one
    # generation.  A cold finalize intent names that generation; an ordinary
    # report run mints a fresh id so an older completion can never satisfy a
    # later intent.
    from backend.services.restart_intent import (
        REPORT_START_ADOPT,
        REPORT_START_COMPLETED,
        active_restart_intent,
        begin_report_generation,
        publish_report_generation,
        report_generation_start_decision,
        report_generation_is_stopped,
    )

    if report_generation_is_stopped(initial_state):
        return initial_state

    cold_report_intent = active_restart_intent(initial_state)
    expected_report_generation = ""
    if (
        cold_report_intent is not None
        and cold_report_intent.kind == "cold_report"
        and cold_report_intent.decision_id
    ):
        expected_report_generation = str(cold_report_intent.decision_id)
        initial_state.report_generation_id = expected_report_generation
    elif not getattr(initial_state, "report_generation_id", None):
        initial_state.report_generation_id = uuid.uuid4().hex

    output_committed = False
    from backend.services.report.output_generation import report_publication_owner
    owner = report_publication_owner(initial_state)
    if owner:
        from backend.services.report.output_generation import report_already_published
        from backend.services.report.paths import resolve_report_output_dir

        lineage = owner["lineage_id"]
        output_dir = resolve_report_output_dir(self.session_id, None if lineage == "main" else lineage)
        output_committed = await asyncio.to_thread(
            report_already_published, initial_state, output_dir,
        )
    if output_committed or report_generation_start_decision(initial_state) == REPORT_START_COMPLETED:
        # The generation this connection would publish already has a completed
        # publication: publishing again would duplicate the report and its
        # artifacts, so the recorded result is the result (§6.8.3).
        logger.info(
            "[%s] Report generation %s already published; not regenerating",
            self.session_id, initial_state.report_generation_id,
        )
        from backend.services.state_transaction import StateTransaction

        transaction = StateTransaction(initial_state)
        requested = bool(initial_state.consume_final_report_request())
        changed = publish_report_generation(initial_state) or requested
        if initial_state.status == TaskStatus.GENERATING_REPORT:
            # A crash between the publication save and the terminal status
            # leaves the session GENERATING_REPORT forever otherwise.
            initial_state.status = TaskStatus.COMPLETED
            changed = True
        if changed:
            try:
                await self._send_state_sync(
                    initial_state, "report_generation_already_published", raise_on_save_error=True,
                )
            except BaseException as exc:
                transaction.rollback(exc)
                raise
        return initial_state

    # Store state for settings provider initialization
    self._state = initial_state

    # Consume any integration-gate finalize request: once we commit to
    # report-only generation the flag must be cleared, otherwise a later WS
    # reconnect would see final_report_requested=True and re-trigger report
    # generation on every reconnect. The live integration-wait path clears
    # this in _wait_for_user_input, but the no-workflow report-only path
    # bypasses that node.
    initial_state.consume_final_report_request()

    try:
        await self._send_message("status", "Resuming report generation (analysis already complete)...")
        await self.initialize()
        logger.info(f"[{self.session_id}] Workflow initialized for report-only generation")
        # §6.8.2: register the generation in one forced save *before* any output
        # exists, and never consume the intent here.  A record this process
        # already owns as running is adopted as-is (the standalone runner wrote
        # it); anything else is (re)registered before the report runs.
        if report_generation_start_decision(initial_state) != REPORT_START_ADOPT:
            _record, _created = begin_report_generation(
                initial_state, source="generate_report",
            )
            if _created:
                await self._send_state_sync(
                    initial_state,
                    "report_generation_registered",
                    raise_on_save_error=True,
                )
    except Exception as e:
        logger.exception(f"[{self.session_id}] Failed to initialize for report generation")
        await self._send_message("error", f"Initialization failed: {str(e)}")
        self._set_status(initial_state, TaskStatus.FAILED)
        return initial_state

    # Create workflow state with existing analysis data
    config = {"configurable": {"thread_id": thread_id}}
    if self.compiled_graph is None:
        self._build_graph()

    workflow_state = None
    try:
        snapshot = await self.compiled_graph.aget_state(config)
        if snapshot and snapshot.values:
            workflow_state = snapshot.values
            workflow_state["analysis_state"] = initial_state
            workflow_state.pop("report_blocked", None)
            if initial_state.current_round > len(initial_state.round_results):
                from backend.services.plan_format import is_structured_read_only

                if is_structured_read_only(initial_state):
                    sandbox_state = dict(initial_state.sandbox_state or {})
                    note = (
                        "Report only: this legacy structured session was never "
                        "fully settled, so current-round results are reported "
                        "from stored records without analysis or PI synthesis."
                    )
                    sandbox_state["report_only_limitation"] = note
                    initial_state.sandbox_state = sandbox_state
                    initial_state.evidence_gate_findings = list(
                        initial_state.evidence_gate_findings or []
                    )
                else:
                    logger.info(f"[{self.session_id}] Found incomplete round {initial_state.current_round}, running report-only synthesis before report")
                    sandbox_state = dict(initial_state.sandbox_state or {})
                    sandbox_state["report_only_report"] = True
                    initial_state.sandbox_state = sandbox_state
                    try:
                        workflow_state = await self._pi_synthesis(workflow_state)
                    finally:
                        sandbox_state = dict(initial_state.sandbox_state or {})
                        sandbox_state.pop("report_only_report", None)
                        initial_state.sandbox_state = sandbox_state
    except WorkflowSupersededError as e:
        return self._superseded_report_result(initial_state, e)
    except WorkflowTerminatedError:
        self._set_status(initial_state, TaskStatus.STOPPED)
        initial_state.wait_input_reason = None
        await self._send_state_sync(initial_state, StateSyncChangeType.LLM_RETRY.value)
        return initial_state
    except Exception as e:
        logger.warning(f"[{self.session_id}] Could not load state from checkpointer: {e}")

    if workflow_state is None:
        workflow_state = {
            "analysis_state": initial_state,
            "current_round": initial_state.current_round,
            "pi_instructions": {},
            "pathology_result": None,
            "bioinformatics_result": None,
            "biochemistry_result": None,
            "literature_result": None,
            "round_result": None,
            "should_continue": False,
            "error": None,
            "messages": []
        }

    try:
        logger.info(f"[{self.session_id}] Running report generation only (skipping analysis)")
        # Report-only execution uses the same durable graph as ordinary runs.
        # Otherwise failures are recorded only in session.json while the graph
        # still points at an unrelated analysis node (or END).
        entry_state = {
            **workflow_state,
            "report_blocked": False,
            "failed_node": None,
            "_restore_entry_plan": {
                "intent": "graph_node", "target_node": "generate_final_report",
            },
        }
        entry_state.pop("messages", None)  # This channel appends on update.
        self._current_analysis_state = initial_state
        self._current_graph_state = entry_state
        await self.compiled_graph.aupdate_state(config, entry_state, as_node="restore_entry")
        state = await _ainvoke_durably(self.compiled_graph, None, config)
        logger.info(f"[{self.session_id}] Report generation completed")
        final = state["analysis_state"]
        # §6.5.2 / §6.8.3 (cold_report): the handoff completes on the save that
        # published the report -- registering the generation record is not
        # enough, and a completion of a different generation cannot satisfy this
        # intent.  The publication node already wrote both in its one save; this
        # is the same rule applied to the state it returned.
        if getattr(final, "status", None) == TaskStatus.COMPLETED:
            publish_report_generation(
                final, generation_id=expected_report_generation or None,
            )
        return final
    except WorkflowSupersededError as e:
        return self._superseded_report_result(initial_state, e)
    except WorkflowTerminatedError:
        effective = await _latest_failure_state(self, config, initial_state)
        self._set_status(effective, TaskStatus.STOPPED)
        effective.wait_input_reason = None
        await self._send_state_sync(effective, StateSyncChangeType.LLM_RETRY.value)
        return effective
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        logger.error(f"[{self.session_id}] Report generation failed: {error_detail}")
        await self._send_message("error", f"Report generation failed: {str(e)}")
        effective = await _latest_failure_state(self, config, initial_state)
        self._set_status(effective, TaskStatus.FAILED)
        return effective

def _superseded_state(self, *fallbacks: Optional[AnalysisState]) -> Optional[AnalysisState]:
    """The state a superseded run must return, and the flag it must drop.

    Shared tail of every ``WorkflowSupersededError`` handler in this class.
    The restore has already persisted the authoritative object, so the live
    session wins over whatever this run was holding; the fallbacks are tried
    in order only when it is gone. The session-scoped superseded flag is
    cleared because this run IS the superseded one and it has now unwound —
    forgetting that in one handler leaks the flag across the process.
    """
    from ...state import sessions as live_sessions

    state = live_sessions.get(self.session_id)
    for fallback in fallbacks:
        if state:
            break
        state = fallback
    return state

def _superseded_report_result(
    self, initial_state: AnalysisState, exc: BaseException,
) -> AnalysisState:
    """Unwind a report run that a committed restore superseded.

    `generate_report` reaches acknowledgement sites (``_pi_synthesis``'s
    node-entry hook, the post-report capture's handover), so it can be
    frozen on a restore safe point and woken with its state already
    replaced. Both of its generic handlers used to absorb that: the
    checkpointer-load one mislabelled it as "could not load state from
    checkpointer" and kept generating — producing reports and a post-report
    snapshot from the state the restore had just discarded — and the
    trailing one wrote FAILED, which is exactly what WorkflowSupersededError
    forbids (see helpers.py).

    Deliberately does not touch session state: the restore already persisted
    the authoritative object. Returning that object rather than
    ``initial_state`` keeps a caller that saves the result from writing the
    pre-restore state back. The session-scoped superseded flag is cleared
    here because this run IS the superseded one and it has now unwound; no
    report path did that, so the flag used to outlive the process.
    """
    logger.info(
        f"[{self.session_id}] Report generation superseded by restore: {exc}"
    )
    # Keep a workflow-scoped record before dropping the session-scoped one.
    # The report runner's `finally` calls close(), which reads both to decide
    # `save=not superseded`; a report workflow is never registered in
    # `state.workflows`, so `_retire_superseded_workflow` cannot set the flag
    # on it and close() would otherwise start a kernel purely to re-dump the
    # runtime the restore just installed and verified.
    self._restore_superseded = True
    return self._superseded_state(initial_state)

async def _invoke_restore_entry(
    self, analysis_state: AnalysisState, thread_id: str,
) -> AnalysisState:
    from ..gate_protocol import clear_pause_markers

    clear_pause_markers(analysis_state, self)
    self._set_status(analysis_state, TaskStatus.RUNNING)
    self._current_analysis_state = analysis_state
    workflow_state = self._make_initial_workflow_state(
        analysis_state,
        current_round=analysis_state.current_round,
    )
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": _recursion_limit_for(self, analysis_state),
    }
    final_state = await _ainvoke_durably(
        self.compiled_graph, workflow_state, config,
    )
    return final_state["analysis_state"]

async def resume(
    self,
    thread_id: str,
    analysis_state: Optional[AnalysisState] = None
) -> AnalysisState:
    """Resume a paused workflow

    Args:
        thread_id: Thread ID for checkpointing
        analysis_state: Optional analysis state to restore custom config from
    """
    logger.info(f"[{self.session_id}] Resuming workflow for thread {thread_id}")

    if analysis_state is not None:
        from backend.services.legacy_state_sanitizer import sanitize_legacy_state

        sanitize_legacy_state(analysis_state, workflow_active=True)
        from backend.services.plan_format import ensure_plan_writable

        ensure_plan_writable(analysis_state)

    def _start_validated_resume_clock() -> None:
        """Start only after blocked/terminal/wait checks have passed."""
        if analysis_state is None:
            return
        if getattr(analysis_state, "status", None) in {
            TaskStatus.PAUSED,
            TaskStatus.WAITING_INPUT,
            TaskStatus.WAITING_ANNOTATION,
            TaskStatus.WAITING_PLAN_REVIEW,
            TaskStatus.WAITING_SPECIES_INPUT,
            TaskStatus.STOPPED,
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.GENERATING_REPORT,
        }:
            return
        if bool(
            getattr(
                getattr(analysis_state, "round_loop", None),
                "user_summary_requested", False,
            )
        ):
            return
        from backend.services.run_budget import (
            heartbeat, resume as budget_resume, start_active_clock,
        )

        budget_resume(analysis_state, "offline_recovery", "")
        start_active_clock(analysis_state)
        heartbeat(analysis_state)

    from ...utils.runtime_pairing import refresh_runtime_availability
    live_continuation = (
        is_live_runtime_continuation_safe(
            self.session_id, analysis_state, self,
        )
        if analysis_state is not None
        else False
    )
    if analysis_state is not None and not live_continuation:
        refresh_runtime_availability(analysis_state)

    # §1d: never run the graph forward on a kernel that is inconsistent with
    # the restored state. This is the workflow-level twin of the lifecycle
    # resume block and covers the WebSocket-reconnect resume path.
    if (
        analysis_state is not None
        and is_forward_resume_blocked(
            getattr(analysis_state, "runtime_restore_status", "complete"),
            coherence=state_runtime_coherence(analysis_state),
            recompute_pending=bool(
                getattr(analysis_state, "runtime_recompute_pending", False)
            ),
        )
        and not live_continuation
    ):
        logger.warning(
            f"[{self.session_id}] resume blocked: runtime_restore_status="
            f"{getattr(analysis_state, 'runtime_restore_status', 'complete')!r} "
            f"coherence={state_runtime_coherence(analysis_state)!r}; "
            "holding without running the graph"
        )
        # Holding must not leave the session RUNNING. It used to: a held
        # WebSocket reconnect persisted RUNNING, POST /run then answered 400
        # "Analysis already running" and /resume acts only on PAUSED, so the
        # session was reachable only through Pause. PAUSED keeps the one action
        # that can actually resolve this -- re-running from the input data --
        # available, and the run path's twin of this guard likewise sets a
        # status rather than returning untouched.
        if analysis_state.status == TaskStatus.RUNNING:
            self._set_status(analysis_state, TaskStatus.PAUSED)
        return analysis_state

    # Terminal restore → no workflow, preserve its exact outcome.
    if (
        analysis_state is not None
        and analysis_state.restore_resume_kind == "terminal"
        and not _has_fresh_start_intent(analysis_state)
    ):
        terminal_status = _restored_terminal_task_status(analysis_state)
        logger.info(
            f"[{self.session_id}] Terminal restore in resume — preserving "
            f"{terminal_status.value} "
            f"(round={analysis_state.current_round})"
        )
        from ..gate_protocol import clear_pause_markers

        clear_pause_markers(analysis_state, self)
        self._set_status(analysis_state, terminal_status)
        self._consume_restore_resume_metadata(analysis_state)
        return analysis_state

    # Re-initialize agents and components if not already initialized
    if self.compiled_graph is None:
        # Restore state for settings provider initialization
        if analysis_state:
            self._state = analysis_state
        logger.info(f"[{self.session_id}] Re-initializing workflow components for resume")
        await self.initialize()

    # A restore Retry may reconstruct the workflow after its new job has
    # already requested a safe point. Acknowledge before touching the
    if analysis_state is not None:
        from ...state import sessions as live_sessions

        refreshed_state = live_sessions.get(self.session_id)
        if refreshed_state is not None:
            analysis_state = refreshed_state
            self._state = refreshed_state

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": _recursion_limit_for(self, analysis_state),
    }

    # Get current state
    state = await self.compiled_graph.aget_state(config)

    retry_request = (
        (analysis_state.sandbox_state or {}).get("node_retry")
        if analysis_state is not None else None
    )
    if retry_request:
        from ...constants import WORKFLOW_GRAPH_NODES

        request_id = retry_request.get("id")
        if not request_id:
            raise ValueError("Node retry request has no identity")
        # Older report-only calls bypassed the graph. Their host-written
        # detailed-report failure marker is the exact continuation point,
        # including when that path never created a graph checkpoint.
        report_retry = (
            (analysis_state.sandbox_state or {}).get("failed_node")
            == "generate_detailed_report"
            and retry_request.get("node_name") in (None, "generate_detailed_report")
            and not retry_request.get("skip")
        )
        if report_retry and (not state or not state.values):
            seed = self._make_initial_workflow_state(
                analysis_state, current_round=analysis_state.current_round,
            )
            seed["_restore_entry_plan"] = {"intent": "idle"}
            seed.pop("messages", None)
            await self.compiled_graph.aupdate_state(config, seed, as_node="restore_entry")
            state = await self.compiled_graph.aget_state(config)
        if not state or not state.values:
            raise ValueError("Cannot retry a node without its saved workflow checkpoint")
        retry_state = analysis_state.model_copy(deep=True)
        retry_state.sandbox_state.pop("node_retry", None)
        if state.values.get("node_retry_id") != request_id:
            failed_node = state.values.get("failed_node")
            pending_nodes = tuple(state.next or ())
            target = retry_request.get("node_name") or (
                "generate_detailed_report" if report_retry else failed_node
            )
            if not target and len(pending_nodes) == 1:
                target = pending_nodes[0]
            if (
                target not in WORKFLOW_GRAPH_NODES
                or target == "restore_entry"
                or (target != failed_node and target not in pending_nodes and not report_retry)
            ):
                raise ValueError("Retry target does not match the failed or pending checkpoint node")
            skip_nodes = list(state.values.get("skip_nodes") or [])
            if retry_request.get("skip"):
                handler = getattr(self, f"_{target}", None)
                if getattr(handler, "_retry_node_name", None) != target:
                    raise ValueError("The failed node does not support Skip")
                if target not in skip_nodes:
                    skip_nodes.append(target)
            else:
                skip_nodes = [node for node in skip_nodes if node != target]
            retry_state.sandbox_state.pop("failed_node", None)
            # Skip decisions belong to the current graph round, not session state.
            retry_state.sandbox_state.pop("skip_nodes", None)
            from ..gate_protocol import clear_pause_markers

            clear_pause_markers(retry_state, self)
            retry_state.status = TaskStatus.RUNNING
            # Rearm the existing checkpoint through the graph's registered
            # routing entry, retaining the round, plan, feedback and results.
            # The token and scheduled successor commit together, so a stale
            # session.json retry intent cannot replay this action after a crash.
            await self.compiled_graph.aupdate_state(config, {
                "analysis_state": retry_state,
                "node_retry_id": request_id,
                "failed_node": None,
                "should_continue": True,
                "error": None,
                "skip_nodes": skip_nodes,
                "_restore_entry_plan": {"intent": "graph_node", "target_node": target},
            }, as_node="restore_entry")
            state = await self.compiled_graph.aget_state(config)
        else:
            # The checkpoint may already have progressed beyond this request.
            # Never replace its results with the stale session retry payload.
            retry_state = state.values["analysis_state"].model_copy(deep=True)
            retry_state.sandbox_state.pop("node_retry", None)
        analysis_state = retry_state

    if analysis_state is not None and not retry_request:
        from backend.services.restart_intent import (
            active_restart_intent, reconcile_restart_intent_handoff,
            restart_intent_of,
        )
        from ..gate_recovery import (
            needs_cold_gate_owner, resume_cold_gate_owner,
            resume_cold_restart_intent,
        )

        # §6.4.1, first: PAUSED without a valid intent is a *user* pause (or a
        # suspended cold intent).  Nobody runs the graph; the caller holds the
        # connection and only an explicit Resume may change that.
        if (
            analysis_state.status == TaskStatus.PAUSED
            and active_restart_intent(analysis_state) is None
        ):
            logger.info(
                f"[{self.session_id}] Resume requested while the session is "
                "paused without a restart intent; holding without running the "
                "graph"
            )
            return analysis_state

        # Session load preserves an unanswered species prompt while parked. Explicit
        # Resume commits RUNNING; its saved prompt identifies the interrupted node.
        from backend.services.restart_intent import species_resume_node
        node = species_resume_node(analysis_state)
        if (node and analysis_state.status in {TaskStatus.RUNNING, TaskStatus.WAITING_SPECIES_INPUT}
                and not analysis_state.final_report_requested and not active_restart_intent(analysis_state)):
            from ..gate_recovery import _resume_bound_graph_owner
            seed = dict(state.values) if state and state.values else self._make_initial_workflow_state(
                analysis_state, current_round=analysis_state.current_round,
            )
            seed["analysis_state"] = analysis_state
            seed.pop("messages", None)
            return await _resume_bound_graph_owner(self, analysis_state, seed, config, node)

        # §6.5.4: repair an intent whose target already committed.  A repaired
        # (or already consumed) intent is not authority; the ordinary checkpoint
        # path below then re-enters the target, which reuses its own record.
        # The repair is itself a write: persist it with the T2 safeguards
        # before any checkpoint is resumed.
        intent_before = restart_intent_of(analysis_state)
        was_consumed = bool(
            intent_before is not None
            and (intent_before.consumed_at is not None or intent_before.consumed_by)
        )
        repair_transaction = None
        if intent_before is not None and not was_consumed:
            from backend.services.state_transaction import StateTransaction

            repair_transaction = StateTransaction(analysis_state)
        repaired = reconcile_restart_intent_handoff(analysis_state)
        newly_repaired = bool(
            repaired
            and not was_consumed
            and intent_before is not None
            and intent_before.consumed_at is not None
        )
        if newly_repaired and not await _persist_reconciled_restart_intent(
            self, analysis_state, repair_transaction,
        ):
            return analysis_state

        # An armed intent with a target node seeds that node directly, whatever
        # the checkpoint says (END, parked gate, or no checkpoint at all).
        seeded = await resume_cold_restart_intent(
            self, analysis_state, state, config,
        )
        if seeded is not None:
            return seeded

        # An intent without a target node leaves the entry to the gate's cold
        # recovery router, authorized by the intent (§6.4.1).
        if needs_cold_gate_owner(analysis_state, state):
            return await resume_cold_gate_owner(self, analysis_state, state, config)

        # The target may have committed to session.json and then died inside its
        # graph task. Keep that task and its checkpoint cursor; bind its state to
        # the loaded owner rather than asking LangGraph to infer a new predecessor.
        intent = restart_intent_of(analysis_state)
        if (intent and intent.consumed_at and intent.kind in {"cold_plan_decision", "cold_plan_review"}
                and intent.target_node and state and tuple(state.next or ()) == (intent.target_node,)):
            from ..gate_recovery import capture_cold_gate_owner
            binding = capture_cold_gate_owner(self, analysis_state, intent.target_node)
            try:
                _start_validated_resume_clock()
                result = await _ainvoke_durably(self.compiled_graph, None, config)
                return result["analysis_state"]
            finally:
                if getattr(self, "_cold_gate_owner_binding", None) is binding:
                    self._cold_gate_owner_binding = None

    # Graph already at END (no pending nodes) — nothing to resume.
    # Continuing would inject stale RUNNING status and ainvoke(None)
    # returns it unchanged, causing an infinite resume loop on every
    # WebSocket reconnect (kernel restart → reconnect → resume → RUNNING).
    if state and state.values and not state.next:
        effective = state.values.get("analysis_state") or analysis_state
        terminal_statuses = {
            TaskStatus.COMPLETED,
            TaskStatus.STOPPED,
            TaskStatus.FAILED,
        }
        if effective and effective.status not in terminal_statuses:
            from backend.services.restart_intent import active_restart_intent

            if active_restart_intent(analysis_state) is not None:
                # A cold intent still owns the continuation; an END checkpoint
                # must not be turned into COMPLETED under it (§6.6/T3-02).
                logger.info(
                    f"[{self.session_id}] Resume requested at an END checkpoint "
                    "with an armed restart intent; holding the intent"
                )
                return analysis_state
            from ..gate_protocol import clear_pause_markers

            clear_pause_markers(effective, self)
            self._set_status(effective, TaskStatus.COMPLETED)
            logger.info(
                f"[{self.session_id}] Resume requested but graph already "
                "terminated; marking complete"
            )
        else:
            logger.info(
                f"[{self.session_id}] Resume requested but graph already "
                f"terminated; preserving status={getattr(effective, 'status', None)}"
            )
        return effective

    if state and state.values:
        # Restore _current_analysis_state for callbacks
        self._current_analysis_state = state.values.get("analysis_state")
        self._current_graph_state = state.values

        # Inject latest analysis_state if provided (so user changes during pause are picked up)
        # An explicit retry already committed its state and successor atomically.
        # Another unqualified update can infer the old terminal node and erase
        # that successor, or be ambiguous on a newly seeded checkpoint.
        if analysis_state and not retry_request:
            await self.compiled_graph.aupdate_state(config, {"analysis_state": analysis_state})
            self._current_analysis_state = analysis_state
            # Keep in-memory graph state in sync with the updated checkpoint
            self._current_graph_state = {**state.values, "analysis_state": analysis_state}

        # The graph checkpoint owns round-scoped Skip decisions. Legacy
        # session-level lists have no round identity and must not overwrite it.

        # Resume from checkpoint
        logger.info(f"[{self.session_id}] Found saved state, resuming execution")
        if analysis_state is not None:
            from ..gate_protocol import clear_pause_markers

            clear_pause_markers(analysis_state, self)
        _start_validated_resume_clock()
        try:
            final_state = await _ainvoke_durably(
                self.compiled_graph, None, config,
            )
            logger.info(f"[{self.session_id}] Workflow resumed and completed")
            return final_state["analysis_state"]
        except WorkflowSupersededError as e:
            logger.info(f"[{self.session_id}] Resume superseded by restore: {e}")
            return self._superseded_state(
                analysis_state, state.values.get("analysis_state")
            )

        except WorkflowTerminatedError as e:
            logger.warning(f"[{self.session_id}] Workflow terminated by user: {e}")
            effective = await _latest_failure_state(
                self, config, analysis_state or state.values.get("analysis_state"),
            )
            if effective:
                from ..gate_protocol import clear_pause_markers

                clear_pause_markers(effective, self)
                self._set_status(effective, TaskStatus.STOPPED)
                effective.wait_input_reason = None
            return effective or analysis_state or state.values["analysis_state"]

    # No checkpoint found. Exact continuation only — never fall back to a
    # generic fresh run from initialize_round.
    if analysis_state is None:
        logger.error(f"[{self.session_id}] No checkpoint and no analysis_state for {thread_id}")
        raise ValueError(f"No saved state found for thread {thread_id}")

    if (
        analysis_state.restore_resume_kind == "semantic_gate"
        and analysis_state.restore_resume_gate in SEMANTIC_WAIT_GATES
        and analysis_state.status == TaskStatus.RUNNING
    ):
        return await self.resume_restored_wait_state(analysis_state)

    if analysis_state.restore_resume_kind == "graph_node":
        logger.info(
            f"[{self.session_id}] Graph-node restore without checkpoint — "
            f"seeding exact next node {analysis_state.restore_resume_node} "
            f"(round={analysis_state.current_round})"
        )
        from ..gate_protocol import clear_pause_markers

        clear_pause_markers(analysis_state, self)
        self._set_status(analysis_state, TaskStatus.RUNNING)
        self._current_analysis_state = analysis_state
        workflow_state = self._make_initial_workflow_state(
            analysis_state, current_round=analysis_state.current_round
        )
        if analysis_state.restore_resume_node:
            workflow_state["_restore_resume_node"] = analysis_state.restore_resume_node
        _start_validated_resume_clock()
        try:
            final_state = await _ainvoke_durably(
                self.compiled_graph, workflow_state, config,
            )
            logger.info(f"[{self.session_id}] Exact graph-node continuation completed")
            self._consume_restore_resume_metadata(final_state["analysis_state"])
            return final_state["analysis_state"]
        except WorkflowSupersededError as e:
            logger.info(f"[{self.session_id}] Resume superseded by restore: {e}")
            return self._superseded_state(analysis_state)

        except WorkflowTerminatedError as e:
            logger.warning(f"[{self.session_id}] Workflow terminated by user: {e}")
            effective = await _latest_failure_state(self, config, analysis_state)
            if effective:
                from ..gate_protocol import clear_pause_markers

                clear_pause_markers(effective, self)
                self._set_status(effective, TaskStatus.STOPPED)
                effective.wait_input_reason = None
            return effective

    if analysis_state.status in (TaskStatus.WAITING_INPUT, TaskStatus.WAITING_ANNOTATION):
        logger.info(
            f"[{self.session_id}] Status is {analysis_state.status.value}, "
            f"deferring to HITL-hold path"
        )
        return analysis_state

    if _has_fresh_start_intent(analysis_state):
        _start_validated_resume_clock()
        return await self._invoke_restore_entry(analysis_state, thread_id)

    # Idle / unknown: do not invent a fresh initialize_round run.
    logger.info(
        f"[{self.session_id}] No checkpoint and no exact continuation target "
        f"(kind={analysis_state.restore_resume_kind}); holding without fresh run "
        f"(current_round={analysis_state.current_round})"
    )
    if analysis_state.status == TaskStatus.RUNNING:
        self._set_status(analysis_state, TaskStatus.PAUSED)
    self._consume_restore_resume_metadata(analysis_state)
    return analysis_state

class PauseRuntimeLease:
    """Runtime locks owned by one Pause across its final state commit.

    Phase 3 of the Pause protocol takes the tail and turn locks, pairs the
    executor checkpoint and saves the kernel.  The route must still hold those
    locks while it re-reads the session, proves the same session object and
    commits PAUSED plus the frozen clocks in one write.  This object is the
    hand-off between those two phases: ``release(committed=False)`` undoes the
    cooperative-gate clear as well, ``release(committed=True)`` leaves the
    durable Pause in force.
    """

    def __init__(self, workflow, owners, gate_snapshot):
        self._workflow = workflow
        self._owners = list(owners)
        self._gate_snapshot = gate_snapshot
        self._released = False

    def owned_locks(self):
        return list(self._owners)

    async def release(self, *, committed: bool) -> None:
        if self._released:
            return
        self._released = True
        for owner in reversed(self._owners):
            owner.release()
        if not committed:
            _restore_pause_gate_after_failed_attempt(
                self._workflow, self._gate_snapshot,
            )


def _clear_pause_gate_events(self) -> None:
    """Block the cooperative gate and every HITL event before acquiring locks."""
    self._pause_event.clear()
    transition = getattr(self, "_pause_transition_event", None)
    if transition is None:
        transition = asyncio.Event()
        self._pause_transition_event = transition
    transition.set()
    self._continue_event.clear()
    self._annotation_event.clear()
    self._plan_review_event.clear()
    self._species_event.clear()
    self._species_user_response = None


async def _save_pause_runtime(self, analysis_state) -> dict:
    """Pair the executor checkpoint and save the kernel while locks are owned.

    Returns the runtime projection and whether persistence committed.  This
    function deliberately does not set status, park the budget stopwatch or
    freeze a gate clock: those belong to the final transaction, so a Pause that
    never commits leaves no durable or in-memory Pause field behind.
    """
    annotation_checkpoint = getattr(
        getattr(self, "bioinformatics_agent", None),
        "pending_tool_checkpoint", None,
    )
    # The sandbox sync API writes projection fields onto the object it is
    # handed.  Hand it a copy: the runtime phase must not mutate the shared
    # AnalysisState before the route's final transaction.  The returned
    # projection is applied by the caller before its rollback baseline.
    runtime_state = analysis_state.model_copy(update={
        "runtime_persistence": dict(analysis_state.runtime_persistence or {}),
        "sandbox_state": dict(analysis_state.sandbox_state or {}),
    })
    runtime_persisted = True
    annotation_pair_persisted = True
    if self.sandbox and getattr(annotation_checkpoint, "tool_name", None) == "annotate_clusters":
        from backend.agents.bioinformatics.executor_checkpoint import (
            ANNOTATION_RESUME_NOTE,
        )

        try:
            # Prepared before the dump, exactly as the decision-snapshot writer
            # does: the pair captured with this generation is the executor
            # position that generation belongs to.
            await annotation_checkpoint.checkpoint_now(
                "step_pause_annotation",
                result_text=ANNOTATION_RESUME_NOTE,
            )
        except Exception:
            annotation_pair_persisted = False
            runtime_persisted = False
            logger.warning(
                "[%s] Pause could not pair the annotation transcript with "
                "the runtime generation; keeping the previous committed "
                "generation",
                self.session_id,
                exc_info=True,
            )
            try:
                self.sandbox.sync_runtime_persistence_state(runtime_state)
            except Exception:
                logger.warning(
                    "[%s] Could not synchronise runtime persistence after a "
                    "failed annotation pair save",
                    self.session_id,
                    exc_info=True,
                )

    if self.sandbox:
        if annotation_pair_persisted:
            try:
                # The pair is only captured by a commit, and a save at an
                # unchanged revision would otherwise reuse the previous
                # generation and leave the refreshed transcript behind.
                force_pair_refresh = annotation_checkpoint is not None
                had_force = hasattr(
                    self.sandbox, "_force_generation_pair_refresh",
                )
                previous_force = getattr(
                    self.sandbox, "_force_generation_pair_refresh", False,
                )
                if force_pair_refresh:
                    self.sandbox._force_generation_pair_refresh = True
                try:
                    saved = await self.sandbox.save_session()
                finally:
                    if force_pair_refresh:
                        if not had_force:
                            delattr(
                                self.sandbox,
                                "_force_generation_pair_refresh",
                            )
                        else:
                            self.sandbox._force_generation_pair_refresh = (
                                previous_force
                            )
                persistence = self.sandbox.sync_runtime_persistence_state(
                    runtime_state
                )
                if not saved or persistence.get("status") == "failed":
                    raise RuntimeError(
                        "runtime persistence did not commit a current generation"
                    )
            except Exception:
                runtime_persisted = False
                logger.warning(
                    "[%s] Pause could not persist the runtime; keeping the "
                    "previous committed generation",
                    self.session_id,
                    exc_info=True,
                )
                try:
                    self.sandbox.sync_runtime_persistence_state(runtime_state)
                except Exception:
                    logger.warning(
                        "[%s] Could not synchronise runtime persistence after a "
                        "failed pause save",
                        self.session_id,
                        exc_info=True,
                    )
        # Independent of the dump (spec 5.1): a failed runtime save must not
        # take the notebook with it.
        try:
            self.sandbox.notebook_state.save()
        except Exception:
            logger.warning(
                "[%s] Notebook save failed while pausing",
                self.session_id,
                exc_info=True,
            )
        logger.info(f"[{self.session_id}] Sandbox pause persistence attempted")
    return {
        "runtime_persisted": runtime_persisted,
        "annotation_pair_persisted": annotation_pair_persisted,
        "runtime_persistence": dict(
            getattr(runtime_state, "runtime_persistence", None) or {}
        ),
        "sandbox_state": dict(runtime_state.sandbox_state or {}),
    }


async def pause_runtime(
    self,
    thread_id: str,
    analysis_state: Optional[AnalysisState] = None,
    *,
    deadline: Optional[float] = None,
) -> Dict[str, Any]:
    """Phase 3 of the Pause protocol: own the runtime locks and save the kernel.

    Clears the cooperative gate first, then acquires ``tail_lock`` and
    ``turn_lock`` under one shared monotonic deadline.  Neither lock is
    released on success: the returned ``PauseRuntimeLease`` (``_lease``) holds
    them until the caller commits the final Pause state or rolls back.  Only
    the runtime projection is captured here; no status, clock or budget field
    is written to ``AnalysisState``.
    """
    from backend.constants import (
        PAUSE_REASON_NOT_ACQUIRED,
        PAUSE_REASON_PAUSED,
        PAUSE_REASON_RUNTIME_NOT_PERSISTED,
    )

    logger.info(f"[{self.session_id}] Pausing workflow for thread {thread_id}")
    gate_snapshot = _pause_gate_snapshot(self)
    _clear_pause_gate_events(self)

    config = {"configurable": {"thread_id": thread_id}}
    try:
        graph_state = await self.compiled_graph.aget_state(config)
    except BaseException:
        _restore_pause_gate_after_failed_attempt(self, gate_snapshot)
        raise

    if graph_state and graph_state.values:
        analysis_state = analysis_state or graph_state.values["analysis_state"]
    if analysis_state is None:
        # Internal callers without an AnalysisState still receive the
        # cooperative-gate result. HTTP lifecycle callers always pass the
        # authoritative object and therefore take the durable path.
        return {
            "success": True,
            "status": TaskStatus.PAUSED.value,
            "still_blocked": False,
            "reason": PAUSE_REASON_PAUSED,
            "budget_park_generation": str(
                getattr(self, "lifecycle_generation", 0) or 0
            ),
        }

    timeout = _pause_lock_timeout_seconds()
    lock_deadline = (
        float(deadline)
        if deadline is not None
        else asyncio.get_running_loop().time() + timeout
    )
    locks = (
        getattr(self, "_pause_bioinformatics_tail_lock", None),
        getattr(getattr(self, "bioinformatics_agent", None), "_pause_turn_lock", None),
    )
    acquired = []
    try:
        for lock in locks:
            if lock is not None:
                await _acquire_pause_lock(lock, lock_deadline)
                acquired.append(lock)
    except asyncio.TimeoutError:
        for owner in reversed(acquired):
            owner.release()
        _restore_pause_gate_after_failed_attempt(self, gate_snapshot)
        logger.warning(
            "[%s] Pause could not acquire the workflow locks within %.1fs; "
            "the analysis keeps running",
            self.session_id, timeout,
        )
        return {
            "success": False,
            "status": analysis_state.status.value,
            "still_blocked": False,
            "reason": PAUSE_REASON_NOT_ACQUIRED,
        }
    except BaseException:
        for owner in reversed(acquired):
            owner.release()
        _restore_pause_gate_after_failed_attempt(self, gate_snapshot)
        raise

    lease = PauseRuntimeLease(self, acquired, gate_snapshot)
    try:
        runtime = await _save_pause_runtime(self, analysis_state)
    except BaseException:
        await lease.release(committed=False)
        raise

    park_generation = str(
        getattr(analysis_state, "lifecycle_generation", 0) or 0
    )
    result = {
        "success": True,
        "status": analysis_state.status.value,
        "still_blocked": False,
        "reason": (
            PAUSE_REASON_PAUSED
            if runtime["runtime_persisted"]
            else PAUSE_REASON_RUNTIME_NOT_PERSISTED
        ),
        "budget_park_generation": park_generation,
        "runtime_persisted": runtime["runtime_persisted"],
        "annotation_pair_persisted": runtime["annotation_pair_persisted"],
        "runtime_persistence": runtime["runtime_persistence"],
        "sandbox_state": runtime["sandbox_state"],
        "_lease": lease,
    }
    logger.info(f"[{self.session_id}] Workflow runtime paused successfully")
    return result


async def pause(
    self,
    thread_id: str,
    analysis_state: Optional[AnalysisState] = None,
) -> Dict[str, Any]:
    """Pause the workflow and save sandbox state including Python session.

    Compatibility entry point for direct/internal callers.  It is the old
    one-call contract built on the two-phase runtime primitive: acquire the
    runtime locks, save the kernel, then apply the in-memory PAUSED status and
    budget park while the locks are still owned.  HTTP Pause uses
    :meth:`pause_runtime` directly so its final state save happens between the
    two phases, under the session lock, without holding it while waiting for
    the runtime locks.
    """
    result = await self.pause_runtime(
        thread_id, analysis_state, deadline=None,
    )
    lease = result.pop("_lease", None)
    committed = bool(result.get("success", True))
    try:
        if not committed or analysis_state is None:
            return result
        if result.get("runtime_persistence") is not None:
            analysis_state.runtime_persistence = dict(
                result.get("runtime_persistence") or {}
            )
        if result.get("sandbox_state") is not None:
            analysis_state.sandbox_state = dict(
                result.get("sandbox_state") or {}
            )
        self._set_status(analysis_state, TaskStatus.PAUSED)
        from backend.services.run_budget import park as budget_park

        budget_park(
            analysis_state, "pause", str(result.get("budget_park_generation") or ""),
        )
        result["status"] = TaskStatus.PAUSED.value
        return result
    finally:
        if lease is not None:
            await lease.release(committed=committed)
