"""Lifecycle run resume action owners."""
from __future__ import annotations

import inspect
import logging

from fastapi import HTTPException

from backend.routes._helpers import reject_pause_landing
from backend.services.session_save_receipt import require_session_write
from backend.constants import (
    GATE_ANNOTATION_CONFIRMATION,
    PAUSE_REASON_NOT_ACQUIRED,
    PAUSE_REASON_PAUSED,
    PAUSE_REASON_RUNTIME_NOT_PERSISTED,
    PAUSE_REASON_STATE_SAVE_FAILED,
    SEMANTIC_WAIT_GATES,
)
from backend.models.schemas import TaskStatus
from backend.services.gate_decisions import (
    active_gate_context,
    bind_gate_mandate,
    copy_restored_gate_snapshot,
    effective_gate_mode,
    ensure_gate_context,
    gate_context,
    gate_decision_id,
    gate_kind_for_wait_gate,
    mark_gate_context,
    record_gate_decision,
    rearm_gate_presentation,
    restore_gate_presentation,
    snapshot_gate_presentation,
    suspend_gate_presentation,
)
from backend.services.round_snapshots.gates import round_boundary_gate
from backend.services.state_transaction import StateTransaction
from backend.services.escalations import (
    open_escalation,
    rearm_paused_timer,
    withdraw_escalations,
)

_PLAN_GATE_KINDS = frozenset({"plan_review", "plan_revision"})


def _clear_pause_markers(state, workflow=None, *, clear_pre_pause_status=True):
    """Clear pause bookkeeping without importing the workflow package early."""
    from backend.workflow.gate_protocol import clear_pause_markers

    clear_pause_markers(
        state, workflow,
        clear_pre_pause_status=clear_pre_pause_status,
    )


def _boundary_stage(state, gate_kind: str) -> str:
    if gate_kind == "direction":
        return "exploration"
    if gate_kind == "integration":
        return "integration"
    return str(getattr(state.analysis_phase, "value", "") or "")


def _unresolved_nonlegacy_gate(state) -> bool:
    """A live nonlegacy presentation no generic lifecycle call may release."""
    gate, context = active_gate_context(state)
    if not gate or not context:
        return False
    if context.get("terminal_recorded") or context.get("stop_recorded"):
        return False
    bind_gate_mandate(state, gate)
    return effective_gate_mode(state, gate) != "legacy"


def _record_stop_decision(state, gate_kind: str, action: dict) -> None:
    if gate_kind in {"plan_review", "plan_revision"}:
        existing = gate_context(state, gate_kind)
        stage = str(existing.get("stage") or "") if existing else ""
        plan = getattr(state, "current_plan", None)
        plan_id = (
            existing.get("plan_id")
            if existing
            else (str(getattr(plan, "id", "") or "") or None)
        )
    else:
        stage = _boundary_stage(state, gate_kind)
        plan_id = None
    context = ensure_gate_context(
        state,
        gate_kind,
        round_number=state.current_round,
        stage=stage,
        plan_id=plan_id,
    )
    copy_restored_gate_snapshot(state, gate_kind)
    slot = "stop" if gate_kind == "annotation" else "terminal"
    record_gate_decision(
        state,
        gate=gate_kind,
        actor="user",
        action=action,
        round_number=context.get("round_number", state.current_round),
        stage=str(
            context.get("stage")
            or _boundary_stage(state, gate_kind)
        ),
        decision_id=gate_decision_id(state, gate_kind, slot),
    )
    mark_gate_context(
        state,
        gate_kind,
        stop_recorded=True,
        terminal_recorded=True,
        presentation_resolved=True,
        delegated_by="user",
    )


_OWNED_NAMES = frozenset({'resume_analysis', '_pause_analysis_locked', '_resume_analysis_locked', 'run_analysis', '_run_analysis_locked', 'stop_analysis', 'pause_analysis', '_stop_analysis_locked'})

bindings = None


def bind_facade(facade) -> None:
    global bindings
    bindings = facade
    globals().update(
        {
            name: value
            for name, value in vars(facade).items()
            if not name.startswith("__") and name not in _OWNED_NAMES
        }
    )


async def run_analysis(session_id: str, request: Request):
    """Start running analysis (use WebSocket for real-time updates)"""
    bindings.validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        return await _run_analysis_locked(session_id, user_id)


async def _run_analysis_locked(session_id: str, user_id: str):
    state = await bindings.require_session_ownership(session_id=session_id, user_id=user_id)
    reject_pause_landing(bindings.workflows.get(session_id))
    from backend.utils.runtime_pairing import refresh_runtime_availability
    refresh_runtime_availability(state)

    from backend.services.legacy_state_sanitizer import sanitize_legacy_state

    sanitize_legacy_state(
        state,
        workflow_active=session_id in bindings.workflows,
    )
    from backend.services.plan_format import (
        StructuredReadOnlyError, ensure_plan_writable,
    )

    try:
        ensure_plan_writable(state)
    except StructuredReadOnlyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    from backend.services.execution_cycles import clear_user_summary_stop

    # A later explicit Start is the one action that clears a user stop.  It
    # must not preserve the stopped round's plan as an idle-restore start.
    summary_restart = clear_user_summary_stop(state)
    if summary_restart:
        state.restore_start_intent = None

    if state.status == TaskStatus.RUNNING:
        raise HTTPException(status_code=400, detail="Analysis already running")

    if state.status != TaskStatus.PAUSED and (
        open_escalation(state) is not None
        or _unresolved_nonlegacy_gate(state)
    ):
        return APIResponse(
            success=True,
            message="Answer the open decision before running the session.",
            data={
                "needs_decision": True,
                "needs_reconnect": session_id not in bindings.workflows,
                "status": state.status.value,
            },
        )

    try:
        bindings.assert_recovery_clear(state, session_id=session_id)
    except RecoveryBlockedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    # Idle-restored session: signal explicit_start so the graph node
    # preserves the restored round and plan rather than auto-incrementing.
    #
    # The same signal is what makes an *imported* session runnable at all. A
    # session that has already run (current_round > 0) is dispatched to
    # workflow.resume() by the WebSocket handler, and resume() refuses to
    # "invent a fresh initialize_round run" when it finds no checkpoint --
    # which an import never carries unless include_runtime was set. Without an
    # explicit start intent it logs, flips the status back to PAUSED and
    # executes nothing, so Start/Re-run looked like a silent no-op and the
    # session had no way forward at all.
    from backend.config import get_session_states
    from backend.utils.runtime_apply import _live_pkl

    # Decided first, because retiring the runtime changes the answer to every
    # question below it. "Re-run from your data" promises an empty namespace,
    # and the agent prompt says so; leaving the dump on disk let the new kernel
    # rehydrate the old variables, and retiring it *after* the checkpoint test
    # left the graph resuming an old node against a namespace that was gone.
    if is_forward_resume_blocked(
        getattr(state, "runtime_restore_status", "complete"),
        coherence=state_runtime_coherence(state),
    ):
        # Spec B2-2. `stale` here says the state and the two positions moved
        # past the committed generation -- not that the generation is bad. By
        # §3.1 that is true of any run interrupted anywhere except the instant
        # a save completed, so retiring on it made "re-run from the input
        # files" the ordinary outcome of every crash. If B2-1 captured this
        # generation's pair, put the positions back and continue from the step
        # the dump was taken at. Retirement stays the fallback for a generation
        # with no usable pair, and for `unavailable` and `inconsistent`.
        from backend.utils.runtime_apply import restore_generation_pair
        from backend.services.generation_pair_state import read_generation_pair_state
        from backend.services.session_store import refresh_runtime_persistence_projection

        committed = dict(
            getattr(state, "runtime_persistence", None) or {}
        ).get("committed_revision")
        restored = False
        if committed is not None:
            closed = await bindings.teardown_running_workflow(
                session_id, discard_runtime=True, retain_restore_point=True,
            )
            if closed is False:
                raise HTTPException(
                    status_code=409,
                    detail="Previous workflow cleanup is incomplete",
                )
            paired_state = await read_generation_pair_state(state, revision=int(committed))
            if paired_state is not None:
                # Progress must reach session.json before the notebook record
                # can declare the pair current. Both WebSocket routing and
                # resume's aupdate_state then see the paired plan and results.
                # Keep the existing object identity for cached route references.
                for name in type(state).model_fields:
                    setattr(state, name, getattr(paired_state, name))
                _clear_pause_markers(state)
                await require_session_write(bindings.async_save_session(session_id, state, force=True))
                restored = restore_generation_pair(session_id, revision=int(committed))
                if restored:
                    refresh_runtime_persistence_projection(session_id, state)

        # An unusable paired analysis state takes the same recompute path as a
        # missing pair; it cannot safely drive the graph over the old namespace.
        if not restored:
            closed = await bindings.teardown_running_workflow(
                session_id, discard_runtime=True, retire_runtime=True,
            )
            if closed is False:
                raise HTTPException(status_code=409, detail="Previous workflow cleanup is incomplete")
            state.runtime_recompute_pending = True
        state.restore_resume_kind = None
        state.restore_resume_workflow_state = None

    # A checkpoint is only resumable together with the kernel it was written
    # against: it names the graph node to continue from, and the pkl holds the
    # values that node expects to find. Testing the file alone let an archive
    # exported with include_runtime but imported without trust=true — the
    # checkpoint travels unconditionally, the pkl does not — look resumable,
    # which withheld the explicit_start intent and sent Re-run into an exact
    # continuation on an empty kernel instead of a fresh round.
    has_resumable_checkpoint = (
        checkpoint_sqlite_path(get_session_states(session_id)).exists()
        and _live_pkl(session_id).exists()
    )
    if (
        not summary_restart
        and getattr(state, "restore_resume_kind", None) is None
        and (
            getattr(state, "restore_branch_id", None)
            or (not has_resumable_checkpoint and state.current_round > 0)
        )
    ):
        state.restore_start_intent = "explicit_start"

    # A Skip armed at a boundary the graph never reached again stays on the
    # session forever — consume_snapshot_skip only clears it at a *matching*
    # boundary. Starting a run is a fresh intent, so an unconsumed marker from a
    # previous run must not silently suppress this run's first required capture
    # (the wildcard form, armed when the failing phase is unknown, would
    # suppress whichever capture happens to come first).
    if getattr(state, "skip_required_snapshot_phase", None) is not None:
        state.skip_required_snapshot_phase = None

    # The recompute decision and its retirement happened above, before anything
    # read the files it retires.
    state.runtime_restore_status = "complete"
    state.runtime_restore_warning = None
    workflow = bindings.workflows.get(session_id)
    if state.status == TaskStatus.PAUSED:
        # A live paused gate still owns the wait. An imported session with no
        # live owner follows the explicit Start/recompute intent prepared above.
        target = (
            state.pre_pause_status
            if workflow is not None and state.pre_pause_status in WAITING_HITL_STATUSES
            else TaskStatus.RUNNING
        )
        await _commit_pause_exit(session_id, state, target, workflow)
    else:
        _clear_pause_markers(state)
        state.status = TaskStatus.RUNNING
        await require_session_write(bindings.async_save_session(session_id, state, force=True))

    return APIResponse(
        success=True,
        message="Analysis started. Connect to WebSocket for updates.",
        data={"websocket_url": f"/ws/{session_id}"}
    )

async def _commit_pause_exit(session_id, state, target, workflow, *, receipt_gate=None):
    """Save the destination and both clocks before a live waiter can start."""
    from backend.services.run_budget import resume as resume_budget

    transaction = StateTransaction(state)
    try:
        if receipt_gate:
            from backend.services.gate_receipts import mark_pending_answer_resume
            mark_pending_answer_resume(state, receipt_gate)
            _enter_gate_on_cold_resume(state)
        gate, _ = active_gate_context(state)
        if gate:
            rearm_gate_presentation(state, gate)
        row = open_escalation(state)
        if row is not None:
            rearm_paused_timer(row)
        resume_budget(state, "pause", str(state.lifecycle_generation or 0))
        state.status = target
        state.pre_pause_status = None
        if await bindings.async_save_session(session_id, state, force=True) is not True:
            raise OSError("Resume save refused")
    except BaseException as exc:
        transaction.rollback()
        if isinstance(exc, Exception):
            raise HTTPException(500, "Could not persist the resumed gate clock; the session remains paused.") from exc
        raise
    _clear_pause_markers(state, workflow, clear_pre_pause_status=False)
    if workflow is not None:
        result = workflow.signal_resume()
        if inspect.isawaitable(result):
            await result


async def pause_analysis(session_id: str, request: Request):
    """Pause running analysis"""
    bindings.validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    # The receipt lock is acquired before the session lock: a Pause revokes a
    # prior Resume's answer-application grant in the same durable save, and
    # must not race a gate consumer applying that answer.
    from backend.state import get_receipt_lock

    async with get_receipt_lock(session_id):
        # P1-9: serialize with concurrent resume/stop/llm-failure mutators.
        sess_lock = get_session_lock(session_id)
        async with sess_lock:
            return await _pause_analysis_locked(session_id, user_id)


logger = logging.getLogger(__name__)


def _rollback_pause_freeze(
    state,
    *,
    gate,
    presentation_snapshot,
    suspended_timer,
    previous_status,
    previous_pre_pause,
    previous_waiting_input_started_at=None,
    budget_park_generation=None,
    remove_budget_park=True,
) -> None:
    """Put the clock fields, run clock and status back after a failed attempt."""
    if gate and presentation_snapshot:
        restore_gate_presentation(state, gate, presentation_snapshot)
    if suspended_timer is not None:
        row, deadline_at, paused_remaining = suspended_timer
        row.deadline_at = deadline_at
        row.paused_remaining_seconds = paused_remaining
    # workflow.pause() parks the run clock under the lifecycle generation that
    # was current when it parked. Release exactly that park; another owner's
    # park (or work that drained while the locks were being acquired) must
    # survive the rollback.
    from backend.services.run_budget import resume as resume_budget

    if remove_budget_park:
        resume_budget(state, "pause", str(budget_park_generation))

    state.status = previous_status
    state.pre_pause_status = previous_pre_pause
    # workflow.pause() sets PAUSED through _set_status(), which clears the
    # wait clock. Putting the status back without its timestamp would restart
    # the user's wait from now. A timestamp a genuinely new wait wrote during
    # the attempt is newer evidence, so it is kept rather than overwritten.
    if state.waiting_input_started_at is None:
        state.waiting_input_started_at = previous_waiting_input_started_at


def _restore_pause_gate(workflow, snapshot) -> None:
    """Undo pause()'s cooperative-gate clear after a refused attempt.

    pause() clears the pause event and every HITL event before it waits for
    the locks. A rollback must put back the exact pre-attempt state: an answer
    that was already pending in one of those events is still the user's answer
    and must not be silently discarded.
    """
    if workflow is None or not snapshot:
        return
    from backend.workflow.core_parts.execution import (
        _restore_pause_gate_after_failed_attempt,
    )

    _restore_pause_gate_after_failed_attempt(workflow, snapshot)


def _paused_response(state):
    degraded = state.pause_warning == "runtime_not_persisted"
    data = {
        "status": state.status.value,
        "state_version": state.state_version,
        "still_blocked": False,
        "reason": PAUSE_REASON_RUNTIME_NOT_PERSISTED if degraded else PAUSE_REASON_PAUSED,
    }
    if degraded:
        data["warning"] = "Analysis paused, but its runtime could not be saved for recovery."
        data["runtime_persistence"] = dict(state.runtime_persistence or {})
    return APIResponse(success=True, message=data.get("warning", "Analysis paused"), data=data)


def _active_native_gate(state):
    gate, context = active_gate_context(state)
    if not gate or not context:
        return None, {}
    if context.get("terminal_recorded") or context.get("stop_recorded"):
        return None, {}
    return gate, context


def _expected_presentation_error(state, body) -> str:
    """Why an automatic resume no longer targets the gate it was for."""
    if body is None:
        return ""
    gate = str(
        getattr(body, "expected_gate", None)
        or getattr(body, "gate", None)
        or ""
    )
    instance = getattr(body, "expected_gate_instance_id", None)
    if instance is None:
        instance = getattr(body, "gate_instance_id", None)
    revision = getattr(body, "expected_presentation_revision", None)
    if revision is None:
        revision = getattr(body, "presentation_revision", None)
    expected_lineage = getattr(body, "lineage_id", None)
    client_request_id = getattr(body, "client_request_id", None)
    if (
        not gate
        and instance is None
        and revision is None
        and expected_lineage is None
        and not client_request_id
    ):
        return ""
    current_gate, context = active_gate_context(state)
    if not context:
        return "missing_gate_presentation"
    if gate and gate != current_gate:
        return "stale_gate_instance"
    gate = current_gate
    if instance is not None and str(
        context.get("instance_id") or ""
    ) != str(instance):
        return "stale_gate_instance"
    if revision is not None:
        try:
            same_revision = int(
                context.get("presentation_revision") or 0
            ) == int(revision)
        except (TypeError, ValueError):
            same_revision = False
        if not same_revision:
            return "stale_presentation_revision"
    from backend.services.gate_receipts import (
        ANSWER_RECEIVED, answer_scope_matches, lineage_id, pending_answer,
    )

    if expected_lineage is not None and str(expected_lineage) != lineage_id(state):
        return "stale_lineage"
    if client_request_id:
        answer = pending_answer(state, gate)
        if answer is None:
            return "missing_answer_receipt"
        if str(answer.get("client_request_id") or "") != str(client_request_id):
            return "stale_answer_request"
        if answer.get("state") != ANSWER_RECEIVED or not answer_scope_matches(
            answer, state, gate, context,
        ):
            return "answer_not_pending"
    if context.get("terminal_recorded") or context.get("stop_recorded"):
        return "presentation_resolved"
    return ""


def _enter_gate_on_cold_resume(state) -> None:
    """Resume a restored gate on its own owner, not after a decision.

    The old path recorded the user's continuation and seeded the post-action
    node; a receipt-bearing round gate instead re-enters
    ``wait_for_user_input`` so the durable answer is applied by the gate itself
    and an unanswered gate is presented again.  Annotation is an executor
    callback, never a round wait: its exact owner continues at
    ``bioinformatics_analysis`` once the confirmation loop has applied the
    answer.
    """
    if getattr(state, "restore_resume_kind", None) == "semantic_gate":
        gate = str(getattr(state, "restore_resume_gate", None) or "")
        if gate in SEMANTIC_WAIT_GATES:
            kind = gate_kind_for_wait_gate(gate)
            previous = gate_context(state, kind)
            ensure_gate_context(
                state, kind, round_number=state.current_round,
                stage=previous.get("stage") or _boundary_stage(state, kind),
                plan_id=previous.get("plan_id"),
            )
            copy_restored_gate_snapshot(state, kind)
            state.restore_resume_workflow_state = {
                **(state.restore_resume_workflow_state or {}), "semantic_gate": gate,
            }
            state.restore_resume_kind = "graph_node"
            state.restore_resume_node = (
                "bioinformatics_analysis" if gate == GATE_ANNOTATION_CONFIRMATION
                else "user_review_gate" if kind in {"plan_review", "plan_revision"}
                else "wait_for_user_input"
            )
            state.restore_resume_gate = None
            return
    # A parked native presentation without a semantic capsule still has an
    # exact owner.  Route to it; the gate itself decides whether a receipt is
    # applied or the same identity is presented again.
    gate, context = active_gate_context(state)
    if not gate or not context:
        return
    if gate in {"round_acceptance", "direction", "integration"}:
        state.restore_resume_kind = "graph_node"
        state.restore_resume_node = "wait_for_user_input"
        state.restore_resume_gate = None
    elif gate in _PLAN_GATE_KINDS:
        # The plan gate re-reads the durable receipt itself; routing to the
        # round wait or a fresh initialize would decide in its place.
        state.restore_resume_kind = "graph_node"
        state.restore_resume_node = "user_review_gate"
        state.restore_resume_gate = None
    elif gate == "annotation":
        state.restore_resume_kind = "graph_node"
        state.restore_resume_node = "bioinformatics_analysis"
        state.restore_resume_gate = None


async def _persist_cold_rebuild_and_reconnect(
    session_id, state, *, transaction=None,
) -> None:
    """Persist the PAUSED rebuild marker, then close the socket for reconnect.

    The reconnect must follow a *successful forced save*: closing first let the
    browser reconnect onto a state whose receipt/rebuild marker had not been
    written (and a refused save must leave the existing connection alone).
    """
    transaction = transaction or StateTransaction(state)
    try:
        state.status = TaskStatus.PAUSED
        await bindings._update_session_cache(session_id, state)
        saved = await bindings.async_save_session(
            session_id, state, force=True,
        )
        if saved is not True:
            raise OSError("session state save was refused")
    except BaseException as exc:
        transaction.rollback()
        await bindings._update_session_cache(session_id, state)
        if isinstance(exc, Exception):
            raise HTTPException(
                503,
                "Could not persist the cold resume; the session was not reconnected.",
            ) from exc
        raise
    from backend.utils.websocket_delivery import close_analysis_websocket

    await close_analysis_websocket(session_id, code=4000)


async def _signal_pending_answer(workflow, gate: str, answer=None) -> None:
    """Wake the live owner; applying the receipt stays the gate's job.

    A plan gate is woken through its wait event only.  Calling
    ``signal_plan_review`` here would put a second, in-memory action in the
    slot and could outrun the durable receipt (and, with no action to supply,
    fabricate a skip).  The gate re-reads ``pending_answer`` after waking.
    """
    if gate in _PLAN_GATE_KINDS:
        event = getattr(workflow, "_plan_review_event", None)
        if event is not None:
            event.set()
            return
        # Lightweight owners expose only the signal API.  Replay the durable
        # answer, never an invented one.
        signal = getattr(workflow, "signal_plan_review", None)
        if callable(signal) and isinstance(answer, dict):
            payload = answer.get("action")
            data = (
                dict(payload) if isinstance(payload, dict)
                else {"action": str(payload or "")}
            )
            action = str(data.get("action") or "")
            if action:
                result = signal(
                    action,
                    str(data.get("user_input") or answer.get("text") or ""),
                )
                if inspect.isawaitable(result):
                    await result
        return
    name = (
        "signal_annotation_confirmed"
        if gate == "annotation" else "signal_continue"
    )
    signal = getattr(workflow, name, None)
    if not callable(signal):
        return
    result = signal()
    if inspect.isawaitable(result):
        await result


async def _pause_analysis_locked(session_id: str, user_id: str):
    state = await bindings.require_session_ownership(session_id=session_id, user_id=user_id)

    # Idempotent: already paused → no-op success (rapid double-click safe).
    if state.status == TaskStatus.PAUSED:
        from backend.services.gate_receipts import pending_answer
        gate, _ = _active_native_gate(state)
        answer = pending_answer(state, gate) if gate else None
        if answer and answer.get("resume_requested_at"):
            # A cold Resume uses PAUSED while its consumer is starting. An
            # explicit Pause during that window must revoke the startup grant.
            transaction = StateTransaction(state)
            answer.pop("resume_requested_at", None)
            answer.pop("resume_requested_by", None)
            state.pre_pause_status = {
                "annotation": TaskStatus.WAITING_ANNOTATION,
                "plan_review": TaskStatus.WAITING_PLAN_REVIEW,
                "plan_revision": TaskStatus.WAITING_PLAN_REVIEW,
            }.get(gate, TaskStatus.WAITING_INPUT)
            try:
                await state.increment_version()
                if await bindings.async_save_session(session_id, state, force=True) is not True:
                    raise OSError("Pause save refused")
            except BaseException as exc:
                transaction.rollback()
                if isinstance(exc, Exception):
                    raise HTTPException(503, detail={
                        "reason": PAUSE_REASON_STATE_SAVE_FAILED,
                        "message": "The Pause could not be saved.",
                    }) from exc
                raise
        return _paused_response(state)

    # Accept RUNNING and any WAITING_* state. Pausing while waiting for HITL
    # input still snapshots sandbox and clears the cooperative gate so when
    # the user later resumes from the gate, the agent loop also honors pause.
    _pausable = {TaskStatus.RUNNING} | WAITING_HITL_STATUSES
    if state.status not in _pausable:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot pause from status '{state.status}'"
        )

    previous_status = state.status
    previous_pre_pause = state.pre_pause_status
    # pause() records PAUSED through the workflow's _set_status(), which clears
    # this clock. Capture it before the attempt so a refused save can put the
    # user's original wait back instead of silently restarting it.
    previous_waiting_input_started_at = state.waiting_input_started_at
    if state.status in WAITING_HITL_STATUSES:
        state.pre_pause_status = state.status
    else:
        state.pre_pause_status = None

    # Resolve the workflow and mark the landing synchronously *before* the
    # freeze below.  Waiters must see the pause during the whole slow forced
    # save, not only once workflow.pause() gets to set its transition event.
    async with _state_lock:
        workflow = bindings.workflows.get(session_id)
    # Capture the cooperative gate before pause() clears it. A refused pause
    # must restore the exact pre-attempt signals (including an answer already
    # set on a HITL event) instead of leaving the workflow blocked on a
    # cleared event while the session still says RUNNING.
    from backend.workflow.core_parts.execution import _pause_gate_snapshot

    pause_gate_snapshot = _pause_gate_snapshot(workflow) if workflow else {}
    pre_pause_generation = str(
        getattr(state, "lifecycle_generation", 0) or 0
    )
    begin_landing = getattr(workflow, "begin_pause_landing", None)
    if callable(begin_landing):
        begin_landing()

    from backend.services.escalations import suspend_open_timer

    gate, _presentation = active_gate_context(state)
    presentation_snapshot = (
        snapshot_gate_presentation(state, gate) if gate else {}
    )
    timer_row = open_escalation(state)
    suspended_timer = (
        (timer_row, timer_row.deadline_at, timer_row.paused_remaining_seconds)
        if timer_row is not None
        else None
    )
    suspend_open_timer(state)
    if gate:
        suspend_gate_presentation(state, gate)
    result = {}
    previous_warning = state.pause_warning
    old_parks = set(getattr(state.budget_usage, "parked_reasons", {}))
    # A Resume grant authorizes exactly that Resume's cold rebuild.  A later
    # Pause must revoke it in the same durable save, or a freshly constructed
    # workflow (whose pause event starts set) could consume the answer while
    # the session is paused.
    removed_resume_grants: list = []

    async def rollback():
        generation = result.get("budget_park_generation") or pre_pause_generation
        _rollback_pause_freeze(
            state, gate=gate, presentation_snapshot=presentation_snapshot,
            suspended_timer=suspended_timer, previous_status=previous_status,
            previous_pre_pause=previous_pre_pause,
            previous_waiting_input_started_at=previous_waiting_input_started_at,
            budget_park_generation=generation,
            remove_budget_park=f"pause:{generation}" not in old_parks,
        )
        if removed_resume_grants:
            from backend.services.gate_receipts import (
                restore_resume_authorization,
            )

            restore_resume_authorization(removed_resume_grants)
        state.pause_warning = previous_warning
        _restore_pause_gate(workflow, pause_gate_snapshot)
        _clear_pause_markers(state, workflow, clear_pre_pause_status=False)
        await bindings._update_session_cache(session_id, state)

    if workflow is not None:
        try:
            result = await workflow.pause(session_id, analysis_state=state)
        except BaseException:
            await rollback()
            raise
        if not result.get("success", True):
            await rollback()
            return APIResponse(
                success=False,
                message="Pause did not take effect. The analysis is still running. Try again shortly.",
                data={
                    "reason": result.get("reason") or PAUSE_REASON_NOT_ACQUIRED,
                    "status": state.status.value, "state_version": state.state_version,
                    "still_blocked": False,
                },
            )

    state.status = TaskStatus.PAUSED
    state.pause_warning = (
        "runtime_not_persisted" if result.get("reason") == PAUSE_REASON_RUNTIME_NOT_PERSISTED else None
    )
    from backend.services.gate_receipts import clear_resume_authorization

    removed_resume_grants = clear_resume_authorization(state)
    # Give the browser the version of this transition. Other messages can
    # arrive between its Pause request and the committed response.
    previous_version = (state.state_version, state.last_sync_timestamp, state.updated_at)
    await state.increment_version()
    pause_version = state.state_version
    try:
        saved = await bindings.async_save_session(session_id, state, force=True)
        if saved is not True:
            raise OSError("session state save was refused")
    except BaseException as exc:
        if state.state_version == pause_version:
            state.state_version, state.last_sync_timestamp, state.updated_at = previous_version
        await rollback()
        if not isinstance(exc, Exception):
            raise
        raise HTTPException(
            status_code=500,
            detail={
                "code": PAUSE_REASON_STATE_SAVE_FAILED, "reason": PAUSE_REASON_STATE_SAVE_FAILED,
                "message": "Pause could not persist the frozen session state. The analysis can continue.",
            },
        ) from exc
    _clear_pause_markers(state, workflow, clear_pre_pause_status=False)
    await bindings._update_session_cache(session_id, state)
    return _paused_response(state)


async def resume_analysis(session_id: str, request: Request, body=None):
    """Resume paused or completed analysis (for re-analysis)"""
    bindings.validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    # A Resume may grant a pending receipt's consumer; the receipt lock keeps
    # that grant, its durable save and any withdrawal/application exclusive.
    from backend.state import get_receipt_lock

    async with get_receipt_lock(session_id):
        # P1-9: serialize with concurrent pause/stop/llm-failure mutators.
        sess_lock = get_session_lock(session_id)
        async with sess_lock:
            return await _resume_analysis_locked(session_id, user_id, body)

def _why_the_runtime_cannot_be_continued(coherence: str, state) -> str:
    """Say what happened, in the words of the thing that actually happened.

    A stale verdict has two causes and this used to report one of them for
    both. On a real crash it told the operator "the committed runtime is stale
    after a failed save" when no save had failed: the kernel had simply run
    past its last committed generation, which is what a crash between saves
    looks like and is a different thing to fix.
    """
    if coherence == "stale":
        persistence = getattr(state, "runtime_persistence", None) or {}
        if not isinstance(persistence, dict):
            persistence = {}
        committed = int(persistence.get("committed_revision") or 0)
        reached = max(
            int(persistence.get("current_revision") or 0),
            int(persistence.get("degraded_from_revision") or 0),
        )
        if reached > committed:
            return (
                "The analysis ran past its last saved runtime, so the kernel "
                "state on disk is older than the work it records. This is what "
                "an interrupted session looks like: the executor kept going "
                "after the last save and stopped before the next one."
            )
        return (
            "A runtime save failed, so the kernel state on disk is older than "
            "the work the session records."
        )
    if coherence == "inconsistent":
        return (
            "The saved kernel state belongs to a different point in this "
            "analysis than the state that was persisted with it."
        )
    return "This session has no kernel state that can be continued."


def _remedies_for_an_unusable_runtime(session_id: str, state=None) -> str:
    """What the operator can actually do, in the order they would rather do it.

    The first remedy is usually the cheapest and this message used not to
    mention it at all. ``_run_analysis_locked`` rolls a blocked session back to
    its committed generation -- the dump, the notebook record, the graph
    checkpoint and the executor position together -- and continues from the
    step that dump was taken at. What the user is being asked to give up is the
    work since the last save, not the run. Saying "re-run the analysis from
    your data" described the fallback as though it were the only outcome, on a
    screen where a five-hour analysis is at stake.
    """
    rollback = ""
    persistence = dict(getattr(state, "runtime_persistence", None) or {})
    committed = persistence.get("committed_revision")
    try:
        from backend.utils.runtime_apply import generation_pair_is_restorable

        if generation_pair_is_restorable(session_id, committed):
            reached = max(
                int(persistence.get("current_revision") or 0),
                int(persistence.get("degraded_from_revision") or 0),
            )
            lost = max(0, reached - int(committed or 0))
            rollback = (
                "Starting the analysis again rolls it back to the last saved "
                f"runtime and continues from there, giving up the {lost} "
                "step(s) run after that save. "
                if lost
                else "Starting the analysis again continues from the last "
                "saved runtime. "
            )
    except Exception:  # noqa: BLE001 - an offer, never a reason to fail a refusal
        logger.warning(
            "Could not tell whether %s can roll back to its committed "
            "generation", session_id, exc_info=True,
        )

    offer = ""
    try:
        from backend.config import snapshots_enabled

        if snapshots_enabled():
            from backend.services.round_snapshots.listing import (
                read_session_listing,
            )

            count = len(read_session_listing(session_id)["snapshots"])
            if count == 1:
                offer = (
                    "This session has one decision snapshot; restoring it "
                    "opens a new session from just before that decision, with "
                    "a runtime that verifies. "
                )
            elif count > 1:
                offer = (
                    f"This session has {count} decision snapshots; restoring "
                    "one opens a new session from just before that decision, "
                    "with a runtime that verifies. "
                )
    except Exception:  # noqa: BLE001 - an offer, never a reason to fail a refusal
        logger.warning(
            "Could not list decision snapshots for %s while explaining a "
            "blocked resume", session_id, exc_info=True,
        )
    if rollback:
        return (
            f"{rollback}{offer}Otherwise re-run the analysis from your data to "
            "recompute the kernel state, or view the session read-only."
        )
    if offer:
        return (
            f"{offer}Otherwise re-run the analysis from your data to recompute "
            "the kernel state, or view the session read-only."
        )
    return (
        "Re-run the analysis from your data to recompute the kernel state, or "
        "view the session read-only."
    )


_LEGAL_RESUME_STATUSES = frozenset({
    TaskStatus.PAUSED,
    TaskStatus.WAITING_INPUT,
    TaskStatus.WAITING_ANNOTATION,
    TaskStatus.WAITING_PLAN_REVIEW,
    TaskStatus.WAITING_SPECIES_INPUT,
    TaskStatus.GENERATING_REPORT,
    TaskStatus.FAILED,
    TaskStatus.COMPLETED,
})


async def _resume_analysis_locked(session_id: str, user_id: str, body=None):
    from uuid import uuid4

    state = await bindings.require_session_ownership(session_id=session_id, user_id=user_id)

    # Status validation is deliberately first and side-effect free. A stale
    # /resume while the analysis is RUNNING must not refresh limits, sanitize
    # state, replace workflow callbacks, or consume original_max_rounds: Stop &
    # Summarize may depend on that pending cap for its final bounded round.
    if state.status == TaskStatus.RUNNING:
        raise HTTPException(status_code=400, detail="Analysis already running")
    if state.status not in _LEGAL_RESUME_STATUSES:
        raise HTTPException(
            status_code=400,
            detail="Analysis not paused, waiting, or completed",
        )

    # An automatic cold resume names the presentation it observed.  Reject a
    # stale identity before anything is sanitized, saved or restarted.
    expected_error = _expected_presentation_error(state, body)
    if expected_error:
        raise HTTPException(status_code=409, detail=expected_error)
    if state.status == TaskStatus.PAUSED and body and (
        getattr(body, "gate_instance_id", None) or getattr(body, "expected_gate_instance_id", None)
    ):
        from backend.services.gate_receipts import pending_answer
        gate, _ = _active_native_gate(state)
        answer = pending_answer(state, gate) if gate else None
        if not answer or not answer.get("resume_requested_at"):
            raise HTTPException(409, "The session is paused; resume it explicitly")
        return APIResponse(success=True, message="Resume already received", data={
            "needs_reconnect": session_id not in bindings.workflows, "resume_required": False,
            "status": state.status.value, "answer_gate": gate, "answer_state": "answer_received",
        })

    if (
        state.status == TaskStatus.WAITING_INPUT
        and state.wait_input_reason in {
            WaitInputReason.LLM_FAILURE.value,
            WaitInputReason.AGENT_DISABLED.value,
            WaitInputReason.MARKER_DB_MISSING.value,
        }
        and session_id in bindings.workflows
    ):
        # This gate owns a different event from the ordinary round-end wait.
        # Keep its status/generation intact so its action endpoint remains usable.
        return APIResponse(
            success=True,
            message="Resolve the active error dialog with Retry, Skip, or Terminate.",
            data={"needs_reconnect": False, "status": state.status.value},
        )

    from backend.services.gate_receipts import answer_scope_matches, pending_answer
    gate, context = _active_native_gate(state)
    pending_plan = (
        gate in _PLAN_GATE_KINDS
        and answer_scope_matches(pending_answer(state, gate), state, gate, context)
        and state.current_plan is not None and str(state.current_plan.id) == context.get("plan_id")
    )
    if state.status != TaskStatus.PAUSED and (
        open_escalation(state) is not None
        or (_unresolved_nonlegacy_gate(state) and not pending_plan)
    ):
        return APIResponse(
            success=True,
            message="Answer the open decision before resuming.",
            data={
                "needs_reconnect": session_id not in bindings.workflows,
                "needs_decision": True,
                "status": state.status.value,
            },
        )

    from backend.utils.runtime_pairing import refresh_runtime_availability

    # Check the live owner before the cold-file probe. A paused workflow whose
    # save failed still owns an intact kernel, and a live HITL gate is itself
    # the continuation boundary; absence of a committed pkl must not turn
    # either case into a false runtime-unavailable refusal.
    live_continuation = is_live_runtime_continuation_safe(session_id, state)
    if not live_continuation:
        refresh_runtime_availability(state)

    from backend.services.legacy_state_sanitizer import sanitize_legacy_state

    sanitize_legacy_state(
        state,
        workflow_active=session_id in bindings.workflows,
    )
    from backend.services.plan_format import (
        StructuredReadOnlyError, ensure_plan_writable,
    )

    try:
        ensure_plan_writable(state)
    except StructuredReadOnlyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    try:
        bindings.assert_recovery_clear(state, session_id=session_id)
    except RecoveryBlockedError as exc:
        return APIResponse(
            success=False,
            message=str(exc),
            data={"needs_reconnect": False, "recovery_blocked": True},
        )

    # A completed session first has to retire its old workflow. Do not consume
    # the saved round limit before that teardown succeeds, otherwise a refused
    # re-analysis request still mutates the durable analysis contract.
    if (
        state.status != TaskStatus.COMPLETED
        and state.original_max_rounds is not None
    ):
        state.max_rounds = state.original_max_rounds
        state.original_max_rounds = None

    coherence = state_runtime_coherence(state)
    if (
        is_forward_resume_blocked(
            state.runtime_restore_status,
            coherence=coherence,
        )
        and not live_continuation
        and state.status != TaskStatus.COMPLETED
    ):
        warning = getattr(state, "runtime_restore_warning", None)
        if not warning:
            warning = _why_the_runtime_cannot_be_continued(coherence, state)
        remedies = _remedies_for_an_unusable_runtime(session_id, state)
        state.runtime_restore_status = "unavailable"
        state.runtime_restore_warning = f"{warning} {remedies}"
        await bindings._update_session_cache(session_id, state)
        await require_session_write(bindings.async_save_session(session_id, state, force=True))
        return APIResponse(
            success=True,
            message=(
                "This session cannot continue on the runtime it has. "
                f"{remedies}"
            ),
            data={
                "needs_reconnect": False,
                "runtime_unavailable": True,
                "runtime_restore_status": state.runtime_restore_status,
                "runtime_restore_warning": state.runtime_restore_warning,
                "status": state.status.value,
            },
        )

    if state.status == TaskStatus.COMPLETED:
        # Re-analysis: tear down the terminated checkpoint so the WS
        # reconnect triggers a fresh run (core.py "no checkpoint" path)
        # instead of resuming a graph already at END (infinite loop).
        #
        # Reaching COMPLETED is not provenance consumption. Durable origin
        # (``last_restored_snapshot_id``) survives for the life of the child,
        # and a still-pending one-shot provenance survives so the next
        # canonical result is attributed exactly once. If it was already
        # consumed, it stays None.
        recompute = is_forward_resume_blocked(
            state.runtime_restore_status, coherence=state_runtime_coherence(state),
        )
        cleanup_options = {"discard_runtime": True}
        if recompute:
            cleanup_options["retire_runtime"] = True
        cleanup_complete = await bindings.teardown_running_workflow(
            session_id, **cleanup_options,
        )
        if cleanup_complete is False:
            return APIResponse(
                success=False,
                message=(
                    "Re-analysis was not started because the previous "
                    "workflow cleanup is incomplete"
                ),
                data={
                    "status": state.status.value,
                    "needs_reconnect": False,
                    "cleanup_incomplete": True,
                },
            )
        if state.original_max_rounds is not None:
            state.max_rounds = state.original_max_rounds
            state.original_max_rounds = None
        state.status = TaskStatus.RUNNING
        state.max_rounds = state.current_round + 1
        # Every completed re-analysis is a fresh start. Without this, a
        # session with current_round > 0 is sent to workflow.resume(), which
        # has no checkpoint after the teardown above and would demote the run
        # back to PAUSED instead of executing anything.
        state.restore_start_intent = "completed_reanalysis"
        # Same contract as POST /run: a re-analysis that is clearing an
        # unavailable runtime has to tell the agent its kernel is empty, or it
        # carries on as though adata were still loaded from the original run.
        if recompute:
            state.runtime_recompute_pending = True
            state.restore_resume_kind = None
            state.restore_resume_workflow_state = None
        state.runtime_restore_status = "complete"  # re-run recomputes kernel state
        state.runtime_restore_warning = None  # fresh rerun clears any restore warning
        await bindings._update_session_cache(session_id, state)
        # Forced for the same reason as POST /run: the cleared runtime block and
        # the recompute flag must survive a restart, and RUNNING does not bypass
        # the save throttle on its own.
        await require_session_write(bindings.async_save_session(session_id, state, force=True))
        return APIResponse(
            success=True,
            message="Re-analysis started",
            data={"needs_reconnect": True}
        )
    elif state.status in {TaskStatus.WAITING_INPUT, TaskStatus.WAITING_ANNOTATION} or (
        state.status == TaskStatus.WAITING_PLAN_REVIEW and pending_plan
    ):
        from backend.services.gate_receipts import (
            answer_scope_matches, mark_pending_answer_resume, pending_answer,
        )

        from backend.state import workflow_consumer_is_active
        async with _state_lock:
            workflow = bindings.workflows.get(session_id)
            if not workflow_consumer_is_active(workflow):
                workflow = None
        gate, context = _active_native_gate(state)
        pending = pending_answer(state, gate) if gate else None
        if pending is not None and not answer_scope_matches(pending, state, gate, context):
            raise HTTPException(409, "The saved answer belongs to a different presentation")
        semantic_wait = (
            state.restore_resume_kind == "semantic_gate"
            and state.restore_resume_gate in SEMANTIC_WAIT_GATES
        )
        has_presentation = context.get("presentation_revision") is not None
        if workflow and not (has_presentation or semantic_wait or pending):
            # Older live workflows that predate presentation identities still
            # use Resume as their continuation signal.
            annotation = state.status == TaskStatus.WAITING_ANNOTATION
            state.status = TaskStatus.RUNNING
            await bindings._update_session_cache(session_id, state)
            await bindings.async_save_session(session_id, state)
            if annotation:
                workflow.signal_annotation_confirmed()
            else:
                workflow.signal_continue()
            return APIResponse(success=True, message="Continuing analysis")

        if not workflow:
            transaction = StateTransaction(state)
            if pending:
                mark_pending_answer_resume(state, gate)
            _enter_gate_on_cold_resume(state)
            await _persist_cold_rebuild_and_reconnect(
                session_id, state, transaction=transaction,
            )
        elif pending:
            await _signal_pending_answer(workflow, gate, pending)
        return APIResponse(
            success=True,
            message="Answer received; continuing" if pending else "Waiting for the gate decision",
            data={
                "needs_reconnect": not bool(workflow),
                "status": state.status.value,
                "answer_state": "answer_received" if pending else "",
                "answer_gate": gate if pending else None,
                "resume_required": False,
            },
        )
    elif state.status == TaskStatus.WAITING_PLAN_REVIEW:
        # Plan review requires an explicit approve/skip/modify action via /plan-review.
        # Generic resume must not silently convert the gate into "skip".
        return APIResponse(
            success=True,
            message="Session is waiting for plan review. Submit /plan-review to approve, skip, or modify the plan.",
            data={"needs_reconnect": False},
        )
    elif state.status == TaskStatus.WAITING_SPECIES_INPUT:
        # Continue from species-input wait by sending an empty signal
        # (workflow treats empty input as "use suggestion / auto-skip").
        # An explicit submission goes through /interaction/species-input instead.
        state.status = TaskStatus.RUNNING
        await bindings._update_session_cache(session_id, state)
        await bindings.async_save_session(session_id, state)
        async with _state_lock:
            workflow = bindings.workflows.get(session_id)
        if workflow:
            workflow.signal_species_input("")
            return APIResponse(
                success=True,
                message="Continuing analysis (species input auto-skipped)"
            )
        else:
            await bindings._pause_and_restart_ws(session_id, state)
            return APIResponse(
                success=True,
                message="Continuing analysis",
                data={"needs_reconnect": True},
            )
    elif state.status == TaskStatus.PAUSED:
        if (state.sandbox_state or {}).get("failed_node") and not state.pre_pause_status:
            state.sandbox_state = {
                **(state.sandbox_state or {}),
                "node_retry": state.sandbox_state.get("node_retry") or {
                    "id": uuid4().hex,
                    "node_name": state.sandbox_state["failed_node"], "skip": False,
                },
            }
        target = state.pre_pause_status if state.pre_pause_status in WAITING_HITL_STATUSES else TaskStatus.RUNNING
        async with _state_lock:
            workflow = bindings.workflows.get(session_id)
        from backend.services.gate_receipts import answer_scope_matches, pending_answer
        from backend.state import workflow_consumer_is_active
        if not workflow_consumer_is_active(workflow):
            workflow = None
        gate, context = _active_native_gate(state)
        pending = pending_answer(state, gate) if gate else None
        receipt_valid = bool(
            gate and answer_scope_matches(pending, state, gate, context)
        )
        receipt_gate = None
        if workflow is None and receipt_valid:
            receipt_gate = gate
            target = TaskStatus.PAUSED  # A reconnect starts the exact gate consumer.
        await _commit_pause_exit(session_id, state, target, workflow, receipt_gate=receipt_gate)
        await bindings._update_session_cache(session_id, state)
        if workflow:
            # The gate clock was re-armed above; publish the new deadline so a
            # connected client drops the frozen countdown instead of showing
            # the pre-pause remaining time until the next reload.
            publish_sync = getattr(workflow, "_send_state_sync", None)
            if inspect.iscoroutinefunction(publish_sync):
                try:
                    await publish_sync(
                        state, "gate_presentation_rearmed", persist=False,
                    )
                except Exception:
                    logger.exception(
                        "[%s] Failed to publish the re-armed gate clock",
                        session_id,
                    )
            if receipt_valid:
                # The user already submitted this durable answer before the
                # Pause.  Resume authorizes its consumer; it does not answer
                # any gate that has no receipt.
                await _signal_pending_answer(workflow, gate, pending)
            # P0-5: do NOT auto-signal HITL gates on generic resume. The user
            # asked to unpause; they must still submit an explicit action via
            # /choose-direction, /confirm-annotation, or /plan-review to
            # advance past the restored WAITING_* gate.
            if state.status in WAITING_HITL_STATUSES:
                message = (
                    "Analysis resumed; awaiting explicit user input via the "
                    "appropriate gate endpoint"
                )
            else:
                message = "Analysis resumed"
            return APIResponse(
                success=True,
                message=message,
                data={"needs_reconnect": False, "status": state.status.value},
            )
        return APIResponse(
            success=True,
            message="Analysis resumed",
            data={"needs_reconnect": True}
        )
    elif state.status in (TaskStatus.GENERATING_REPORT, TaskStatus.FAILED):
        # Interrupted during report generation or failed — allow re-run
        if state.status == TaskStatus.FAILED:
            state.sandbox_state = {
                **(state.sandbox_state or {}),
                "node_retry": (state.sandbox_state or {}).get("node_retry") or {
                    "id": uuid4().hex,
                    "node_name": (state.sandbox_state or {}).get("failed_node"),
                    "skip": False,
                },
            }
        state.status = TaskStatus.RUNNING
        await bindings._update_session_cache(session_id, state)
        await bindings.async_save_session(
            session_id, state, force=bool((state.sandbox_state or {}).get("node_retry")),
        )
        return APIResponse(
            success=True,
            message="Resuming analysis",
            data={"needs_reconnect": True}
        )

async def stop_analysis(session_id: str, request: Request, req: StopAnalysisRequest):
    """Stop a running analysis - either immediately or with summary report"""
    bindings.validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    from backend.state import get_receipt_lock
    async with get_receipt_lock(session_id), get_session_lock(session_id):
        return await _stop_analysis_locked(session_id, user_id, req)

def _consume_round_stop_recommendation(state) -> None:
    """Consume the durable round-stop advisory owned by this stop request.

    Stop & Summarize is a Stop for every actor and every resume_stage, so it
    shares the answer owner's single consume helper instead of keeping a
    second implementation that could drift from it.
    """
    from backend.services.gate_actions import consume_round_stop_recommendation

    consume_round_stop_recommendation(state, "stop")


async def _stop_analysis_locked(session_id: str, user_id: str, req: StopAnalysisRequest):
    state = await bindings.require_session_ownership(session_id=session_id, user_id=user_id)

    if state.status not in ({TaskStatus.RUNNING, TaskStatus.GENERATING_REPORT} | WAITING_HITL_STATUSES):
        if state.status == TaskStatus.PAUSED:
            if state.escalations or (
                (state.sandbox_state or {}).get("supplementary_requests_v1")
            ):
                withdraw_escalations(state, reason="stop")
                await bindings._update_session_cache(session_id, state)
                await require_session_write(bindings.async_save_session(session_id, state, force=True))
                return APIResponse(
                    success=True,
                    message="Analysis is already paused; open decision withdrawn",
                )
            return APIResponse(success=True, message="Analysis is already paused")
        return APIResponse(success=True, message=f"Analysis is {state.status.value}")

    # Handle GENERATING_REPORT state
    if state.status == TaskStatus.GENERATING_REPORT:
        if req.action == "immediate":
            return await _terminate_analysis(
                session_id, state,
                message="Report generation cancelled", notify=False,
            )
        return APIResponse(success=True, message="Report generation already in progress")

    if req.action == "immediate":
        return await _terminate_analysis(
            session_id, state,
            message="Analysis terminated", notify=True,
        )

    transaction = StateTransaction(state)
    withdraw_escalations(state, reason="stop")
    try:
        return await _summarize_stop(session_id, state)
    except BaseException:
        transaction.rollback()
        await bindings._update_session_cache(session_id, state)
        try:
            await require_session_write(bindings.async_save_session(
                session_id, state, force=True,
            ))
        except BaseException:
            logger.warning(
                "[%s] Could not persist the rolled-back stop request",
                session_id, exc_info=True,
            )
        raise


async def _terminate_analysis(session_id, state, *, message: str, notify: bool):
    """Pause and cancel one running analysis as a single durable owner action.

    The withdrawal of open/queued questions is part of the same transaction:
    a refused save rolls the state (and the questions) back instead of leaving
    a cancellation that the database never received.
    """
    transaction = StateTransaction(state)
    withdraw_escalations(state, reason="stop")
    state.status = TaskStatus.PAUSED
    try:
        await bindings._update_session_cache(session_id, state)
        saved = await bindings.async_save_session(
            session_id, state, force=True,
        )
        if saved is not True:
            raise RuntimeError(
                "Could not persist the stopped analysis; the task was not cancelled"
            )
    except BaseException:
        transaction.rollback()
        await bindings._update_session_cache(session_id, state)
        # Mirror the summarize owner: persist the rolled-back projection so a
        # restart cannot resurrect the uncommitted cancellation.
        try:
            await require_session_write(bindings.async_save_session(
                session_id, state, force=True,
            ))
        except BaseException:
            logger.warning(
                "[%s] Could not persist the rolled-back stop request",
                session_id, exc_info=True,
            )
        raise
    task = _run_tasks.get(session_id)
    if task and not task.done():
        task.cancel()
    if notify:
        await send_analysis_json(session_id, {
            "type": "status",
            "agent": None,
            "content": "Analysis terminated. State saved.",
            "timestamp": datetime.now().isoformat()
        })
    return APIResponse(success=True, message=message)


async def _summarize_stop(session_id, state):
    """Apply Stop & Summarize as one owner transaction.

    Every mutation below is committed by the forced save inside
    ``_resume_workflow`` before its signal is sent (or by the explicit save in
    the mid-agent branch).  The caller rolls the whole block back if any save
    is refused or raises, so no unsaved cancellation can be signalled.  The
    caller owns the transaction and withdraws the open questions before
    calling this helper.
    """
    from backend.services.execution_cycles import record_user_summary_request

    if not state.round_loop.user_summary_requested:
        record_user_summary_request(
            state, reason="User requested a stop and summary.",
        )
    _consume_round_stop_recommendation(state)
    if state.status == TaskStatus.WAITING_INPUT:
        skip_target = resolve_hitl_skip_target(state)
        if skip_target is not None:
            node_name, generation = skip_target
            if node_name == "species_input":
                # Species-input gate — released via signal_species_input
                if state.original_max_rounds is None:
                    state.original_max_rounds = state.max_rounds
                state.max_rounds = state.current_round
                state.status = TaskStatus.RUNNING
                await _resume_workflow(session_id, state,
                    signal_fn=lambda w: w.signal_species_input(""))
                return APIResponse(success=True, message="Skipping species input, generating report...")
            # LLM-failure OR disabled-agent gate — both wait on
            # _llm_failure_events[node] and are released by
            # signal_llm_failure_action. Using signal_continue here would
            # leave the gate blocked forever (deadlock).
            if state.original_max_rounds is None:
                state.original_max_rounds = state.max_rounds
            state.max_rounds = state.current_round
            state.status = TaskStatus.RUNNING
            await _resume_workflow(session_id, state,
                signal_fn=lambda w, nn=node_name, g=generation: w.signal_llm_failure_action(nn, "skip", g))
            return APIResponse(success=True, message="Skipping blocked step, generating report...")
        else:
            # Round completion wait — existing behavior
            if state.original_max_rounds is None:
                state.original_max_rounds = state.max_rounds
            state.max_rounds = state.current_round
            state.status = TaskStatus.RUNNING
            stop_gate = gate_kind_for_wait_gate(
                round_boundary_gate(state)
            )
            if stop_gate is not None:
                _record_stop_decision(
                    state, stop_gate, {"action": "stop"},
                )
            await _resume_workflow(session_id, state,
                signal_fn=lambda w: w.signal_continue())
            return APIResponse(success=True, message="Generating report...")
    elif state.status == TaskStatus.WAITING_ANNOTATION:
        # Workflow is blocked at _annotation_event.wait() inside callback
        # Unblock it and let the round finish, then route to report gen
        if state.original_max_rounds is None:
            state.original_max_rounds = state.max_rounds
        state.max_rounds = state.current_round
        state.status = TaskStatus.RUNNING
        annotation_state = getattr(state, "annotation_state", None)
        if annotation_state is not None and not annotation_state.confirmed:
            _record_stop_decision(
                state,
                "annotation",
                {"reason": "stop_and_summarize"},
            )
        await _resume_workflow(session_id, state,
            signal_fn=lambda w: w.signal_annotation_confirmed())
        return APIResponse(success=True, message="Generating report...")
    elif state.status == TaskStatus.WAITING_PLAN_REVIEW:
        # A Stop that precedes application retires the pending answer in the
        # same save as the Stop decision.
        if state.original_max_rounds is None:
            state.original_max_rounds = state.max_rounds
        state.max_rounds = state.current_round
        state.status = TaskStatus.RUNNING
        plan_gate = (
            "plan_revision"
            if gate_context(state, "plan_revision")
            and not gate_context(state, "plan_revision").get("terminal_recorded")
            and not gate_context(state, "plan_revision").get(
                "presentation_resolved",
            )
            else "plan_review"
        )
        from backend.services.gate_receipts import pending_answer, withdraw_pending_answer

        answer = pending_answer(state, plan_gate)
        if answer is not None:
            withdraw_pending_answer(
                state, plan_gate, instance_id=answer["instance_id"],
                presentation_revision=answer["presentation_revision"],
                client_request_id=answer.get("client_request_id"), reason="stop_and_summarize",
            )
        _record_stop_decision(
            state,
            plan_gate,
            {"action": "stop", "reason": "stop_and_summarize"},
        )
        # Distinct from Skip: the plan stays unapproved, no approval is
        # fabricated, and the gate routes directly to the report exit.
        await _resume_workflow(session_id, state,
            signal_fn=lambda w: w.signal_plan_review("summarize"))
        return APIResponse(success=True, message="Generating report...")
    elif state.status == TaskStatus.WAITING_SPECIES_INPUT:
        # Workflow is blocked at _species_event.wait() inside planning or
        # gene validation callback. Release via empty signal (auto-skip).
        if state.original_max_rounds is None:
            state.original_max_rounds = state.max_rounds
        state.max_rounds = state.current_round
        state.status = TaskStatus.RUNNING
        await _resume_workflow(session_id, state,
            signal_fn=lambda w: w.signal_species_input(""))
        return APIResponse(success=True, message="Generating report...")
    else:
        # RUNNING - mid-agent execution: cancel task, start report generation
        state.status = TaskStatus.GENERATING_REPORT
        await bindings._update_session_cache(session_id, state)
        saved = await bindings.async_save_session(
            session_id, state, force=True,
        )
        if saved is not True:
            raise RuntimeError(
                "Could not persist the stopped analysis; the task was not cancelled"
            )
        task = _run_tasks.get(session_id)
        if task and not task.done():
            task.cancel()
        return APIResponse(success=True, message="Generating report...")
