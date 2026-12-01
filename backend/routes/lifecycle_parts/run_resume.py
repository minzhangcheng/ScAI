"""Lifecycle run resume action owners."""
from __future__ import annotations

import asyncio
import inspect
import logging
from uuid import uuid4

from fastapi import HTTPException

from backend.routes._helpers import reject_pause_landing
from backend.services.session_save_receipt import require_session_write
from backend.services.session_store import notify_reconnect
from backend.services.restart_intent import (
    active_restart_intent,
    arm_restart_intent,
    migrate_legacy_cold_approval,
    revoke_restart_intent,
    intent_is_suspended,
    begin_report_generation,
    report_generation_is_stopped,
    reset_report_generation_for_new_analysis,
    resume_restart_intent,
    suspend_restart_intent,
)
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
    suspend_gate_presentation,
)
from backend.services.round_snapshots.gates import round_boundary_gate
from backend.services.state_transaction import StateTransaction, durable_state_commit_confirmed
from backend.services.escalations import (
    open_escalation,
    rearm_paused_timer,
    withdraw_escalations,
)

_PLAN_GATE_KINDS = frozenset({"plan_review", "plan_revision"})


def _versioned(data=None, state=None, *, status=None, version=None) -> dict:
    """Return ``data`` carrying the version of the status it reports.

    T5 §8.3: every /run, /resume and /pause success body (including early
    exits that changed nothing) must let the client order the response
    against its store.  Both fields are captured from the same state object
    while the caller still holds the session lock, so a response can never
    pair an old status with a version read after the lock was released.

    A commit helper can pass the status/version it captured at its save
    boundary.  That is what keeps a later workflow transition (which may run
    while a signal is being delivered) from being attributed to the earlier
    response.
    """
    payload = dict(data or {})
    if version is None and state is not None:
        version = getattr(state, "state_version", 0)
    if version is not None:
        payload["state_version"] = int(version or 0)
    if status is not None:
        payload["status"] = status
    return payload


def _live_consumer(session_id: str) -> bool:
    """Whether this session has a real consumer for a received gate answer."""
    from backend.state import workflow_consumer_is_active

    return workflow_consumer_is_active(bindings.workflows.get(session_id))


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
    from backend.services.restart_intent import REPORT_START_ADOPT, report_generation_start_decision
    intent = active_restart_intent(state)
    if ((intent is not None and intent.kind == "cold_report") or
            (state.status == TaskStatus.GENERATING_REPORT and
             report_generation_start_decision(state) == REPORT_START_ADOPT)):
        raise HTTPException(409, "A report generation already owns this session.")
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
            data=_versioned({
                "needs_decision": True,
                "needs_reconnect": session_id not in bindings.workflows,
                "status": state.status.value,
            }, state),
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
        committed = await _commit_pause_exit(
            session_id, state, target, workflow, explicit_start=True,
        )
    else:
        reset_report_generation_for_new_analysis(state)
        _clear_pause_markers(state)
        state.status = TaskStatus.RUNNING
        # /run is a visible transition: the same forced save that persists
        # RUNNING must advance the version clients order against (T5 §8.3).
        await state.increment_version()
        await require_session_write(bindings.async_save_session(session_id, state, force=True))
        committed = None

    response_status = (
        committed["status"] if committed else state.status.value
    )
    response_version = (
        committed["state_version"] if committed
        else int(getattr(state, "state_version", 0) or 0)
    )
    return APIResponse(
        success=True,
        message="Analysis started. Connect to WebSocket for updates.",
        data=_versioned(
            {"websocket_url": f"/ws/{session_id}"},
            state,
            status=response_status,
            version=response_version,
        )
    )

async def _commit_pause_exit(session_id, state, target, workflow, *, receipt_gate=None, explicit_start=False,
                             resume_stopped_report=False):
    """Save the destination and both clocks before a live waiter can start."""
    from backend.services.run_budget import resume as resume_budget
    from backend.services.state_transaction import durable_state_commit_confirmed

    transaction = StateTransaction(state)
    committed_after_cancel: BaseException | None = None
    committed_snapshot: dict | None = None
    try:
        if resume_stopped_report:
            stopped_generation = state.report_generation_id
            begin_report_generation(
                state, source="explicit_report_resume", generation_id=uuid4().hex,
            )
            state.report_generation["resumed_from"] = stopped_generation
        elif explicit_start:
            if report_generation_is_stopped(state):
                reset_report_generation_for_new_analysis(state)
                state.restore_start_intent = "explicit_start"
        if receipt_gate:
            from backend.services.gate_receipts import mark_pending_answer_resume
            mark_pending_answer_resume(state, receipt_gate)
            _enter_gate_on_cold_resume(state)
        gate, _ = active_gate_context(state)
        if gate:
            rearm_gate_presentation(state, gate)
        row = open_escalation(state)
        if row is not None:
            rearm_paused_timer(row, state)
        resume_budget(state, "pause", str(state.lifecycle_generation or 0))
        state.status = target
        state.pre_pause_status = None
        # Resume is a visible transition.  The status, both re-armed clocks
        # and this version advance in one save (T5 §8.3).
        await state.increment_version()
        try:
            if await bindings.async_save_session(session_id, state, force=True) is not True:
                raise OSError("Resume save refused")
            committed_snapshot = {
                "status": state.status.value,
                "state_version": int(state.state_version or 0),
            }
        except asyncio.CancelledError as exc:
            if not durable_state_commit_confirmed(exc):
                raise
            # The resumed state and both clocks are already durable. Finish the
            # success path (clear the pause markers, wake the live owner) and
            # only then propagate the marked cancellation.
            committed_snapshot = {
                "status": state.status.value,
                "state_version": int(state.state_version or 0),
            }
            committed_after_cancel = exc
    except BaseException as exc:
        transaction.rollback(exc)
        if isinstance(exc, Exception):
            raise HTTPException(500, "Could not persist the resumed gate clock; the session remains paused.") from exc
        raise
    _clear_pause_markers(state, workflow, clear_pre_pause_status=False)
    if workflow is not None:
        result = workflow.signal_resume()
        if inspect.isawaitable(result):
            await result
    if resume_stopped_report:
        await bindings._update_session_cache(session_id, state)
        await notify_reconnect(session_id)
    if committed_after_cancel is not None:
        raise committed_after_cancel
    return committed_snapshot


async def _commit_intent_resume(session_id, state, *, already_active: bool):
    """Unpause the one intent an explicit Resume is allowed to re-arm.

    The intent is written by the cold decision's own transaction.  Explicit
    Resume only clears its suspension (or re-arms an already effective one),
    re-arms the frozen clocks and saves once.  The target status is left as the
    intent wrote it: a reconnect sees the effective intent first and starts its
    target instead of treating PAUSED as a user hold (PLAN §6.4).
    """
    from backend.services.gate_decisions import (
        active_gate_context, rearm_gate_presentation,
    )
    from backend.services.escalations import (
        open_escalation, rearm_paused_timer,
    )
    from backend.services.run_budget import resume as resume_budget

    transaction = StateTransaction(state)
    committed_cancel = None
    try:
        if not already_active and not resume_restart_intent(state):
            return None
        gate, _ = active_gate_context(state)
        if gate:
            rearm_gate_presentation(state, gate)
        row = open_escalation(state)
        if row is not None:
            rearm_paused_timer(row, state)
        resume_budget(state, "pause", str(state.lifecycle_generation or 0))
        state.pre_pause_status = None
        await state.increment_version()
        try:
            await require_session_write(bindings.async_save_session(session_id, state, force=True))
        except asyncio.CancelledError as exc:
            if not durable_state_commit_confirmed(exc):
                raise
            committed_cancel = exc
        committed_status = state.status.value
        committed_version = int(state.state_version or 0)
    except BaseException as exc:
        transaction.rollback(exc)
        await bindings._update_session_cache(session_id, state)
        if isinstance(exc, Exception):
            raise HTTPException(
                503,
                "Could not persist the resumed intent; the session remains "
                "paused.",
            ) from exc
        raise
    await bindings._update_session_cache(session_id, state)
    async with _state_lock:
        workflow = bindings.workflows.get(session_id)
    from backend.state import workflow_consumer_is_active
    if not workflow_consumer_is_active(workflow):
        workflow = None
    _clear_pause_markers(state, workflow, clear_pre_pause_status=False)
    if workflow is not None:
        result = workflow.signal_resume()
        if inspect.isawaitable(result):
            await result
    else:
        await notify_reconnect(session_id)
    if committed_cancel is not None:
        raise committed_cancel
    return APIResponse(
        success=True,
        message="Analysis resumed",
        data=_versioned({
            "needs_reconnect": workflow is None,
            "resume_required": False,
        }, status=committed_status, version=committed_version),
    )


async def _commit_cold_gate_consumer_resume(
    session_id, state, gate, context, answer,
    *, supplementary_request_id=None,
):
    """Explicit Resume of a cold gate with a durable receipt.

    The receipt already answers the presentation; this commit authorizes its
    consumer (``cold_gate_consumer``) and re-arms the frozen clocks.  It does
    not answer any gate that has no receipt and does not close the socket
    before the intent is durable.
    """
    from backend.services.gate_decisions import rearm_gate_presentation
    from backend.services.escalations import (
        open_escalation, rearm_paused_timer,
    )
    from backend.services.gate_receipts import mark_pending_answer_resume
    from backend.services.run_budget import resume as resume_budget

    transaction = StateTransaction(state)
    committed_cancel = None
    try:
        mark_pending_answer_resume(state, gate)
        _enter_gate_on_cold_resume(state)
        rearm_gate_presentation(state, gate)
        row = open_escalation(state)
        if row is not None:
            rearm_paused_timer(row, state)
        resume_budget(state, "pause", str(state.lifecycle_generation or 0))
        state.pre_pause_status = None
        before_version = int(getattr(state, "state_version", 0) or 0)
        await arm_restart_intent(
            state,
            "cold_gate_consumer",
            target_status=TaskStatus.PAUSED,
            target_node=None,
            gate=gate,
            instance_id=str(context.get("instance_id") or "") or None,
            presentation_revision=context.get("presentation_revision"),
            lineage_id=str(
                getattr(state, "restore_branch_id", None) or "main"
            ),
            decision_id=(answer or {}).get("decision_id"),
            receipt_client_request_id=(
                (answer or {}).get("client_request_id")
            ),
            supplementary_request_id=supplementary_request_id,
            source="explicit_resume",
        )
        if int(getattr(state, "state_version", 0) or 0) == before_version:
            # Authorizing an already-armed identical intent still re-arms the
            # visible clocks; the page must observe a new authoritative
            # version for this Resume (T5 §8.3).
            await state.increment_version()
        try:
            await require_session_write(bindings.async_save_session(session_id, state, force=True))
        except asyncio.CancelledError as exc:
            if not durable_state_commit_confirmed(exc):
                raise
            committed_cancel = exc
        committed_status = state.status.value
        committed_version = int(state.state_version or 0)
    except BaseException as exc:
        transaction.rollback(exc)
        await bindings._update_session_cache(session_id, state)
        if isinstance(exc, Exception):
            raise HTTPException(
                503,
                "Could not persist the resumed gate; the session remains "
                "paused.",
            ) from exc
        raise
    await bindings._update_session_cache(session_id, state)
    _clear_pause_markers(state, clear_pre_pause_status=False)
    await notify_reconnect(session_id)
    if committed_cancel is not None:
        raise committed_cancel
    return APIResponse(
        success=True,
        message="Analysis resumed",
        data=_versioned({
            "needs_reconnect": True,
            "resume_required": False,
            "answer_gate": gate,
            "answer_state": (
                "supplementary_pending" if supplementary_request_id
                else "answer_received"
            ),
            "supplementary_request_id": supplementary_request_id or None,
        }, status=committed_status, version=committed_version),
    )


async def pause_analysis(session_id: str, request: Request):
    """Pause running analysis"""
    bindings.validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    # The receipt lock is acquired before the session lock: a Pause revokes a
    # prior Resume's answer-application grant in the same durable save, and
    # must not race a gate consumer applying that answer.
    from backend.state import get_receipt_lock

    async with get_receipt_lock(session_id):
        return await _pause_analysis_locked(session_id, user_id)


logger = logging.getLogger(__name__)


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


def _resume_body_names_target(body) -> bool:
    """Whether this is an automatic Resume (it observed a specific owner).

    The Resume button sends neither an expected identity nor a target.  Any
    expected gate/instance/revision/lineage, a client request id, a
    supplementary request id, or an explicit resume target makes the request
    automatic.  Such a request is bound to the presentation/receipt it names
    and may never unpause a user Pause.
    """
    if body is None:
        return False
    for name in (
        "gate", "gate_instance_id", "presentation_revision", "lineage_id",
        "client_request_id", "target", "supplementary_request_id",
        "expected_gate", "expected_gate_instance_id",
        "expected_presentation_revision",
        "expected_supplementary_request_id",
    ):
        if getattr(body, name, None) not in (None, ""):
            return True
    return False


def _resume_supplementary_request_id(body) -> str:
    if body is None:
        return ""
    return str(
        getattr(body, "supplementary_request_id", None)
        or getattr(body, "expected_supplementary_request_id", None)
        or ""
    )


def _find_supplementary_request(state, request_id: str):
    if not request_id:
        return None
    request_map = (
        (getattr(state, "sandbox_state", None) or {}).get(
            "supplementary_requests_v1"
        )
    )
    if not isinstance(request_map, dict):
        return None
    record = request_map.get(str(request_id))
    return record if isinstance(record, dict) else None


def _supplementary_target_gate(record) -> str:
    if not isinstance(record, dict):
        return ""
    return {
        "annotation": "annotation",
        "direction": "direction",
        "round": "round_acceptance",
    }.get(str(record.get("target") or ""), "")


def _pending_supplementary_owner(state, gate, context) -> str:
    """The one retired supplementary request this gate still owns, if any.

    An explicit Resume must target the owner that already holds execution
    authority, so this asks the shared projection (§7.2.4) rather than keeping
    a second copy of the request statuses: the projection names the request
    exactly when *this* display's retirement (or its unique round-2 match)
    owns it and its successor is not published yet.  An ambiguous display
    projects nothing and is left as a wait instead of being guessed.
    """
    from backend.services.supplementary_authority import (
        supplementary_resume_projection,
    )

    projection = supplementary_resume_projection(
        state, gate or None, context or None, live=False,
    )
    if not projection:
        return ""
    return str(projection.get("supplementary_request_id") or "")


def _supplementary_resume_error(state, body) -> str:
    """Why an automatic Resume no longer targets the supplementary request.

    The request's own identity (gate, instance, revision, lineage) is the
    binding.  Its *status* is not a refusal: a terminal request whose successor
    has not been published is exactly what the projection asks a page to
    finish (§7.2.3/§7.2.4), and a request already finished is refused by the
    gate's own exactly-once tail rather than by this identity check.
    """
    request_id = _resume_supplementary_request_id(body)
    if not request_id:
        return ""
    record = _find_supplementary_request(state, request_id)
    if record is None:
        return "missing_supplementary_request"
    gate = str(
        getattr(body, "expected_gate", None)
        or getattr(body, "gate", None)
        or getattr(body, "target", None)
        or ""
    )
    gate = {"round": "round_acceptance"}.get(gate, gate)
    current_gate, context = _active_native_gate(state)
    if not current_gate or (gate and current_gate != gate):
        return "stale_gate_instance"
    from backend.services.lineage_visibility import current_lineage_id
    from backend.services.supplementary_authority import supplementary_execution_authority, successor_published
    instance = getattr(body, "expected_gate_instance_id", None) or getattr(body, "gate_instance_id", None)
    revision = getattr(body, "expected_presentation_revision", None)
    if revision is None:
        revision = getattr(body, "presentation_revision", None)
    if instance is not None and str(instance) != str(context.get("instance_id") or ""):
        return "stale_gate_instance"
    if revision is not None and str(revision) != str(context.get("presentation_revision")):
        return "stale_presentation_revision"
    lineage = getattr(body, "lineage_id", None)
    if lineage is not None and str(lineage) != current_lineage_id(state):
        return "stale_lineage"
    authority = supplementary_execution_authority(state, current_gate, context, request_id)
    if not authority.accepted or successor_published(context, request_id):
        return "supplementary_request_not_current"
    return ""


def _expected_presentation_error(state, body) -> str:
    """Why an automatic resume no longer targets the gate it was for."""
    if body is None:
        return ""
    gate = str(
        getattr(body, "expected_gate", None)
        or getattr(body, "gate", None)
        or getattr(body, "target", None)
        or ""
    )
    gate = {"round": "round_acceptance"}.get(gate, gate)
    instance = getattr(body, "expected_gate_instance_id", None)
    if instance is None:
        instance = getattr(body, "gate_instance_id", None)
    revision = getattr(body, "expected_presentation_revision", None)
    if revision is None:
        revision = getattr(body, "presentation_revision", None)
    expected_lineage = getattr(body, "lineage_id", None)
    client_request_id = getattr(body, "client_request_id", None)
    supplementary_request_id = _resume_supplementary_request_id(body)
    if (
        not gate
        and instance is None
        and revision is None
        and expected_lineage is None
        and not client_request_id
        and not supplementary_request_id
    ):
        return ""
    if supplementary_request_id:
        # A supplementary request is its own durable owner.  Validate it
        # against the request it named; the gate checks below only apply when
        # the request also named a current presentation.
        supplementary_error = _supplementary_resume_error(state, body)
        if supplementary_error:
            return supplementary_error
        if (
            not gate and instance is None and revision is None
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
    session_id, state, *, transaction=None, supplementary_request_id=None,
) -> None:
    """Commit the cold consumer intent, then close the socket for reconnect.

    The intent names the exact gate/receipt (or supplementary request) that
    may consume this Resume; the save that persists it is the commit boundary.
    The reconnect must follow a *successful forced save*: closing first let the
    browser reconnect onto a state whose receipt/rebuild marker had not been
    written (and a refused save must leave the existing connection alone).
    """
    from backend.services.state_transaction import durable_state_commit_confirmed

    from backend.services.gate_receipts import pending_answer

    transaction = transaction or StateTransaction(state)
    committed_after_cancel: BaseException | None = None
    gate, context = _active_native_gate(state)
    context = context or {}
    answer = pending_answer(state, gate) if gate else None
    try:
        before_version = int(getattr(state, "state_version", 0) or 0)
        await arm_restart_intent(
            state,
            "cold_gate_consumer",
            target_status=TaskStatus.PAUSED,
            target_node=None,
            gate=gate or None,
            instance_id=str(context.get("instance_id") or "") or None,
            presentation_revision=context.get("presentation_revision"),
            lineage_id=str(
                getattr(state, "restore_branch_id", None) or "main"
            ),
            decision_id=(
                (answer or {}).get("decision_id") if answer else None
            ),
            receipt_client_request_id=(
                (answer or {}).get("client_request_id") if answer else None
            ),
            supplementary_request_id=supplementary_request_id,
            source=(
                "cold_supplementary_resume"
                if supplementary_request_id else "cold_gate_consumer_resume"
            ),
        )
        if int(getattr(state, "state_version", 0) or 0) == before_version:
            await state.increment_version()
        await bindings._update_session_cache(session_id, state)
        try:
            saved = await bindings.async_save_session(
                session_id, state, force=True,
            )
            if saved is not True:
                raise OSError("session state save was refused")
        except asyncio.CancelledError as exc:
            if not durable_state_commit_confirmed(exc):
                raise
            # The rebuild marker is durable; the reconnect it authorizes is
            # still this request's success follow-up.
            committed_after_cancel = exc
    except BaseException as exc:
        transaction.rollback(exc)
        await bindings._update_session_cache(session_id, state)
        if isinstance(exc, Exception):
            raise HTTPException(
                503,
                "Could not persist the cold resume; the session was not reconnected.",
            ) from exc
        raise
    await notify_reconnect(session_id)
    if committed_after_cancel is not None:
        raise committed_after_cancel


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


def _capture_pause_landing(state) -> dict:
    """The immutable picture of the gate taken before the runtime wait.

    Nothing here is written to ``AnalysisState``.  The capture lives in
    workflow memory until the final commit decides whether the presentation
    it describes is still the one the user was looking at.
    """
    from datetime import datetime, timezone
    from backend.services.escalations import open_escalation, timer_remaining_seconds
    from backend.services.gate_decisions import (
        active_gate_context, gate_presentation_remaining,
    )

    gate, context = active_gate_context(state)
    context = context or {}
    row = open_escalation(state)
    return {
        "requested_at": datetime.now(timezone.utc).isoformat(),
        "status": state.status.value,
        "gate": gate or None,
        "gate_instance_id": (
            str(context.get("instance_id") or "") or None
        ),
        "presentation_revision": context.get("presentation_revision"),
        "presentation_remaining_seconds": (
            gate_presentation_remaining(state, gate) if gate else None
        ),
        "escalation_id": str(getattr(row, "id", "") or "") or None,
        "question_revision": (
            int(getattr(row, "question_revision", 0) or 0)
            if row is not None else None
        ),
        "row_remaining_seconds": (
            timer_remaining_seconds(row) if row is not None else None
        ),
        "waiting_input_started_at": state.waiting_input_started_at,
    }



def _freeze_pause_clocks(state, capture):
    from backend.services.escalations import suspend_open_timer

    gate, context = active_gate_context(state)
    if gate and suspend_gate_presentation(state, gate):
        if (gate, context.get("instance_id"), context.get("presentation_revision")) == (
            capture["gate"], capture["gate_instance_id"], capture["presentation_revision"],
        ) and capture["presentation_remaining_seconds"] is not None:
            context["paused_remaining_seconds"] = capture["presentation_remaining_seconds"]
    row = open_escalation(state)
    if row is not None and row.deadline_at is not None:
        suspend_open_timer(state)
        if (str(row.id), row.question_revision) == (
            capture["escalation_id"], capture["question_revision"],
        ) and capture["row_remaining_seconds"] is not None:
            row.paused_remaining_seconds = capture["row_remaining_seconds"]


async def _already_paused(session_id, state):
    from backend.services.gate_receipts import clear_resume_authorization

    # A second Pause is still the user's Pause: suspend any effective restart
    # intent (the cold decision's authorization) in the same durable save that
    # revokes the receipt grant.  A cold_report intent cannot be suspended and
    # therefore cannot be paused at all; Pause never reaches GENERATING_REPORT.
    removed = []
    suspended = False
    transaction = StateTransaction(state)
    try:
        removed = clear_resume_authorization(state)
        suspended = suspend_restart_intent(state)
        if removed or suspended:
            await state.increment_version()
            if await bindings.async_save_session(
                session_id, state, force=True,
            ) is not True:
                raise OSError("Pause save refused")
    except BaseException as exc:
        transaction.rollback(exc)
        if isinstance(exc, Exception):
            raise HTTPException(503, detail={
                "reason": PAUSE_REASON_STATE_SAVE_FAILED,
                "message": "The Pause could not be saved.",
            }) from exc
        raise
    return _paused_response(state)


async def _pause_analysis_locked(session_id: str, user_id: str):
    """The caller serializes gate decisions; acquire the session lock only for state changes."""
    from backend.services.gate_receipts import clear_resume_authorization
    from backend.services.run_budget import park
    from backend.services.state_transaction import durable_state_commit_confirmed
    from backend.workflow.core_parts.execution import (
        _pause_gate_snapshot, _restore_pause_gate_after_failed_attempt,
    )
    from backend.constants import PAUSE_REASON_PAUSED

    lock = get_session_lock(session_id)
    pausable = {TaskStatus.RUNNING} | WAITING_HITL_STATUSES
    async with lock:
        state = await bindings.require_session_ownership(session_id=session_id, user_id=user_id)
        intent = active_restart_intent(state)
        if intent is not None and str(
            getattr(intent, "kind", "") or ""
        ) == "cold_report":
            # A report generation intent is not pausable; only Stop cancels it.
            raise HTTPException(409, "cold_report_in_progress")
        if state.status == TaskStatus.PAUSED:
            return await _already_paused(session_id, state)
        if state.status not in pausable:
            raise HTTPException(400, f"Cannot pause from status '{state.status}'")
        from backend.services.session_lifecycle import read_lifecycle_record
        initial_generation = state.lifecycle_generation
        generation = initial_generation or (read_lifecycle_record(session_id) or {}).get("generation") or 1
        workflow = bindings.workflows.get(session_id)
        capture = _capture_pause_landing(state)
        events = _pause_gate_snapshot(workflow) if workflow is not None else {}
        if workflow is not None and callable(getattr(workflow, "begin_pause_landing", None)):
            workflow.begin_pause_landing(capture)

    result = {}
    lease = None
    committed = False
    try:
        if workflow is not None:
            runtime = getattr(workflow, "pause_runtime", None) or workflow.pause
            result = await runtime(session_id, analysis_state=state)
            lease = result.pop("_lease", None)
            if not result.get("success", True):
                return APIResponse(success=False, message="Pause did not take effect.", data={
                    "reason": result.get("reason") or PAUSE_REASON_NOT_ACQUIRED,
                    "status": state.status.value, "state_version": state.state_version,
                    "still_blocked": False,
                })

        async with lock:
            current = await bindings.require_session_ownership(session_id=session_id, user_id=user_id)
            if (current is not state or current.lifecycle_generation not in (initial_generation, generation)
                    or bindings.workflows.get(session_id) is not workflow):
                raise HTTPException(409, "Session owner changed during Pause")
            if state.status not in pausable:
                raise HTTPException(409, "Session left its pausable state")

            # The checkpoint is already committed by the kernel. Carry forward
            # only its projection, preserving other gate changes made during landing.
            if result.get("runtime_persistence"):
                state.runtime_persistence = result["runtime_persistence"]
                for key in ("runtime_persistence", "runtime_revision", "saved_runtime_revision",
                            "runtime_instance_id", "adata_binding_registry_name"):
                    if key in result.get("sandbox_state", {}):
                        state.sandbox_state[key] = result["sandbox_state"][key]

            transaction = StateTransaction(state)
            try:
                state.pre_pause_status = state.status if state.status in WAITING_HITL_STATUSES else None
                _freeze_pause_clocks(state, capture)
                state.status = TaskStatus.PAUSED
                state.waiting_input_started_at = None
                state.pause_warning = (
                    "runtime_not_persisted"
                    if result.get("reason", PAUSE_REASON_PAUSED) == PAUSE_REASON_RUNTIME_NOT_PERSISTED
                    else None
                )
                park(state, "pause", str(generation or 0))
                clear_resume_authorization(state)
                # An effective restart intent belongs to a decision that was
                # committed before this Pause.  Suspend it in the same final
                # commit as the status/clock/projection write so no consumer
                # can advance while the user holds the session.
                suspend_restart_intent(state)
                await state.increment_version()
                if await bindings.async_save_session(session_id, state, force=True) is not True:
                    raise OSError("session state save was refused")
                committed = True
            except BaseException as exc:
                committed = durable_state_commit_confirmed(exc)
                transaction.rollback(exc)
                await bindings._update_session_cache(session_id, state)
                if not isinstance(exc, Exception):
                    raise
                raise HTTPException(500, detail={
                    "code": PAUSE_REASON_STATE_SAVE_FAILED, "reason": PAUSE_REASON_STATE_SAVE_FAILED,
                    "message": "Could not persist the paused session.",
                }) from exc
            await bindings._update_session_cache(session_id, state)
            return _paused_response(state)
    finally:
        if lease is not None:
            await lease.release(committed=committed)
        if workflow is not None:
            if not committed:
                _restore_pause_gate_after_failed_attempt(workflow, events)
            _clear_pause_markers(state, workflow, clear_pre_pause_status=False)


async def resume_analysis(session_id: str, request: Request, body=None):
    """Resume paused or completed analysis (for re-analysis)"""
    bindings.validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    # A Resume may grant a pending receipt's consumer; the receipt lock keeps
    # that grant, its durable save and any withdrawal/application exclusive.
    from backend.state import get_receipt_lock
    from backend.services.workflow_runner import _report_tasks

    stopped_generation = None
    if not _resume_body_names_target(body):
        retiring = [task for task in (_run_tasks.get(session_id), _report_tasks.get(session_id))
                    if task and not task.done() and task.cancelling()]
        if retiring:
            stopped = await bindings.require_session_ownership(session_id=session_id, user_id=user_id)
            if stopped.status == TaskStatus.PAUSED and report_generation_is_stopped(stopped):
                stopped_generation = stopped.report_generation_id
                # Worker shutdown may acquire the session lock. Join outside both locks.
                await asyncio.wait(retiring)

    async with get_receipt_lock(session_id):
        # P1-9: serialize with concurrent pause/stop/llm-failure mutators.
        sess_lock = get_session_lock(session_id)
        async with sess_lock:
            if stopped_generation:
                current = await bindings.require_session_ownership(session_id=session_id, user_id=user_id)
                if current.report_generation_id != stopped_generation:
                    if (current.report_generation or {}).get("resumed_from") == stopped_generation:
                        return APIResponse(
                            success=True, message="Report generation already resumed",
                            data=_versioned({"needs_reconnect": current.status == TaskStatus.GENERATING_REPORT}, current),
                        )
                    raise HTTPException(409, "The report changed while its previous task was closing.")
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

    explicit = not _resume_body_names_target(body)
    if (explicit and state.status in (TaskStatus.PAUSED, TaskStatus.RUNNING)
            and not active_restart_intent(state) and not intent_is_suspended(state)
            and report_generation_is_stopped(state)):
        # RUNNING also covers a pre-fix Resume that stranded a cancelled report.
        from backend.services.workflow_runner import _report_tasks
        if any(task and not task.done() for task in (_run_tasks.get(session_id), _report_tasks.get(session_id))):
            raise HTTPException(409, "The stopped report is still closing. Retry Resume.")
        await _commit_pause_exit(
            session_id, state, TaskStatus.GENERATING_REPORT, None, resume_stopped_report=True,
        )
        return APIResponse(success=True, message="Resuming report generation",
                           data=_versioned({"needs_reconnect": True}, state))
    if (explicit and state.status == TaskStatus.GENERATING_REPORT
            and (state.report_generation or {}).get("source") == "explicit_report_resume"):
        return APIResponse(success=True, message="Report generation already resumed",
                           data=_versioned({"needs_reconnect": True}, state))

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

    # An explicit Resume is the button: it names neither an expected identity
    # nor a target.  Anything else is an automatic Resume bound to what the
    # page observed.
    automatic_resume = not explicit

    if state.status == TaskStatus.PAUSED and automatic_resume:
        # An automatic Resume never unpauses the user's hold.  A missing
        # effective intent (including a suspended one) is exactly that hold;
        # this must change no state at all (PLAN §6.3, T3-04b).
        if active_restart_intent(state) is None:
            raise HTTPException(409, "paused_explicitly")
        expected_error = _expected_presentation_error(state, body)
        if expected_error:
            raise HTTPException(status_code=409, detail=expected_error)
        from backend.services.gate_receipts import pending_answer

        async with _state_lock:
            workflow = bindings.workflows.get(session_id)
        from backend.state import workflow_consumer_is_active
        if workflow_consumer_is_active(workflow):
            gate, _ = _active_native_gate(state)
            answer = pending_answer(state, gate) if gate else None
            response_status = state.status.value
            response_version = int(state.state_version or 0)
            if answer is not None:
                await _signal_pending_answer(workflow, gate, answer)
            return APIResponse(
                success=True, message="Resume already received",
                data=_versioned({
                    "needs_reconnect": False,
                    "resume_required": False,
                    "answer_gate": gate if answer is not None else None,
                    "answer_state": (
                        "answer_received" if answer is not None else ""
                    ),
                }, status=response_status, version=response_version),
            )
        gate, _ = _active_native_gate(state)
        return APIResponse(
            success=True, message="Resume already received",
            data=_versioned({
                "needs_reconnect": True,
                "resume_required": False,
                "status": state.status.value,
                "answer_gate": gate,
                "answer_state": "answer_received",
                "supplementary_request_id": (
                    _resume_supplementary_request_id(body) or None
                ),
            }, state),
        )

    # An automatic cold resume names the presentation it observed.  Reject a
    # stale identity before anything is sanitized, saved or restarted.
    expected_error = _expected_presentation_error(state, body)
    if expected_error:
        raise HTTPException(status_code=409, detail=expected_error)

    if state.status == TaskStatus.PAUSED and not automatic_resume:
        # Explicit Resume: first unsuspend/continue the intent this decision
        # already committed (the target status stays exactly as the decision
        # wrote it, so a reconnect starts the target rather than holding), then
        # adopt the one legacy 94a101f9 cold approval shape (PLAN §6.5.5).
        active_intent = active_restart_intent(state)
        if active_intent is not None:
            resumed = await _commit_intent_resume(
                session_id, state, already_active=True,
            )
            if resumed is not None:
                return resumed
        else:
            resumed = await _commit_intent_resume(
                session_id, state, already_active=False,
            )
            if resumed is not None:
                return resumed

            transaction = StateTransaction(state)
            migrated = False
            before_version = int(getattr(state, "state_version", 0) or 0)
            try:
                migrated = await migrate_legacy_cold_approval(state)
                if migrated and int(
                    getattr(state, "state_version", 0) or 0
                ) == before_version:
                    # The helper may arm through arm_restart_intent (which
                    # already bumped the version) or adopt an already-consumed
                    # intent directly.  Never double-increment.
                    await state.increment_version()
                if migrated and (
                    state.status == TaskStatus.PAUSED
                    and active_restart_intent(state) is None
                ):
                    # Option 1 adopts an already-started dispatch by writing a
                    # consumed intent.  There is no consumer left to enter, so
                    # the reconnect must continue the ordinary checkpoint
                    # rather than hold on the legacy PAUSED status.
                    state.status = (
                        state.pre_pause_status
                        if state.pre_pause_status in WAITING_HITL_STATUSES
                        else TaskStatus.RUNNING
                    )
                    state.pre_pause_status = None
                if migrated:
                    await bindings._update_session_cache(session_id, state)
                    if await bindings.async_save_session(
                        session_id, state, force=True,
                    ) is not True:
                        raise OSError("legacy cold approval save refused")
            except BaseException as exc:
                transaction.rollback(exc)
                await bindings._update_session_cache(session_id, state)
                if isinstance(exc, Exception):
                    raise HTTPException(
                        503,
                        "Could not persist the adopted cold approval; the "
                        "session remains paused.",
                    ) from exc
                raise
            if migrated:
                await notify_reconnect(session_id)
                return APIResponse(
                    success=True,
                    message="Analysis resumed",
                    data=_versioned({
                        "needs_reconnect": True,
                        "status": state.status.value,
                        "resume_required": False,
                        "legacy_cold_approval_adopted": True,
                    }, state),
                )

    pending_foundation = getattr(state, "foundation_evidence_pending", None)
    if (
        state.status == TaskStatus.WAITING_INPUT
        and state.wait_input_reason is None
        and isinstance(pending_foundation, dict)
        and pending_foundation
    ):
        from backend.services.plan_scope import foundation_evidence_report

        report = foundation_evidence_report(state)
        gate, _context = _active_native_gate(state)
        if gate is None and report.get("decision_available"):
            transaction = StateTransaction(state)
            try:
                state.status = TaskStatus.RUNNING
                workflow = await _resume_workflow(
                    session_id, state,
                    signal_fn=lambda owner: owner.signal_continue(),
                )
            except BaseException as exc:
                if not durable_state_commit_confirmed(exc):
                    transaction.rollback(exc)
                raise
            if workflow is None:
                await notify_reconnect(session_id)
            return APIResponse(
                success=True,
                message="Resuming the Round 1 foundation decision",
                data=_versioned({
                    "needs_reconnect": workflow is None,
                    "status": state.status.value,
                    "resume_required": False,
                }, state),
            )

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
            data=_versioned(
                {"needs_reconnect": False, "status": state.status.value},
                state,
            ),
        )

    from backend.services.gate_receipts import answer_scope_matches, pending_answer
    gate, context = _active_native_gate(state)
    pending_plan = (
        gate in _PLAN_GATE_KINDS
        and answer_scope_matches(pending_answer(state, gate), state, gate, context)
        and state.current_plan is not None and str(state.current_plan.id) == context.get("plan_id")
    )
    resume_owner_request = bool(
        (pending_answer(state, gate) if gate else None) is not None
        or _resume_supplementary_request_id(body)
    )
    if state.status != TaskStatus.PAUSED and not resume_owner_request and (
        open_escalation(state) is not None
        or (_unresolved_nonlegacy_gate(state) and not pending_plan)
    ):
        return APIResponse(
            success=True,
            message="Answer the open decision before resuming.",
            data=_versioned({
                "needs_reconnect": session_id not in bindings.workflows,
                "needs_decision": True,
                "status": state.status.value,
            }, state),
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
            data=_versioned({
                "needs_reconnect": False, "recovery_blocked": True,
            }, state),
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
        await state.increment_version()
        await bindings._update_session_cache(session_id, state)
        await require_session_write(bindings.async_save_session(session_id, state, force=True))
        return APIResponse(
            success=True,
            message=(
                "This session cannot continue on the runtime it has. "
                f"{remedies}"
            ),
            data=_versioned({
                "needs_reconnect": False,
                "runtime_unavailable": True,
                "runtime_restore_status": state.runtime_restore_status,
                "runtime_restore_warning": state.runtime_restore_warning,
                "status": state.status.value,
            }, state),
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
                data=_versioned({
                    "status": state.status.value,
                    "needs_reconnect": False,
                    "cleanup_incomplete": True,
                }, state),
            )
        if state.original_max_rounds is not None:
            state.max_rounds = state.original_max_rounds
            state.original_max_rounds = None
        # Re-analysis is a new analysis and therefore a new report request.
        # Keeping the completed generation would make the next report start
        # replay "already published" and silently produce no report at all.
        reset_report_generation_for_new_analysis(state)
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
        await state.increment_version()
        await bindings._update_session_cache(session_id, state)
        # Forced for the same reason as POST /run: the cleared runtime block and
        # the recompute flag must survive a restart, and RUNNING does not bypass
        # the save throttle on its own.
        await require_session_write(bindings.async_save_session(session_id, state, force=True))
        return APIResponse(
            success=True,
            message="Re-analysis started",
            data=_versioned({"needs_reconnect": True}, state)
        )
    elif state.status in {TaskStatus.WAITING_INPUT, TaskStatus.WAITING_ANNOTATION} or (
        state.status == TaskStatus.WAITING_PLAN_REVIEW and pending_plan
    ) or (state.status == TaskStatus.RUNNING and _resume_supplementary_request_id(body)):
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
        supplementary_request_id = _resume_supplementary_request_id(body)
        if supplementary_request_id and gate:
            from backend.services.supplementary_authority import (
                supplementary_execution_authority,
            )

            verdict = supplementary_execution_authority(
                state, gate, context, supplementary_request_id,
            )
            if not verdict.accepted:
                # §3.7: only when *every* evidence path fails is the request
                # refused; the exact retirement, intent and round-2 match are
                # all consulted by the shared function.
                raise HTTPException(409, verdict.reason or "supplementary_not_authorized")
        semantic_wait = (
            state.restore_resume_kind == "semantic_gate"
            and state.restore_resume_gate in SEMANTIC_WAIT_GATES
        )
        has_presentation = context.get("presentation_revision") is not None
        if workflow and not (has_presentation or semantic_wait or pending):
            # §7.1.2: the old "no presentation identity, so Resume continues
            # the live workflow" branch is gone.  Resume never answers a gate:
            # without a durable receipt there is no owner to wake, and a bare
            # signal would be discarded by the published-presentation rule
            # anyway.  Report the decision the user must submit instead.
            return APIResponse(
                success=True,
                message="Waiting for the gate decision",
                data=_versioned({
                    "needs_reconnect": False,
                    "needs_decision": True,
                    "status": state.status.value,
                    "gate_protocol": state.public_gate_protocol(live=True),
                }, state),
            )

        if not workflow:
            if pending is None and not supplementary_request_id:
                if semantic_wait and not has_presentation and not automatic_resume:
                    # Restoring a snapshot can leave an exact waiting node without
                    # a published question. Reopen that node so the user can answer.
                    transaction = StateTransaction(state)
                    try:
                        _enter_gate_on_cold_resume(state)
                        state.status = TaskStatus.RUNNING
                        await state.increment_version()
                        await require_session_write(bindings.async_save_session(session_id, state, force=True))
                    except BaseException as exc:
                        if not durable_state_commit_confirmed(exc):
                            transaction.rollback(exc)
                            raise
                    await notify_reconnect(session_id)
                    return APIResponse(success=True, message="Reopening the restored question",
                                       data={"needs_reconnect": True, "needs_decision": True,
                                             "state_version": state.state_version, "status": state.status.value})
                # No durable owner to wake.  Resume never answers a gate that
                # has no receipt and never fabricates one; it reports the
                # current decision the user must submit (PLAN §6.3).
                return APIResponse(
                    success=True,
                    message="Waiting for the gate decision",
                    data=_versioned({
                        "needs_reconnect": False,
                        "needs_decision": True,
                        "status": state.status.value,
                        "gate_protocol": state.public_gate_protocol(live=_live_consumer(session_id)),
                    }, state),
                )
            if (
                automatic_resume
                and pending is not None
                and pending.get("resume_requested_at")
                and active_restart_intent(state) is None
            ):
                # A legacy archive used ``resume_requested_at`` as its
                # authority.  It is not authority any more: only the user's
                # explicit Resume writes the cold_gate_consumer intent.
                return APIResponse(
                    success=True,
                    message="Resume the session explicitly to apply this answer.",
                    data=_versioned({
                        "needs_reconnect": False,
                        "needs_decision": True,
                        "resume_required": True,
                        "status": state.status.value,
                        "answer_gate": gate,
                        "answer_state": "answer_received",
                    }, state),
                )
            transaction = StateTransaction(state)
            if pending:
                mark_pending_answer_resume(state, gate)
            _enter_gate_on_cold_resume(state)
            await _persist_cold_rebuild_and_reconnect(
                session_id, state, transaction=transaction,
                supplementary_request_id=supplementary_request_id or None,
            )
        elif pending:
            await _signal_pending_answer(workflow, gate, pending)
        elif supplementary_request_id:
            record = _find_supplementary_request(
                state, supplementary_request_id,
            )
            signal = getattr(
                workflow, "signal_supplementary_analysis", None,
            )
            if callable(signal):
                signal(
                    str((record or {}).get("request_text") or ""),
                    str((record or {}).get("target") or ""),
                    request_id=supplementary_request_id,
                )
            else:
                # No executable supplementary owner is live: hold rather than
                # pretending the request was consumed.
                return APIResponse(
                    success=True,
                    message="Waiting for the supplementary owner",
                    data=_versioned({
                        "needs_reconnect": False,
                        "needs_decision": True,
                        "status": state.status.value,
                        "supplementary_request_id": supplementary_request_id,
                    }, state),
                )
        return APIResponse(
            success=True,
            message=(
                "Answer received; continuing" if pending
                else "Supplementary request resumed" if supplementary_request_id
                else "Waiting for the gate decision"
            ),
            data=_versioned({
                "needs_reconnect": not bool(workflow),
                "status": state.status.value,
                "answer_state": (
                    "answer_received" if pending
                    else "supplementary_pending" if supplementary_request_id
                    else ""
                ),
                "answer_gate": gate if pending else None,
                "supplementary_request_id": supplementary_request_id or None,
                "needs_decision": not pending and not supplementary_request_id,
                "gate_protocol": (
                    state.public_gate_protocol(
                        live=_live_consumer(session_id),
                    )
                    if not pending and not supplementary_request_id else None
                ),
                "resume_required": False,
            }, state),
        )
    elif state.status == TaskStatus.WAITING_PLAN_REVIEW:
        # Plan review requires an explicit approve/skip/modify action via /plan-review.
        # Generic resume must not silently convert the gate into "skip".
        return APIResponse(
            success=True,
            message="Session is waiting for plan review. Submit /plan-review to approve, skip, or modify the plan.",
            data=_versioned({"needs_reconnect": False}, state),
        )
    elif state.status == TaskStatus.WAITING_SPECIES_INPUT:
        # Resume never answers the species gate.  Explicit submission/skip is
        # the species owner's route; a generic Resume only reports the current
        # decision (and never emits the old empty-input auto-skip).
        return APIResponse(
            success=True,
            message=(
                "Session is waiting for species input. Submit the species "
                "decision to continue."
            ),
            data=_versioned({
                "needs_reconnect": False,
                "needs_decision": True,
                "status": state.status.value,
                "gate_protocol": state.public_gate_protocol(live=_live_consumer(session_id)),
            }, state),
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
        if workflow is None and target == TaskStatus.WAITING_SPECIES_INPUT:
            from backend.services.restart_intent import species_resume_node

            if species_resume_node(state):
                target = TaskStatus.RUNNING
        gate, context = _active_native_gate(state)
        pending = pending_answer(state, gate) if gate else None
        receipt_valid = bool(
            gate and answer_scope_matches(pending, state, gate, context)
        )
        if workflow is None and receipt_valid:
            # Cold session with a durable receipt: explicit Resume grants that
            # exact consumer and reconnects.  Nothing is answered here and the
            # socket only closes after the cold_gate_consumer intent is saved.
            return await _commit_cold_gate_consumer_resume(
                session_id, state, gate, context, pending,
            )
        if workflow is None:
            supplementary_owner = _pending_supplementary_owner(
                state, gate, context,
            )
            if supplementary_owner:
                # A retired supplementary request keeps execution authority.
                # Explicit Resume targets exactly that owner; it does not
                # reinterpret the request or run a generic resume.
                return await _commit_cold_gate_consumer_resume(
                    session_id, state, gate, context, pending,
                    supplementary_request_id=supplementary_owner,
                )
        committed = await _commit_pause_exit(
            session_id, state, target, workflow,
        )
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
            committed_status = (
                committed.get("status") if committed else state.status.value
            )
            if committed_status in {
                status.value for status in WAITING_HITL_STATUSES
            }:
                message = (
                    "Analysis resumed; awaiting explicit user input via the "
                    "appropriate gate endpoint"
                )
            else:
                message = "Analysis resumed"
            return APIResponse(
                success=True,
                message=message,
                data=_versioned({
                    "needs_reconnect": False,
                }, state, status=committed_status,
                version=(committed or {}).get("state_version")),
            )
        return APIResponse(
            success=True,
            message="Analysis resumed",
            data=_versioned(
                {"needs_reconnect": True},
                state,
                status=(
                    (committed or {}).get("status")
                    or state.status.value
                ),
                version=(committed or {}).get("state_version"),
            )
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
        await state.increment_version()
        await bindings._update_session_cache(session_id, state)
        await bindings.async_save_session(
            session_id, state, force=bool((state.sandbox_state or {}).get("node_retry")),
        )
        return APIResponse(
            success=True,
            message="Resuming analysis",
            data=_versioned({"needs_reconnect": True}, state)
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


def _cancel_stopped_tasks(session_id: str) -> None:
    from backend.services.workflow_runner import _report_tasks

    for registry in (_run_tasks, _report_tasks):
        task = registry.get(session_id)
        if task is not None and not task.done():
            task.cancel()
    # Owners may need this session lock to finish. Leave the join to their runner.


async def _stop_analysis_locked(session_id: str, user_id: str, req: StopAnalysisRequest):
    state = await bindings.require_session_ownership(session_id=session_id, user_id=user_id)
    if state.status == TaskStatus.PAUSED:
        technical = active_restart_intent(state) is not None or intent_is_suspended(state)
        if technical:
            return await _terminate_analysis(
                session_id, state, message="Analysis stopped", notify=False,
                summarize=req.action != "immediate",
            )
        # Preserve the historical withdrawal of open questions from a user pause.
        return await _terminate_analysis(
            session_id, state, message="Analysis is already paused", notify=False,
            already_paused=True,
        )
    if state.status not in ({TaskStatus.RUNNING, TaskStatus.GENERATING_REPORT} | WAITING_HITL_STATUSES):
        return APIResponse(success=True, message=f"Analysis is {state.status.value}",
                           data=_versioned({"status": state.status.value}, state))
    if req.action == "immediate":
        return await _terminate_analysis(
            session_id, state, message="Analysis stopped",
            notify=state.status != TaskStatus.GENERATING_REPORT,
        )
    if state.status == TaskStatus.GENERATING_REPORT:
        return APIResponse(success=True, message="Report generation already in progress",
                           data=_versioned({"status": state.status.value}, state))

    transaction = StateTransaction(state)
    withdraw_escalations(state, reason="stop")
    try:
        return await _summarize_stop(session_id, state)
    except BaseException as exc:
        if durable_state_commit_confirmed(exc):
            raise
        transaction.rollback(exc)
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


async def _terminate_analysis(
    session_id, state, *, message: str, notify: bool, summarize=False, already_paused=False,
):
    from backend.services.execution_cycles import record_stop_audit, record_user_stop, record_user_summary_request
    from backend.services.gate_receipts import withdraw_pending_answers
    from backend.services.report.output_generation import report_already_published, report_publication_owner
    from backend.services.report.paths import resolve_report_output_dir
    from backend.services.restart_intent import publish_report_generation, restart_intent_of, settle_partial_report_receipt

    intent = restart_intent_of(state)
    owner = report_publication_owner(state)
    published = False
    if owner:
        branch = owner["lineage_id"]
        root = resolve_report_output_dir(session_id, None if branch == "main" else branch)
        published = await asyncio.to_thread(report_already_published, state, root)

    transaction = StateTransaction(state)
    cancellation = None
    try:
        if published:
            state.status = TaskStatus.COMPLETED
            publish_report_generation(state)
            state.consume_final_report_request()
            message = "Report already published"
        else:
            was_generating = state.status == TaskStatus.GENERATING_REPORT
            rows = withdraw_escalations(state, reason="stop")
            answers = withdraw_pending_answers(state, reason="stop")
            revoked = revoke_restart_intent(state, reason="stop_and_summarize" if summarize else "stop")
            if already_paused and not (revoked or rows or answers):
                return APIResponse(success=True, message=message, data=_versioned({}, state))
            if revoked:
                record_user_stop(state)
            state.consume_final_report_request()
            state.status = TaskStatus.PAUSED
            if revoked:
                state.pre_pause_status = None
            record = state.report_generation
            if was_generating and (not record or record.get("id") != state.report_generation_id
                                   or record.get("status") != "running"):
                # Stop can arrive before the report worker registers its generation.
                begin_report_generation(state, source="report_start", generation_id=(
                    owner["decision_id"] if owner and "decision_id" in owner else uuid4().hex
                ))
                record = state.report_generation
            if record and record.get("id") == state.report_generation_id and record.get("status") == "running":
                record["status"] = "cancelled"
                settle_partial_report_receipt(state, record)
            if summarize:
                record_user_summary_request(state, reason="User requested a stop and summary.")
                await arm_restart_intent(state, "cold_report", decision_id=uuid4().hex,
                                         source="stop_and_summarize")
                message = "Generating report..."
        record_stop_audit(state, {
            "action": "stop_and_summarize" if summarize else "stop",
            "intent_id": intent.id if intent else None,
            "published_output_wins": published,
        })
        if not summarize:
            await state.increment_version()
        await bindings._update_session_cache(session_id, state)
        if await bindings.async_save_session(session_id, state, force=True) is not True:
            raise RuntimeError("Could not persist the stopped analysis; the task was not cancelled")
    except BaseException as exc:
        if not durable_state_commit_confirmed(exc):
            transaction.rollback(exc)
            await bindings._update_session_cache(session_id, state)
            try:
                await require_session_write(bindings.async_save_session(session_id, state, force=True))
            except Exception:
                logger.warning("[%s] Could not persist the rolled-back Stop", session_id, exc_info=True)
            raise
        cancellation = exc

    if not published:
        _cancel_stopped_tasks(session_id)
    if summarize:
        await notify_reconnect(session_id)
    if notify:
        await send_analysis_json(session_id, {"type": "status", "agent": None,
            "content": "Analysis terminated. State saved.", "timestamp": datetime.now().isoformat()})
    if cancellation is not None:
        raise cancellation
    return APIResponse(success=True, message=message,
                       data=_versioned({"needs_reconnect": True} if summarize else {}, state))


async def _summarize_species(session_id, state):
    info = dict(state.species_input_info or {})
    prompt_id = info.get("prompt_id")
    request_id = f"stop_and_summarize:{prompt_id}" if prompt_id else None
    if prompt_id:
        info.update(answered=True, answer_action="skip", answer_input="", client_request_id=request_id,
                    stop_and_summarize=True)
        from backend.services.execution_cycles import record_stop_audit
        record_stop_audit(state, {"action": "stop_and_summarize", "gate": "species_input",
                                  "prompt_id": prompt_id, "decision": "skip"})
        state.species_input_info = info
    state.wait_input_reason = None
    if state.original_max_rounds is None:
        state.original_max_rounds = state.max_rounds
    state.max_rounds = state.current_round
    await arm_restart_intent(state, "cold_report", decision_id=uuid4().hex,
                             source="species_stop_and_summarize")
    cancellation = None
    await bindings._update_session_cache(session_id, state)
    try:
        await require_session_write(bindings.async_save_session(session_id, state, force=True))
    except BaseException as exc:
        if not durable_state_commit_confirmed(exc):
            raise
        cancellation = exc

    workflow = bindings.workflows.get(session_id)
    delivered = False
    if workflow is not None:
        try:
            delivered = workflow.signal_species_input(
                "", action="skip", prompt_id=prompt_id, client_request_id=request_id,
            )
        except Exception:
            logger.warning("[%s] Species skip saved, but its wake-up failed", session_id, exc_info=True)
    if not delivered:
        # The original wait cannot consume the signal. The persisted summary
        # owns the next attach, including when the signal was lost in a crash.
        _cancel_stopped_tasks(session_id)
        try:
            await notify_reconnect(session_id)
        except BaseException as exc:
            from backend.services.state_transaction import mark_state_commit_confirmed
            mark_state_commit_confirmed(exc)
            raise
    if cancellation is not None:
        raise cancellation
    return APIResponse(success=True, message="Skipping species input, generating report...",
                       data=_versioned({"needs_reconnect": not delivered}, state))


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
                return await _summarize_species(session_id, state)
            # LLM-failure OR disabled-agent gate — both wait on
            # _llm_failure_events[node] and are released by
            # signal_llm_failure_action. Using signal_continue here would
            # leave the gate blocked forever (deadlock).
            if state.original_max_rounds is None:
                state.original_max_rounds = state.max_rounds
            state.max_rounds = state.current_round
            state.status = TaskStatus.RUNNING
            await state.increment_version()
            await _resume_workflow(session_id, state,
                signal_fn=lambda w, nn=node_name, g=generation: w.signal_llm_failure_action(nn, "skip", g))
            return APIResponse(
                success=True,
                message="Skipping blocked step, generating report...",
                data=_versioned({"status": state.status.value}, state),
            )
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
            await state.increment_version()
            await _resume_workflow(session_id, state,
                signal_fn=lambda w: w.signal_continue())
            return APIResponse(
                success=True, message="Generating report...",
                data=_versioned({"status": state.status.value}, state),
            )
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
        await state.increment_version()
        await _resume_workflow(session_id, state,
            signal_fn=lambda w: w.signal_annotation_confirmed())
        return APIResponse(
            success=True, message="Generating report...",
            data=_versioned({"status": state.status.value}, state),
        )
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
        await state.increment_version()
        await _resume_workflow(session_id, state,
            signal_fn=lambda w: w.signal_plan_review("summarize"))
        return APIResponse(
            success=True, message="Generating report...",
            data=_versioned({"status": state.status.value}, state),
        )
    elif state.status == TaskStatus.WAITING_SPECIES_INPUT:
        return await _summarize_species(session_id, state)
    else:
        # RUNNING - mid-agent execution: cancel task, start report generation
        state.status = TaskStatus.GENERATING_REPORT
        await state.increment_version()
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
        return APIResponse(
            success=True, message="Generating report...",
            data=_versioned({"status": state.status.value}, state),
        )
