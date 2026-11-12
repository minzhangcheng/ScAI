"""Interaction routes: human-input, confirm-annotations, supplementary-analysis, choose-direction, request-input.

Extracted from backend/main.py to decouple human-in-the-loop route handlers.
"""
import json
import logging
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Request

from backend.constants import PI_DECIDE_SIGNAL
from backend.models.api_requests import (
    HumanInputRequest, AnnotationConfirmation, SupplementaryAnalysisRequest,
    DirectionChoice, PlanReviewRequest, SpeciesInputRequest,
)
from backend.models.schemas import AnalysisPhase, APIResponse, TaskStatus
from backend.services.session_store import (
    async_save_session, ensure_session_loaded,
    update_session_cache as _update_session_cache,
    pause_and_restart_ws as _pause_and_restart_ws_impl,
)
from backend.state import (
    state_lock as _state_lock,
    workflows,
    get_session_lock,
)
from backend.utils.auth import require_session_ownership
from backend.utils.files import validate_session_id
from backend.utils.websocket_delivery import (
    close_analysis_websocket,
    send_analysis_json,
)
from backend.routes._helpers import (
    mark_gate_action_received,
    send_gate_action_received,
)
from backend.services.interaction_record_capture import (
    get_or_open_direction_record, map_selections,
    populate_direction_record_from_state, resolve_integration_gate,
)
from backend.services.gate_decisions import (
    apply_annotation_confirmation,
    begin_gate_context,
    copy_restored_gate_snapshot,
    ensure_gate_context,
    gate_context,
    gate_decision_id,
    mark_gate_context,
    record_gate_decision,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/session", tags=["interaction"])

_UNSAFE_PATTERN = re.compile(r'[{}\[\]\\;`$]|__\w+__|import\s|exec\s*\(|eval\s*\(')


async def _pause_and_restart_ws(session_id: str, state):
    await _pause_and_restart_ws_impl(session_id, state)


@router.post("/{session_id}/human-input")
async def send_human_input(session_id: str, request: Request, body: HumanInputRequest):
    """Send human input/intervention to the analysis"""
    user_id = getattr(request.state, "user_id", "")
    # P1-9: serialize read-modify-save with concurrent mutators on this session.
    sess_lock = get_session_lock(session_id)
    async with sess_lock:
        state = await require_session_ownership(session_id=session_id, user_id=user_id)

        # The snapshot-failure gate parks the session on WAITING_INPUT — the
        # same status the round-completion gate uses — and `signal_continue()`
        # below releases exactly the event `_wait_for_user_input` waits on. So
        # without this check the one endpoint whose purpose is to release the
        # round gate would also release a fail-closed snapshot gate and let the
        # graph advance into the next round while `snapshot_failure` is still
        # armed. Every other forward-motion endpoint (run, resume,
        # stop-and-summarize, choose-direction) already refuses here; only the
        # producer-aware retry/skip/terminate handlers may clear the gate.

        state.pending_human_input = body.message
        state.pending_uploaded_files = [f.model_dump() for f in body.uploaded_files]
        state.human_input_requested = False

        if body.clear_queue and state.directions_queue:
            cleared_count = len(state.directions_queue)
            state.directions_queue = []
            state.max_rounds = state.current_round + 1
            logger.info(f"[{session_id}] Direction queue cleared ({cleared_count} directions removed) by user")

        state.human_messages.append({
            "timestamp": datetime.now().isoformat(),
            "message": body.message,
            "target_agent": body.target_agent,
            "uploaded_files": [f.model_dump() for f in body.uploaded_files]
        })

        await send_analysis_json(session_id, {
                    "type": "human_input_received",
                    "content": {
                        "message": body.message,
                        "uploaded_files": [f.model_dump() for f in body.uploaded_files]
                    },
                    "target_agent": body.target_agent,
                    "timestamp": datetime.now().isoformat()
        })

        continuation_started = False
        async with _state_lock:
            workflow = workflows.get(session_id)
        if workflow and state.status == TaskStatus.WAITING_INPUT:
            await mark_gate_action_received(state)
            await send_gate_action_received(
                session_id, state, "human_input_received",
            )
            workflow.signal_continue()
            continuation_started = True
            logger.info(f"[{session_id}] Human input received, signalling workflow to continue")

    return APIResponse(
        success=True,
        message="Human input received",
        data={
            "target_agent": body.target_agent,
            "files_count": len(body.uploaded_files),
            "continuation_started": continuation_started,
        }
    )


@router.get("/{session_id}/human-input")
async def get_human_input_status(session_id: str, request: Request):
    """Check if system is waiting for human input"""
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)

    return {
        "waiting_for_input": state.human_input_requested,
        "pending_input": state.pending_human_input,
        "history": state.human_messages[-10:]
    }


@router.post("/{session_id}/confirm-annotations")
async def confirm_annotations(session_id: str, request: Request, body: AnnotationConfirmation):
    """User confirms or modifies cell type annotations during exploration phase"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    # P1-9: serialize read-modify-save with concurrent mutators on this session.
    sess_lock = get_session_lock(session_id)
    async with sess_lock:
        state = await require_session_ownership(session_id=session_id, user_id=user_id)

        if state.status != TaskStatus.WAITING_ANNOTATION:
            raise HTTPException(status_code=400, detail="Session is not waiting for annotation confirmation")

        if state.annotation_state:
            prepared_overrides = []
            for ua in body.annotations:
                cluster_id = ua.get("cluster_id", "")
                entry = {"cluster_id": cluster_id}
                matched = any(
                    ca.cluster_id == cluster_id
                    for ca in state.annotation_state.cluster_annotations
                )
                # The old route only read/sanitized an override after matching
                # the raw cluster id; unmatched entries were ignored untouched.
                if matched and ua.get("user_override"):
                    override = ua["user_override"].strip()
                    entry["user_override"] = _UNSAFE_PATTERN.sub('', override)[:200]
                prepared_overrides.append(entry)
            copy_restored_gate_snapshot(state, "annotation")
            apply_annotation_confirmation(
                state,
                prepared_overrides,
                actor="user",
                decision_id=gate_decision_id(state, "annotation", "user"),
            )

        async with _state_lock:
            workflow = workflows.get(session_id)
        if not workflow:
            from backend.constants import GATE_ANNOTATION_CONFIRMATION
            from backend.workflow.restore_targets import (
                prepare_restored_semantic_action,
            )

            prepare_restored_semantic_action(
                state,
                expected_gate=GATE_ANNOTATION_CONFIRMATION,
            )
        else:
            await mark_gate_action_received(state)

        await _update_session_cache(session_id, state)
        await async_save_session(session_id, state)

        if workflow:
            await send_gate_action_received(
                session_id, state, "annotation_confirmation_received",
            )
            workflow.signal_annotation_confirmed()
        else:
            await _pause_and_restart_ws(session_id, state)

    return APIResponse(
        success=True,
        message="Annotations confirmed"
    )


@router.post("/{session_id}/supplementary-analysis")
async def request_supplementary_analysis(
    session_id: str, request: Request, body: SupplementaryAnalysisRequest
):
    """User requests additional analysis at a HITL point before finalizing their decision."""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    # P1-9: serialize with other mutators on this session.
    sess_lock = get_session_lock(session_id)
    async with sess_lock:
        state = await require_session_ownership(session_id=session_id, user_id=user_id)

        # `signal_supplementary_analysis` sets `_continue_event` for both the
        # "direction" and "round" targets — the same event `/human-input`
        # releases and the same one `_wait_for_user_input` blocks on. Releasing
        # it here does not cross the round boundary (the wait loop re-parks),
        # but it does run a full PI-planned supplementary analysis: agent turns,
        # kernel steps, workspace and AnnData mutation, all past a point the
        # design guarantees is snapshotted and while `snapshot_failure` is still
        # armed. A later successful retry would then capture that work under the
        # label of the boundary it was supposed to precede. Checked before the
        # target/status branches below because "round" has no status guard at
        # all and would otherwise reach the signal from any status.

        if body.target == "annotation" and state.status != TaskStatus.WAITING_ANNOTATION:
            raise HTTPException(status_code=400, detail="Session is not at annotation confirmation point")
        if body.target == "direction" and state.status != TaskStatus.WAITING_INPUT:
            raise HTTPException(status_code=400, detail="Session is not at direction selection point")
        if body.target == "round" and state.status != TaskStatus.WAITING_INPUT:
            raise HTTPException(status_code=400, detail="Session is not at round decision point")

        async with _state_lock:
            workflow = workflows.get(session_id)
        if not workflow:
            raise HTTPException(status_code=400, detail="No active workflow for this session")

        request_id = f"supp_{uuid.uuid4().hex[:12]}"
        request_scope_id = f"supp_scope_{uuid.uuid4().hex[:12]}"
        sandbox_state = dict(getattr(state, "sandbox_state", None) or {})
        request_map = dict(sandbox_state.get("supplementary_requests_v1") or {})
        request_map[request_id] = {
            "request_id": request_id,
            "request_text": str(body.request_text or "")[:2000],
            "target": str(body.target or ""),
            "round_number": int(getattr(state, "current_round", 0) or 0),
            "request_scope_id": request_scope_id,
            "status": "queued",
            "adata_source": None,
            "source_selection_signature": None,
            "adata_source_preparation_id": None,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "error_summary": None,
        }
        sandbox_state["supplementary_requests_v1"] = request_map
        state.sandbox_state = sandbox_state
        await async_save_session(session_id, state, force=True)

        workflow.signal_supplementary_analysis(
            request_id, body.target, request_id=request_id,
        )

    return APIResponse(
        success=True,
        message="Supplementary analysis started"
    )


@router.post("/{session_id}/choose-direction")
async def choose_direction(session_id: str, request: Request, body: DirectionChoice):
    """User chooses research direction(s) for innovation phase after exploration report"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    # P1-9: serialize read-modify-save with concurrent mutators on this session.
    sess_lock = get_session_lock(session_id)
    async with sess_lock:
        return await _choose_direction_locked(session_id, user_id, body)


async def _choose_direction_locked(session_id: str, user_id: str, body: DirectionChoice):
    state = await require_session_ownership(session_id=session_id, user_id=user_id)

    if state.status != TaskStatus.WAITING_INPUT:
        raise HTTPException(status_code=400, detail="Session is not waiting for input")
    post_exploration_phase_drift = (
        state.current_round == 1
        and state.analysis_phase == AnalysisPhase.EXPLORATION
        and state.exploration_report is not None
        and not state.user_chosen_direction
        and not state.user_chosen_directions
    )
    if post_exploration_phase_drift:
        logger.warning(
            "[%s] Repairing post-exploration direction gate phase drift "
            "(EXPLORATION -> INNOVATION)",
            session_id,
        )
        state.analysis_phase = AnalysisPhase.INNOVATION
    exploration_gate = (
        state.current_round == 1
        and state.analysis_phase == AnalysisPhase.INNOVATION
        and not state.user_chosen_direction
    )
    integration_gate = (state.analysis_phase == AnalysisPhase.INTEGRATION)
    if not (exploration_gate or integration_gate):
        raise HTTPException(
            status_code=400,
            detail=("This endpoint is only valid at a direction selection gate "
                    "(post-exploration or integration). For mid-analysis input use "
                    "/supplementary-analysis or /human-input."),
        )
    if integration_gate and (body.direction and not body.directions):
        # Single direction string not allowed at integration gate;
        # use directions list, let_pi_decide, or /finalize-from-integration.
        raise HTTPException(
            status_code=400,
            detail="At the integration gate, select explicit new directions (list) or let PI decide.",
        )

    has_direction_choice = bool(body.let_pi_decide or body.direction or body.directions)
    if not has_direction_choice:
        raise HTTPException(
            status_code=400,
            detail="No direction provided: specify direction, directions list, or let_pi_decide",
        )

    if integration_gate:
        if body.let_pi_decide:
            rec = resolve_integration_gate(state, event_type="open", clear_gate=False)
        else:
            rec = resolve_integration_gate(state, event_type="select")
    else:
        rec = get_or_open_direction_record(
            state, round_number=state.current_round, phase="exploration",
        )
        populate_direction_record_from_state(state, rec, "select")
    if body.let_pi_decide:
        rec.let_pi_decide = True
        rec.event_type = "open"
    elif body.directions:
        rec.selections = map_selections(list(body.directions), rec.candidates)
        rec.event_type = "select"
    elif body.direction:
        rec.selections = map_selections(
            [{"direction": body.direction, "notes": ""}], rec.candidates)
        rec.event_type = "select"

    if body.let_pi_decide:
        state.user_chosen_direction = PI_DECIDE_SIGNAL
        state.pending_human_input = PI_DECIDE_SIGNAL
        if integration_gate:
            state.analysis_phase = AnalysisPhase.INNOVATION
    elif body.directions and len(body.directions) > 0:
        if integration_gate:
            state.user_chosen_directions = (state.user_chosen_directions or []) + list(body.directions)
            state.analysis_phase = AnalysisPhase.INNOVATION
            state.max_rounds = state.current_round + len(body.directions)
        else:
            state.user_chosen_directions = list(body.directions)
            state.max_rounds = len(body.directions) + 1
        state.directions_queue = [d.copy() for d in body.directions]
        state.active_direction_batch = [d.copy() for d in body.directions]
        state.pending_integration = False
        state.user_chosen_direction = None
        state.pending_human_input = json.dumps(
            [d.get("direction", "") for d in body.directions], ensure_ascii=False
        )
        logger.info(f"[{session_id}] Multi-direction mode: {len(body.directions)} directions, max_rounds={state.max_rounds}")
    elif body.direction:
        state.user_chosen_directions = [{"direction": body.direction, "notes": ""}]
        state.directions_queue = [{"direction": body.direction, "notes": ""}]
        state.active_direction_batch = [{"direction": body.direction, "notes": ""}]
        state.pending_integration = False
        state.max_rounds = 2
        state.user_chosen_direction = body.direction
        state.pending_human_input = body.direction

    gate_kind = "integration" if integration_gate else "direction"
    ensure_gate_context(
        state,
        gate_kind,
        round_number=rec.round_number,
        stage=rec.phase,
    )
    copy_restored_gate_snapshot(state, gate_kind)
    if body.let_pi_decide:
        mark_gate_context(
            state, gate_kind, delegated_by="user",
            presentation_resolved=True,
        )
    else:
        decision_id = rec.decision_id or uuid.uuid4().hex
        record = record_gate_decision(
            state,
            gate=gate_kind,
            actor="user",
            action={
                "selections": [
                    selection.model_dump(mode="json")
                    for selection in rec.selections
                ],
            },
            round_number=rec.round_number,
            stage=rec.phase,
            decision_id=decision_id,
        )
        rec.decision_id = record.id
        mark_gate_context(
            state, gate_kind, terminal_recorded=True,
            presentation_resolved=True,
        )

    async with _state_lock:
        workflow = workflows.get(session_id)
    if not workflow:
        from backend.constants import (
            GATE_DIRECTION_SELECTION,
            GATE_INTEGRATION_SELECTION,
        )
        from backend.workflow.restore_targets import (
            prepare_restored_semantic_action,
        )

        expected_gate = (
            GATE_INTEGRATION_SELECTION
            if integration_gate
            else GATE_DIRECTION_SELECTION
        )
        prepare_restored_semantic_action(
            state,
            expected_gate=expected_gate,
        )
    else:
        # The workflow may still be copying a large decision snapshot before
        # it reaches `_wait_for_user_input` and consumes this signal.  The
        # direction is already validated and owned by this route, so keeping
        # the authoritative status at WAITING_INPUT during that copy invites a
        # duplicate submission and makes the UI look unresponsive.
        await mark_gate_action_received(state)

    await _update_session_cache(session_id, state)
    await async_save_session(session_id, state)

    if workflow:
        await send_gate_action_received(session_id, state, "direction_selected")
        workflow.signal_continue()
    else:
        await _pause_and_restart_ws(session_id, state)

    direction_count = len(body.directions) if body.directions else (1 if body.direction else 0)
    return APIResponse(
        success=True,
        message=f"Direction selected: {'PI decides' if body.let_pi_decide else f'{direction_count} direction(s)'}"
    )


@router.post("/{session_id}/finalize-from-integration")
async def finalize_from_integration(session_id: str, request: Request):
    """User stops the integration loop and proceeds to the final report."""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        if not (state.analysis_phase == AnalysisPhase.INTEGRATION
                and state.status == TaskStatus.WAITING_INPUT):
            raise HTTPException(
                status_code=400,
                detail="finalize-from-integration is only valid at the integration gate.",
            )
        # A required-snapshot failure at the integration gate leaves both
        # conditions above intact — the gate parks on WAITING_INPUT and never
        # touches `analysis_phase` — so the guard above cannot see it. Without
        # this check `signal_continue()` below releases the same
        # `_continue_event` `/human-input` was blocked from touching, the
        # integration gate consumes `final_report_requested`, and the graph runs
        # to a COMPLETED final report with the gate still armed. Nothing between
        # here and `generate_final_report` rechecks it, so this endpoint is the
        # only place the fail-closed contract can still hold.
        state.final_report_requested = True
        rec = resolve_integration_gate(state, event_type="finalize")
        ensure_gate_context(
            state,
            "integration",
            round_number=rec.round_number,
            stage=rec.phase,
        )
        copy_restored_gate_snapshot(state, "integration")
        decision_id = rec.decision_id or uuid.uuid4().hex
        record = record_gate_decision(
            state,
            gate="integration",
            actor="user",
            action={"action": "finalize"},
            round_number=rec.round_number,
            stage=rec.phase,
            decision_id=decision_id,
        )
        rec.decision_id = record.id
        mark_gate_context(
            state, "integration", terminal_recorded=True,
            presentation_resolved=True,
        )
        async with _state_lock:
            workflow = workflows.get(session_id)
        if workflow:
            await mark_gate_action_received(state)
        await _update_session_cache(session_id, state)
        await async_save_session(session_id, state)
        if workflow:
            await send_gate_action_received(
                session_id, state, "integration_finalize_received",
            )
            workflow.signal_continue()
        else:
            # No active workflow — set GENERATING_REPORT so the WS reconnect
            # path detects the finalize request via needs_report_only and
            # runs generate_report directly. Do NOT pause-and-restart
            # (that sets status=PAUSED, which prevents final_report_requested
            # from being consumed by the integration-gate wait logic).
            state.status = TaskStatus.GENERATING_REPORT
            await _update_session_cache(session_id, state)
            await async_save_session(session_id, state)
            # Close any existing WS so the frontend reconnects and triggers
            # the report-only path.
            await close_analysis_websocket(session_id, code=4000)
        return APIResponse(success=True, message="Finalizing: proceeding to the final report")


@router.post("/{session_id}/request-input")
async def request_human_input(session_id: str, request: Request):
    """Request human input (called by workflow when needing guidance)"""
    user_id = getattr(request.state, "user_id", "")
    # P1-9: serialize the flag flip with other mutators.
    sess_lock = get_session_lock(session_id)
    async with sess_lock:
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        state.human_input_requested = True

    await send_analysis_json(session_id, {
                "type": "human_input_requested",
                "content": "System is requesting human guidance",
                "timestamp": datetime.now().isoformat()
    })

    return APIResponse(success=True, message="Human input requested")


@router.post("/{session_id}/plan-review")
async def submit_plan_review(session_id: str, request: Request, body: PlanReviewRequest):
    """Submit user's review decision for an analysis plan."""
    user_id = getattr(request.state, "user_id", "")
    # P1-9: serialize plan-state mutation with other mutators on this session.
    sess_lock = get_session_lock(session_id)
    async with sess_lock:
        state = await require_session_ownership(session_id=session_id, user_id=user_id)

        action = body.action
        user_input = _UNSAFE_PATTERN.sub('', body.user_input) if body.user_input else ""

        if state.status != TaskStatus.WAITING_PLAN_REVIEW:
            raise HTTPException(
                status_code=409,
                detail="Session is not waiting for plan review",
            )

        async with _state_lock:
            workflow = workflows.get(session_id)
        if not workflow:
            if state.status == TaskStatus.WAITING_PLAN_REVIEW:
                if action == "modify":
                    raise HTTPException(
                        status_code=409,
                        detail="Cannot modify plan without an active workflow. Resume the session first.",
                    )
                if action in ("approve", "skip"):
                    if state.current_plan is None:
                        raise HTTPException(
                            status_code=404,
                            detail="No plan available to approve. Resume the session first.",
                        )
                    state.current_plan.status = "approved"
                    state.current_plan.approved_at = datetime.now()
                context = gate_context(state, "plan_review")
                if not context:
                    begin_gate_context(
                        state,
                        "plan_review",
                        round_number=state.current_round,
                        stage="",
                    )
                    context = gate_context(state, "plan_review")
                record_gate_decision(
                    state,
                    gate="plan_review",
                    actor="user",
                    action={"action": action},
                    round_number=context.get(
                        "round_number", state.current_round,
                    ),
                    stage=str(context.get("stage") or ""),
                    decision_id=gate_decision_id(
                        state, "plan_review", "terminal",
                    ),
                )
                mark_gate_context(
                    state, "plan_review", terminal_recorded=True,
                    presentation_resolved=True,
                )
                await async_save_session(session_id, state)
                await _pause_and_restart_ws(session_id, state)
                return APIResponse(success=True, message="Plan review recorded, restarting")
            raise HTTPException(status_code=404, detail="Session not found")

        accepted = workflow.signal_plan_review(action, user_input)
        if accepted is False:
            raise HTTPException(
                status_code=409,
                detail="A plan review action has already been accepted",
            )
        await mark_gate_action_received(state)
        await send_gate_action_received(
            session_id, state, "plan_review_received",
        )
    return APIResponse(success=True, message=f"Plan review action '{action}' received")


@router.post("/{session_id}/species-input")
async def species_input(session_id: str, request: Request, body: SpeciesInputRequest):
    """User submits species-related input (inference or gene validation)."""
    user_id = getattr(request.state, "user_id", "")
    sess_lock = get_session_lock(session_id)
    async with sess_lock:
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        if state.status != TaskStatus.WAITING_SPECIES_INPUT:
            raise HTTPException(status_code=400, detail="Session is not waiting for species input")

        async with _state_lock:
            workflow = workflows.get(session_id)
        if not workflow:
            raise HTTPException(status_code=404, detail="No active workflow")

        accepted = workflow.signal_species_input(body.input)
        if accepted is False:
            raise HTTPException(
                status_code=409,
                detail="Species input has already been accepted",
            )
        await mark_gate_action_received(state)
        await send_gate_action_received(
            session_id, state, "species_input_received",
        )
    return APIResponse(success=True, message="Species input received")
