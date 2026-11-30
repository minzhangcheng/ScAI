"""Cold-side preparation of a stopped native gate presentation.

The workflow owns publication while it is running.  After a restart the same
presentation must be republished with a new identity before it can be answered;
this service is the single owner of that decision and stays free of HTTP and
persistence concerns so every gate can reuse it.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

from backend.models.schemas import TaskStatus
from backend.services.escalations import escalation_for_gate
from backend.services.gate_decisions import (
    CLOCK_SKEW_TOLERANCE_SECONDS,
    begin_gate_context,
    effective_gate_mode,
    gate_presentation_deadline,
    gate_presentation_remaining,
    ensure_gate_context,
    gate_context,
    active_gate_context,
    gate_kind_for_wait_gate,
    prepare_gate_presentation,
)


WAIT_STATUS_BY_GATE = {
    "plan_review": TaskStatus.WAITING_PLAN_REVIEW,
    "plan_revision": TaskStatus.WAITING_PLAN_REVIEW,
    "annotation": TaskStatus.WAITING_ANNOTATION,
    "direction": TaskStatus.WAITING_INPUT,
    "round_acceptance": TaskStatus.WAITING_INPUT,
    "integration": TaskStatus.WAITING_INPUT,
}


def unpublished_final_round_gate(state: Any) -> Optional[str]:
    """Recover the owed native wait from a retained final round before presentation."""
    if (state.status != TaskStatus.WAITING_INPUT or state.wait_input_reason
            or state.current_round <= 0 or state.current_round < state.max_rounds
            or state.final_report_requested or state.restore_start_intent
            or any(row.status == "open" for row in state.escalations)):
        return None
    from backend.services.lineage_visibility import current_lineage_id
    from backend.services.round_snapshots.gates import round_boundary_gate

    if not any(row.round_number == state.current_round and row.lineage_id == current_lineage_id(state)
               for row in state.round_results):
        return None
    gate, active = active_gate_context(state)
    if gate in {"direction", "integration", "round_acceptance"} and active.get("round_number") == state.current_round:
        if active.get("presentation_revision") or active.get("terminal_recorded") or active.get("stop_recorded"):
            return None
        return gate
    expected = gate_kind_for_wait_gate(round_boundary_gate(state, state.restore_resume_workflow_state))
    previous = gate_context(state, expected)
    if previous.get("round_number") == state.current_round:
        return None
    return expected


def _open_nonlegacy_row(state: Any, gate: str):
    context = gate_context(state, gate)
    if not context or effective_gate_mode(state, gate) == "legacy":
        return None
    return escalation_for_gate(state, gate, context.get("instance_id"))


def plan_question_trigger(row) -> Optional[Dict[str, str]]:
    if not row.hard_trigger and row.category not in ("hard", "authority"):
        return None
    summary = row.result_summary or {}
    return {
        "code": str(row.hard_trigger or row.category),
        "detail": str(summary.get("trigger_detail") or "")[:1800],
    }


def plan_gate_presentation_spec(
    state: Any, gate: str,
) -> Tuple[int, bool, str, Optional[Dict[str, Any]], str, Optional[int]]:
    """Rebuild the wait facts a reloaded plan gate must keep."""
    plan = getattr(state, "current_plan", None)
    plan_id = str(getattr(plan, "id", "") or "")
    row = _open_nonlegacy_row(state, gate)
    if row is not None:
        trigger = plan_question_trigger(row)
        return (
            -1,
            bool(trigger),
            str(row.hard_trigger or row.category or ""),
            trigger,
            plan_id or str(getattr(row, "plan_id", "") or ""),
            row.question_revision,
        )

    # Imported lazily: the workflow package depends on the services package.
    from backend.workflow.planning_parts.review import _legacy_plan_hard_wait
    from backend.workflow.planning_parts.shared import resolve_plan_review_wait

    trigger = _legacy_plan_hard_wait(state, gate, plan)
    wait_seconds = -1 if trigger else resolve_plan_review_wait(state)
    return (
        wait_seconds,
        bool(trigger),
        str(trigger.get("code") or ""),
        trigger or None,
        plan_id,
        None,
    )


def _bind_stopped_context(
    state: Any,
    gate: str,
    *,
    plan_id: str,
    stage: str,
) -> None:
    """Pin a cold presentation context to the question currently on disk.

    A changed plan or round is a different question and starts a new identity;
    the same plan/round/stage keeps the existing context (and its frozen
    clock).  ``prepare_gate_presentation`` still compares full identities for
    trigger/question changes.
    """
    current_round = int(getattr(state, "current_round", 0) or 0)
    context = gate_context(state, gate)
    if not context:
        ensure_gate_context(
            state, gate, round_number=current_round,
            stage=stage, plan_id=plan_id,
        )
        return
    same_round = int(context.get("round_number") or 0) == current_round
    same_plan = not plan_id or str(
        context.get("plan_id") or ""
    ) == str(plan_id)
    if same_round and same_plan:
        return
    begin_gate_context(
        state,
        gate,
        round_number=current_round,
        stage=str(stage or context.get("stage") or ""),
        plan_id=plan_id or None,
    )


def prepare_stopped_plan_gate(
    state: Any, gate: str,
) -> Tuple[Dict[str, Any], bool]:
    """Publish (or return) the identity of a cold plan-gate presentation."""
    plan = getattr(state, "current_plan", None)
    _bind_stopped_context(
        state,
        gate,
        plan_id=str(getattr(plan, "id", "") or ""),
        stage="",
    )
    (
        wait_seconds, hard, reason, trigger, plan_id, question_revision,
    ) = plan_gate_presentation_spec(state, gate)
    return prepare_gate_presentation(
        state,
        gate,
        wait_seconds=wait_seconds,
        plan_id=plan_id,
        hard_wait=hard,
        hard_wait_reason=reason,
        trigger=trigger,
        question_revision=question_revision,
    )


def stopped_gate_presentation_spec(
    state: Any, gate: str,
) -> Tuple[int, bool, str, Optional[Dict[str, Any]], str, Optional[int]]:
    """Rebuild the wait facts of a cold presentation for any native gate."""
    if gate in ("plan_review", "plan_revision"):
        return plan_gate_presentation_spec(state, gate)
    row = _open_nonlegacy_row(state, gate)
    if row is not None:
        hard = bool(
            getattr(row, "category", "") in ("hard", "authority")
            or getattr(row, "hard_trigger", None)
        )
        reason = str(
            getattr(row, "hard_trigger", "")
            or getattr(row, "category", "")
            or ""
        )
        trigger = {"code": reason, "detail": ""} if hard else None
        return (
            -1, hard, reason, trigger,
            str(getattr(row, "plan_id", "") or ""),
            row.question_revision,
        )
    wait_seconds = int(getattr(state, "round_wait_seconds", 0) or 0)
    return (wait_seconds, False, "", None, "", None)


def prepare_stopped_gate(
    state: Any, gate: str,
) -> Tuple[Dict[str, Any], bool]:
    """Publish (or return) the identity of a cold presentation for any gate."""
    if gate in ("plan_review", "plan_revision"):
        return prepare_stopped_plan_gate(state, gate)
    from backend.services.round_snapshots.gates import round_boundary_stage
    stage = round_boundary_stage(state, gate) if gate != "annotation" else ""
    _bind_stopped_context(state, gate, plan_id="", stage=stage)
    (
        wait_seconds, hard, reason, trigger, plan_id, question_revision,
    ) = stopped_gate_presentation_spec(state, gate)
    return prepare_gate_presentation(
        state,
        gate,
        wait_seconds=wait_seconds,
        plan_id=plan_id,
        hard_wait=hard,
        hard_wait_reason=reason,
        trigger=trigger,
        question_revision=question_revision,
    )


def sample_conflict_hints(state: Any, gate: str) -> list[Dict[str, Any]]:
    """Legacy sample-count conflicts shown next to the plan gate.

    A hint is advisory: it names the group, modality, detected count and the
    declared count so the user can judge the plan instead of the gate silently
    accepting or rejecting it.
    """
    if gate not in {"plan_review", "plan_revision"} or effective_gate_mode(state, gate) != "legacy":
        return []
    groups = {
        str(getattr(group, "id", "") or ""): group
        for group in (getattr(state, "treatment_groups", None) or [])
    }
    hints: list[Dict[str, Any]] = []
    for record in getattr(state, "detected_sample_counts", None) or []:
        group = groups.get(str(getattr(record, "group_id", "") or ""))
        if group is None:
            continue
        try:
            detected = int(getattr(record, "detected_count", 0) or 0)
            declared = int(getattr(group, "sample_count", 0) or 0)
        except (TypeError, ValueError):
            continue
        if detected < 1 or detected == declared:
            continue
        hints.append({
            "group_id": str(getattr(group, "id", "") or ""),
            "group": str(getattr(group, "name", "") or ""),
            "modality": str(getattr(record, "data_type", "") or ""),
            "detected_count": detected,
            "declared_count": declared,
        })
    return hints


def presentation_material(state: Any, gate: str) -> Dict[str, Any]:
    """Content that must be rendered with the identity the user answers.

    Cold clients load sessions without messages (``include_messages=False``),
    and a republished revision may never have been sent as a message, so the
    dialog content is derived directly from the same saved state as the
    identity (plan §6.3.5).
    """
    context = gate_context(state, gate)
    plan = (
        getattr(state, "current_plan", None)
        if gate in ("plan_review", "plan_revision")
        else None
    )
    plan_payload = (
        plan.model_dump(mode="json") if plan is not None else None
    )
    return {
        "gate": gate,
        "identity_gate": gate,
        "instance_id": context.get("instance_id"),
        "presentation_revision": context.get("presentation_revision"),
        "plan_id": str(
            getattr(plan, "id", "")
            or context.get("plan_id")
            or ""
        ),
        "plan": plan_payload,
        "plan_body": str(getattr(plan, "body", "") or ""),
        "trigger_code": str(context.get("trigger_code") or ""),
        "trigger_detail": str(context.get("trigger_detail") or "")[:1800],
        "sample_conflicts": sample_conflict_hints(state, gate),
        "wait_seconds": context.get("wait_seconds"),
        "hard_wait": bool(
            context.get("hard_wait")
            or context.get("requires_explicit_user")
        ),
        "hard_wait_reason": str(context.get("hard_wait_reason") or ""),
        "requires_explicit_user": bool(
            context.get("requires_explicit_user")
        ),
        "deadline_at": context.get("deadline_at"),
        "paused_remaining_seconds": context.get(
            "paused_remaining_seconds"
        ),
        "remaining_seconds": gate_presentation_remaining(state, gate),
        "paused": context.get("paused_remaining_seconds") is not None,
        "timing_source": str(context.get("timing_source") or ""),
        "origin_required": bool(context.get("origin_required")),
        "state_version": int(getattr(state, "state_version", 0) or 0),
        "lineage_id": str(
            getattr(state, "restore_branch_id", None) or "main"
        ),
    }


def presentation_error(
    state: Any,
    gate: str,
    *,
    origin: Optional[str],
    gate_instance_id: Optional[str],
    presentation_revision: Optional[int],
) -> str:
    """Why an answer does not match the current published presentation.

    Every native presentation answer must carry the origin, the current gate
    instance id and the presentation revision; a request without the instance
    id is not "compatible with an old client" and must refresh (plan §4.4.6).
    A ``client_countdown`` answer is only accepted once the frozen
    ``deadline_at`` has been reached and never on a hard wait: exactly one
    timer owns the timeout, and the browser only mirrors it.
    """
    if origin not in ("user", "client_countdown"):
        return "missing_presentation_origin"
    context = gate_context(state, gate)
    if not context or context.get("presentation_revision") is None:
        return "missing_presentation"
    # §7.2.2: a display retired by an admitted supplementary request has exactly
    # one result.  Its old identity refuses new answers and the browser timer;
    # only the successor revision the finish tail publishes is answerable.
    from backend.services.supplementary_authority import presentation_retired

    if presentation_retired(context):
        return "supplementary_in_progress"
    if not gate_instance_id or str(
        context.get("instance_id") or ""
    ) != str(gate_instance_id):
        return "stale_gate_instance"
    if presentation_revision is None:
        return "missing_presentation_revision"
    if int(context.get("presentation_revision") or 0) != int(
        presentation_revision
    ):
        return "stale_presentation_revision"
    if context.get("presentation_resolved"):
        return "stale_presentation_revision"
    if origin == "client_countdown":
        if context.get("hard_wait") or context.get("requires_explicit_user"):
            return "countdown_not_allowed_for_hard_wait"
        deadline = gate_presentation_deadline(state, gate)
        if deadline is None:
            return "countdown_not_in_progress"
        if datetime.now(timezone.utc) < deadline - timedelta(
            seconds=CLOCK_SKEW_TOLERANCE_SECONDS
        ):
            return "countdown_before_deadline"
    return ""
