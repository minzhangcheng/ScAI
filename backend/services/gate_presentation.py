"""Cold-side preparation of a stopped native gate presentation.

The workflow owns publication while it is running.  After a restart the same
presentation must be republished with a new identity before it can be answered;
this service is the single owner of that decision and stays free of HTTP and
persistence concerns so every gate can reuse it.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

from backend.services.escalations import escalation_for_gate
from backend.services.gate_decisions import (
    CLOCK_SKEW_TOLERANCE_SECONDS,
    effective_gate_mode,
    gate_presentation_deadline,
    gate_presentation_remaining,
    ensure_gate_context,
    gate_context,
    prepare_gate_presentation,
)


def _open_nonlegacy_row(state: Any, gate: str):
    context = gate_context(state, gate)
    if not context or effective_gate_mode(state, gate) == "legacy":
        return None
    return escalation_for_gate(state, gate, context.get("instance_id"))


def plan_gate_presentation_spec(
    state: Any, gate: str,
) -> Tuple[int, bool, str, Optional[Dict[str, Any]], str, Optional[int]]:
    """Rebuild the wait facts a reloaded plan gate must keep."""
    plan = getattr(state, "current_plan", None)
    plan_id = str(getattr(plan, "id", "") or "")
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
            -1,
            hard,
            reason,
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


def prepare_stopped_plan_gate(
    state: Any, gate: str,
) -> Tuple[Dict[str, Any], bool]:
    """Publish (or return) the identity of a cold plan-gate presentation."""
    plan = getattr(state, "current_plan", None)
    if not gate_context(state, gate):
        ensure_gate_context(
            state,
            gate,
            round_number=getattr(state, "current_round", 0),
            stage="",
            plan_id=str(getattr(plan, "id", "") or ""),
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
    if not gate_context(state, gate):
        ensure_gate_context(
            state,
            gate,
            round_number=getattr(state, "current_round", 0),
            stage="",
        )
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
