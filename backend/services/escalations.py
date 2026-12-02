"""Pure escalation queue, classification, and safe-question construction."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from backend.models.schemas import (
    AnalysisState,
    EscalationOption,
    EscalationQuestion,
    EscalationRequest,
    ResearchMandate,
)
from backend.services.research_mandate import (
    blocking_reasons,
    classify_escalation,
)
from backend.services.supplementary_budget import is_terminal_supplementary_status

TIMER_ACTIONS = {
    "plan_review": {"approve", "skip"},
    "annotation": {"accept_pi_labels"},
    "direction": {"select"},
    "round_acceptance": {"continue", "stop"},
    "integration": {"select", "finalize"},
}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def escalation_projection(
    state: AnalysisState,
    row: EscalationRequest,
    *,
    reason_cache: Optional[Dict[Any, Any]] = None,
) -> Dict[str, Any]:
    return {
        **row.model_dump(mode="json"),
        "reasons": blocking_reasons(state, row, cache=reason_cache),
    }


def human_only_reason(state: AnalysisState, row: Any) -> Optional[Dict[str, Any]]:
    return next((r for r in blocking_reasons(state, row) if r["requires_human"]), None)


def timer_blocking_reason(
    state: AnalysisState, row: Any,
) -> Optional[Dict[str, Any]]:
    """The reason no timer may answer this question right now.

    A human-only reason always blocks.  A known-quality reason blocks too while
    the explicit B5b opt-in is active: otherwise the mode's ordinary timer
    could answer the exact question the opt-in may not answer.  With the opt-in
    off, quality reasons alone keep the mode's existing rules.
    """
    reasons = blocking_reasons(state, row)
    reason = next((r for r in reasons if r["requires_human"]), None)
    if reason is not None:
        return reason
    from backend.services.unattended_policy import quality_timer_hold

    return quality_timer_hold(state, row, reasons)


def validate_recovered_timer_action(state, gate, row, action):
    from backend.services.gate_actions import GateActionError, validate_gate_action

    from backend.services.unattended_policy import receipt_matches
    if (row.result_summary or {}).get("unattended_policy") and not receipt_matches(state, row):
        raise GateActionError("The stored timer answer no longer matches its published policy.")
    reason = timer_blocking_reason(state, row)
    if reason:
        raise GateActionError(reason["detail"])
    return validate_gate_action(state, gate, action, actor="timer")


def reopen_invalid_timer_answer(state: AnalysisState, row: EscalationRequest) -> None:
    """Retire the obsolete timer receipt so the published question can be answered."""
    row.result_summary = {
        **(row.result_summary or {}),
        "trigger_reasons": blocking_reasons(state, row),
        "rejected_timer_answer": {"answer": row.answer, "answer_digest": row.answer_digest},
    }
    row.answer = None
    row.answer_digest = None
    row.answered_by = None
    row.answered_at = None
    row.resolution_phase = None
    row.status = "open"
    row.category = "hard"
    row.hard_trigger = "timer_recovery_invalid"
    row.deadline_at = row.paused_remaining_seconds = row.soft_timeout_seconds = None
    row.question.recommended = None
    row.question_revision += 1


def reject_stale_timer_deadline(state: AnalysisState, row: EscalationRequest) -> bool:
    """Remove every rearm source if the question requires an explicit answer.

    Publication, re-arm and receipt recovery all pass through here, so a B5b
    opt-in question holding a known-quality reason can never inherit the
    mode's ordinary timer as a fallback.
    """
    if not timer_blocking_reason(state, row):
        return False
    row.deadline_at = None
    row.paused_remaining_seconds = None
    row.soft_timeout_seconds = None
    return True


def timer_applicable(gate: str, action: Optional[Dict[str, Any]]) -> bool:
    action = timer_action_for_gate(gate, action)
    if not isinstance(action, dict):
        return False
    kind = str(action.get("action") or "")
    if kind not in TIMER_ACTIONS.get(gate, set()):
        return False
    if gate == "integration" and kind == "select":
        return bool(action.get("selections"))
    return True


def timer_action_for_gate(
    gate: str, action: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Map a user-facing recommended option to its timer actor action.

    Annotation questions present ``confirm`` to the PI. A timer must never
    apply PI overrides, so the equivalent nonuser action is
    ``accept_pi_labels`` and only when the confirmation carries none.
    """
    if not isinstance(action, dict):
        return None
    normalized = dict(action)
    if (
        gate == "annotation"
        and normalized.get("action") == "confirm"
        and not normalized.get("overrides")
    ):
        normalized = {"action": "accept_pi_labels"}
    return normalized


def answer_digest(value: Any) -> str:
    if isinstance(value, dict):
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    else:
        payload = " ".join(str(value or "").split())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def open_escalation(state: AnalysisState) -> Optional[EscalationRequest]:
    for row in getattr(state, "escalations", None) or []:
        if row.status == "open":
            return row
    return None


def escalation_for_gate(
    state: AnalysisState,
    gate: str,
    instance_id: Optional[str] = None,
    *,
    include_queued: bool = False,
) -> Optional[EscalationRequest]:
    allowed = {"open", "queued"} if include_queued else {"open"}
    for row in reversed(getattr(state, "escalations", None) or []):
        if row.gate != gate or row.status not in allowed:
            continue
        if instance_id is not None and row.gate_instance_id != instance_id:
            continue
        return row
    return None


def _row_identity(row: EscalationRequest) -> tuple:
    if row.context == "batch_review":
        return (
            "batch_review",
            str(row.dispatch_id or ""),
            str(row.review_id or ""),
            str(row.gate_instance_id or ""),
        )
    return ("gate", str(row.gate or ""), str(row.gate_instance_id or ""))


def batch_review_context_key(dispatch_id: str, review_id: str) -> str:
    return f"batch:{dispatch_id}:{review_id}"


def batch_review_row_for_pending(
    state: AnalysisState,
) -> Optional[EscalationRequest]:
    pending = getattr(getattr(state, "round_loop", None), "pending_execution_review", None)
    if pending is None:
        return None
    for row in reversed(getattr(state, "escalations", None) or []):
        if row.context != "batch_review":
            continue
        if str(row.dispatch_id or "") != str(pending.dispatch_id or ""):
            continue
        if str(row.review_id or "") != str(pending.review_id or ""):
            continue
        return row
    return None


def republish_batch_review_readiness(state: AnalysisState) -> bool:
    """Restore the in-memory ready projection for an already-saved batch row.

    Older checkpoints can contain an open row saved before acknowledgement.
    Republish that row without giving it a new identity or clock.
    """
    pending = getattr(getattr(state, "round_loop", None), "pending_execution_review", None)
    row = batch_review_row_for_pending(state)
    if pending is None or row is None:
        return False
    if row.status not in {"open", "answered", "timed_out"}:
        return False
    if row.status in {"answered", "timed_out"} and row.resolution_phase == "consumed":
        return False
    contexts = getattr(state, "pending_gate_context", None)
    if not isinstance(contexts, dict):
        return False
    context = contexts.get(
        batch_review_context_key(str(row.dispatch_id or ""), str(row.review_id or ""))
    )
    if not isinstance(context, dict):
        return False
    if context.get("terminal_recorded") or context.get("stop_recorded"):
        return False
    if context.get("ready") is True:
        return False
    context["ready"] = True
    context["escalation_id"] = row.id
    return True


def _start_open_timer(row: EscalationRequest, state: Optional[AnalysisState] = None) -> None:
    """Start a queued question's answer window exactly when it becomes open.

    The captured timeout is stored at creation; a queued row must not consume
    it, and an old queued row's stale absolute deadline is replaced by the full
    captured window once, when it is first published.  A row without a captured
    window must not retain an old deadline either.
    """
    from backend.services.unattended_policy import arm
    if state is not None and arm(state, row):
        return
    if reject_stale_timer_deadline(state, row) or row.category != "judgement" or row.hard_trigger:
        # Only an ordinary judgement question may carry a timer.
        row.deadline_at = None
        row.paused_remaining_seconds = None
        return
    timeout = row.soft_timeout_seconds
    row.paused_remaining_seconds = None
    if timeout is None or timeout < 0:
        row.deadline_at = None
        return
    row.deadline_at = utcnow() + timedelta(seconds=max(0, int(timeout)))


def reopen_escalation_timer(row: EscalationRequest, *, paused: bool, state: Optional[AnalysisState] = None) -> None:
    """Restart a reopened row's answer window from its captured policy.

    Promotion and withdrawal share one timer rule: only the soft window
    captured when the question was built may arm a clock.  A hard or manual
    row has no captured window, so it stays untimed; ``timeout_seconds`` is
    the batch-review policy field and is normally unset on a regular plan row.
    A row holding the remainder frozen by Pause keeps that remainder (and no
    deadline) so Resume re-arms the same remainder instead of restarting the
    full window.
    """
    if (
        row.mode == "manual"
        or row.category in ("hard", "authority")
        or row.hard_trigger
        or reject_stale_timer_deadline(state, row)
    ):
        row.deadline_at = None
        row.paused_remaining_seconds = None
        return
    if row.paused_remaining_seconds is not None:
        row.deadline_at = None
        return
    if paused:
        row.deadline_at = None
        timeout = row.soft_timeout_seconds
        row.paused_remaining_seconds = float(timeout) if timeout is not None and timeout >= 0 else None
        return
    _start_open_timer(row, state)


def _current_lineage(state: AnalysisState) -> str:
    from backend.services.lineage_visibility import current_lineage_id

    return str(current_lineage_id(state) or "main")


def _lineage_matches(state: AnalysisState, value: Any) -> bool:
    expected = str(value or "").strip()
    if not expected:
        return True
    return expected == _current_lineage(state)


def _mid_batch_park_for_row(state: AnalysisState, row: EscalationRequest):
    """Return the currently pending park that owns this exact queued row.

    A restored branch may still own the source lineage's exact pending park:
    visibility is the same exact inherited round/binding check used for the
    park's dispatch, never a blanket "any park from the source" rule.
    """
    from backend.services.lineage_visibility import record_visible_for_state

    loop = getattr(state, "round_loop", None)
    pending_id = str(
        getattr(loop, "pending_mid_batch_park_id", "") or ""
    )
    if not pending_id:
        return None
    for park in getattr(loop, "mid_batch_parks", None) or []:
        if str(getattr(park, "id", "") or "") != pending_id:
            continue
        if str(getattr(park, "escalation_id", "") or "") != str(row.id):
            continue
        if str(getattr(park, "status", "") or "") != "pending":
            continue
        if (
            str(getattr(row, "dispatch_id", "") or "")
            and str(getattr(park, "dispatch_id", "") or "")
            and str(row.dispatch_id) != str(park.dispatch_id)
        ):
            continue
        try:
            if not record_visible_for_state(park, state):
                continue
        except (TypeError, ValueError):
            continue
        return park
    return None


def _batch_review_owner_ready(
    state: AnalysisState, row: EscalationRequest, contexts: Dict[str, Any],
) -> bool:
    """The saved batch context is only current with its execution review.

    ``pending_execution_review`` is the real owner of a batch question; the
    context dict can survive a finished dispatch and must not open a question
    nobody will consume.  Duplicate historical rows for the same review are
    also not owners: the last row is the one the review loop waits on.
    """
    pending = getattr(
        getattr(state, "round_loop", None),
        "pending_execution_review",
        None,
    )
    if pending is None:
        return False
    if (
        str(row.dispatch_id or "") != str(pending.dispatch_id or "")
        or str(row.review_id or "") != str(pending.review_id or "")
    ):
        return False
    try:
        pending_round = int(pending.round_number)
    except (TypeError, ValueError):
        return False
    current_round = int(getattr(state, "current_round", 0) or 0)
    if pending_round and pending_round != current_round:
        return False
    owner = batch_review_row_for_pending(state)
    if owner is not None and str(owner.id) != str(row.id):
        # A review asks successive model, budget, design and readiness
        # questions. Its last settled row only owns the previous stage.
        if owner.status in {"queued", "open"} or any(
            previous.id == row.id for previous in state.escalations
        ):
            return False
    batch_context = contexts.get(
        batch_review_context_key(
            str(row.dispatch_id or ""), str(row.review_id or ""),
        )
    )
    if not isinstance(batch_context, dict):
        return False
    expected = str(batch_context.get("instance_id") or "")
    if (
        expected
        and str(row.gate_instance_id or "")
        and expected != str(row.gate_instance_id)
    ):
        return False
    if (
        batch_context.get("terminal_recorded")
        or batch_context.get("stop_recorded")
    ):
        return False
    return True


def _run_budget_owner_ready(
    state: AnalysisState, row: EscalationRequest, summary: Dict[str, Any],
) -> bool:
    """Promote a run-budget row only while its real gate owner is current."""
    admission = summary.get("admission_identity") or {}
    if not isinstance(admission, dict) or not admission:
        return False
    if not _lineage_matches(state, admission.get("origin_lineage_id")):
        return False
    if admission.get("round_number") is not None:
        try:
            round_number = int(admission.get("round_number"))
        except (TypeError, ValueError):
            return False
        current = int(getattr(state, "current_round", 0) or 0)
        if round_number not in {current, current + 1}:
            return False
    from backend.services.run_budget_gate import run_budget_policy_matches, run_budget_row

    try:
        owner = run_budget_row(state)
    except (TypeError, ValueError):
        return False
    if owner is not None and str(owner.id) != str(row.id):
        return False
    # The answer and consume paths reject a question whose captured policy,
    # plan or scope changed.  Non-promotable stale material must not acquire a
    # fresh visible clock while it waits for a decision that can never apply.
    # Older owner-only queue markers have no budget evidence to compare at
    # promotion. Answering or consuming still requires an actual policy.
    if ("issues" in summary or "policy_digest" in summary) and not run_budget_policy_matches(
        row, state.research_mandate,
    ):
        return False
    plan_id = str(summary.get("plan_id") or "")
    current_plan = getattr(state, "current_plan", None)
    if plan_id and plan_id != str(getattr(current_plan, "id", "") or ""):
        return False
    return True


def _integration_conclusion_owner_ready(
    state: AnalysisState, row: EscalationRequest, summary: Dict[str, Any],
) -> bool:
    """Only the gate recovery owner may open a conclusion-readiness row."""
    if not row.gate:
        return False
    if not summary.get("fingerprint"):
        return False
    if not _lineage_matches(state, summary.get("lineage_id")):
        return False
    try:
        row_round = int(summary.get("round_number", row.round_number) or 0)
    except (TypeError, ValueError):
        return False
    if row_round != int(getattr(state, "current_round", 0) or 0):
        return False
    from backend.workflow.gate_recovery import (
        pending_integration_conclusion_owner,
    )

    try:
        owner = pending_integration_conclusion_owner(state)
    except (TypeError, ValueError):
        owner = None
    if owner is not None:
        return str(owner[0].id) == str(row.id)
    # No verified committed result/readiness owner exists yet.  Only the row
    # being created may open; an existing queued row waits for the recovery
    # owner to become verifiable instead of exposing an unapplyable question.
    return not any(
        item is row or str(getattr(item, "id", "") or "") == str(row.id)
        for item in (getattr(state, "escalations", None) or [])
    )


def _gate_row_owner_ready(
    state: AnalysisState, row: EscalationRequest, gate_ctx: Dict[str, Any],
) -> bool:
    """A normal gate row is current only for this instance, round and stage."""
    if str(gate_ctx.get("instance_id") or "") != str(
        row.gate_instance_id or ""
    ):
        return False
    if gate_ctx.get("terminal_recorded") or gate_ctx.get("stop_recorded"):
        return False
    context_round = gate_ctx.get("round_number")
    if context_round is not None:
        try:
            expected_round = int(context_round)
        except (TypeError, ValueError):
            return False
        if int(row.round_number or 0) and int(row.round_number) != expected_round:
            return False
    context_stage = str(gate_ctx.get("stage") or "")
    row_stage = str(row.stage or "")
    if context_stage and row_stage and context_stage != row_stage:
        return False
    summary = row.result_summary or {}
    lineage = str(summary.get("lineage_id") or "")
    if lineage and not _lineage_matches(state, lineage):
        return False
    return True


def _row_owner_ready(
    state: AnalysisState, row: EscalationRequest,
) -> bool:
    """Whether this row's captured owner is still current and publishable.

    Opening a question and starting its clock is legal only when the exact
    owner that captured it can still present and consume the answer.  A queued
    row whose owner vanished stays queued without a deadline instead of leaking
    an unanswerable open question.
    """
    context = str(row.context or "")
    if context == "mid_batch":
        return _mid_batch_park_for_row(state, row) is not None
    summary = row.result_summary or {}
    subcontext = str(summary.get("subcontext") or "")
    if context == "gate" and subcontext in {
        "run_budget", "integration_conclusion_readiness",
    }:
        if subcontext == "run_budget":
            return _run_budget_owner_ready(state, row, summary)
        return _integration_conclusion_owner_ready(state, row, summary)
    contexts = getattr(state, "pending_gate_context", None)
    if not isinstance(contexts, dict):
        return False
    if context == "batch_review":
        return _batch_review_owner_ready(state, row, contexts)
    if context != "gate" or not row.gate:
        return False
    gate_ctx = contexts.get(row.gate)
    if not isinstance(gate_ctx, dict):
        return False
    return _gate_row_owner_ready(state, row, gate_ctx)


def enqueue_escalation(
    state: AnalysisState, escalation: EscalationRequest,
) -> EscalationRequest:
    """Add one question, opening it only when no ownerless question leaks.

    A new or duplicate row becomes open (and starts its captured clock) only
    when no other question is open and its exact owner is still current.  A
    duplicate enqueue must not restart an already open question's timer.
    """
    identity = _row_identity(escalation)
    for row in getattr(state, "escalations", None) or []:
        if (
            _row_identity(row) == identity
            and row.status in {"open", "queued"}
        ):
            if (
                row.status == "queued"
                and open_escalation(state) is None
                and _row_owner_ready(state, row)
            ):
                row.status = "open"
                _start_open_timer(row, state)
            elif row.status == "queued":
                # A duplicate enqueue never publishes a queued row whose
                # owner is not current, and a queued row never carries a
                # countdown that a later promotion would have to repair.
                row.deadline_at = None
                row.paused_remaining_seconds = None
            return row
    can_open = (
        open_escalation(state) is None
        and _row_owner_ready(state, escalation)
    )
    escalation.status = "open" if can_open else "queued"
    if not can_open:
        escalation.deadline_at = None
        escalation.paused_remaining_seconds = None
    else:
        # A detached draft may already carry the builder's estimated deadline.
        # Only publication opens the answer window for this new row, and only
        # when no human-only reason blocks a timer answer.
        _start_open_timer(escalation, state)
    state.escalations.append(escalation)
    return escalation


def promote_queued_escalation(
    state: AnalysisState, gate: str, instance_id: str,
) -> Optional[EscalationRequest]:
    if open_escalation(state) is not None:
        return None
    for row in getattr(state, "escalations", None) or []:
        if (
            row.status == "queued"
            and row.context == "gate"
            and row.gate == gate
            and row.gate_instance_id == instance_id
            and _row_owner_ready(state, row)
        ):
            row.status = "open"
            _start_open_timer(row, state)
            return row
    return None


def next_promotable_escalation(
    state: AnalysisState,
) -> Optional[EscalationRequest]:
    """Return the next queued row without mutating state or taking snapshots.

    Wait loops call this before creating a ``StateTransaction`` so an idle
    queue never snapshots the session every poll.
    """
    if open_escalation(state) is not None:
        return None
    for row in sorted(
        (item for item in (getattr(state, "escalations", None) or [])
         if item.status == "queued"),
        key=lambda item: (item.created_at, item.id),
    ):
        if _row_owner_ready(state, row):
            return row
    return None


def promote_next_queued_escalation(
    state: AnalysisState,
) -> Optional[EscalationRequest]:
    """Promote one queued question whose captured owner is still current."""
    row = next_promotable_escalation(state)
    if row is None:
        return None
    row.status = "open"
    _start_open_timer(row, state)
    return row


def recommended_timer_action(
    row: EscalationRequest, gate: str,
) -> Optional[Dict[str, Any]]:
    index = row.question.recommended
    if index is None or not (0 <= index < len(row.question.options)):
        return None
    action = row.question.options[index].action
    converted = timer_action_for_gate(gate, action)
    if (
        isinstance(converted, dict)
        and converted.get("decision_outcome") == "tooling_failure"
    ):
        return None
    return converted


def suspend_open_timer(state: AnalysisState) -> None:
    row = open_escalation(state)
    if row is None or row.deadline_at is None:
        return
    deadline = row.deadline_at
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    remaining = (deadline - utcnow()).total_seconds()
    row.paused_remaining_seconds = max(0.0, remaining)
    row.deadline_at = None


def rearm_paused_timer(row: EscalationRequest, state: Optional[AnalysisState] = None) -> None:
    if row.paused_remaining_seconds is None or reject_stale_timer_deadline(state, row):
        return
    row.deadline_at = utcnow() + timedelta(
        seconds=max(0.0, float(row.paused_remaining_seconds))
    )
    row.paused_remaining_seconds = None


def timer_remaining_seconds(row: EscalationRequest) -> Optional[float]:
    if row.paused_remaining_seconds is not None:
        return max(0.0, float(row.paused_remaining_seconds))
    if row.deadline_at is None:
        return None
    deadline = row.deadline_at
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    return max(0.0, (deadline - utcnow()).total_seconds())


def apply_expiry_checks(
    state: AnalysisState,
    row: EscalationRequest,
    *,
    early_stop_detail: Optional[str] = None,
) -> Optional[str]:
    """Return a hard-trigger code if expiry may not apply, and mutate category."""
    from backend.services.research_mandate import (
        evaluate_predecision_triggers,
    )

    mandate = row.mandate_snapshot or state.research_mandate
    from backend.services.gate_decisions import effective_gate_mode

    if (
        row.mandate_snapshot is None
        and effective_gate_mode(state, row.gate or "") != "legacy"
    ):
        row.result_summary = {**(row.result_summary or {}), "trigger_reasons": blocking_reasons(state, row)}
        row.category = "hard"
        row.hard_trigger = "missing_mandate_policy"
        row.deadline_at = None
        row.paused_remaining_seconds = None
        row.soft_timeout_seconds = None
        row.question.recommended = None
        row.question.why_asking = (
            str(row.question.why_asking or "")
            + " The captured mandate policy is unavailable; human decision required."
        )[:2000]
        return "missing_mandate_policy"
    if (row.result_summary or {}).get("unattended_policy"):
        from backend.services.unattended_policy import due_choice
        selected = due_choice(state, row)
        if selected and not early_stop_detail:
            row.result_summary = {**row.result_summary, "policy_code": selected["policy_code"]}
            return None
        row.deadline_at = row.paused_remaining_seconds = row.soft_timeout_seconds = None
        return "unattended_policy_changed"
    # Consumption re-verifies the current question afresh.  It must not use the
    # projection memo, and an opt-in question whose known-quality reason blocks
    # ``choice`` must not fall through to an ordinary timer answer either.
    from backend.services.unattended_policy import quality_timer_hold

    quality_hold = quality_timer_hold(state, row)
    if quality_hold is not None:
        row.deadline_at = row.paused_remaining_seconds = row.soft_timeout_seconds = None
        return quality_hold["code"]
    trigger = evaluate_predecision_triggers(state, row.gate or "", mandate)
    if trigger is None and row.gate == "annotation":
        # annotation risk is part of evaluate; no extra path.
        trigger = None
    if trigger is None and early_stop_detail:
        trigger = {
            "code": "selected_directions_incomplete",
            "detail": early_stop_detail,
        }
    if trigger is None:
        # The shared classifier may still require a human (restored authority,
        # reserved action, unknown authority, recovery uncertainty).  Keep the
        # question answerable but refuse any timer deadline on it.
        reason = human_only_reason(state, row)
        if reason:
            row.deadline_at = None
            row.paused_remaining_seconds = None
            row.soft_timeout_seconds = None
            return reason["code"]
        return None
    all_reasons = blocking_reasons(state, row)
    row.category = "hard"
    row.hard_trigger = trigger["code"]
    row.result_summary = {**(row.result_summary or {}), "trigger_reasons": all_reasons}
    row.deadline_at = None
    row.paused_remaining_seconds = None
    row.question.why_asking = (
        str(row.question.why_asking or "") + " " + trigger["detail"]
    )[:2000]
    return trigger["code"]


def escalation_from_question(
    state: AnalysisState,
    gate: str,
    question: EscalationQuestion,
    *,
    mandate: Optional[ResearchMandate] = None,
    context: Optional[Dict[str, Any]] = None,
    hard_trigger: Optional[str] = None,
    proposed_category: Optional[str] = None,
    recommendation: Optional[Dict[str, Any]] = None,
) -> Optional[EscalationRequest]:
    from backend.services.gate_actions import GateActionError, validate_gate_action

    effective = mandate or getattr(state, "research_mandate", ResearchMandate())
    context = context or {}
    citations = classify_escalation(
        effective, question, proposed_category=proposed_category,
    )
    category = "hard" if hard_trigger else citations["category"]
    delegation_disabled = (
        category in {"hard", "authority"}
        or citations["unknown_authority_reference"]
    )
    recommended = question.recommended
    opts: List[EscalationOption] = []
    for index, option in enumerate(question.options):
        try:
            validate_gate_action(state, gate, option.action, actor="user")
        except GateActionError:
            # A model-produced question is usable only if every option is a
            # concrete, valid user action. Silently dropping one would shift
            # the recommended index and present an incomplete question.
            return None
        if (
            delegation_disabled
            and str(option.action.get("action") or "") == "let_pi_decide"
        ):
            if recommended is not None:
                if index == recommended:
                    recommended = None
                elif index < recommended:
                    recommended -= 1
            continue
        opts.append(option)
    if not (2 <= len(opts) <= 4):
        return None
    if recommended is not None and not (0 <= recommended < len(opts)):
        recommended = None
    if citations["unknown_authority_reference"]:
        recommended = None
    if recommendation is None and recommended is not None:
        recommendation = opts[recommended].action
    row = EscalationRequest(
        context="gate",
        gate=gate,
        gate_instance_id=context.get("instance_id"),
        round_number=int(context.get("round_number", state.current_round) or 0),
        stage=str(context.get("stage") or ""),
        question=EscalationQuestion(
            text=question.text,
            options=opts,
            recommended=recommended,
            cited_red_lines=question.cited_red_lines,
            cited_objective_id=question.cited_objective_id,
            why_asking=question.why_asking,
            impact_if_wrong=question.impact_if_wrong,
        ),
        hard_trigger=hard_trigger,
        category=category,
        unknown_authority_ids=citations["unknown_authority_ids"],
        cited_red_lines=citations["cited_red_lines"],
        cited_objective_id=citations["cited_objective_id"],
        mode=effective.autonomy,
        mandate_version=int(effective.version),
        mandate_snapshot=effective.model_copy(deep=True),
    )
    if hard_trigger and proposed_category == "authority":
        row.result_summary = {**(row.result_summary or {}), "proposed_category": "authority"}

    if (
        effective.autonomy == "tiered"
        and category == "judgement"
        and not citations["unknown_authority_reference"]
        and recommended is not None
    ):
        timer_recommendation = (
            opts[recommended].action
            if recommended is not None
            else recommendation
        )
        if (
            timer_applicable(gate, timer_recommendation)
            and effective.soft_escalation_timeout_seconds >= 0
        ):
            row.soft_timeout_seconds = int(
                effective.soft_escalation_timeout_seconds
            )
            row.deadline_at = utcnow() + timedelta(
                seconds=effective.soft_escalation_timeout_seconds
            )
    reject_stale_timer_deadline(state, row)
    return row


def rebuild_restored_gate_escalation(state: AnalysisState, gate_wait: str) -> None:
    """Rebuild or preserve a parked escalation for a restored semantic gate."""
    from backend.services.gate_decisions import (
        begin_gate_context,
        bind_gate_mandate,
        effective_gate_mode,
        gate_context,
        gate_kind_for_wait_gate,
        mark_gate_protocol_ready,
    )

    gate = gate_kind_for_wait_gate(str(gate_wait or ""))
    if gate is None or gate == "plan_revision":
        return
    context = gate_context(state, gate)
    matching = None
    for row in state.escalations:
        if row.gate == gate and row.status in {"open", "queued"}:
            matching = row
            break
    if matching is not None:
        matching.deadline_at = None
        matching.paused_remaining_seconds = None
        matching.soft_timeout_seconds = None
        supersede_other_gate_rows(state, gate, matching.gate_instance_id or "")
        if not context or context.get("instance_id") != matching.gate_instance_id:
            begin_gate_context(
                state, gate,
                instance_id=matching.gate_instance_id,
                round_number=matching.round_number,
                stage=matching.stage,
            )
            bind_gate_mandate(
                state, gate, mandate=matching.mandate_snapshot,
            )
        if matching.status == "queued":
            matching.status = "open"
        mark_gate_protocol_ready(
            state, gate, ready=True,
            escalation_id=matching.id,
            question_revision=matching.question_revision,
            instance_id=matching.gate_instance_id,
        )
        return
    mode = effective_gate_mode(state, gate)
    if mode == "legacy":
        return
    if not context:
        begin_gate_context(
            state, gate,
            round_number=state.current_round,
            stage=str(getattr(state.analysis_phase, "value", "") or ""),
        )
        bind_gate_mandate(state, gate)
        context = gate_context(state, gate)
    mandate = context.get("mandate_snapshot")
    if isinstance(mandate, dict):
        from backend.models.schemas import ResearchMandate

        mandate_obj = ResearchMandate.model_validate(mandate)
    else:
        mandate_obj = state.research_mandate
    withdraw_escalations(state, reason="restore")
    row = build_safe_escalation(
        state, gate,
        reason="restored gate before a decision",
        recommendation=None,
        mandate=mandate_obj,
        context=context,
        why_asking=(
            "This gate was restored from a snapshot taken before a decision. "
            "Review the restored evidence and choose an action."
        ),
    )
    enqueue_escalation(state, row)
    mark_gate_protocol_ready(
        state, gate, ready=True, escalation_id=row.id,
        question_revision=row.question_revision,
        instance_id=context.get("instance_id"),
    )


def withdraw_escalations(state: AnalysisState, *, reason: str = "stop") -> int:
    count = cancel_pending_gate_continuations(state, reason=reason)
    return count


def cancel_pending_gate_continuations(
    state: AnalysisState, *, reason: str = "stop",
) -> int:
    """Cancel every unresolved gate continuation and runnable supplement.

    Open/queued questions are withdrawn. Answered/timed-out rows lose their
    replay cursor but retain the audit status/result. Durable supplementary
    requests that have not settled are failed so restart reconstruction cannot
    execute pre-stop work.
    """
    count = 0
    now = utcnow()
    for row in getattr(state, "escalations", None) or []:
        if row.status in {"open", "queued"}:
            row.status = "withdrawn"
            row.answered_at = now
            row.answered_by = None
            row.resolution_phase = "consumed"
            row.deadline_at = None
            row.paused_remaining_seconds = None
            count += 1
        elif (
            row.status in {"answered", "timed_out"}
            and row.resolution_phase != "consumed"
        ):
            row.resolution_phase = "consumed"
            row.deadline_at = None
            row.paused_remaining_seconds = None
            count += 1
    sandbox_state = dict(getattr(state, "sandbox_state", None) or {})
    request_map = sandbox_state.get("supplementary_requests_v1")
    if isinstance(request_map, dict):
        updated = False
        for request_id, record in list(request_map.items()):
            if not isinstance(record, dict):
                continue
            if is_terminal_supplementary_status(record.get("status")):
                continue
            record["status"] = "failed"
            record["error_summary"] = (
                f"Supplementary request cancelled by {reason}."
            )[:500]
            record["updated_at"] = now.isoformat()
            request_map[request_id] = record
            updated = True
        if updated:
            sandbox_state["supplementary_requests_v1"] = request_map
            state.sandbox_state = sandbox_state
    return count


def supersede_other_gate_rows(
    state: AnalysisState, gate: str, instance_id: str,
) -> None:
    now = utcnow()
    for row in getattr(state, "escalations", None) or []:
        if row.status not in {"open", "queued"}:
            continue
        if row.gate == gate and row.gate_instance_id == instance_id:
            continue
        row.status = "withdrawn"
        row.answered_at = now


def record_resolution(
    row: EscalationRequest,
    phase: str,
    summary: Optional[Dict[str, Any]] = None,
) -> None:
    row.resolution_phase = phase
    if summary is not None:
        row.result_summary = dict(summary)


def _option(label: str, action: Dict[str, Any], description: str = "") -> EscalationOption:
    return EscalationOption(
        label=label, description=description, action=action,
    )


def _candidate_options(
    state: AnalysisState, gate: str, limit: int = 2,
) -> List[EscalationOption]:
    if gate == "integration":
        candidates = list(getattr(state, "integration_gate_candidates", None) or [])
    else:
        report = getattr(state, "exploration_report", None)
        candidates = list(
            getattr(report, "research_direction_candidates", None) or []
            if report else []
        )
    options: List[EscalationOption] = []
    for candidate in candidates:
        text = str(candidate.get("direction") or "").strip()
        if not text:
            continue
        options.append(_option(
            text[:120],
            {"action": "select", "selections": [
                {"direction": text, "notes": str(candidate.get("notes") or "")}
            ], "decision_outcome": "selected"},
        ))
        if len(options) >= limit:
            break
    return options


def build_safe_escalation(
    state: AnalysisState,
    gate: str,
    *,
    reason: str,
    recommendation: Optional[Dict[str, Any]] = None,
    hard_trigger: Optional[str] = None,
    mandate: Optional[ResearchMandate] = None,
    context: Optional[Dict[str, Any]] = None,
    proposed_category: Optional[str] = None,
    why_asking: str = "",
    authority_question: Optional[EscalationQuestion] = None,
    question_text: str = "",
    options: Optional[List[Dict[str, Any]]] = None,
    budget_refused_supplementary: Optional[str] = None,
    supplementary_blocked: bool = False,
) -> EscalationRequest:
    effective = mandate or getattr(state, "research_mandate", ResearchMandate())
    context = context or {}
    gate_value = gate
    citation_input = {
        "why_asking": "\n".join([why_asking, authority_question.why_asking if authority_question else ""]),
        "cited_red_lines": authority_question.cited_red_lines if authority_question else [],
        "cited_objective_id": authority_question.cited_objective_id if authority_question else None,
    }
    citations = classify_escalation(effective, citation_input, proposed_category=proposed_category)
    delegation_allowed = (
        hard_trigger is None and citations["category"] != "authority"
        and not citations["unknown_authority_reference"]
        and effective.autonomy in ("manual", "tiered")
    )
    if gate in {"plan_review", "plan_revision"}:
        # A gate for a *revised* plan is named ``plan_revision``; it takes the
        # same two user answers. Leaving it out raised
        # "no actionable options for plan_revision" the moment a plan was
        # republished after PI feedback, which killed the workflow (or parked
        # the session with no published question) instead of asking the user.
        opts = [
            _option("Approve the plan", {"action": "approve"}),
            _option("Skip review", {"action": "skip"}),
        ]
    elif gate == "annotation":
        if getattr(state, "annotation_state", None) is None:
            opts = [_option(
                "Re-run annotation and validation",
                {
                    "action": "supplementary",
                    "request_text": (
                        "Re-run cluster annotation and validation before confirmation."
                    ),
                },
            )]
        else:
            opts = [_option(
                "Accept the co-PI's labels",
                {"action": "confirm", "overrides": []},
            )]
        if budget_refused_supplementary:
            opts.append(_option(
                "Request this supplementary analysis",
                {
                    "action": "supplementary",
                    "request_text": budget_refused_supplementary,
                },
                "Runs the co-PI's refused proposal as an explicit user request; "
                "a user request is exempt from the execution-cycle count.",
            ))
    elif gate in ("direction", "integration"):
        opts = _candidate_options(state, gate)
        if gate == "direction":
            opts.append(_option(
                "Finish without a new direction",
                {"action": "select", "selections": [],
                 "decision_outcome": "none_selected"},
            ))
        else:
            opts.append(_option(
                "Finalize the report", {"action": "finalize"},
            ))
        if delegation_allowed:
            opts.append(_option(
                "Ask the co-PI to decide", {"action": "let_pi_decide"},
            ))
        if budget_refused_supplementary:
            opts.append(_option(
                "Request this supplementary analysis",
                {
                    "action": "supplementary",
                    "request_text": budget_refused_supplementary,
                },
                "Runs the co-PI's refused proposal as an explicit user request; "
                "a user request is exempt from the execution-cycle count.",
            ))
    elif gate == "round_acceptance":
        opts = [
            _option("Continue analysis", {"action": "continue"}),
            _option("Stop and report", {"action": "stop"}),
        ]
        if budget_refused_supplementary:
            opts.append(_option(
                "Request this supplementary analysis",
                {
                    "action": "supplementary",
                    "request_text": budget_refused_supplementary,
                },
                "Runs the co-PI's refused proposal as an explicit user request; "
                "a user request is exempt from the execution-cycle count.",
            ))
        if isinstance(recommendation, dict):
            action = recommendation.get("action")
            if action == "supplementary" and recommendation.get("request_text"):
                opts.append(_option(
                    "Request supplementary analysis",
                    {"action": "supplementary",
                     "request_text": recommendation["request_text"]},
                ))
    else:
        opts = []
    if options:
        opts = [_option(
            str(item.get("label") or "Choose"),
            dict(item.get("action") or {}),
            str(item.get("description") or ""),
        ) for item in options]
    if (
        gate in ("direction", "integration")
        and isinstance(recommendation, dict)
        and recommendation.get("action") == "select"
        and not any(option.action == recommendation for option in opts)
    ):
        selections = recommendation.get("selections") or []
        labels = [
            str(item.get("direction") or "").strip()[:60]
            for item in selections if isinstance(item, dict)
        ]
        opts.insert(0, _option(
            "Recommended selection"
            + (f": {' + '.join(labels)}" if labels else ""),
            dict(recommendation),
        ))
    opts = [
        opt for opt in opts if isinstance(opt.action, dict)
        and (delegation_allowed or opt.action.get("action") != "let_pi_decide")
    ]
    if supplementary_blocked:
        # The wall-clock allowance is exhausted: neither another supplement
        # nor a delegation that could propose one may be offered.
        opts = [
            opt for opt in opts
            if str(opt.action.get("action") or "")
            not in {"supplementary", "let_pi_decide"}
        ]
        if not opts:
            # Some hosts only had a supplementary option.  Offer the one
            # current-evidence decision their gate supports instead of
            # crashing the wait with an empty question.
            fallback = {
                "annotation": {"action": "confirm", "overrides": []},
                "direction": {
                    "action": "select", "selections": [],
                    "decision_outcome": "none_selected",
                },
                "integration": {"action": "finalize"},
            }.get(gate)
            if fallback is not None:
                opts = [_option(
                    "Decide with the current evidence", fallback,
                )]
    opts = opts[:4]
    if not opts:
        raise ValueError(f"no actionable options for {gate}")
    single_host_fallback = (
        len(opts) == 1
        and (
            gate == "annotation"
            or (
                gate in ("direction", "integration")
                and not _candidate_options(state, gate)
                and not delegation_allowed
            )
        )
    )
    if len(opts) < 2 and not single_host_fallback:
        raise ValueError(f"fewer than two actionable options for {gate}")
    no_timer_fallback = (
        len(opts) == 1 and gate in ("direction", "integration")
    )
    recommended: Optional[int] = None
    if isinstance(recommendation, dict):
        for index, option in enumerate(opts):
            if option.action == recommendation:
                recommended = index
                break
            if (
                gate == "annotation"
                and recommendation.get("action") == "accept_pi_labels"
                and option.action.get("action") == "confirm"
            ):
                recommended = index
                break
    category = "hard" if hard_trigger else citations["category"]
    text = question_text or (
        f"The {gate.replace('_', ' ')} gate needs the PI's decision."
    )
    why = citation_input["why_asking"].strip() or reason
    question = EscalationQuestion(
        text=text[:2000],
        options=opts,
        recommended=recommended,
        cited_red_lines=citation_input["cited_red_lines"],
        cited_objective_id=citation_input["cited_objective_id"],
        why_asking=why[:2000],
        impact_if_wrong=(
            "The decision changes who proceeds and what is recorded for this gate."
        ),
    )
    row = EscalationRequest(
        context="gate",
        gate=gate_value,
        gate_instance_id=context.get("instance_id"),
        round_number=int(context.get("round_number", state.current_round) or 0),
        stage=str(context.get("stage") or ""),
        question=question,
        hard_trigger=hard_trigger,
        category=category,
        unknown_authority_ids=citations["unknown_authority_ids"],
        cited_red_lines=citations["cited_red_lines"],
        cited_objective_id=citations["cited_objective_id"],
        mode=effective.autonomy,
        mandate_version=int(effective.version),
        mandate_snapshot=effective.model_copy(deep=True),
    )
    if hard_trigger and proposed_category == "authority":
        row.result_summary = {**(row.result_summary or {}), "proposed_category": "authority"}

    if no_timer_fallback:
        # Documented narrow exception: no candidate direction/integration
        # action exists and authority/hard handling forbids delegation. Do not
        # invent a choice or duplicate a terminal action to fill the question;
        # this host question never times out.
        row.soft_timeout_seconds = None
        row.deadline_at = None
        row.paused_remaining_seconds = None
        return row
    if (
        effective.autonomy == "tiered"
        and category == "judgement"
        and not citations["unknown_authority_reference"]
        and recommended is not None
    ):
        timer_recommendation = (
            opts[recommended].action
            if recommended is not None
            else recommendation
        )
        if (
            timer_applicable(gate, timer_recommendation)
            and effective.soft_escalation_timeout_seconds >= 0
        ):
            row.soft_timeout_seconds = int(
                effective.soft_escalation_timeout_seconds
            )
            row.deadline_at = utcnow() + timedelta(
                seconds=effective.soft_escalation_timeout_seconds
            )
    reject_stale_timer_deadline(state, row)
    return row


def _batch_recommended_action(question: EscalationQuestion) -> Optional[Dict[str, Any]]:
    """Return the recommended batch action, or None when a timer cannot apply it.

    A timer may only apply a legal judgement action: never cohort consent, a
    budget extension, or an unspecified change request.
    """
    recommended = getattr(question, "recommended", None)
    if not isinstance(recommended, int) or isinstance(recommended, bool):
        return None
    if not (0 <= recommended < len(question.options)):
        return None
    action = dict(question.options[recommended].action or {})
    if not action or action.get("accept_design") or action.get("extension_cycles"):
        return None
    control = str(action.get("control_action") or action.get("action") or "")
    if control in {"stop", "end_analysis"}:
        provided = str(action.get("continuation") or "")
        if provided and provided != "end_analysis":
            # The option contradicts its own terminal control; do not arm a
            # timer that would have to choose one interpretation for the user.
            return None
    if control in {
        "continue", "close_with_limitations", "close_review", "stop",
        "end_analysis",
    }:
        return action
    if control == "request_changes":
        if not str(
            action.get("requested_change")
            or action.get("requested_changes")
            or ""
        ).strip():
            return None
        return action
    return None


def _batch_review_timeout_policy(
    state: AnalysisState,
    mandate: ResearchMandate,
    question: EscalationQuestion,
    category: str,
    unknown_authority: bool,
    *,
    round_wait_seconds: Optional[int] = None,
) -> tuple[Optional[str], Optional[int], Optional[int]]:
    """Resolve the batch-review timer from the policy captured at review start.

    ``round_wait_seconds`` is the review-boundary capture supplied by the
    batch-review owner.  The live ``state.round_wait_seconds`` fallback only
    serves historical rows and direct callers that have no review record.

    Returns ``(timeout_source, timeout_seconds, captured_round_wait_seconds)``.
    ``timeout_seconds`` is ``-1`` for an explicitly indefinite timer and ``None``
    when no timer may be armed.
    """
    if category != "judgement" or unknown_authority:
        return None, None, None
    if _batch_recommended_action(question) is None:
        return None, None, None
    if mandate.autonomy == "manual":
        return None, None, None
    if mandate.autonomy == "tiered":
        if mandate.soft_escalation_timeout_seconds < 0:
            return None, None, None
        return "soft", int(mandate.soft_escalation_timeout_seconds), None
    # legacy: an explicit non-negative soft timeout overrides the normal wait;
    # the default -1 inherits the round wait captured when the review started.
    if mandate.soft_escalation_timeout_seconds >= 0:
        return "soft", int(mandate.soft_escalation_timeout_seconds), None
    captured_round_wait = (
        int(round_wait_seconds)
        if round_wait_seconds is not None
        else int(state.round_wait_seconds)
    )
    return "round_wait", captured_round_wait, captured_round_wait


def build_batch_review_escalation(
    state: AnalysisState,
    *,
    dispatch_id: str,
    review_id: str,
    batch_id: str,
    question: EscalationQuestion,
    mandate: ResearchMandate,
    hard_trigger: Optional[str] = None,
    proposed_category: Optional[str] = None,
    context_extra: Optional[Dict[str, Any]] = None,
    round_number: Optional[int] = None,
    stage: str = "",
    round_wait_seconds: Optional[int] = None,
) -> EscalationRequest:
    """Build one batch-review question with the review's captured policy.

    ``round_wait_seconds`` must be the value captured when the review began so
    a later session edit cannot move the inherited legacy timer.
    """
    citations = classify_escalation(
        mandate, question, proposed_category=proposed_category,
    )
    category = "hard" if hard_trigger else citations["category"]
    row = EscalationRequest(
        context="batch_review",
        gate=None,
        gate_instance_id=batch_review_context_key(dispatch_id, review_id),
        dispatch_id=dispatch_id,
        review_id=review_id,
        round_number=(
            int(state.current_round or 0)
            if round_number is None else int(round_number)
        ),
        stage=str(stage or ""),
        question=question,
        hard_trigger=hard_trigger,
        category=category,
        unknown_authority_ids=citations["unknown_authority_ids"],
        cited_red_lines=citations["cited_red_lines"],
        cited_objective_id=citations["cited_objective_id"],
        mode=mandate.autonomy,
        mandate_version=int(mandate.version),
        mandate_snapshot=mandate.model_copy(deep=True),
        result_summary={
            "batch_id": batch_id,
            "dispatch_id": dispatch_id,
            "review_id": review_id,
            "phase": "published",
            **(context_extra or {}),
        },
    )
    if hard_trigger and proposed_category == "authority":
        row.result_summary = {**(row.result_summary or {}), "proposed_category": "authority"}

    source, timeout_seconds, captured_wait = _batch_review_timeout_policy(
        state, mandate, question, category,
        citations["unknown_authority_reference"],
        round_wait_seconds=round_wait_seconds,
    )
    row.timeout_source = source
    row.timeout_seconds = timeout_seconds
    row.captured_round_wait_seconds = captured_wait
    if timeout_seconds is not None and timeout_seconds >= 0:
        row.soft_timeout_seconds = int(timeout_seconds)
        row.deadline_at = utcnow() + timedelta(seconds=int(timeout_seconds))
    else:
        row.soft_timeout_seconds = None
        row.deadline_at = None
    reject_stale_timer_deadline(state, row)
    return row


def host_question_ready(row) -> bool:
    summary = row.result_summary or {}
    return (
        summary.get("phase") == "ready"
        and summary.get("ready_question_revision") == int(row.question_revision or 1)
    )


def acknowledge_host_questions(state) -> None:
    """Expose exact host questions only after a save or a verified disk load."""
    for row in state.escalations or []:
        if row.status != "open" or (row.result_summary or {}).get("subcontext") not in {
            "run_budget", "integration_conclusion_readiness",
        }:
            continue
        row.result_summary = {
            **(row.result_summary or {}), "phase": "ready",
            "ready_question_revision": int(row.question_revision or 1),
        }
