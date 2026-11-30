"""Bounded timeout decisions on the exact escalation question published to the PI."""
from __future__ import annotations

from datetime import timedelta
from typing import Any, Optional

from backend.services.escalations import answer_digest, timer_action_for_gate, timer_applicable, timer_remaining_seconds, utcnow
from backend.services.research_mandate import blocking_reasons
from backend.models.schemas import TaskStatus


def question_digest(row) -> str:
    summary = row.result_summary or {}
    return answer_digest({
        "row": row.id, "gate_instance": row.gate_instance_id, "dispatch": row.dispatch_id,
        "review": row.review_id, "round": row.round_number, "stage": row.stage,
        "fingerprint": summary.get("fingerprint"), "result_identity": summary.get("result_identity"),
        "mandate_version": row.mandate_version, "question": row.question.model_dump(mode="json"),
    })


def _recommended_index(row) -> Optional[int]:
    index = row.question.recommended
    if type(index) is int and 0 <= index < len(row.question.options):
        return index
    return None


def opt_in_seconds(state, row, *, committed_receipt=False) -> Optional[int]:
    """The explicit B5b window captured for this question, or None when off.

    The captured snapshot owns what the user saw; the live policy may only
    disable it (never enable an already-published question retroactively) and
    only an explicit revocation marks it off after publication.
    """
    timeout = getattr(
        getattr(row, "mandate_snapshot", None),
        "unattended_hard_wait_seconds", None,
    )
    if type(timeout) is not int or timeout < 0:
        return None
    if (getattr(row, "result_summary", None) or {}).get("unattended_revoked"):
        return None
    if not committed_receipt and getattr(
        getattr(state, "research_mandate", None),
        "unattended_hard_wait_seconds", None,
    ) is None:
        return None
    return timeout


def quality_timer_hold(
    state, row, reasons=None,
) -> Optional[dict[str, Any]]:
    """The quality reason that forbids this question's ordinary fallback timer.

    While B5b's explicit opt-in owns automatic handling, a known-quality
    reason blocks ``choice``.  The mode's ordinary timer must not answer in its
    place at publication, re-arm, consumption or receipt recovery.  With the
    opt-in off (or explicitly revoked) the quality reason alone keeps the
    mode's existing rules, so no hold is returned.
    """
    if row is None or opt_in_seconds(state, row) is None:
        return None
    if reasons is None:
        reasons = blocking_reasons(state, row)
    return next(
        (reason for reason in reasons if reason.get("quality")),
        None,
    )


def choice(
    state, row, *, committed_receipt=False, reasons=None,
) -> Optional[dict[str, Any]]:
    """Select a unique published option using the policy frozen for this question.

    ``reasons`` lets one read-only projection reuse the exact reasons it has
    already computed for this same question.  Callers that consume an answer
    pass nothing and therefore re-evaluate the question afresh.
    """
    if (opt_in_seconds(
            state, row, committed_receipt=committed_receipt,
        ) is None
            or row.category == "authority"
            or getattr(row, "pending_text_proposal", None) or row.followup_question):
        return None
    if reasons is None:
        reasons = blocking_reasons(state, row)
    # Known-quality reasons are disclosed, not delegated: the opt-in may not
    # answer them on the user's behalf.
    if any(
        reason["requires_human"] or reason.get("quality")
        for reason in reasons
    ):
        return None
    codes = {reason["code"] for reason in reasons}
    summary = row.result_summary or {}
    subcontext = summary.get("subcontext")
    context = subcontext if row.context == "gate" and subcontext else row.context
    options = [option.action for option in row.question.options]
    recommended = _recommended_index(row)
    if row.context == "mid_batch":
        from backend.workflow.agent_nodes.mid_batch import MID_BATCH_CONTINUE, normalize_mid_batch_action

        if row.category != "judgement" or codes or recommended is None:
            return None
        action = options[recommended]
        try:
            normalized = normalize_mid_batch_action(action)
        except ValueError:
            return None
        guidance = normalized.get("guidance")
        supplied = [action[k] for k in ("guidance", "text", "response", "answer") if action.get(k)]
        if (set(action) - {"action", "guidance", "response", "text", "answer"}
                or normalized.get("action") != MID_BATCH_CONTINUE or not supplied
                or any(not isinstance(v, str) or v.strip() != guidance for v in supplied)):
            return None
        matches = [i for i, candidate in enumerate(options) if candidate == action]
        code = "judgement"
    elif row.context == "batch_review" and codes and codes <= {
        "run_budget_exhausted", "execution_readiness", "execution_cycle_budget_exhausted",
    }:
        matches = [i for i, a in enumerate(options)
                   if a.get("control_action") == "close_review" and a.get("continuation") == "end_analysis"]
        code = "+".join(sorted(codes))
    elif subcontext == "run_budget" and row.gate == "round_acceptance" and codes == {"run_budget_exhausted"}:
        matches = [i for i, a in enumerate(options) if a == {"action": "accept_run_budget_limitations"}]
        code = "run_budget_exhausted"
    elif (subcontext == "integration_conclusion_readiness" and row.gate == "integration"
          and codes == {"conclusion_readiness_incomplete"}
          and not any("assessment_unavailable" in str(reason) for reason in summary.get("missing") or [])):
        matches = [i for i, a in enumerate(options) if a == {"action": "finalize_with_limitations"}]
        code = "conclusion_not_ready"
    elif (row.context == "gate" and not subcontext and row.gate in {"annotation", "direction", "round_acceptance", "integration"}
          and codes and codes <= {"sample_count_conflict", "annotation_low_confidence"} and recommended is not None):
        from backend.services.gate_actions import GateActionError, validate_gate_action

        action = timer_action_for_gate(row.gate, options[recommended])
        if not timer_applicable(row.gate, action):
            return None
        try:
            validate_gate_action(state, row.gate, action, actor="timer")
        except GateActionError:
            return None
        matches = [i for i, a in enumerate(options) if timer_action_for_gate(row.gate, a) == action]
        context, code = row.gate, "+".join(sorted(codes))
    else:
        return None
    if len(matches) != 1:
        return None
    index = matches[0]
    return {
        "action": dict(options[index]), "option_index": index,
        "question_revision": row.question_revision, "question_digest": question_digest(row),
        "policy_code": f"unattended:{context}:{code}",
    }


def arm(state, row, *, restart=False) -> bool:
    """Bind once at publication. A changed question cannot inherit its predecessor's expiry."""
    if row.status != "open":
        return False
    selected = choice(state, row)
    summary = row.result_summary or {}
    binding = summary.get("unattended_policy")
    if binding and not restart:
        if not selected or selected != binding:
            row.timeout_source = row.timeout_seconds = None
            row.deadline_at = row.paused_remaining_seconds = row.soft_timeout_seconds = None
        return bool(selected and selected == binding)
    if not selected:
        if row.context == "mid_batch" and getattr(row.mandate_snapshot, "unattended_hard_wait_seconds", None) is not None:
            row.deadline_at = row.paused_remaining_seconds = row.soft_timeout_seconds = None
        return False
    row.result_summary = {**summary, "unattended_policy": selected}
    row.timeout_source = "unattended"
    row.timeout_seconds = row.mandate_snapshot.unattended_hard_wait_seconds
    row.soft_timeout_seconds = row.timeout_seconds
    row.paused_remaining_seconds = None
    row.deadline_at = utcnow() + timedelta(seconds=row.soft_timeout_seconds)
    return True


def revoke_unattended_timers(state) -> None:
    """Close policy clocks with the mandate edit. Ordinary escalation clocks keep their existing deadline."""
    for row in state.escalations:
        if row.status not in {"open", "queued"} or not getattr(row, "mandate_snapshot", None):
            continue
        summary = row.result_summary or {}
        if summary.get("unattended_policy"):
            row.timeout_source = row.timeout_seconds = None
            row.deadline_at = row.paused_remaining_seconds = row.soft_timeout_seconds = None
        if row.mandate_snapshot.unattended_hard_wait_seconds is not None:
            row.result_summary = {**summary, "unattended_revoked": True}


def bound_choice(
    state, row, *, reasons=None,
) -> Optional[dict[str, Any]]:
    """Verify the B5b binding on the current published question.

    Expiry consumption and the V1 status projection share this check: the
    exact policy, question revision and visible owner must still be current.
    Only ``due_choice`` additionally requires the captured clock to have
    reached its deadline.  The projection passes its already computed reasons
    so this read does not re-evaluate the question.
    """
    binding = (row.result_summary or {}).get("unattended_policy")
    if (state.status in {TaskStatus.PAUSED, TaskStatus.STOPPED, TaskStatus.FAILED, TaskStatus.COMPLETED}
            or state.round_loop.user_summary_requested
            or not binding or row.status != "open" or row.publication_pending
            or row.paused_remaining_seconds is not None or row.deadline_at is None):
        return None
    if row.context in {"batch_review", "mid_batch"}:
        shown = (state.public_batch_review_projection() if row.context == "batch_review"
                 else state.public_mid_batch_park_projection())
        if not shown or not shown.get("ready") or shown.get("escalation_id") != row.id:
            return None
    elif (row.result_summary or {}).get("subcontext"):
        from backend.services.escalations import host_question_ready
        if not host_question_ready(row):
            return None
    else:
        from backend.services.gate_decisions import gate_context
        ctx = gate_context(state, row.gate)
        if (not ctx.get("protocol_ready") or ctx.get("escalation_id") != row.id
                or ctx.get("instance_id") != row.gate_instance_id
                or ctx.get("question_revision") != row.question_revision):
            return None
    selected = choice(state, row, reasons=reasons)
    return selected if selected == binding else None


def due_choice(state, row) -> Optional[dict[str, Any]]:
    """The bound option only once the published clock has actually expired."""
    if timer_remaining_seconds(row) != 0:
        return None
    return bound_choice(state, row)


def receipt_matches(state, row) -> bool:
    """Cold replay may consume only the same timer action, option, revision and policy."""
    if row.answered_by != "timer" or row.status != "timed_out" or not row.answer:
        return False
    binding = (row.result_summary or {}).get("unattended_policy")
    # Mandate edits serialize against committing a timer receipt. An edit that
    # won first marked this still-open row revoked. Once the receipt won, the
    # captured policy remains the source for verifying its already-made choice.
    current = choice(state, row, committed_receipt=True)
    if not current or current != binding or current["policy_code"] != (row.result_summary or {}).get("policy_code"):
        return False
    projected = timer_action_for_gate(row.gate, current["action"]) if row.gate else None
    return row.answer == current["action"] or bool(projected and row.answer == projected)


async def expire_host_question(workflow, state, row) -> bool:
    """Commit the exact host option under the same receipt lock used by human answers."""
    from backend.services.escalations import _row_owner_ready, host_question_ready, open_escalation
    from backend.services.gate_decisions import record_gate_decision
    from backend.services.state_transaction import StateTransaction
    from backend.state import get_receipt_lock, sessions
    from backend.workflow.gate_protocol import pause_in_progress

    if not (row.result_summary or {}).get("unattended_policy") or timer_remaining_seconds(row) != 0:
        return False
    async with get_receipt_lock(str(state.id)):
        owner = sessions.get(str(state.id))
        if (owner is not None and owner is not state or open_escalation(state) is not row
                or state.status in {TaskStatus.COMPLETED, TaskStatus.STOPPED, TaskStatus.FAILED}
                or pause_in_progress(workflow, state) or state.round_loop.user_summary_requested
                or not host_question_ready(row) or not _row_owner_ready(state, row)):
            return False
        if row.publication_pending:
            return False
        selected = due_choice(state, row)
        if selected is None:
            tx = StateTransaction(state)
            try:
                row.deadline_at = row.paused_remaining_seconds = row.soft_timeout_seconds = None
                await workflow._send_state_sync(state, "unattended_timer_disabled", raise_on_save_error=True)
            except BaseException as exc:
                tx.rollback(exc)
                raise
            return False
        action = selected["action"]
        detail = {}
        if (row.result_summary or {}).get("subcontext") == "run_budget":
            from backend.services.run_budget_gate import validate_run_budget_action
            validated = validate_run_budget_action(state, row, action)
            detail["remaining_limitations"] = validated["remaining_limitations"]
        tx = StateTransaction(state)
        try:
            row.answer = dict(action)
            row.status, row.answered_by = "timed_out", "timer"
            row.answered_at = utcnow()
            row.answer_digest = answer_digest({"action": action, "answered_by": "timer"})
            row.resolution_phase = "received"
            row.deadline_at = None
            row.result_summary = {**row.result_summary, **detail, "actor": "timer", "policy_code": selected["policy_code"]}
            decision = record_gate_decision(
                state, gate=row.gate, actor="timer", action=action,
                decision_id=f"unattended:{row.id}:{row.question_revision}", escalation_id=row.id,
                gate_instance_id=row.gate_instance_id, round_number=row.round_number,
                mode=row.mode, mandate_version=row.mandate_version, stage=row.stage,
            )
            decision.policy_code = selected["policy_code"]
            row.decision_id = decision.id
            await workflow._send_state_sync(state, "unattended_gate_answer", raise_on_save_error=True)
        except BaseException as exc:
            tx.rollback(exc)
            raise
        return True


async def reopen_unverified_receipt(workflow, state, row, *, park=None) -> bool:
    """Return an unapplied, unverifiable timer receipt to its original question."""
    from backend.services.escalations import reopen_invalid_timer_answer
    from backend.services.state_transaction import StateTransaction
    from backend.state import get_receipt_lock, sessions
    from backend.workflow.gate_protocol import pause_in_progress

    def needs_reopening():
        if (row is None or row.status != "timed_out" or row.answered_by != "timer"
                or row.resolution_phase in {"applied", "consumed"}):
            return False
        if park is not None:
            if not (row.result_summary or {}).get("unattended_policy") or park.resolution_phase in {"applied", "consumed"}:
                return False
            if (park.question_revision != row.question_revision or park.answer_digest != row.answer_digest
                    or park.answer_action != row.answer or park.answered_by != "timer"):
                return True
        return not receipt_matches(state, row)

    if not needs_reopening():
        return False
    async with get_receipt_lock(str(state.id)):
        owner = sessions.get(str(state.id))
        if (owner is not None and owner is not state or state.round_loop.user_summary_requested
                or state.status in {TaskStatus.STOPPED, TaskStatus.COMPLETED, TaskStatus.FAILED}
                or pause_in_progress(workflow, state) or not needs_reopening()
                or not any(item is row for item in state.escalations)):
            return False
        tx = StateTransaction(state)
        try:
            reopen_invalid_timer_answer(state, row)
            summary = dict(row.result_summary or {})
            summary.pop("policy_code", None)
            row.result_summary = {**summary, "phase": "published"}
            if park is not None:
                park.status = "pending"
                park.answered_by = park.answered_at = park.answer_digest = park.answer_option_index = None
                park.answer_action, park.answer_text = {}, ""
                park.resolution_phase = park.policy_code = None
                park.question_revision = row.question_revision
            with row.publishing():
                await workflow._send_state_sync(state, "unattended_timer_reopened", raise_on_save_error=True)
        except BaseException as exc:
            tx.rollback(exc)
            raise
        return True
