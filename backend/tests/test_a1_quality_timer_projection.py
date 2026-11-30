"""A1 quality classification/B5b timer protection and A4 projection reuse."""
from __future__ import annotations

import pytest

from backend.models.schemas import (
    EscalationQuestion, EscalationRequest, ResearchMandate, RoundResult,
)
from backend.services import escalations, research_mandate, unattended_policy
from backend.services.gate_actions import GateActionError, apply_gate_action
from backend.services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    gate_context,
    mark_gate_protocol_ready,
    native_human_reason,
    publish_gate_presentation,
    rearm_gate_presentation,
)
from backend.tests.test_phase1_mandate_escalation_core import (
    _annotation_state, _state,
)
from backend.tests.test_phase4_review_readiness_budget import _claim, _link


def _quality_state(*, autonomy="legacy", b5b=None, soft=5):
    """A state whose only annotation issue is the known-quality validation one."""
    state = _state(current_round=1)
    annotation = _annotation_state()
    annotation.validation_status = "failed"
    for cluster in annotation.cluster_annotations:
        cluster.confidence = "high"
    state.annotation_state = annotation
    state.research_mandate = ResearchMandate(
        autonomy=autonomy,
        unattended_hard_wait_seconds=b5b,
        soft_escalation_timeout_seconds=soft,
    )
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    bind_gate_mandate(state, "annotation")
    return state


def _annotation_row(state):
    context = gate_context(state, "annotation")
    row = escalations.build_safe_escalation(
        state,
        "annotation",
        reason="annotation quality",
        context=context,
        mandate=state.research_mandate,
        recommendation={"action": "accept_pi_labels"},
    )
    return escalations.enqueue_escalation(state, row)


def _direction_row(state, row_id="row-direction"):
    return EscalationRequest(
        id=row_id,
        context="gate",
        gate="direction",
        gate_instance_id="direction-instance",
        round_number=1,
        stage="exploration",
        status="open",
        category="judgement",
        mode="manual",
        question=EscalationQuestion(
            text="Choose a direction",
            options=[
                {"label": "A", "action": {
                    "action": "select",
                    "selections": [{"direction": "A", "notes": ""}],
                }},
                {"label": "B", "action": {
                    "action": "select", "selections": [],
                }},
            ],
            recommended=0,
        ),
        mandate_snapshot=state.research_mandate.model_copy(deep=True),
    )


def _reasons(state):
    context = gate_context(state, "annotation")
    return research_mandate.blocking_reasons(
        state, {**context, "gate": "annotation"},
    )


def test_quality_codes_are_disclosed_but_not_human_holds():
    assert research_mandate.QUALITY_REASON_CODES == {
        "annotation_validation_failed",
        "annotation_partition_unverified",
        "core_claim_contradiction",
        "conclusion_readiness_assessment_failed",
    }
    state = _quality_state()
    by_code = {reason["code"]: reason for reason in _reasons(state)}
    assert by_code["annotation_validation_failed"]["quality"] is True
    assert by_code["annotation_validation_failed"]["requires_human"] is False

    # An unlisted reason remains a human hold; the classification is not a
    # blanket "every known trigger is soft".
    unknown = research_mandate.blocking_reasons(state, {
        "gate": "annotation",
        "trigger_reasons": [{"code": "unlisted_trigger", "detail": "x"}],
    })
    recorded = {reason["code"]: reason for reason in unknown}
    assert recorded["unlisted_trigger"]["requires_human"] is True
    assert recorded["unlisted_trigger"]["quality"] is False


def test_mixed_authorization_keeps_the_human_hold_over_quality():
    state = _quality_state(autonomy="legacy", b5b=0)
    row = escalations.build_safe_escalation(
        state,
        "annotation",
        reason="annotation quality and citation",
        context=gate_context(state, "annotation"),
        mandate=state.research_mandate,
        why_asking="Review [red_line:absent] before confirming.",
        recommendation={"action": "accept_pi_labels"},
    )
    row = escalations.enqueue_escalation(state, row)
    reasons = research_mandate.blocking_reasons(state, row)
    by_code = {reason["code"]: reason for reason in reasons}
    assert by_code["unknown_authority_reference"]["requires_human"]
    assert by_code["annotation_validation_failed"]["quality"]
    assert escalations.timer_blocking_reason(state, row)["code"] == (
        "unknown_authority_reference"
    )
    assert row.deadline_at is None and row.soft_timeout_seconds is None


def test_b5b_opt_in_rejects_quality_and_blocks_publication_fallback():
    # A tiered mode would otherwise arm its ordinary soft timer at publication.
    state = _quality_state(autonomy="tiered", b5b=0, soft=0)
    row = _annotation_row(state)
    assert row.category == "judgement"
    assert unattended_policy.choice(state, row) is None
    assert unattended_policy.quality_timer_hold(state, row)["code"] == (
        "annotation_validation_failed"
    )
    # Publication and re-arm cannot fall back to an ordinary clock.
    assert row.deadline_at is None and row.soft_timeout_seconds is None
    row.deadline_at = escalations.utcnow()
    row.paused_remaining_seconds = 5.0
    escalations.rearm_paused_timer(row, state)
    assert row.deadline_at is None and row.soft_timeout_seconds is None


def test_b5b_off_keeps_the_modes_existing_timer_but_consume_reverifies():
    state = _quality_state(autonomy="tiered", b5b=None, soft=0)
    row = _annotation_row(state)
    assert row.soft_timeout_seconds == 0 and row.deadline_at is not None
    # Re-arm is the mode's ordinary timer rule; the reason is still disclosed.
    row.deadline_at = None
    row.paused_remaining_seconds = 5.0
    escalations.rearm_paused_timer(row, state)
    assert row.deadline_at is not None
    # Consumption re-verifies and withholds the timer answer.
    assert escalations.apply_expiry_checks(state, row) == "annotation_risk"
    assert row.deadline_at is None and row.category == "hard"


def test_b5b_off_legacy_zero_wait_executes_and_records_the_limitation():
    state = _quality_state(autonomy="legacy", b5b=None)
    assert native_human_reason(state, "annotation") is None
    published = publish_gate_presentation(state, "annotation", wait_seconds=0)
    assert published["wait_seconds"] == 0 and not published["hard_wait"]
    assert published["deadline_at"]

    assert not state.sandbox_state.get("conclusion_limitations")
    apply_gate_action(
        state, "annotation", {"action": "accept_pi_labels"},
        actor="timer", decision_id="legacy-zero-wait",
    )
    limitations = state.sandbox_state["conclusion_limitations"]
    assert limitations[-1]["trigger"] == "annotation_validation_failed"
    assert limitations[-1]["accepted_by"] == "timer"
    assert limitations[-1]["policy_code"] == "ordinary_timer"
    assert "annotation validation status=failed" in limitations[-1]["detail"]
    from backend.services.report.quality import build_quality_disclosures

    disclosures = build_quality_disclosures(state)
    structured = disclosures["phase4_disclosures"]["conclusion_limitations"]
    assert structured[-1]["accepted_by"] == "timer"
    assert structured[-1]["policy_code"] == "ordinary_timer"
    narrative = "\n".join(disclosures["cautions"])
    assert "Ordinary countdown expired" in narrative
    assert "annotation validation status=failed" in narrative
    # The internal policy token stays in the structured audit, not the prose.
    assert "ordinary_timer" not in narrative


def test_legacy_round_timer_records_the_core_contradiction_limitation():
    state = _state(current_round=2)
    state.claims = [_claim("core", core=True)]
    state.evidence_links = [_link("link", "core", source_valid=False)]
    state.round_results = [
        RoundResult(round_number=2, phase="innovation", claim_ids=["core"]),
    ]
    begin_gate_context(state, "round_acceptance", round_number=2)
    result = apply_gate_action(
        state, "round_acceptance", {"action": "continue"},
        actor="timer", decision_id="legacy-round-timer",
    )
    assert result.record is not None
    limitations = state.sandbox_state["conclusion_limitations"]
    assert limitations[-1]["trigger"] == "core_claim_contradiction"
    assert limitations[-1]["accepted_by"] == "timer"
    assert limitations[-1]["policy_code"] == "ordinary_timer"
    assert "stored=False" in limitations[-1]["detail"]
    # The pre-answer reason read did not persist a trigger row.
    assert state.ledger_triggers == []


def test_b5b_opt_in_legacy_native_zero_wait_and_rearm_wait_for_the_user():
    state = _quality_state(autonomy="legacy", b5b=0)
    reason = native_human_reason(state, "annotation")
    assert reason is not None and reason["code"] == "annotation_validation_failed"
    published = publish_gate_presentation(state, "annotation", wait_seconds=0)
    assert published["hard_wait"] and published["wait_seconds"] == -1
    assert not published["deadline_at"]

    context = gate_context(state, "annotation")
    context["paused_remaining_seconds"] = 5.0
    context["deadline_at"] = None
    assert rearm_gate_presentation(state, "annotation")
    assert context["wait_seconds"] == -1 and context["hard_wait"]
    assert context["deadline_at"] is None
    # A human-only reason keeps its own code precedence.
    context["recovery_requires_user"] = True
    assert native_human_reason(state, "annotation")["code"] == "recovery_requires_user"


def test_recovery_reverifies_quality_under_b5b_but_allows_the_ordinary_rule():
    state = _quality_state(autonomy="legacy", b5b=0)
    row = _annotation_row(state)
    row.status, row.answered_by = "timed_out", "timer"
    row.answer = {"action": "accept_pi_labels"}
    row.answer_digest = escalations.answer_digest(
        {"action": row.answer, "answered_by": "timer"},
    )
    with pytest.raises(GateActionError):
        escalations.validate_recovered_timer_action(
            state, "annotation", row, {"action": "accept_pi_labels"},
        )

    ordinary = _quality_state(autonomy="legacy", b5b=None)
    row = _annotation_row(ordinary)
    row.status, row.answered_by = "timed_out", "timer"
    row.answer = {"action": "accept_pi_labels"}
    assert escalations.validate_recovered_timer_action(
        ordinary, "annotation", row, {"action": "accept_pi_labels"},
    ) == {"action": "accept_pi_labels"}


def test_old_or_revoked_questions_do_not_gain_the_opt_in_hold():
    # A question published while B5b was off keeps the ordinary rule even if a
    # later session edit enables it.
    state = _quality_state(autonomy="tiered", b5b=None, soft=0)
    row = _annotation_row(state)
    state.research_mandate = ResearchMandate(
        autonomy="tiered", unattended_hard_wait_seconds=0,
        soft_escalation_timeout_seconds=0,
    )
    assert unattended_policy.opt_in_seconds(state, row) is None
    assert unattended_policy.quality_timer_hold(state, row) is None
    assert not escalations.reject_stale_timer_deadline(state, row)

    # An explicit revocation returns the ordinary rules as well.
    revoked = _quality_state(autonomy="tiered", b5b=0, soft=0)
    row = _annotation_row(revoked)
    row.result_summary = {
        **(row.result_summary or {}), "unattended_revoked": True,
    }
    assert unattended_policy.quality_timer_hold(revoked, row) is None
    assert not escalations.reject_stale_timer_deadline(revoked, row)


def test_projection_reuses_only_the_exact_open_question(monkeypatch):
    state = _quality_state(autonomy="manual", b5b=None)
    row = _annotation_row(state)
    context = gate_context(state, "annotation")
    mark_gate_protocol_ready(
        state, "annotation", ready=True, escalation_id=row.id,
        question_revision=row.question_revision,
        instance_id=context["instance_id"],
    )
    state.escalations.append(_direction_row(state))

    calls = []
    original = research_mandate._evaluate_trigger_reasons

    def counting(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(research_mandate, "_evaluate_trigger_reasons", counting)

    state.to_api_dict(include_messages=False)
    # One evaluation for each of the two open questions; the active row's
    # second read (gate protocol) reuses the first.
    assert calls.count("annotation") == 1
    assert calls.count("direction") == 1

    # The memo belongs to that one projection only.
    calls.clear()
    state.to_api_dict(include_messages=False)
    assert calls.count("annotation") == 1
    assert calls.count("direction") == 1


def test_rowless_native_gate_reuses_its_own_reasons_only_in_that_projection(
    monkeypatch,
):
    state = _quality_state(autonomy="manual", b5b=None)
    calls = []
    original = research_mandate._evaluate_trigger_reasons

    def counting(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(research_mandate, "_evaluate_trigger_reasons", counting)
    state.to_api_dict(include_messages=False)
    assert calls.count("annotation") == 1
    state.to_api_dict(include_messages=False)
    assert calls.count("annotation") == 2


def test_reason_only_projection_is_side_effect_free():
    state = _state(current_round=2)
    state.claims = [_claim("core", core=True)]
    state.evidence_links = [_link("link", "core", source_valid=False)]
    state.round_results = [
        RoundResult(round_number=2, phase="innovation", claim_ids=["core"]),
    ]
    context = begin_gate_context(
        state, "round_acceptance", round_number=2,
    )
    reasons = research_mandate.blocking_reasons(
        state, {**context, "gate": "round_acceptance"},
    )
    assert any(
        reason["code"] == "core_claim_contradiction" and reason["quality"]
        for reason in reasons
    )
    assert state.ledger_triggers == []
    assert not (state.sandbox_state or {}).get("conclusion_limitations")


def test_report_preserves_unattended_policy_and_manual_attribution():
    from backend.services.conclusion_readiness import record_user_limitation_acceptance
    from backend.services.report.quality import build_quality_disclosures

    state = _state(current_round=2)
    policy = "unattended:annotation:sample_count_conflict"
    record_user_limitation_acceptance(
        state, trigger_code="sample_count_conflict",
        trigger_detail="Observed sample counts differ from the design",
        round_number=2, lineage_id="main", decision_id="timer-decision",
        actor="timer", policy_code=policy,
    )
    record_user_limitation_acceptance(
        state, trigger_code="conclusion_not_ready",
        trigger_detail="conclusion readiness is incomplete",
        round_number=2, lineage_id="main", decision_id="user-decision",
    )
    disclosures = build_quality_disclosures(state)
    structured = disclosures["phase4_disclosures"]["conclusion_limitations"]
    assert structured[-2]["accepted_by"] == "timer"
    assert structured[-2]["policy_code"] == policy
    assert structured[-1]["accepted_by"] == "user"
    narrative = "\n".join(disclosures["cautions"])
    assert f"Timer ({policy}) accepted a limitation" in narrative
    assert (
        "User accepted a conclusion-readiness/core-contradiction limitation"
        in narrative
    )
