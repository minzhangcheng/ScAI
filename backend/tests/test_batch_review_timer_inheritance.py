"""E: legacy batch-review timers inherit the round wait captured at review start."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from backend.models.schemas import (
    AnalysisState,
    EscalationOption,
    EscalationQuestion,
    GateDecisionRecord,
    ResearchMandate,
    TaskStatus,
)
from backend.services.config_io import apply_resolved_mandate_defaults
from backend.services.escalations import build_batch_review_escalation


def _state(round_wait_seconds: int) -> AnalysisState:
    return AnalysisState(
        id="e-batch",
        user_id="u",
        status=TaskStatus.WAITING_INPUT,
        round_wait_seconds=round_wait_seconds,
        current_round=2,
    )


def _question(*, control: str = "close_review", recommended: int | None = 0,
              requested_change: str = "") -> EscalationQuestion:
    action = {"control_action": control}
    if control == "request_changes":
        action["requested_change"] = requested_change
    return EscalationQuestion(
        text="Review the batch",
        options=[
            EscalationOption(label="Apply", description="", action=dict(action)),
            EscalationOption(
                label="Keep open", description="",
                action={"control_action": "close_review", "continuation": "continue"},
            ),
        ],
        recommended=recommended,
        why_asking="w",
        impact_if_wrong="i",
    )


def _build(state, mandate, question, *, hard_trigger=None, category=None,
           round_wait_seconds=None):
    return build_batch_review_escalation(
        state,
        dispatch_id="disp-1",
        review_id="review-1",
        batch_id="batch-1",
        question=question,
        mandate=mandate,
        hard_trigger=hard_trigger,
        proposed_category=category,
        round_number=2,
        stage="stage2",
        round_wait_seconds=round_wait_seconds,
    )


def test_legacy_soft_minus_one_inherits_zero_round_wait():
    row = _build(_state(0), ResearchMandate(autonomy="legacy", soft_escalation_timeout_seconds=-1), _question())
    assert row.timeout_source == "round_wait"
    assert row.timeout_seconds == 0
    assert row.captured_round_wait_seconds == 0
    assert row.soft_timeout_seconds == 0
    assert row.deadline_at is not None


def test_filtered_model_option_cannot_retarget_an_immediate_legacy_timer():
    from backend.agents.pi.execution_review_batch import normalize_escalation_question

    raw = {
        "text": "How should the batch end?",
        "options": [
            {"label": "Invalid for Stage 2", "action": {
                "control_action": "close_review", "continuation": "stage2_planning",
            }},
            {"label": "Continue", "action": {
                "control_action": "close_review", "continuation": "continue_workflow",
            }},
            {"label": "Stop", "action": {
                "control_action": "close_review", "continuation": "end_analysis",
            }},
        ],
        "recommended": 1,
    }
    parsed = normalize_escalation_question(raw, plan_stage="stage2")
    question = EscalationQuestion.model_validate(parsed)
    row = _build(_state(0), ResearchMandate(autonomy="legacy"), question)

    assert [option.label for option in row.question.options] == ["Continue", "Stop"]
    assert row.deadline_at is None
    assert row.question.recommended is None


def test_legacy_soft_minus_one_inherits_positive_round_wait():
    row = _build(_state(45), ResearchMandate(autonomy="legacy", soft_escalation_timeout_seconds=-1), _question())
    assert row.timeout_source == "round_wait"
    assert row.soft_timeout_seconds == 45
    assert row.deadline_at is not None


def test_legacy_soft_minus_one_inherits_indefinite_round_wait():
    row = _build(_state(-1), ResearchMandate(autonomy="legacy", soft_escalation_timeout_seconds=-1), _question())
    assert row.timeout_source == "round_wait"
    assert row.timeout_seconds == -1
    assert row.soft_timeout_seconds is None
    assert row.deadline_at is None


def test_legacy_explicit_soft_timeout_overrides_round_wait():
    row = _build(_state(0), ResearchMandate(autonomy="legacy", soft_escalation_timeout_seconds=7), _question())
    assert row.timeout_source == "soft"
    assert row.soft_timeout_seconds == 7
    assert row.deadline_at is not None


def test_manual_never_arms_a_batch_timer():
    row = _build(_state(0), ResearchMandate(autonomy="manual", soft_escalation_timeout_seconds=7), _question())
    assert row.timeout_source is None
    assert row.soft_timeout_seconds is None
    assert row.deadline_at is None


def test_tiered_keeps_indefinite_for_minus_one_and_uses_soft_otherwise():
    indefinite = _build(_state(0), ResearchMandate(autonomy="tiered", soft_escalation_timeout_seconds=-1), _question())
    assert indefinite.timeout_source is None
    assert indefinite.deadline_at is None
    timed = _build(_state(0), ResearchMandate(autonomy="tiered", soft_escalation_timeout_seconds=5), _question())
    assert timed.timeout_source == "soft"
    assert timed.soft_timeout_seconds == 5


def test_hard_and_authority_questions_never_inherit_a_timer():
    legacy = ResearchMandate(autonomy="legacy", soft_escalation_timeout_seconds=-1)
    hard = _build(_state(0), legacy, _question(), hard_trigger="cohort_declaration")
    assert hard.category == "hard"
    assert hard.deadline_at is None
    authority = _build(_state(0), legacy, _question(), category="authority")
    assert authority.category == "authority"
    assert authority.deadline_at is None


def test_invalid_or_illegal_recommendation_disables_inheritance():
    legacy = ResearchMandate(autonomy="legacy", soft_escalation_timeout_seconds=-1)
    assert _build(_state(0), legacy, _question(recommended=None)).deadline_at is None
    assert _build(
        _state(0), legacy, _question(control="request_changes", requested_change=""),
    ).deadline_at is None
    consent = EscalationQuestion(
        text="q",
        options=[
            EscalationOption(label="a", description="", action={"accept_design": True}),
            EscalationOption(label="b", description="", action={"control_action": "close_review"}),
        ],
        recommended=0,
        why_asking="w",
        impact_if_wrong="i",
    )
    assert _build(_state(0), legacy, consent).deadline_at is None


def test_legacy_inheritance_uses_review_captured_round_wait():
    # The review-boundary capture wins over a later live session edit.
    row = _build(
        _state(0),
        ResearchMandate(autonomy="legacy", soft_escalation_timeout_seconds=-1),
        _question(),
        round_wait_seconds=45,
    )
    assert row.timeout_source == "round_wait"
    assert row.timeout_seconds == 45
    assert row.captured_round_wait_seconds == 45
    assert row.soft_timeout_seconds == 45
    assert row.deadline_at is not None


def test_legacy_inheritance_accepts_captured_indefinite_round_wait():
    row = _build(
        _state(30),
        ResearchMandate(autonomy="legacy", soft_escalation_timeout_seconds=-1),
        _question(),
        round_wait_seconds=-1,
    )
    assert row.timeout_source == "round_wait"
    assert row.timeout_seconds == -1
    assert row.soft_timeout_seconds is None
    assert row.deadline_at is None


def test_pending_review_round_wait_round_trips_and_old_archives_default():
    from backend.models.schema_parts.round_loop import PendingBatchReview

    captured = PendingBatchReview(
        batch_id="batch-1", dispatch_id="disp-1", round_number=2,
        budget_scope="r2:stage1", plan_id="plan-1", review_id="review-1",
        round_wait_seconds=45,
    )
    restored = PendingBatchReview.model_validate(
        captured.model_dump(mode="json"),
    )
    assert restored.round_wait_seconds == 45

    older = captured.model_dump(mode="json")
    older.pop("round_wait_seconds")
    assert PendingBatchReview.model_validate(older).round_wait_seconds is None


def test_gate_decision_created_at_is_utc_aware():
    record = GateDecisionRecord(id="d", gate="annotation", round_number=1, actor="user")
    assert record.created_at.tzinfo is not None
    assert record.created_at.utcoffset().total_seconds() == 0


def test_old_naive_gate_decision_timestamp_still_round_trips():
    record = GateDecisionRecord(
        id="d", gate="annotation", round_number=1, actor="user",
        created_at=datetime(2026, 1, 1, 12, 0, 0),
    )
    restored = GateDecisionRecord.model_validate(record.model_dump(mode="json"))
    assert restored.created_at.replace(tzinfo=timezone.utc) == datetime(
        2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc,
    )


def test_resolved_defaults_apply_without_touching_explicit_objective():
    state = AnalysisState(id="s", user_id="u", initial_instruction="do science")
    config = SimpleNamespace(
        default_autonomy_mode="manual",
        default_soft_escalation_timeout_seconds=9,
    )
    apply_resolved_mandate_defaults(state, config)
    assert state.research_mandate.autonomy == "manual"
    assert state.research_mandate.soft_escalation_timeout_seconds == 9
    assert state.research_mandate.objective == "do science"

    explicit = AnalysisState(
        id="s2", user_id="u", initial_instruction="do science",
        research_mandate=ResearchMandate(objective="keep this"),
    )
    apply_resolved_mandate_defaults(explicit, config)
    assert explicit.research_mandate.objective == "keep this"
