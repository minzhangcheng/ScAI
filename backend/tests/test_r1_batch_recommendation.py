"""A batch timer can apply only the model's explicit, unambiguous option."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import EscalationQuestion
from backend.services.escalations import build_batch_review_escalation
from backend.tests.test_phase2_batch_review import _normalized
from backend.tests.test_r1_batch_pause_timer import _pending, _state
from backend.workflow.agent_nodes import text_plan_batch


def _review(options, recommended):
    return _normalized({
        "control_action": "escalate",
        "reasoning": "The batch needs a user decision.",
        "question": {
            "text": "Continue this batch?",
            "options": [
                {"label": name, "action": {"control_action": "close_review", "continuation": name}}
                for name in options
            ],
            "recommended": recommended,
            "why_asking": "A decision is needed.",
            "impact_if_wrong": "The workflow could stop early.",
        },
    })


@pytest.mark.parametrize(("options", "recommended"), [
    (["continue_workflow", "stage2_planning", "end_analysis"], 1),
    (["stage2_planning", "end_analysis"], True),
    (["stage2_planning", "end_analysis"] * 3, 1),
])
def test_filtered_or_invalid_recommendation_cannot_arm_a_timer(options, recommended):
    review = _review(options, recommended)
    assert review["question"]["recommended"] is None

    state, pending = _state(), _pending()
    question = EscalationQuestion.model_validate(review["question"])
    row = build_batch_review_escalation(
        state, dispatch_id=pending.dispatch_id, review_id=pending.review_id,
        batch_id=pending.batch_id, question=question,
        mandate=pending.mandate_snapshot, proposed_category="judgement",
        round_number=1, stage="stage1", round_wait_seconds=0,
    )
    assert row.deadline_at is None
    assert row.paused_remaining_seconds is None
    assert row.soft_timeout_seconds is None


def test_filtered_option_diagnostic_survives_completion_of_the_review():
    state, pending = _state(), _pending()
    review = _review(["continue_workflow", "stage2_planning", "end_analysis"], 1)
    text_plan_batch.append_batch_review(
        state, pending=pending, review=review, actor="co_pi", control_action="escalate",
    )
    archived = type(state).model_validate_json(state.model_dump_json()).batch_reviews[-1]
    diagnostics = archived.review_diagnostics
    assert diagnostics["recommended_disabled"]
    assert diagnostics["question_options_filtered"][0]["index"] == 0


@pytest.mark.asyncio
async def test_legacy_zero_wait_executes_explicit_recommendation_once(monkeypatch):
    state, pending = _state(), _pending()
    review = _review(["stage2_planning", "end_analysis"], 0)
    question = EscalationQuestion.model_validate(review["question"])
    assert question.recommended == 0
    row = build_batch_review_escalation(
        state, dispatch_id=pending.dispatch_id, review_id=pending.review_id,
        batch_id=pending.batch_id, question=question, mandate=pending.mandate_snapshot,
        proposed_category="judgement", round_number=1, stage="stage1", round_wait_seconds=0,
    )
    assert row.timeout_source == "round_wait"
    assert row.deadline_at is not None
    state.escalations.append(row)
    persist = AsyncMock(return_value=True)
    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)

    owner = SimpleNamespace()
    await text_plan_batch._wait_for_batch_answer(owner, state, row, pending)
    await text_plan_batch._wait_for_batch_answer(owner, state, row, pending)

    assert (row.status, row.answered_by, row.resolution_phase) == ("timed_out", "timer", "received")
    assert row.answer["control_action"] == question.options[0].action["control_action"]
    assert row.answer["continuation"] == question.options[0].action["continuation"]
    persist.assert_awaited_once()
