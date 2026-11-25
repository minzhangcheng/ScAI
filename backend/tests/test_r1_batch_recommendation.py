"""R1/H6: batch-review recommendation indexes after option filtering.

``normalize_escalation_question`` drops options the reviewer may not act on.
When it does, the model's index no longer identifies the action it pointed at,
so no timer may be armed.  A boolean is not an index either.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from backend.agents.pi.execution_review_batch import (
    normalize_batch_review_result,
    normalize_escalation_question,
)
from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    EscalationQuestion,
    ResearchMandate,
    RoundLoopState,
    TaskStatus,
)
from backend.models.schema_parts.round_loop import PendingBatchReview
from backend.services.escalations import build_batch_review_escalation
from backend.workflow.agent_nodes import text_plan_batch


def _state(stage: str = "stage1") -> AnalysisState:
    return AnalysisState(
        user_id="u",
        plan_format="text",
        current_round=1,
        status=TaskStatus.WAITING_INPUT,
        round_loop=RoundLoopState(phase="reviewing"),
        current_plan=AnalysisPlan(
            id="plan-1",
            phase="exploration",
            stage=stage,
            body="# Plan\n\nQC and cluster.",
            steps=[],
            status="approved",
        ),
    )


def _legacy_question(*, recommended):
    return {
        "text": "How should the review proceed?",
        "options": [
            {
                "label": "An illegal option",
                "description": "the reviewer may not choose this",
                "action": {"control_action": "skip"},
            },
            {
                "label": "Continue to Stage 2",
                "description": "",
                "action": {
                    "control_action": "close_review",
                    "continuation": "stage2_planning",
                },
            },
            {
                "label": "Stop and report",
                "description": "",
                "action": {
                    "control_action": "close_review",
                    "continuation": "end_analysis",
                },
            },
        ],
        "recommended": recommended,
        "why_asking": "The batch needs a decision.",
        "impact_if_wrong": "The wrong choice spends work.",
    }


def _build_row(state, question, *, round_wait_seconds=0):
    return build_batch_review_escalation(
        state,
        dispatch_id="dispatch-1",
        review_id="review-1",
        batch_id="batch-1",
        question=EscalationQuestion.model_validate(question),
        mandate=ResearchMandate(
            autonomy="legacy", soft_escalation_timeout_seconds=-1,
        ),
        proposed_category="judgement",
        round_number=1,
        stage="stage1",
        round_wait_seconds=round_wait_seconds,
    )


def test_filtered_option_disables_the_recommended_timer():
    """R1-09: filtering renumbers the options, so no timer may be armed."""
    normalized = normalize_escalation_question(
        _legacy_question(recommended=1), plan_stage="stage1",
    )
    assert normalized is not None
    assert [option["label"] for option in normalized["options"]] == [
        "Continue to Stage 2", "Stop and report",
    ]
    assert normalized["recommended"] is None

    row = _build_row(_state(), normalized)
    assert row.deadline_at is None
    assert row.paused_remaining_seconds is None
    assert row.soft_timeout_seconds is None


def test_boolean_recommendation_is_not_an_index():
    """R1-10: ``recommended=True`` must never be treated as option 1."""
    raw = _legacy_question(recommended=None)
    raw["options"] = raw["options"][1:]
    raw["recommended"] = True

    normalized = normalize_escalation_question(raw, plan_stage="stage1")

    assert normalized is not None
    assert normalized["recommended"] is None


def test_explicit_recommendation_survives_and_runs_once():
    """R1-11: no filtering => the explicit index is preserved and applied."""
    raw = _legacy_question(recommended=0)
    raw["options"] = raw["options"][1:]
    raw["recommended"] = 0

    normalized = normalize_escalation_question(raw, plan_stage="stage1")
    assert normalized is not None
    assert normalized["recommended"] == 0
    # The full batch-review normalization keeps the same question.
    reviewed = normalize_batch_review_result(
        {
            "control_action": "escalate",
            "reasoning": "The batch needs a user decision.",
            "question": _legacy_question(recommended=None),
        },
        plan=SimpleNamespace(id="plan-1", stage="stage1"),
        batch={"batch_id": "batch-1", "dispatch_id": "dispatch-1"},
        plan_stage="stage1",
        projected_round_status="completed",
        additional_cycles_remaining=2,
        inspection_rounds_used=0,
        inspection_ids=[],
        inspection_evidence=[],
        inspected_figure_ids=[],
    )
    assert reviewed is not None
    assert reviewed["question"]["recommended"] is None

    state = _state()
    row = _build_row(state, normalized)
    assert row.deadline_at is not None
    assert row.timeout_source == "round_wait"
    pending = PendingBatchReview(
        batch_id="batch-1",
        dispatch_id="dispatch-1",
        round_number=1,
        budget_scope="r1:stage1",
        plan_id="plan-1",
        review_id="review-1",
        mandate_snapshot=ResearchMandate(
            autonomy="legacy", soft_escalation_timeout_seconds=-1,
        ),
    )
    action = text_plan_batch._timer_batch_action(state, pending, row)
    assert action == {
        "control_action": "close_review",
        "continuation": "stage2_planning",
    }


@pytest.mark.asyncio
async def test_legacy_zero_wait_executes_the_explicit_recommendation_once(
    monkeypatch,
):
    """R1-11: inherited ``round_wait_seconds=0`` applies it exactly once."""
    state = _state()
    raw = _legacy_question(recommended=0)
    raw["options"] = raw["options"][1:]
    raw["recommended"] = 0
    normalized = normalize_escalation_question(raw, plan_stage="stage1")
    row = _build_row(state, normalized)
    state.escalations.append(row)
    pending = PendingBatchReview(
        batch_id="batch-1",
        dispatch_id="dispatch-1",
        round_number=1,
        budget_scope="r1:stage1",
        plan_id="plan-1",
        review_id="review-1",
        mandate_snapshot=ResearchMandate(
            autonomy="legacy", soft_escalation_timeout_seconds=-1,
        ),
    )

    async def persist(owner, saved_state):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    await text_plan_batch._wait_for_batch_answer(
        SimpleNamespace(), state, row, pending,
    )

    assert row.status == "timed_out"
    assert row.answered_by == "timer"
    assert row.answer["control_action"] == "close_review"
    assert row.answer["continuation"] == "stage2_planning"
    # The timer answer is a single terminal transition, not a loop.
    assert row.resolution_phase == "received"
