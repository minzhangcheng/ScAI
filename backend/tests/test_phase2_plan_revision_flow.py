"""Execution-requested text plan revisions: direct co-PI approval vs user gate."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisPlan, AnalysisState, ResearchMandate
from backend.models.schema_parts.round_loop import (
    DispatchRecord, PendingBatchReview,
)
from backend.workflow.planning_parts.dialogue import (
    _approve_text_revision_directly,
)


def _state(autonomy: str) -> AnalysisState:
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=2,
        research_mandate=ResearchMandate(
            objective="x", autonomy=autonomy,
        ),
    )
    state.current_plan = AnalysisPlan(
        id="plan-1", phase="innovation", stage="stage2",
        body="# Old", status="approved",
    )
    state.round_loop.additional_execution_dispatches = [DispatchRecord(
        dispatch_id="d1", round_number=2, budget_scope="r2:stage2",
        stage="stage2", plan_id="plan-1", plan_version="plan-1",
        kind="initial", state="completed",
    )]
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="b1", dispatch_id="d1", round_number=2,
        budget_scope="r2:stage2", plan_id="plan-1",
        plan_version_text="plan-1", review_id="review-1",
        review={
            "control_action": "request_changes",
            "requested_change": "add the contrast",
            "reasoning": "missing contrast",
        },
    )
    return state


def _revision() -> AnalysisPlan:
    return AnalysisPlan(
        id="plan-2", phase="innovation", stage="stage2",
        body="# Revised\n\nAdd the contrast.", steps=[],
        status="user_reviewing", revision_of="plan-1",
        change_explanation="Added the requested contrast.",
        cohort_declaration_draft={"scope": "full"},
    )


@pytest.mark.asyncio
async def test_in_scope_tiered_revision_dispatches_without_user_gate():
    state = _state("tiered")
    plan = _revision()
    owner = SimpleNamespace(
        _send_state_sync=AsyncMock(), session_id="s",
    )
    approved = await _approve_text_revision_directly(
        owner, {}, state, plan, previous_plan=state.current_plan,
    )
    assert approved is True
    assert plan.status == "approved"
    assert plan.approved_by == "co_pi"
    assert state.current_plan is plan
    assert state.round_loop.pending_execution_review is None
    intent = state.round_loop.pending_text_revision_dispatch
    assert intent is not None and intent.kind == "additional"
    record = next(
        row for row in state.gate_decision_records
        if row.gate == "plan_revision"
    )
    assert record.dispatch_id == intent.dispatch_id
    assert record.action["review_id"] == "review-1"


@pytest.mark.asyncio
async def test_manual_revision_goes_to_user_gate_and_keeps_request():
    state = _state("manual")
    plan = _revision()
    owner = SimpleNamespace(
        _send_state_sync=AsyncMock(), session_id="s",
    )
    approved = await _approve_text_revision_directly(
        owner, {}, state, plan, previous_plan=state.current_plan,
    )
    assert approved is False
    assert plan.status == "user_reviewing"
    assert state.current_plan.id == "plan-1"
    assert state.round_loop.pending_execution_review is not None
    assert state.round_loop.pending_text_revision_dispatch is None
