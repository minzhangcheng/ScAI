"""Table cases for source plan-optimize-review-fix defects (T-SRC-REV)."""
from __future__ import annotations

import asyncio
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisPlan, AnalysisState, ResearchMandate
from backend.services.execution_status import round_execution_status
from backend.models.schema_parts.round_loop import (
    DispatchRecord, ReviewContinuation, RoundStopRecommendation,
)


def _state() -> AnalysisState:
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=2,
        research_mandate=ResearchMandate(),
    )
    state.current_plan = AnalysisPlan(
        id="plan-1", phase="exploration", stage="stage1",
        body="# Plan", status="approved",
    )
    return state


def test_T_SRC_REV_H1_revised_body_is_injected_once():
    from backend.agents.bioinformatics.shared import inject_revised_plan_context

    plan = AnalysisPlan(
        id="plan-2", phase="exploration", stage="stage2",
        body="# Revised\n\nNew body.", steps=[], status="approved",
    )
    messages = []
    assert inject_revised_plan_context(messages, plan, "plan-1") is True
    assert len(messages) == 1
    assert "New body." in messages[0]["content"]
    assert inject_revised_plan_context(messages, plan, "plan-2") is False
    assert len(messages) == 1


def test_T_SRC_REV_M3_paused_revision_is_partial_not_failure():
    state = _state()
    state.round_loop.additional_execution_dispatches = [DispatchRecord(
        dispatch_id="d", round_number=2, budget_scope="r2:stage1",
        stage="stage1", plan_id="plan-1", plan_version="plan-1",
        state="completed", result_status="paused_for_revision",
    )]
    assert round_execution_status(state) == "partial"


def test_T_SRC_REV_M6_start_after_summary_clears_only_the_stop():
    from backend.services.execution_cycles import (
        clear_user_summary_stop, record_user_summary_request,
    )

    state = _state()
    record_user_summary_request(state, reason="stop")
    assert clear_user_summary_stop(state) is True
    assert state.round_loop.user_summary_requested is False
    assert state.final_report_requested is False


@pytest.mark.asyncio
async def test_T_SRC_REV_L4_stopped_plan_review_leaves_plan_unapproved():
    from backend.routes.lifecycle_parts import run_resume
    from backend.services.gate_decisions import bind_gate_mandate
    from backend.workflow import SingleCellAnalysisWorkflow

    state = _state()
    state.research_mandate = ResearchMandate(objective="x", autonomy="manual")
    state.current_plan.status = "user_reviewing"
    from backend.services.gate_decisions import begin_gate_context

    begin_gate_context(
        state, "plan_review", round_number=2, stage="stage1",
        plan_id=state.current_plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    # Drive the same owner the lifecycle Stop/Summarize path uses.  This
    # records the real terminal stop and its captured policy; it is not a
    # pre-approval or a synthetic skip.
    run_resume._record_stop_decision(
        state, "plan_review",
        {"action": "stop", "reason": "stop_and_summarize"},
    )
    bind_gate_mandate(state, "plan_review")
    workflow_state = {
        "analysis_state": state,
        "planning_stage": "stage1",
        "plan_approved": False,
    }
    wf = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._settings_provider = None
    wf._plan_review_action = None
    wf._plan_review_event = asyncio.Event()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf.pi_agent = SimpleNamespace()
    result = await asyncio.wait_for(wf._user_review_gate(workflow_state), 2)
    assert result["plan_approved"] is False
    assert result["should_continue"] is False
    assert result["human_stop_requested"] is True
    assert state.current_plan.status == "user_reviewing"
    assert state.gate_decision_records[-1].action["reason"] == "stop_and_summarize"


def test_T_SRC_REV_F4_stage1_stop_continue_resumes_stage2_same_round():
    from backend.workflow.routing import RoutingMixin

    state = _state()
    state.round_loop.round_stop_recommendation = RoundStopRecommendation(
        action="end_analysis", reason="provisional", round_number=2,
        lineage_id="main", resume_stage="stage2",
    )
    wf = RoutingMixin()
    wf.session_id = "s"
    workflow_state = {
        "analysis_state": state,
        "human_stop_requested": False,
        "should_continue": True,
        "planning_stage": "stage1",
        "plan_approved": True,
        "pi_instructions": {"bioinformatics_tasks": ["stage1"]},
    }
    # The router never applies the transition itself.  Without the durable
    # owner's committed flag it fails closed instead of mutating state.
    import pytest as _pytest

    with _pytest.raises(RuntimeError):
        wf._should_continue(dict(workflow_state))
    assert state.round_loop.round_stop_recommendation.consumed is False
    assert state.current_plan is not None

    # After the gate-answer owner commits the transition, routing only selects
    # the already-durable Stage 2 continuation.
    state.round_loop.round_stop_recommendation.consumed = True
    state.current_plan = None
    workflow_state["resume_stage2_same_round"] = True
    route = wf._should_continue(workflow_state)
    assert route == "resume_stage2"


def test_T_SRC_REV_G1_double_bound_facade_keeps_function_identity():
    from backend.workflow.planning_parts import dialogue

    def example(value):
        return value + 1

    facade = ModuleType("facade")
    facade.example = example
    dialogue.bind_facade(facade)
    first = dialogue.example
    dialogue.bind_facade(facade)
    assert dialogue.example is first
    assert dialogue.example(1) == 2


def test_T_SRC_REV_G3_continuation_is_typed_and_has_no_dict_spread():
    from backend.workflow.agent_nodes.text_plan_batch import (
        apply_text_plan_withdrawal,
    )
    from backend.models.schema_parts.round_loop import PendingBatchReview

    state = _state()
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="b", dispatch_id="d", round_number=2,
        budget_scope="r2:stage1", plan_id="plan-1", review_id="r1",
        review={"control_action": "request_changes", "requested_change": "x"},
    )
    continuation = apply_text_plan_withdrawal(
        state, reason="limitation", continuation="continue_workflow",
    )
    assert isinstance(continuation, ReviewContinuation)
    assert continuation.action == "stage2_planning"
