"""Table cases for source plan-optimize-fix defects (T-SRC-FIX)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisPlan, AnalysisState, ResearchMandate
from backend.models.schema_parts.round_loop import (
    DispatchRecord, PendingBatchReview, ReviewContinuation,
)
from backend.services.execution_cycles import record_user_summary_request
from backend.workflow.loop_state import loop_entry_target, resolve_loop_entry


def _state(stage="stage1") -> AnalysisState:
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=2,
        research_mandate=ResearchMandate(),
    )
    state.current_plan = AnalysisPlan(
        id=f"plan-{stage}", phase="exploration", stage=stage,
        body="# Plan", status="approved",
    )
    return state


def _record(state, state_name="completed") -> DispatchRecord:
    record = DispatchRecord(
        dispatch_id="dispatch-1", round_number=2,
        budget_scope=f"r2:{state.current_plan.stage}", stage=state.current_plan.stage,
        plan_id=state.current_plan.id, plan_version=state.current_plan.id,
        state=state_name,
    )
    state.round_loop.additional_execution_dispatches.append(record)
    return record


def test_T_SRC_FIX_A1_restart_preserves_review_continuation():
    state = _state()
    state.round_loop.execution_review_continuation = ReviewContinuation(
        action="continue_workflow", review_id="r1", dispatch_id="dispatch-1",
    )
    entry = resolve_loop_entry(state)
    assert entry.pending_continuation_resume is True
    assert loop_entry_target(entry) == "literature_research"


def test_T_SRC_FIX_A2_executing_dispatch_is_durable_with_scope():
    state = _state()
    record = _record(state, "executing")
    entry = resolve_loop_entry(state)
    assert entry.active_dispatch_resume is True
    assert entry.preserve_round is True
    assert record.budget_scope == "r2:stage1"
    assert record.round_number == 2


@pytest.mark.parametrize("action", ["close_review", "review_failed", ""])
def test_T_SRC_FIX_A3_pending_review_retry_covers_close_and_failure(action):
    state = _state()
    _record(state)
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="b", dispatch_id="dispatch-1", round_number=2,
        budget_scope="r2:stage1", plan_id="plan-stage1", review_id="r1",
        review={"control_action": action},
    )
    entry = resolve_loop_entry(state)
    assert entry.pending_review_retry is True
    assert loop_entry_target(entry) == "bioinformatics_analysis"


@pytest.mark.asyncio
async def test_T_SRC_FIX_A4_persist_failure_refuses_dispatch_and_rolls_back():
    from backend.workflow.agent_nodes.bioinformatics_dispatch import (
        _bind_bioinformatics_dispatch_boundary,
    )

    state = _state()
    state.round_loop.pending_text_revision_dispatch = None
    async def fail():
        return False

    blocked = await _bind_bioinformatics_dispatch_boundary(
        SimpleNamespace(session_id="s"), {}, state, "stage1", fail,
    )
    assert blocked["max_steps"] == 0
    assert blocked["instruction"] == ""
    assert state.round_loop.additional_execution_dispatches == []
    assert state.round_loop.pending_text_revision_dispatch is None


def test_T_SRC_FIX_A6_summary_preserves_round_until_start():
    state = _state()
    _record(state, "executing")
    record_user_summary_request(state, reason="stop")
    entry = resolve_loop_entry(state)
    assert entry.preserve_round is True
    assert entry.phase == "stopped"
    assert loop_entry_target(entry) == "generate_final_report"
    from backend.services.execution_cycles import clear_user_summary_stop

    assert clear_user_summary_stop(state) is True
    assert resolve_loop_entry(state).user_summary_requested is False


def test_T_SRC_FIX_B3_stage2_transition_resets_stage1_instructions():
    from backend.workflow.agent_nodes import text_plan_batch

    state = _state("stage1")
    graph_state = {"pi_instructions": {"bioinformatics_tasks": ["stage1 task"]}}
    text_plan_batch._stage1_to_stage2(
        None, state, {}, {}, graph_state,
    )
    assert graph_state["planning_stage"] == "stage2"
    assert graph_state["plan_approved"] is False
    assert graph_state["pi_instructions"] != {
        "bioinformatics_tasks": ["stage1 task"]
    }
    assert state.current_plan is None
    assert state.plan_versions[0].id == "plan-stage1"


def test_T_SRC_FIX_C3_step_and_receipt_identity_fields_exist():
    from backend.models.schemas import AnalysisStep, CodeExecution

    assert "dispatch_id" in CodeExecution.model_fields
    assert "dispatch_id" in AnalysisStep.model_fields


def test_T_SRC_FIX_D4_illegal_close_never_auto_ends():
    from backend.agents.pi.execution_review_batch import (
        normalize_batch_review_result,
    )

    result = normalize_batch_review_result(
        {"control_action": "close_review", "continuation": "bogus"},
        plan=SimpleNamespace(id="p", stage="stage2"),
        batch={"batch_id": "b", "dispatch_id": "d"},
        plan_stage="stage2",
        projected_round_status="completed",
        additional_cycles_remaining=1,
        inspection_rounds_used=0,
        inspection_ids=[],
        inspection_evidence=[],
        inspected_figure_ids=[],
    )
    assert result is None

    from backend.workflow.agent_nodes import text_plan_batch

    state = _state("stage2")
    state.round_loop.phase = "reviewing"
    _record(state)
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="b", dispatch_id="dispatch-1", round_number=2,
        budget_scope="r2:stage2", plan_id="plan-stage2", review_id="r1",
        review={"control_action": "close_review", "continuation": "bogus"},
    )
    with pytest.raises(RuntimeError, match="no legal continuation"):
        asyncio.run(text_plan_batch.apply_text_continuation(
            None, state, {},
            {"control_action": "close_review", "review": {
                "control_action": "close_review", "continuation": "bogus",
            }},
            graph_state={},
        ))
    assert state.round_loop.execution_review_continuation is None


def test_T_SRC_FIX_F15_summary_has_precedence_over_pending_work():
    state = _state()
    _record(state, "executing")
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="b", dispatch_id="dispatch-1", round_number=2,
        budget_scope="r2:stage1", plan_id="plan-stage1", review_id="r1",
        review={"control_action": "request_changes", "requested_change": "x"},
    )
    record_user_summary_request(state, reason="stop")
    entry = resolve_loop_entry(state)
    assert entry.user_summary_requested is True
    assert loop_entry_target(entry) == "generate_final_report"
