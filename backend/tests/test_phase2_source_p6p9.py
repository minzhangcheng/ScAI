"""Table cases for source plan-optimize-p6-p9 defects (T-SRC-P6/P8/P9)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    ResearchMandate,
)
from backend.models.schema_parts.round_loop import DispatchRecord, PendingBatchReview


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


def _pending(state, review):
    state.round_loop.additional_execution_dispatches.append(DispatchRecord(
        dispatch_id="dispatch-1", round_number=2,
        budget_scope="r2:stage1", stage="stage1",
        plan_id="plan-stage1", plan_version="plan-stage1",
        state="completed",
    ))
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="b", dispatch_id="dispatch-1", round_number=2,
        budget_scope="r2:stage1", plan_id=state.current_plan.id,
        plan_version_text=state.current_plan.id,
        review_id="r1", review=review,
    )


def test_T_SRC_P6_F2_stage1_continue_normalizes_to_stage2():
    from backend.agents.pi.execution_review_batch import (
        normalize_batch_review_result,
    )

    result = normalize_batch_review_result(
        {
            "control_action": "close_review",
            "continuation": "continue_workflow",
            "reasoning": "Stage 1 is technically complete.",
        },
        plan=SimpleNamespace(id="p", stage="stage1"),
        batch={"batch_id": "b", "dispatch_id": "d"},
        plan_stage="stage1",
        projected_round_status="completed",
        additional_cycles_remaining=1,
        inspection_rounds_used=0,
        inspection_ids=[],
        inspection_evidence=[],
        inspected_figure_ids=[],
    )
    assert result["continuation"] == "stage2_planning"


def test_T_SRC_P6_F3_prior_batch_figures_survive_retry_and_additional_batch():
    from backend.workflow.agent_nodes.bioinformatics_dispatch import (
        _merge_unique_figure_records,
    )

    merged = _merge_unique_figure_records(
        ["new-figure"], ["prior-figure", "new-figure"],
    )
    assert merged == ["new-figure", "prior-figure"]


@pytest.mark.asyncio
@pytest.mark.parametrize("dispatch_id,legacy_step_ids", [
    (None, [1]), ("dispatch-table", [99]), (None, 1),
    ("dispatch-table", "1"), (None, {"id": 1}), ("dispatch-table", None),
])
async def test_T_SRC_P6_F8_table_registration_does_not_require_dispatch(
    tmp_path, dispatch_id, legacy_step_ids,
):
    from backend.agents.bioinformatics.executor_dispatch import ToolAction
    from backend.agents.bioinformatics.executor_registration import (
        handle_register_publication_table,
    )

    from backend.models.schemas import PlanStep

    state = _state()
    state.plan_format = "text"
    state.current_plan.steps = [PlanStep(id=1, title="Historical method", method="QC")]
    state.current_round = 1
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("gene,logfc\nCD3D,1.2\n", encoding="utf-8")
    context = SimpleNamespace(
        state=state,
        agent=SimpleNamespace(
            sandbox=SimpleNamespace(working_dir=str(tmp_path)),
        ),
        messages=[],
        analysis_log=[], step_count=1, agent_reasoning="",
        dispatch_id=dispatch_id, executor_run_kind="ordinary",
    )
    tool_call = SimpleNamespace(
        id="call-1",
        arguments={
            "csv_path": "table.csv", "name": "Table",
            "description": "registered without a dispatch id",
            "plan_step_ids": legacy_step_ids,
        },
    )
    result = await handle_register_publication_table(context, tool_call)
    assert result == ToolAction.CONTINUE
    assert context.messages
    assert "rejected" not in context.messages[-1]["content"].lower()
    assert state.publication_tables
    table = state.publication_tables[-1]
    assert table.plan_step_ids == []
    assert table.total_rows == 1
    assert table.dispatch_id == dispatch_id
    assert table.plan_id == "plan-stage1"
    assert table.plan_step_ids == []
    assert table.plan_binding_status in {"bound", "candidate", "unverified"}


def test_T_SRC_P6_F9_text_discriminator_is_format_not_missing_steps():
    from backend.models.plan_text import is_text_plan, plan_has_content

    plan = _state().current_plan
    assert is_text_plan(plan) is True
    assert plan_has_content(plan) is True
    empty = AnalysisPlan(id="empty", phase="exploration", stage="full")
    assert plan_has_content(empty) is False


def test_T_SRC_P6_P1_TASK_dispatch_boundary_stamps_historical_task():
    from backend.workflow.agent_nodes.bioinformatics_dispatch import (
        _bind_bioinformatics_dispatch_boundary,
    )
    from backend.models.schemas import FigureRevisionTask

    state = _state()
    state.figure_revision_tasks = [FigureRevisionTask(
        logical_figure_id="f", plan_id="old-plan", reason="visual_revision",
        status="pending", round_number=2,
    )]

    async def persist():
        return True

    import asyncio

    blocked = asyncio.run(_bind_bioinformatics_dispatch_boundary(
        SimpleNamespace(session_id="s"), {}, state, "stage1", persist,
    ))
    assert blocked is None
    task = state.figure_revision_tasks[0]
    assert task.dispatch_id
    assert task.plan_id == "old-plan"


def test_T_SRC_P9_3_mandatory_review_is_not_switch_gated():
    from backend.workflow.agent_nodes import text_plan_batch

    source = __import__("inspect").getsource(
        text_plan_batch._run_text_plan_batch_review
    )
    assert "enable_post_execution_review" not in source
    assert "review_execution_batch" in source


def test_T_SRC_P9_4_legacy_review_names_are_absent():
    from backend.workflow import SingleCellAnalysisWorkflow

    assert not hasattr(SingleCellAnalysisWorkflow, "review_round_execution")
    assert not hasattr(
        SingleCellAnalysisWorkflow, "assess_supplementary_result",
    )
