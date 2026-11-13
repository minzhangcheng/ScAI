"""The executor writes dispatch identity onto receipts and analysis logs."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisPlan, AnalysisState


@pytest.mark.asyncio
@pytest.mark.parametrize("dispatch_id", ["dispatch-one", None])
async def test_real_receipt_and_log_producers_preserve_dispatch(dispatch_id):
    from backend.agents import bioinformatics_agent as facade
    from backend.agents.bioinformatics import executor_execute as execution

    execution.bind_facade(facade)
    state = AnalysisState(user_id="u", current_round=2, plan_format="text")
    state.current_plan = AnalysisPlan(id="plan", phase="exploration", stage="stage2", body="# Plan\nAnalyze", status="approved")
    context = SimpleNamespace(
        dispatch_id=dispatch_id, executor_run_kind="ordinary",
        resolved_adata_source_context={},
        agent=SimpleNamespace(code_history=[], last_result=None, _notify=AsyncMock(), sandbox=SimpleNamespace(working_dir="/tmp")),
        state=state, analysis_log=[], step_count=1, agent_reasoning="r", all_figures=[], step_figures=[],
    )
    result = SimpleNamespace(output="ok", error=None, figures=[])
    receipt = execution.build_code_execution_receipt(
        state, "print(1)", result, .1, "planned", [], {}, [], "candidate", "", [],
        executor_context=context, input_cohort={}, execution_id="receipt",
    )
    await execution.record_execution_result(context, receipt, result, "print(1)", "description", "technical", "planned", [])
    assert receipt.plan_id == "plan"
    assert receipt.dispatch_id == dispatch_id
    assert context.agent.code_history[-1] is receipt
    log = context.analysis_log[-1]
    assert log.dispatch_id == dispatch_id
    assert log.execution_id == receipt.id
    assert log.plan_id == receipt.plan_id
    assert log.round_number == 2
