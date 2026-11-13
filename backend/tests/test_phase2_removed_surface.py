"""Read-only structured enforcement and absent legacy execution surfaces."""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.models.schemas import AnalysisPlan, AnalysisState, TaskStatus
from backend.services.plan_format import StructuredReadOnlyError


def _structured() -> AnalysisState:
    state = AnalysisState(user_id="u", current_round=1)
    state.current_plan = AnalysisPlan(
        id="legacy", phase="innovation", stage="full",
        steps=[], status="approved",
    )
    return state


def test_retired_post_execution_modules_and_methods_are_absent():
    from backend.tests import split_facade
    from backend.workflow import SingleCellAnalysisWorkflow

    for module in (
        "backend.workflow.post_execution",
        "backend.workflow.post_execution_review",
    ):
        assert importlib.util.find_spec(module) is None, module
    assert "backend.workflow.post_execution_review" not in (
        split_facade.SPLIT_PACKAGES
    )
    assert not hasattr(
        SingleCellAnalysisWorkflow, "_run_post_execution_review",
    )
    assert not hasattr(SingleCellAnalysisWorkflow, "review_round_execution")


def test_text_executor_tools_do_not_expose_plan_step_linkage():
    from backend.agents.bioinformatics.tool_schemas import TOOLS

    by_name = {
        item["function"]["name"]: item["function"]["parameters"]
        for item in TOOLS
    }
    for name in (
        "execute_code", "generate_publication_figure",
        "register_publication_table",
    ):
        properties = by_name[name]["properties"]
        assert "plan_step_id" not in properties
        assert "plan_step_ids" not in properties
        assert "plan_requirement_key" not in properties


@pytest.mark.asyncio
async def test_central_workflow_start_refuses_structured_before_task_registration(
    monkeypatch,
):
    from backend.services import workflow_runner
    from backend.state import _run_tasks

    state = _structured()
    monkeypatch.setitem(workflow_runner.sessions, "readonly-session", state)
    monkeypatch.setattr(
        workflow_runner, "assert_generation_writable",
        lambda *args, **kwargs: None,
    )
    assert "readonly-session" not in _run_tasks
    with pytest.raises(StructuredReadOnlyError):
        await workflow_runner.start_workflow_if_needed(
            "readonly-session", expected_state=state,
        )
    assert "readonly-session" not in _run_tasks


@pytest.mark.asyncio
async def test_generated_figure_chat_refuses_before_runtime_reservation(monkeypatch):
    from backend.routes.chat_parts import figures

    reserve = AsyncMock(return_value=object())
    monkeypatch.setattr(figures, "_reserve_chat_runtime", reserve)
    result = await figures._generate_figures_in_chat(
        "s", _structured(), ["a UMAP"],
    )
    assert result == []
    reserve.assert_not_awaited()


def test_every_mutating_interaction_guard_returns_409():
    from backend.routes import interaction

    with pytest.raises(HTTPException) as caught:
        interaction._ensure_writable(_structured())
    assert caught.value.status_code == 409


@pytest.mark.asyncio
async def test_cold_gate_owner_refuses_read_only_structured_state():
    from backend.workflow.gate_recovery import needs_cold_gate_owner
    from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate
    from backend.models.schemas import TaskStatus

    state = _structured()
    state.status = TaskStatus.WAITING_PLAN_REVIEW
    begin_gate_context(
        state, "plan_review", round_number=1, stage="full",
        plan_id=state.current_plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    # The load/import sanitizer withdraws the gate and clears its context
    # before any cold owner can be selected.
    from backend.services.legacy_state_sanitizer import sanitize_legacy_state

    sanitize_legacy_state(state, workflow_active=False)
    assert state.status == TaskStatus.PAUSED
    assert state.pending_gate_context == {}
    assert needs_cold_gate_owner(state, None) is False
