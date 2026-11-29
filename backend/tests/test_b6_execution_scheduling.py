"""Synthetic scheduling checks for the execution-revision decision boundary.

These tests use a fake agent/state callback and never call a model or kernel.
They cover the real node entry: identity persistence before the request,
ambiguous-request recovery, duplicate failure delivery, and the next real
failure.
"""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    AgentType,
    AnalysisPlan,
    AnalysisState,
    MessageRole,
    TaskStatus,
)
from backend.workflow.agent_nodes import bioinformatics_node as node
from backend.workflow.helpers import (
    consume_execution_revision_attempt,
    execution_revision_budget,
    execution_revision_budget_key,
)


def _state(**updates) -> AnalysisState:
    state = AnalysisState(user_id="b6-scheduling", current_round=2)
    state.status = TaskStatus.RUNNING
    for name, value in updates.items():
        setattr(state, name, value)
    return state


def _workflow(*, sync=None, intervention=None, run=None):
    return SimpleNamespace(
        session_id="b6-scheduling",
        _send_state_sync=sync or AsyncMock(),
        _wait_for_llm_intervention=intervention,
        _send_message=AsyncMock(),
        _figure_review_callback=None,
        _supervisor_callback=None,
        _current_graph_state=None,
        _collect_agent_suggestions=lambda _result: [],
        bioinformatics_agent=SimpleNamespace(
            run_autonomous_analysis=run or AsyncMock(return_value={"status": "completed"})
        ),
        pi_agent=SimpleNamespace(
            summarize_bioinformatics_analysis=AsyncMock(return_value="summary")
        ),
    )


def _ctx(state, **updates):
    payload = {
        "state": {"analysis_state": state},
        "analysis_state": state,
        "planning_stage": "full",
        "instruction": "run",
        "max_steps": 5,
        "all_findings": [],
        "all_figures": [],
        "audit_summary": {},
        "review_meta": {},
        "figure_contract": SimpleNamespace(
            passed=True, summary=lambda: {"missing": []}
        ),
        "figure_followup": {},
    }
    payload.update(updates)
    return payload


@pytest.fixture(autouse=True)
def _bind_module_globals(monkeypatch):
    from backend.workflow import agents

    node.bind_facade(agents)
    monkeypatch.setattr(
        node, "cache_hit", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        node, "cache_invalidate", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        node, "cache_store", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        node, "logger", logging.getLogger("b6-scheduling"), raising=False
    )
    monkeypatch.setattr(node, "AgentType", AgentType, raising=False)
    monkeypatch.setattr(node, "json", json, raising=False)
    monkeypatch.setattr(node, "MessageRole", MessageRole, raising=False)
    monkeypatch.setattr(
        node, "count_saved_figures", lambda _log: 0, raising=False
    )


@pytest.mark.asyncio
async def test_attempt_identity_and_in_flight_marker_are_saved_before_request():
    state = _state()
    order = []

    async def sync(analysis_state, change_type, **_kwargs):
        key = execution_revision_budget_key(analysis_state, "full")
        attempt = analysis_state.execution_attempt_active.get(key)
        order.append(("save", change_type, attempt))
        assert attempt
        assert analysis_state.execution_attempt_ledger[attempt]["status"] == "in_flight"

    async def run(_state, _instruction, **_kwargs):
        key = execution_revision_budget_key(state, "full")
        order.append(("request", state.execution_attempt_active.get(key)))
        return {"status": "completed"}

    workflow = _workflow(sync=sync, run=run)
    result = await node.execute_bioinformatics_analysis(workflow, _ctx(state))

    assert result["status"] == "completed"
    assert [item[0] for item in order] == ["save", "request"]
    assert order[0][2] == order[1][1]


@pytest.mark.asyncio
async def test_save_failure_rolls_back_and_never_starts_the_request():
    state = _state()
    run = AsyncMock(return_value={"status": "completed"})

    async def failing_sync(*_args, **_kwargs):
        raise OSError("synthetic storage failure")

    workflow = _workflow(sync=failing_sync, run=run)
    ctx = _ctx(state)
    await node.execute_bioinformatics_analysis(workflow, ctx)

    assert run.await_count == 0
    assert ctx["execution_attempt_persistence_failed"] is True
    assert state.execution_attempt_active == {}
    assert state.execution_attempt_ledger == {}
    assert state.execution_revision_attempts == {}


@pytest.mark.asyncio
async def test_ambiguous_request_requires_an_explicit_decision():
    from backend.constants import LlmFailureAction

    state = _state()
    key = execution_revision_budget_key(state, "full")
    attempt = "exec_attempt_in_flight"
    state.execution_attempt_active = {key: attempt}
    state.execution_attempt_last = {key: attempt}
    state.execution_attempt_ledger = {
        attempt: {
            "attempt_id": attempt,
            "status": "in_flight",
            "request_status": "in_flight",
            "sources": ["stdout:partial"],
        }
    }
    run = AsyncMock(return_value={"status": "completed"})
    workflow = _workflow(
        intervention=AsyncMock(return_value=LlmFailureAction.SKIP), run=run
    )
    ctx = _ctx(state)

    result = await node.execute_bioinformatics_analysis(workflow, ctx)

    assert result["status"] == "request_unacknowledged"
    assert ctx["execution_request_blocked"] is True
    assert run.await_count == 0
    assert state.execution_attempt_active == {}
    assert state.execution_attempt_ledger[attempt]["status"] == "abandoned"
    assert execution_revision_budget(state, "full").attempts == 0


@pytest.mark.asyncio
async def test_explicit_retry_reuses_the_same_identity():
    from backend.constants import LlmFailureAction

    state = _state()
    key = execution_revision_budget_key(state, "full")
    attempt = "exec_attempt_retry"
    state.execution_attempt_active = {key: attempt}
    state.execution_attempt_last = {key: attempt}
    state.execution_attempt_ledger = {
        attempt: {
            "attempt_id": attempt,
            "status": "in_flight",
            "request_status": "in_flight",
            "sources": [],
        }
    }
    seen = {}

    async def run(_state, _instruction, **_kwargs):
        seen["attempt"] = state.execution_attempt_active.get(key)
        return {"status": "completed"}

    workflow = _workflow(
        intervention=AsyncMock(return_value=LlmFailureAction.RETRY), run=run
    )
    await node.execute_bioinformatics_analysis(workflow, _ctx(state))

    assert seen["attempt"] == attempt
    assert state.execution_attempt_active.get(key) == attempt


@pytest.mark.asyncio
async def test_replayed_failure_does_not_charge_or_reenter_the_success_summary():
    state = _state()
    key = execution_revision_budget_key(state, "full")
    attempt = "exec_attempt_consumed"
    state.execution_revision_attempts = {key: 1}
    state.execution_attempt_last = {key: attempt}
    state.execution_attempt_ledger = {
        attempt: {
            "attempt_id": attempt,
            "status": "failed",
            "revision_consumed": True,
            "failure_category": "error",
            "sources": ["stdout:partial"],
        }
    }
    workflow = _workflow()

    result_state = await node.finalize_bioinformatics_analysis(
        workflow,
        _ctx(state),
        {
            "status": "error",
            "error": "same failure",
            "findings": [],
            "figures": [],
            "steps_executed": 0,
        },
    )

    assert result_state["should_continue"] is False
    assert result_state["failed_node"] == "bioinformatics_execution_replay"
    assert result_state["plan_revision_needed"] is False
    assert execution_revision_budget(state, "full").attempts == 1
    workflow.pi_agent.summarize_bioinformatics_analysis.assert_not_awaited()
    workflow._send_state_sync.assert_awaited_once()


@pytest.mark.asyncio
async def test_next_real_failure_spends_the_second_credit_and_schedules_revision():
    state = _state()
    key = execution_revision_budget_key(state, "full")
    attempt = "exec_attempt_real_second"
    state.execution_revision_attempts = {key: 1}
    state.execution_attempt_active = {key: attempt}
    state.execution_attempt_ledger = {
        attempt: {
            "attempt_id": attempt,
            "status": "in_flight",
            "request_status": "in_flight",
            "sources": [],
        }
    }
    workflow = _workflow()

    result_state = await node.finalize_bioinformatics_analysis(
        workflow,
        _ctx(state),
        {
            "status": "error",
            "error": "new failure",
            "execution_attempt_id": attempt,
            "findings": [],
            "figures": [],
            "steps_executed": 0,
        },
    )

    assert result_state["plan_revision_needed"] is True
    assert result_state["execution_revision_budget"]["attempts"] == 2
    assert execution_revision_budget(state, "full").attempts == 2
    assert state.execution_attempt_active == {}
    workflow.pi_agent.summarize_bioinformatics_analysis.assert_not_awaited()


@pytest.mark.asyncio
async def test_success_decision_is_durable_before_the_pi_summary_request():
    state = _state()
    key = execution_revision_budget_key(state, "full")
    attempt = "exec_attempt_success"
    state.execution_attempt_active = {key: attempt}
    state.execution_attempt_ledger = {
        attempt: {
            "attempt_id": attempt,
            "status": "in_flight",
            "request_status": "in_flight",
            "sources": [],
        }
    }
    order = []

    async def sync(_analysis_state, _change_type, **_kwargs):
        order.append("save")

    async def summarize(*_args, **_kwargs):
        order.append("summary")
        return "summary"

    workflow = _workflow(sync=sync)
    workflow.pi_agent.summarize_bioinformatics_analysis = AsyncMock(
        side_effect=summarize
    )

    result_state = await node.finalize_bioinformatics_analysis(
        workflow,
        _ctx(state),
        {
            "status": "completed",
            "execution_attempt_id": attempt,
            "findings": [],
            "figures": [],
            "steps_executed": 1,
        },
    )

    assert order[0] == "save"
    assert order[1] == "summary"
    assert state.execution_attempt_active == {}
    assert result_state["execution_revision_save_failed"] is False


@pytest.mark.asyncio
async def test_decision_save_failure_rolls_back_and_stops_before_the_pi_call():
    state = _state()
    key = execution_revision_budget_key(state, "full")
    attempt = "exec_attempt_save_failure"
    state.execution_attempt_active = {key: attempt}
    state.execution_attempt_ledger = {
        attempt: {
            "attempt_id": attempt,
            "status": "in_flight",
            "request_status": "in_flight",
            "sources": [],
        }
    }

    async def failing_sync(*_args, **_kwargs):
        raise OSError("synthetic storage failure")

    workflow = _workflow(sync=failing_sync)
    result_state = await node.finalize_bioinformatics_analysis(
        workflow,
        _ctx(state),
        {
            "status": "error",
            "error": "boom",
            "execution_attempt_id": attempt,
            "findings": [],
            "figures": [],
            "steps_executed": 0,
        },
    )

    assert result_state["execution_revision_save_failed"] is True
    assert result_state["should_continue"] is False
    assert execution_revision_budget(state, "full").attempts == 0
    assert state.execution_attempt_active.get(key) == attempt
    assert state.execution_attempt_ledger[attempt]["status"] == "in_flight"
    workflow.pi_agent.summarize_bioinformatics_analysis.assert_not_awaited()


def test_execution_revision_route_fields_survive_a_cold_workflow_state():
    from backend.workflow.state import WorkflowState, make_initial_workflow_state

    initial = make_initial_workflow_state(AnalysisState(user_id="cold-load"))
    assert initial["execution_revision_save_failed"] is False
    assert WorkflowState.__annotations__["execution_revision_save_failed"] is bool
    assert "execution_revision_budget_key" in WorkflowState.__annotations__
    assert "bioinformatics_early_return" in WorkflowState.__annotations__

    cold = dict(initial)
    cold["execution_revision_save_failed"] = True
    cold["failed_node"] = "bioinformatics_attempt_persistence"
    assert cold["execution_revision_save_failed"] is True


def test_stage_task_and_replacement_plan_contexts_are_separate_or_stable():
    state = _state()
    consume_execution_revision_attempt(
        state, "stage1", attempt_id="exec_stage1", failure_category="error"
    )

    assert execution_revision_budget(state, "stage1").attempts == 1
    assert execution_revision_budget(state, "stage2").attempts == 0

    planned = AnalysisPlan(phase="innovation", stage="full", id="plan-a")
    state.current_plan = planned
    first_key = execution_revision_budget_key(state, "full")
    planned.id = "plan-b"
    assert execution_revision_budget_key(state, "full") == first_key

    state.restore_branch_id = "branch-b"
    assert execution_revision_budget_key(state, "full") != first_key
