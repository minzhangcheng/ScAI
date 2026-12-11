"""Synthetic scheduling checks for the execution-request boundary (0.69.x).

These tests use a fake agent/state callback and never call a model or kernel.
They cover the real node entry: identity persistence before the request,
ambiguous-request recovery, explicit retry, the bounded PI end-of-run
continuation, and the frozen route keys a restored workflow must still carry.
"""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    AgentType,
    AnalysisState,
    MessageRole,
    TaskStatus,
)
from backend.services.plan_book import approve, create_plan_doc
from backend.workflow.agent_nodes import bioinformatics_node as node
from backend.workflow.helpers import (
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
        config=SimpleNamespace(
            plan_max_revisions=5,
            plan_end_check_max_continues=1,
            bioinfo_max_steps=5,
        ),
        _send_state_sync=sync or AsyncMock(),
        _wait_for_llm_intervention=intervention,
        _send_message=AsyncMock(),
        _publish_plan_update=AsyncMock(),
        _figure_review_callback=None,
        _supervisor_callback=None,
        _current_graph_state=None,
        _collect_agent_suggestions=lambda _result: [],
        bioinformatics_agent=SimpleNamespace(
            run_autonomous_analysis=run
            or AsyncMock(return_value={"status": "completed"})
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
async def test_end_check_continuation_runs_once_and_merges_results(monkeypatch):
    state = _state()
    doc = create_plan_doc(
        state, round_number=2, stage="full", markdown="- [ ] Step A\n"
    )
    approve(doc, by=["pi"])
    continuation = {"status": "completed", "steps_executed": 2, "findings": ["b"]}
    run = AsyncMock(return_value=continuation)
    workflow = _workflow(run=run)
    collected = []

    async def collect(_self, _ctx, result):
        collected.append(result)
        return None

    async def check(_self, _analysis_state, _doc, _result):
        return "Continue the approved plan."

    monkeypatch.setattr(node, "collect_bioinformatics_results", collect)
    monkeypatch.setattr(node, "run_end_of_run_check", check)
    first = {"status": "completed", "steps_executed": 1, "findings": ["a"]}
    ctx = _ctx(state)

    merged = await node._collect_with_end_check(workflow, ctx, first)

    assert [item["findings"] for item in collected] == [["a"], ["b"]]
    run.assert_awaited_once()
    kwargs = run.await_args.kwargs
    assert kwargs["resume_from_checkpoint"] is False
    assert kwargs["planning_stage"] == "full"
    assert merged["steps_executed"] == 3
    assert merged["findings"] == ["a", "b"]


@pytest.mark.asyncio
async def test_end_check_continuation_is_bounded_by_config(monkeypatch):
    state = _state()
    create_plan_doc(
        state, round_number=2, stage="full", markdown="- [ ] Step A\n"
    )
    run = AsyncMock(
        return_value={"status": "completed", "steps_executed": 1, "findings": []}
    )
    workflow = _workflow(run=run)
    workflow.config = SimpleNamespace(
        plan_max_revisions=5,
        plan_end_check_max_continues=2,
        bioinfo_max_steps=5,
    )

    async def collect(_self, _ctx, _result):
        return None

    async def check(_self, _analysis_state, _doc, _result):
        return "Continue the approved plan."

    monkeypatch.setattr(node, "collect_bioinformatics_results", collect)
    monkeypatch.setattr(node, "run_end_of_run_check", check)
    ctx = _ctx(state)

    merged = await node._collect_with_end_check(
        workflow, ctx, {"status": "completed", "steps_executed": 0, "findings": []}
    )

    assert run.await_count == 2
    assert merged["steps_executed"] == 2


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
