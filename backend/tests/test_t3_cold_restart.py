"""T3 cold restart: real cold-plan approval, PAUSED holds, explicit species skip."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import WebSocketDisconnect
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from backend.models.api_requests import PlanReviewRequest
from backend.models.schemas import (
    AnalysisState,
    ResearchMandate,
    TaskStatus,
)
from backend.routes import interaction, lifecycle, websockets
from backend.routes.lifecycle_parts import run_resume
from backend.routes.websocket_parts import analysis_connection
from backend.services import workflow_runner
from backend.services.gate_decisions import publish_gate_presentation
from backend.state import (
    _run_tasks,
    detailed_report_tasks,
    initializing_session_owners,
    initializing_sessions,
    report_workflows,
    sessions,
    workflows,
)
from backend.tests.test_phase1_cold_gate_recovery import _workflow
from backend.tests.test_gate_presentation_prepare import _state
from backend.tests.test_round3_batch_serialization import session_disk
from backend.services import session_store
from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate
from backend.workflow.state import WorkflowState

SCENARIOS = ["round_wait", "mid_batch", "report_only"]
CHECKPOINTS = ["parked_at_gate", "graph_at_end", "no_checkpoint"]


def _registries():
    from backend.services.workflow_runner import _report_tasks

    return (
        sessions, workflows, report_workflows, initializing_sessions,
        initializing_session_owners, _run_tasks, _report_tasks,
        detailed_report_tasks,
    )


@pytest.fixture(autouse=True)
def _clear_state(monkeypatch):
    async def _noop_save(*args, **kwargs):
        return True

    monkeypatch.setattr(workflow_runner, "assert_generation_writable", lambda *a: None)
    monkeypatch.setattr(workflow_runner, "_async_save_session_under_lifecycle", _noop_save)
    for registry in _registries():
        registry.clear()
    yield
    for registry in _registries():
        registry.clear()


def _paused_state(scenario: str) -> AnalysisState:
    """A user Paused session with no restart intent, in one of T3-05's shapes."""
    state = AnalysisState(
        id=f"t3-paused-{scenario}", user_id="owner", current_round=3,
        status=TaskStatus.PAUSED, plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    state.max_rounds = 3
    if scenario == "round_wait":
        state.pre_pause_status = TaskStatus.WAITING_INPUT
    elif scenario == "mid_batch":
        state.pre_pause_status = TaskStatus.RUNNING
        state.sandbox_state = {"mid_batch_park": {"dispatch_id": "dispatch-1"}}
    else:  # report_only shape: all rounds consumed, no continuation
        state.round_results = []
    return state


async def _approve_cold_plan(monkeypatch, disk):
    """Approve through the real cold /plan-review route and return the disk state."""
    state = _state()
    state.current_plan.stage = "stage1"
    state.research_mandate.reserved_decisions = ["plan_review"]
    begin_gate_context(state, "plan_review", stage="stage1", plan_id=state.current_plan.id)
    bind_gate_mandate(state, "plan_review")
    shown = publish_gate_presentation(
        state, "plan_review", wait_seconds=-1,
        plan_id=state.current_plan.id, hard_wait=True,
        hard_wait_reason="reserved_decision",
    )
    identity = {
        "gate_instance_id": shown["instance_id"],
        "presentation_revision": shown["presentation_revision"],
        "client_request_id": "t3-cold-approve",
    }

    async def owner(*args, **kwargs):
        return state

    for route in (interaction, lifecycle):
        monkeypatch.setattr(route, "require_session_ownership", owner)
        monkeypatch.setattr(route, "workflows", {})
        monkeypatch.setattr(route, "_update_session_cache", AsyncMock())
        monkeypatch.setattr(route, "async_save_session", session_store.async_save_session)
    monkeypatch.setattr(interaction, "close_analysis_websocket", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())

    request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    response = await interaction.submit_plan_review(
        state.id, request, PlanReviewRequest(
            action="approve", origin="user", plan_id=state.current_plan.id,
            hard_wait_confirmed=True, **identity,
        ),
    )
    assert response.success
    approved = AnalysisState.model_validate_json(disk.read_bytes())
    assert approved.status == TaskStatus.PAUSED
    assert approved.current_plan.status == "approved"
    from backend.services.restart_intent import active_restart_intent
    assert active_restart_intent(approved) is not None
    sessions[approved.id] = approved
    return approved, disk


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_user_paused_websocket_connection_holds_without_starting(
    monkeypatch, scenario,
):
    """PAUSED with no intent must be held, so run/resume/report is never chosen."""
    state = _paused_state(scenario)
    analysis_connection.bind_facade(websockets)
    monkeypatch.setattr(analysis_connection, "bindings", SimpleNamespace(
        send_connection_json=AsyncMock(return_value=True),
        unregister_websocket=AsyncMock(),
    ))
    socket = SimpleNamespace(
        close=AsyncMock(), send_json=AsyncMock(),
        receive_text=AsyncMock(side_effect=WebSocketDisconnect(1000)),
        receive_json=AsyncMock(side_effect=WebSocketDisconnect(1000)),
    )
    handled = await asyncio.wait_for(
        analysis_connection._handle_existing_or_held_connection(
            socket, state.id, state, object(),
            snapshot_operation_running=False, workflow_running=False,
            workflow_initializing=False, report_task_running=False,
            report_workflow_running=False, report_tasks={},
            _discard_captured_initializing=AsyncMock(),
        ), 2,
    )
    assert handled is True


class _CountingWorkflow:
    instances = []

    def __init__(self, config, session_id, message_callback=None, state_callback=None):
        self.run_calls = self.resume_calls = self.report_calls = 0
        _CountingWorkflow.instances.append(self)

    async def run(self, initial_state, thread_id):
        self.run_calls += 1
        return initial_state

    async def resume(self, thread_id, analysis_state):
        self.resume_calls += 1
        return analysis_state

    async def generate_report(self, initial_state, thread_id):
        self.report_calls += 1
        return initial_state

    async def close(self):
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_user_paused_headless_runner_never_runs_resumes_or_reports(
    monkeypatch, scenario,
):
    import backend.workflow as workflow_module

    state = _paused_state(scenario)
    sessions[state.id] = state
    _CountingWorkflow.instances.clear()

    async def config(_user_id):
        return SimpleNamespace(max_rounds=3)

    monkeypatch.setattr(workflow_module, "SingleCellAnalysisWorkflow", _CountingWorkflow)
    monkeypatch.setattr(workflow_runner, "resolve_config_for_user", config)
    await workflow_runner._headless_workflow_runner(state.id)
    assert sum(
        w.run_calls + w.resume_calls + w.report_calls
        for w in _CountingWorkflow.instances
    ) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpoint", CHECKPOINTS)
async def test_cold_plan_approval_reconnect_enters_dispatch_once(
    monkeypatch, session_disk, checkpoint,
):
    """A cold approval must reconnect to the dispatch node, never re-enter the gate."""
    state, disk = await _approve_cold_plan(monkeypatch, session_disk[0])

    workflow, _current = _workflow(monkeypatch, state)
    workflow.restore_entry_loader = None
    gate_entries, dispatches = [], []

    async def gate(gs):
        gate_entries.append(gs)
        return gs

    async def dispatch(gs):
        from backend.workflow.agent_nodes.bioinformatics_dispatch import _bind_bioinformatics_dispatch_boundary
        from backend.workflow.gate_recovery import bind_cold_gate_state
        gs = bind_cold_gate_state(workflow, gs, "bioinformatics_analysis")
        actual = gs["analysis_state"]
        async def persist():
            return await session_store.async_save_session(actual.id, actual, force=True)
        await _bind_bioinformatics_dispatch_boundary(workflow, gs, actual, actual.current_plan.stage, persist)
        dispatches.append(actual)
        return gs

    graph = StateGraph(WorkflowState)
    graph.add_node("restore_entry", workflow._restore_entry)
    graph.add_node("user_review_gate", gate)
    graph.add_node("bioinformatics_analysis", dispatch)
    graph.set_entry_point("restore_entry")
    graph.add_conditional_edges(
        "restore_entry", workflow._route_from_restore_entry,
        {"hold": END, "route_user_review_gate": "user_review_gate",
         "route_bioinformatics_analysis": "bioinformatics_analysis"},
    )
    graph.add_edge("user_review_gate", "bioinformatics_analysis")
    graph.add_edge("bioinformatics_analysis", END)
    workflow.compiled_graph = graph.compile(checkpointer=MemorySaver())

    config = {"configurable": {"thread_id": state.id}}
    if checkpoint == "parked_at_gate":
        await workflow.compiled_graph.aupdate_state(
            config,
            {"analysis_state": state,
             "_restore_entry_plan": {"intent": "graph_node", "target_node": "user_review_gate"}},
            as_node="restore_entry",
        )
        assert (await workflow.compiled_graph.aget_state(config)).next == ("user_review_gate",)
    elif checkpoint == "graph_at_end":
        await workflow.compiled_graph.aupdate_state(
            config, {"analysis_state": state}, as_node="bioinformatics_analysis",
        )
        assert not (await workflow.compiled_graph.aget_state(config)).next

    result = await asyncio.wait_for(workflow.resume(state.id, state), 2)
    assert gate_entries == []
    assert len(dispatches) == 1
    assert result.status != TaskStatus.COMPLETED
    archived = AnalysisState.model_validate_json(disk.read_bytes())
    assert archived.current_plan.status == "approved"
    assert archived.restart_intent.consumed_at
    assert len([record for record in archived.round_loop.additional_execution_dispatches
                if record.dispatch_id == archived.restart_intent.dispatch_intent_id]) == 1


@pytest.mark.asyncio
async def test_live_species_resume_leaves_the_prompt_unanswered(monkeypatch):
    """Only a submitted species decision can release this prompt."""
    state = AnalysisState(
        id="t3-species-live", user_id="owner", current_round=1,
        status=TaskStatus.WAITING_SPECIES_INPUT, plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    workflow = SimpleNamespace(signal_species_input=MagicMock())

    async def owner(*args, **kwargs):
        return state

    async def resume_workflow(session_id, current, signal_fn=None, **kwargs):
        if signal_fn is not None:
            signal_fn(workflow)

    run_resume.bind_facade(lifecycle)
    monkeypatch.setattr(run_resume, "bindings", SimpleNamespace(
        require_session_ownership=owner,
        workflows={state.id: workflow},
        assert_recovery_clear=lambda *a, **k: None,
        _update_session_cache=AsyncMock(),
        async_save_session=AsyncMock(return_value=True),
        teardown_running_workflow=AsyncMock(return_value=True),
    ))
    monkeypatch.setattr(run_resume, "_state_lock", asyncio.Lock(), raising=False)
    monkeypatch.setattr(run_resume, "is_live_runtime_continuation_safe", lambda *a: True, raising=False)
    monkeypatch.setattr(run_resume, "is_forward_resume_blocked", lambda *a, **k: False, raising=False)
    monkeypatch.setattr(run_resume, "state_runtime_coherence", lambda _s: "complete", raising=False)
    monkeypatch.setattr(run_resume, "_resume_workflow", resume_workflow, raising=False)

    await run_resume._resume_analysis_locked(state.id, "owner")
    assert workflow.signal_species_input.call_count == 0

    assert state.status == TaskStatus.WAITING_SPECIES_INPUT
