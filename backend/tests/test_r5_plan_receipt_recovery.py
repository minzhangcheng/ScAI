"""A cold plan edit must reach the actual plan review node and its revision exit."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.api_requests import PlanReviewRequest, ResumeRequest
from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes import interaction, lifecycle, websockets
from backend.routes.websocket_parts import analysis_connection
from backend.services import session_store
from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate, publish_gate_presentation
from backend.tests.test_gate_presentation_prepare import _state
from backend.tests.test_phase1_cold_gate_recovery import _workflow
from backend.workflow.state import WorkflowState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["plan_review", "plan_revision"])
async def test_cold_modify_recovers_and_routes_the_users_feedback(monkeypatch, tmp_path, gate):
    state = _state()
    state.current_plan.stage = "stage1"
    state.research_mandate.reserved_decisions = [gate]
    begin_gate_context(state, gate, round_number=0, stage="stage1", plan_id=state.current_plan.id)
    bind_gate_mandate(state, gate)
    shown = publish_gate_presentation(state, gate, wait_seconds=-1, plan_id=state.current_plan.id,
                                      hard_wait=True, hard_wait_reason="reserved_decision")
    identity = dict(gate_instance_id=shown["instance_id"], presentation_revision=shown["presentation_revision"],
                    client_request_id="cold-change")
    req = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    text = "Use the existing paired samples"
    disk = tmp_path / "session.json"

    async def owner(*args, **kwargs):
        return state

    async def save(_id, current, *, force=False):
        disk.write_text(current.model_dump_json())
        return True

    for route in (interaction, lifecycle):
        monkeypatch.setattr(route, "require_session_ownership", owner)
        monkeypatch.setattr(route, "workflows", {})
        monkeypatch.setattr(route, "_update_session_cache", AsyncMock())
        monkeypatch.setattr(route, "async_save_session", save)
    monkeypatch.setattr(session_store, "async_save_session", save)
    monkeypatch.setattr(session_store, "update_session_cache", AsyncMock())
    monkeypatch.setattr("backend.utils.websocket_delivery.close_analysis_websocket", AsyncMock())
    monkeypatch.setattr(lifecycle, "is_live_runtime_continuation_safe", lambda *args: True)
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())
    response = await interaction.submit_plan_review(state.id, req, PlanReviewRequest(
        action="modify", origin="user", plan_id=state.current_plan.id, user_input=text, **identity,
    ))
    assert response.success and response.data["resume_required"]
    state = AnalysisState.model_validate_json(disk.read_bytes())
    assert state.status == TaskStatus.WAITING_PLAN_REVIEW
    assert state.public_gate_protocol(live=False)["answer_state"] == "answer_received"
    request = ResumeRequest(gate=gate, lineage_id="main", **identity)
    resumed = await lifecycle.resume_analysis(state.id, req, request)
    assert resumed.success and resumed.data["needs_reconnect"]
    state = AnalysisState.model_validate_json(disk.read_bytes())
    analysis_connection.bind_facade(websockets)
    held = await asyncio.wait_for(analysis_connection._handle_existing_or_held_connection(
        AsyncMock(), state.id, state, object(), snapshot_operation_running=False,
        workflow_running=False, workflow_initializing=False, report_task_running=False,
        report_workflow_running=False, report_tasks={}, _discard_captured_initializing=AsyncMock(),
    ), 2)
    assert not held
    workflow, _ = _workflow(monkeypatch, state)
    workflow.config = SimpleNamespace(max_rounds=5)
    workflow.pi_agent.process_user_plan_feedback.return_value = {
        "action": "revise_with_bioinfo", "guidance_for_bioinfo": text,
    }

    async def sync(current, change, **flags):
        if flags.get("persist", True):
            await save(current.id, current, force=True)

    workflow._send_state_sync = sync
    workflow._require_core_agent = AsyncMock(return_value=None)
    draft = state.current_plan.model_copy(update={"id": "modified-plan", "body": text, "status": "draft"})
    workflow.bioinformatics_agent = SimpleNamespace(revise_plan_incrementally=AsyncMock(return_value=draft))
    workflow.pi_agent.review_bioinfo_plan.return_value = {"decision": "approved", "feedback": "Paired design retained"}
    graph = StateGraph(WorkflowState)
    graph.add_node("restore_entry", lambda values: {})
    graph.add_node("user_review_gate", workflow._user_review_gate)
    graph.add_node("planning_dialogue", workflow._planning_dialogue)
    graph.set_entry_point("restore_entry")
    graph.add_conditional_edges("restore_entry", workflow._route_from_restore_entry,
                                {"route_user_review_gate": "user_review_gate", "hold": END})
    graph.add_conditional_edges("user_review_gate", workflow._after_review,
                                {"revise": "planning_dialogue", "approved": END, "abort": END, "failed": END})
    graph.add_edge("planning_dialogue", END)
    workflow.compiled_graph = graph.compile(checkpointer=MemorySaver())
    result = await asyncio.wait_for(workflow.resume(state.id, state), 3)
    workflow.pi_agent.process_user_plan_feedback.assert_awaited_once()
    revision = workflow.bioinformatics_agent.revise_plan_incrementally
    revision.assert_awaited_once()
    assert text in revision.await_args.kwargs["pi_feedback"]
    assert result.current_plan.id == "modified-plan" and result.current_plan.body == text
    restored = AnalysisState.model_validate_json(disk.read_bytes())
    assert not restored.pending_gate_context[gate].get("pending_answer")
    assert restored.current_plan.status != "approved" and restored.round_loop.pending_text_revision_dispatch is None
