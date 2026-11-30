"""Cold reconnection must restore the decision owner, not start a new round."""
import asyncio
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from backend.models.schemas import AnalysisPlan, AnalysisState, PlanStep, ResearchMandate, TaskStatus
from backend.routes import interaction, lifecycle, websockets as websocket
from backend.routes.lifecycle_parts import run_resume
from backend.routes.websocket_parts import analysis_connection
from backend.services.escalations import build_safe_escalation, enqueue_escalation
from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate, gate_context
from backend.workflow import SingleCellAnalysisWorkflow, core
from backend.workflow.state import WorkflowState


def _plan_state(*, budget=None):
    state = AnalysisState(id="cold-plan", user_id="owner", current_round=3,
        status=TaskStatus.WAITING_PLAN_REVIEW, plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="manual", budget=budget))
    state.current_plan = AnalysisPlan(phase="exploration", stage="full", overview="p",
        body="# Cold plan\n\nQC the cells.",
        cohort_declaration_draft={"scope": "full"},
        steps=[], status="user_reviewing")
    begin_gate_context(state, "plan_review", round_number=3, stage="full", plan_id=state.current_plan.id)
    bind_gate_mandate(state, "plan_review")
    row = build_safe_escalation(state, "plan_review", reason="review", mandate=state.research_mandate,
        context=gate_context(state, "plan_review"))
    enqueue_escalation(state, row)
    return AnalysisState.model_validate_json(state.model_dump_json())


def _workflow(monkeypatch, state):
    monkeypatch.setattr(core, "is_live_runtime_continuation_safe", lambda *a: True)
    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = state.id
    wf._settings_provider = None
    wf._plan_review_event = asyncio.Event()
    wf._plan_review_action = None
    wf._pause_event = asyncio.Event()
    wf._pause_event.set()
    wf._pause_transition_event = asyncio.Event()
    wf._annotation_event = asyncio.Event()
    wf._continue_event = asyncio.Event()
    wf._supplementary_queue = deque()
    wf._send_message = AsyncMock()
    wf.pi_agent = SimpleNamespace(process_user_plan_feedback=AsyncMock(return_value={
        "action": "revise", "guidance_for_bioinfo": "Use paired samples"}),
        review_bioinfo_plan=AsyncMock(), review_cluster_annotations=AsyncMock())
    current = {"state": state}

    async def save_projection(st, *args, **kwargs):
        current["state"] = st
        wf._current_analysis_state = st
    wf._send_state_sync = AsyncMock(side_effect=save_projection)
    monkeypatch.setattr(interaction, "workflows", {state.id: wf})
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "mark_gate_action_received", AsyncMock())
    return wf, current


def _compile(wf, owner, owner_name, next_name, seen):
    async def continuation(gs):
        seen.append(gs)
        gs["analysis_state"].status = TaskStatus.COMPLETED
        return gs
    graph = StateGraph(WorkflowState)
    graph.add_node("restore_entry", lambda st: {})
    graph.add_node(owner_name, owner)
    graph.add_node(next_name, continuation)
    graph.set_entry_point("restore_entry")
    graph.add_conditional_edges("restore_entry", wf._route_from_restore_entry,
        {"hold": END, f"route_{owner_name}": owner_name, f"route_{next_name}": next_name})
    if owner_name == "user_review_gate":
        graph.add_conditional_edges(owner_name, wf._after_review,
            {"revise": next_name, "approved": next_name, "abort": END, "failed": END})
    else:
        graph.add_edge(owner_name, next_name)
    graph.add_edge(next_name, END)
    wf.compiled_graph = graph.compile(checkpointer=MemorySaver())


async def _until(predicate, task):
    for _ in range(300):
        if task.done():
            await task
            break
        if predicate():
            return
        await asyncio.sleep(.001)
    assert predicate(), "cold owner failed to reach its parked boundary"


@pytest.mark.asyncio
@pytest.mark.parametrize("restored", [False, True])
async def test_cold_resume_route_ws_real_graph_parks_then_modifies(monkeypatch, restored):
    state = _plan_state()
    if restored:
        state.restore_resume_kind = "semantic_gate"
        state.restore_resume_gate = "plan_review"
        state.restore_resume_workflow_state = {"planning_stage": "full", "pi_instructions": {"frozen": True}}
    run_resume.bind_facade(lifecycle)
    monkeypatch.setattr(run_resume, "bindings", SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state), workflows={}))
    response = await run_resume._resume_analysis_locked(state.id, "owner")
    assert response.data["needs_reconnect"] and response.data["needs_decision"]
    assert state.escalations[0].status == "open"
    analysis_connection.bind_facade(websocket)
    held = await analysis_connection._handle_existing_or_held_connection(
        AsyncMock(), state.id, state, object(), snapshot_operation_running=False,
        workflow_running=False, workflow_initializing=False, report_task_running=False,
        report_workflow_running=False, report_tasks={}, _discard_captured_initializing=AsyncMock())
    assert held is False
    wf, current = _workflow(monkeypatch, state)
    seen = []
    _compile(wf, wf._user_review_gate, "user_review_gate", "planning_dialogue", seen)
    task = asyncio.create_task(wf.resume(state.id, state))
    try:
        await _until(lambda: current["state"].public_gate_protocol().get("ready"), task)
        parked = current["state"]
        assert not task.done() and not seen
        assert parked.current_round == 3
        assert parked.escalations[0].id == state.escalations[0].id
        wf.pi_agent.review_bioinfo_plan.assert_not_called()
        await interaction._answer_escalation_locked(state.id, parked, parked.escalations[0],
            action={"action": "modify", "user_input": "paired design"})
        result = await asyncio.wait_for(task, 3)
        assert result.status == TaskStatus.COMPLETED
        assert len(seen) == 1 and seen[0]["user_plan_feedback"] == "Use paired samples"
        assert seen[0]["current_round"] == 3
        if restored:
            assert seen[0]["pi_instructions"] == {"frozen": True}
        wf.pi_agent.process_user_plan_feedback.assert_awaited_once()
        assert result.escalations[0].resolution_phase == "consumed"
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", ["applied", "consumed"])
async def test_cold_graph_reconstructs_saved_modify_continuation(monkeypatch, cursor):
    state = _plan_state()
    row = state.escalations[0]
    row.status = "answered"
    row.answer = {"action": "modify", "user_input": "paired design"}
    row.result_summary = {"action": "modify", "outcome": "revise", "guidance": "Saved guidance"}
    row.resolution_phase = cursor
    state = AnalysisState.model_validate_json(state.model_dump_json())
    wf, current = _workflow(monkeypatch, state)
    seen = []
    _compile(wf, wf._user_review_gate, "user_review_gate", "planning_dialogue", seen)
    result = await asyncio.wait_for(wf.resume(state.id, state), 3)
    assert result.status == TaskStatus.COMPLETED
    assert len(seen) == 1 and seen[0]["user_plan_feedback"] == "Saved guidance"
    wf.pi_agent.process_user_plan_feedback.assert_not_called()


@pytest.mark.asyncio
async def test_cold_annotation_owner_reuses_question_without_new_science(monkeypatch):
    from backend.models.schemas import AnalysisPhase, AnnotationConfirmationState, ClusterAnnotation
    from backend.workflow.annotation_parts import callback
    state = AnalysisState(id="cold-annotation", user_id="owner", current_round=3,
        analysis_phase=AnalysisPhase.EXPLORATION, status=TaskStatus.WAITING_ANNOTATION,
        plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="manual"))
    state.annotation_state = AnnotationConfirmationState(pending=True, validation_status="completed",
        annotation_source={"partition_digest": "digest"},
        cluster_annotations=[ClusterAnnotation(cluster_id="0", cell_type="T", confidence="high")])
    begin_gate_context(state, "annotation", round_number=3, stage="exploration")
    bind_gate_mandate(state, "annotation")
    row = build_safe_escalation(state, "annotation", reason="confirm", mandate=state.research_mandate,
        context=gate_context(state, "annotation"))
    enqueue_escalation(state, row)
    state = AnalysisState.model_validate_json(state.model_dump_json())
    wf, current = _workflow(monkeypatch, state)
    wf.bioinformatics_agent = SimpleNamespace(code_history=[], sandbox=object())
    wf._run_annotation_validation_round = AsyncMock()
    seen = []
    _compile(wf, AsyncMock(), "user_review_gate", "bioinformatics_analysis", seen)
    task = asyncio.create_task(wf.resume(state.id, state))
    try:
        await _until(lambda: current["state"].public_gate_protocol().get("ready"), task)
        assert not task.done() and not seen
        parked = current["state"]
        assert parked.annotation_state.cluster_annotations[0].cell_type == "T"
        assert len(parked.escalations) == 1
        wf.pi_agent.review_cluster_annotations.assert_not_called()
        wf._run_annotation_validation_round.assert_not_called()
        await interaction._answer_escalation_locked(state.id, parked, parked.escalations[0],
            action={"action": "confirm", "overrides": {}})
        result = await asyncio.wait_for(task, 3)
        assert len(seen) == 1 and result.annotation_state.confirmed
        assert result.current_round == 3 and len(result.gate_decision_records) == 1
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["plan_review", "annotation", "round_acceptance"])
async def test_invalid_timer_recovery_rolls_back_same_question_on_save_failure(monkeypatch, gate):
    from backend.constants import GATE_ROUND_WAIT
    from backend.models.schemas import AnnotationConfirmationState, ClusterAnnotation
    from backend.workflow import annotation
    from backend.workflow.annotation_parts import callback
    state = _plan_state()
    if gate != "plan_review":
        state.escalations.clear()
        state.status = TaskStatus.WAITING_ANNOTATION if gate == "annotation" else TaskStatus.WAITING_INPUT
        if gate == "annotation":
            state.annotation_state = AnnotationConfirmationState(pending=True,
                cluster_annotations=[ClusterAnnotation(cluster_id="0", cell_type="T", confidence="high")])
        begin_gate_context(state, gate, round_number=3, stage="exploration")
        bind_gate_mandate(state, gate)
        enqueue_escalation(state, build_safe_escalation(state, gate, reason="test", mandate=state.research_mandate,
            context=gate_context(state, gate)))
    row = state.escalations[0]
    row.status = "timed_out"
    row.answer = {"action": "invalid"}
    row.resolution_phase = "received"
    wf, _ = _workflow(monkeypatch, state)
    before = state.model_dump(mode="json")
    wf._send_state_sync = AsyncMock(side_effect=RuntimeError("save not acknowledged"))
    with pytest.raises(RuntimeError, match="save not acknowledged"):
        if gate == "plan_review":
            await wf._user_review_gate({"analysis_state": state, "planning_stage": "full"})
        elif gate == "annotation":
            callback.bind_facade(annotation)
            await callback.review_and_confirm_annotations(wf, {"state": state, "result": {}, "annotations": {}},
                {}, "", "", resume_parked=True)
        else:
            await wf._nonlegacy_wait_gate({"analysis_state": state}, state, GATE_ROUND_WAIT, gate,
                context=gate_context(state, gate), active_resolved=False)
    assert state.escalations[0] is row
    assert state.model_dump(mode="json") == before
    assert wf._send_message.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("actor", ["user", "co_pi"])
async def test_cold_supplementary_ledger_is_recovered_before_new_decision(monkeypatch, actor):
    from backend.constants import GATE_ROUND_WAIT
    from backend.services.gate_actions import apply_gate_action
    from backend.workflow.gate_recovery import needs_cold_gate_owner
    state = AnalysisState(id="cold-supp", user_id="owner", current_round=3,
        status=TaskStatus.RUNNING, research_mandate=ResearchMandate(objective="x", autonomy="manual"))
    begin_gate_context(state, "round_acceptance", round_number=3, stage="round")
    bind_gate_mandate(state, "round_acceptance")
    result = apply_gate_action(state, "round_acceptance", {"action": "supplementary", "request_text": "Check robustness"},
        actor=actor, decision_id=None)
    state = AnalysisState.model_validate_json(state.model_dump_json())
    wf, current = _workflow(monkeypatch, state)
    wf._state = state
    from backend.workflow.core_parts import initialization
    initialization.bind_facade(core)
    await initialization._rebuild_supplementary_queue(wf)
    assert list(wf._supplementary_queue) == [(result.supplementary_request_id, "round")]
    assert needs_cold_gate_owner(state, None)
    observed = []
    async def settle(st, request_id, target):
        observed.append((request_id, target))
        st.sandbox_state["supplementary_requests_v1"][request_id]["status"] = "settled"
    wf._run_supplementary_analysis = AsyncMock(side_effect=settle)
    wf.pi_agent.review_round_acceptance = AsyncMock(return_value=None)
    task = asyncio.create_task(wf._nonlegacy_wait_gate({"analysis_state": state}, state, GATE_ROUND_WAIT,
        "round_acceptance", context=gate_context(state, "round_acceptance"), active_resolved=False))
    try:
        await _until(lambda: state.public_gate_protocol().get("ready"), task)
        assert observed == [(result.supplementary_request_id, "round")]
        assert len(state.gate_decision_records) == 1 and not task.done()
        assert len(state.escalations) == 1
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
async def test_stop_during_plan_feedback_keeps_committed_stop(monkeypatch):
    from backend.services.escalations import withdraw_escalations
    state = _plan_state()
    row = state.escalations[0]
    row.status = "answered"
    row.answer = {"action": "modify", "user_input": "paired design"}
    row.resolution_phase = "received"
    wf, _ = _workflow(monkeypatch, state)
    entered, release = asyncio.Event(), asyncio.Event()
    async def feedback(**kwargs):
        entered.set()
        await release.wait()
        return {"action": "revise", "guidance_for_bioinfo": "stale"}
    wf.pi_agent.process_user_plan_feedback = AsyncMock(side_effect=feedback)
    gs = {"analysis_state": state, "planning_stage": "full"}
    task = asyncio.create_task(wf._user_review_gate(gs))
    await asyncio.wait_for(entered.wait(), 2)
    context = gate_context(state, "plan_review")
    context.update(stop_recorded=True, terminal_recorded=True)
    state.status = TaskStatus.STOPPED
    state.research_mandate.objective = "Edited while model was pending"
    withdraw_escalations(state)
    saved = wf._send_state_sync.await_count
    release.set()
    await asyncio.wait_for(task, 2)
    assert state.status == TaskStatus.STOPPED and context["stop_recorded"]
    assert state.research_mandate.objective == "Edited while model was pending"
    assert row.resolution_phase == "consumed"
    assert gs["should_continue"] is False
    assert not gs.get("user_plan_feedback") and not state.gate_decision_records
    assert wf._send_state_sync.await_count == saved


@pytest.mark.asyncio
async def test_saved_live_answer_retry_wakes_only_its_unconsumed_owner(monkeypatch):
    from backend.services.escalations import answer_digest
    from backend.services.gate_decisions import mark_gate_protocol_ready
    state = _plan_state()
    row = state.escalations[0]
    action = {"action": "modify", "user_input": "paired"}
    row.status = "answered"
    row.answer = action
    row.answer_digest = answer_digest(action)
    row.resolution_phase = "received"
    row.result_summary = {"status": "answered", "nonterminal": True}
    mark_gate_protocol_ready(state, "plan_review", ready=False, escalation_id=row.id,
        question_revision=row.question_revision, instance_id=row.gate_instance_id)
    wf, _ = _workflow(monkeypatch, state)
    assert not wf._plan_review_event.is_set()
    await interaction._answer_escalation_locked(state.id, state, row, action=action)
    assert wf._plan_review_event.is_set()
    interaction.async_save_session.assert_not_called()
    wf._plan_review_event.clear()
    begin_gate_context(state, "round_acceptance", round_number=3, stage="round")
    state.status = TaskStatus.WAITING_INPUT
    await interaction._answer_escalation_locked(state.id, state, row, action=action)
    assert not wf._plan_review_event.is_set()


@pytest.mark.asyncio
async def test_late_annotation_model_does_not_reopen_after_stop(monkeypatch):
    from backend.models.schemas import AnalysisPhase, AnnotationConfirmationState, ClusterAnnotation
    from backend.workflow import annotation
    from backend.workflow.annotation_parts import callback
    state = AnalysisState(id="late-annotation", user_id="owner", current_round=1,
        analysis_phase=AnalysisPhase.EXPLORATION, status=TaskStatus.WAITING_ANNOTATION,
        research_mandate=ResearchMandate(objective="x", autonomy="manual"))
    state.annotation_state = AnnotationConfirmationState(pending=True, validation_status="completed",
        annotation_source={"partition_digest": "digest"},
        cluster_annotations=[ClusterAnnotation(cluster_id="0", cell_type="T", confidence="high")])
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    bind_gate_mandate(state, "annotation")
    wf, _ = _workflow(monkeypatch, state)
    entered, release = asyncio.Event(), asyncio.Event()
    async def model(*args, **kwargs):
        entered.set()
        await release.wait()
        return None
    wf.pi_agent.review_cluster_annotations = AsyncMock(side_effect=model)
    callback.bind_facade(annotation)
    task = asyncio.create_task(callback.review_and_confirm_annotations(wf,
        {"state": state, "result": {}, "annotations": {}}, {}, "", "", resume_parked=True))
    await asyncio.wait_for(entered.wait(), 2)
    gate_context(state, "annotation").update(stop_recorded=True, terminal_recorded=True)
    state.status = TaskStatus.STOPPED
    release.set()
    await asyncio.wait_for(task, 2)
    assert state.status == TaskStatus.STOPPED
    assert state.escalations == [] and not state.annotation_state.confirmed
    wf._send_state_sync.assert_not_called()
    assert not any("Annotation confirmed" in str(call) for call in wf._send_message.await_args_list)
