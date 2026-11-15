"""Cross-phase transitions through actual workflow nodes and graph routing."""
import asyncio
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import RunBudget
from backend.tests.test_phase2_graph_acceptance import _GraphHarness, _graph_state


@pytest.mark.asyncio
@pytest.mark.parametrize("cold_restart", [False, True])
async def test_budget_extension_reenters_initializer_once_then_reaches_pipeline(monkeypatch, cold_restart):
    from backend.routes import interaction
    from backend.state import sessions

    state = _graph_state()
    state.id = "flow-budget-round"
    state.current_round = 0
    state.current_plan = None
    state.round_loop.phase = "closed"
    state.restore_resume_kind = None
    state.restore_resume_node = None
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 120
    reached = []

    async def profiling(gs):
        reached.append(gs["analysis_state"].current_round)
        return gs

    async def finish_planning(gs):
        gs["analysis_state"].final_report_requested = True
        return gs

    harness = _GraphHarness(state, [], node_overrides={
        "_data_profiling": profiling, "_pi_planning": finish_planning,
    })
    wf = harness.wf
    monkeypatch.setitem(sessions, state.id, state)
    monkeypatch.setitem(interaction.workflows, state.id, wf)

    async def publish(current, *, force=False):
        monkeypatch.setitem(sessions, current.id, current)
        return await harness._persist(current, force=force)

    async def save(session_id, current, *, force=False):
        return await publish(current, force=force)

    wf.state_callback = publish
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    answered = []
    can_answer = not cold_restart

    async def message(msg):
        if msg.type != "state_sync" or not can_answer:
            return
        current = sessions[state.id]
        for row in current.escalations:
            summary = row.result_summary or {}
            if (row.status == "open" and summary.get("subcontext") == "run_budget"
                    and summary.get("phase") == "ready"):
                response = await interaction._answer_run_budget_locked(
                    current.id, current, row,
                    action={"action": "extend_run_budget", "limit_kind": "wall_clock",
                            "extra_wall_clock_minutes": 30},
                )
                assert response.success
                answered.append(row.id)

    wf.message_callback = message
    if cold_restart:
        from backend.models.schemas import AnalysisState
        from backend.workflow.gate_recovery import needs_cold_gate_owner, resume_cold_gate_owner

        gs = wf._make_initial_workflow_state(state, current_round=0)
        parked = await wf._initialize_round.__wrapped__(wf, gs)
        assert parked["_resume_loop_target"] == "run_budget_gate"
        cold = AnalysisState.model_validate_json(state.model_dump_json())
        monkeypatch.setitem(sessions, cold.id, cold)
        can_answer = True
        assert needs_cold_gate_owner(cold, None)
        final = await asyncio.wait_for(resume_cold_gate_owner(
            wf, cold, None, {"configurable": {"thread_id": cold.id}},
        ), timeout=4)
    else:
        result = await harness.run(state, timeout=4)
        final = result["analysis_state"]
    assert len(answered) == 1
    assert reached == [1]
    assert final.current_round == 1
    assert len(final.round_loop.budget_extensions) == 1
    assert final.escalations[0].resolution_phase == "consumed"


@pytest.mark.asyncio
async def test_dispatch_budget_refusal_reaches_real_bioinformatics_node_result():
    state = _graph_state()
    state.id = "flow-budget-dispatch"
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 120
    harness = _GraphHarness(state, [])
    gs = harness.wf._make_initial_workflow_state(state, current_round=state.current_round)
    result = await harness.wf._bioinformatics_analysis.__wrapped__(harness.wf, gs)
    assert result["analysis_state"] is state
    assert result["_resume_loop_target"] == "run_budget_gate"
    assert harness.wf._after_bioinformatics(result) == "run_budget_gate"
    assert harness.wf.bioinformatics_agent.execution_count == 0
    assert not state.round_loop.additional_execution_dispatches


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_lock", [False, True])
async def test_real_bioinformatics_node_passes_current_state_to_park_owner(monkeypatch, tail_lock):
    from backend.workflow.agent_nodes import mid_batch

    state = _graph_state()
    state.id = "flow-midbatch-node"
    harness = _GraphHarness(state, [])
    if tail_lock:
        harness.wf._pause_bioinformatics_tail_lock = asyncio.Lock()
    outcome = {"status": "mid_batch_park", "mid_batch_park": {"park_id": "park"}}
    harness.wf.bioinformatics_agent.run_autonomous_analysis = AsyncMock(return_value=outcome)
    persist = AsyncMock()
    monkeypatch.setattr(mid_batch, "persist_mid_batch_park", persist)
    gs = harness.wf._make_initial_workflow_state(state, current_round=state.current_round)
    result = await harness.wf._bioinformatics_analysis.__wrapped__(harness.wf, gs)
    assert result["analysis_state"] is state
    assert result["bioinformatics_result"] == outcome
    persist.assert_awaited_once()
    assert persist.await_args.args[1] is state
    assert not state.batch_reviews


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement_status", ["paused", "running"])
async def test_integration_rejects_late_result_after_same_identity_owner_replacement(
    monkeypatch, replacement_status,
):
    from backend.models.schemas import AnalysisState, TaskStatus
    from backend.state import sessions
    from backend.tests.test_integration_synthesis_node import _Harness, _state_with_batch
    from backend.workflow.helpers import WorkflowSupersededError

    state = _state_with_batch()
    state.id = "flow-integration-owner"
    state.plan_format = "text"
    harness = _Harness([{"direction": "NEW", "direction_id": "int_001"}])
    replacement = None

    async def proposal(*args):
        nonlocal replacement
        replacement = AnalysisState.model_validate_json(state.model_dump_json())
        replacement.status = TaskStatus(replacement_status)
        replacement.pending_human_input = "New user instruction"
        monkeypatch.setitem(sessions, state.id, replacement)
        return {"status": "completed"}

    harness.pi_agent.propose_integration_claims = proposal
    with pytest.raises(WorkflowSupersededError):
        await harness._integration_synthesis({"analysis_state": state})
    assert state.current_round == replacement.current_round == 3
    assert state.integration_cycle == replacement.integration_cycle == 0
    assert sessions[state.id] is replacement
    assert replacement.pending_human_input == "New user instruction"
    assert not any(row.phase == "integration" for row in state.round_results)


@pytest.mark.asyncio
@pytest.mark.parametrize("answered", [False, True])
@pytest.mark.parametrize("action", ["finalize_with_limitations", "stop_integration"])
@pytest.mark.parametrize("fresh_graph", [False, True])
async def test_cold_conclusion_question_retains_recoverable_owner(monkeypatch, answered, action, fresh_graph):
    from backend.models.schemas import AnalysisState, RoundResult
    from backend.models.schema_parts.review import ConclusionReadiness
    from backend.tests.test_integration_synthesis_node import _Harness, _state_with_batch
    from backend.workflow.gate_recovery import needs_cold_gate_owner, resume_cold_gate_owner
    from backend.routes import interaction
    from backend.state import sessions

    state = _state_with_batch()
    state.plan_format = "text"
    harness = _Harness([])
    harness._batch_review_event = asyncio.Event()
    published = asyncio.Event()

    async def save(*args, **kwargs):
        published.set()
        return True

    harness.state_callback = save
    result = RoundResult(round_number=3, phase="integration", result_identity_key="integration:3")
    readiness = ConclusionReadiness(checked_round=3, scope="integration", ready=False, missing=["core_claim"], fingerprint="readiness")
    result.conclusion_readiness = readiness
    state.round_results.append(result)
    state.pending_integration = False
    task = asyncio.create_task(harness._ask_integration_conclusion_readiness(
        {"analysis_state": state}, state, result, readiness,
    ))
    try:
        await asyncio.wait_for(published.wait(), timeout=1)
        cold = AnalysisState.model_validate_json(state.model_dump_json())
        if answered:
            cold.escalations[-1].status = "answered"
            cold.escalations[-1].answer = {"action": action}
            cold.escalations[-1].resolution_phase = "received"
        assert needs_cold_gate_owner(cold, None)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    # Resume the compiled production graph with only external model/tool work
    # absent. Replaying synthesis would fail because these agents cannot synthesize.
    restored = _GraphHarness(cold, [])
    wf = restored.wf
    question_id = cold.escalations[-1].id
    monkeypatch.setitem(sessions, cold.id, cold)
    monkeypatch.setitem(interaction.workflows, cold.id, wf)

    async def persist(current, *, force=False):
        monkeypatch.setitem(sessions, current.id, current)
        return await restored._persist(current, force=force)

    async def save(session_id, current, *, force=False):
        return await persist(current, force=force)

    wf.state_callback = persist
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())

    async def answer(msg):
        if msg.type != "state_sync":
            return
        from backend.services.escalations import host_question_ready

        current = sessions[cold.id]
        row = next(row for row in current.escalations if row.id == question_id)
        if row.status == "open" and host_question_ready(row):
            await interaction._answer_integration_conclusion_readiness_locked(
                current.id, current, row,
                action={"action": action},
            )

    wf.message_callback = answer
    if fresh_graph:
        final = (await restored.run(cold, timeout=3))["analysis_state"]
    else:
        final = await asyncio.wait_for(resume_cold_gate_owner(
            wf, cold, None, {"configurable": {"thread_id": cold.id}},
        ), timeout=3)
    assert final.current_round == 3
    assert final.integration_cycle == 0
    assert len(final.round_results) == 3
    assert len(final.escalations) == 1
    assert final.escalations[0].id == question_id
    assert final.escalations[0].resolution_phase == "consumed"
    assert final.round_results[-1].conclusion_readiness.ready is False
    assert any("limitations" in note for note in final.round_results[-1].evidence_notes) == (
        action == "finalize_with_limitations"
    )
    durable = AnalysisState.model_validate_json(restored.snapshots[-1])
    assert durable.escalations[0].resolution_phase == "consumed"
    assert durable.final_report_requested
    assert restored.wf.bioinformatics_agent.execution_count == 0
    # A crash after the consumption save, before the graph advances, must
    # retain the committed report exit rather than synthesize again.
    monkeypatch.setitem(sessions, durable.id, durable)
    replayed = await asyncio.wait_for(resume_cold_gate_owner(
        wf, durable, None, {"configurable": {"thread_id": durable.id + "-after-consumption"}},
    ), timeout=3)
    assert replayed.current_round == 3 and replayed.integration_cycle == 0
    assert len(replayed.round_results) == 3 and len(replayed.escalations) == 1
    assert replayed.round_results[-1].evidence_notes == final.round_results[-1].evidence_notes


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["inputs", "conclusion"])
async def test_queued_integration_question_waits_for_user_authority(kind):
    from types import SimpleNamespace
    from backend.models.schemas import EscalationRequest, RoundResult
    from backend.models.schema_parts.review import ConclusionReadiness
    from backend.tests.test_integration_synthesis_node import _Harness, _state_with_batch

    state = _state_with_batch()
    state.escalations = [EscalationRequest(
        id="earlier-question", context="gate", gate="integration",
        question={"text": "Earlier decision", "options": [
            {"label": "Continue", "action": {"action": "continue"}},
        ]},
    )]
    harness = _Harness([])
    harness._batch_review_event = asyncio.Event()
    result = RoundResult(round_number=3, phase="integration", result_identity_key="integration:3")
    readiness = ConclusionReadiness(checked_round=3, scope="integration", ready=False, missing=["core_claim"], fingerprint="readiness")
    result.conclusion_readiness = readiness
    state.round_results.append(result)
    state.pending_integration = False
    if kind == "conclusion":
        wait = harness._ask_integration_conclusion_readiness(
            {"analysis_state": state}, state, result, readiness,
        )
    else:
        wait = harness._ask_integration_readiness(
            {"analysis_state": state}, state,
            SimpleNamespace(missing=["B"], fingerprint="inputs", prepared={"available": [], "required": ["B"]}),
            [],
        )
    task = asyncio.create_task(wait)
    try:
        await asyncio.sleep(0.02)
        assert not task.done(), "A queued question must not automatically finalize integration"
        assert state.escalations[-1].status == "queued"
        assert state.escalations[-1].resolution_phase != "consumed"
        state.escalations[0].status = "answered"
        state.escalations[0].resolution_phase = "consumed"

        async def promoted():
            while state.escalations[-1].status == "queued":
                await asyncio.sleep(0.01)

        await asyncio.wait_for(promoted(), timeout=1)
        assert not task.done()
        row = state.escalations[-1]
        row.status = "answered"
        row.answered_by = "user"
        row.answer = {"action": "stop_integration"}
        row.resolution_phase = "received"
        harness._batch_review_event.set()
        assert await asyncio.wait_for(task, timeout=1) in {"stop", "stop_integration"}
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cold_recovery_rejects_real_owner_replacement_during_checkpoint(monkeypatch):
    from backend.state import sessions
    from backend.tests.test_phase4_lead_regressions import _answered_budget_state
    from backend.workflow.gate_recovery import resume_cold_gate_owner
    from backend.workflow.helpers import WorkflowSupersededError

    state, row = _answered_budget_state()
    harness = _GraphHarness(state, [])
    monkeypatch.setitem(sessions, state.id, state)
    update = harness.wf.compiled_graph.aupdate_state
    replacement = None

    async def replace_after_checkpoint(*args, **kwargs):
        nonlocal replacement
        result = await update(*args, **kwargs)
        replacement = state.model_copy(deep=True)
        replacement.pending_human_input = "A newer user instruction"
        monkeypatch.setitem(sessions, state.id, replacement)
        return result

    monkeypatch.setattr(harness.wf.compiled_graph, "aupdate_state", replace_after_checkpoint)
    with pytest.raises(WorkflowSupersededError):
        await resume_cold_gate_owner(
            harness.wf, state, None, {"configurable": {"thread_id": state.id}},
        )
    assert sessions[state.id] is replacement
    assert not replacement.round_loop.budget_extensions
    assert row.resolution_phase == replacement.escalations[0].resolution_phase == "received"


@pytest.mark.asyncio
async def test_conclusion_answer_respects_pause_and_failed_commit(monkeypatch):
    from backend.models.schemas import RoundResult, TaskStatus
    from backend.models.schema_parts.review import ConclusionReadiness
    from backend.state import sessions
    from backend.tests.test_integration_synthesis_node import _Harness, _state_with_batch

    state = _state_with_batch()
    harness = _Harness([])
    harness._batch_review_event = asyncio.Event()
    harness._pause_event = asyncio.Event()
    harness._pause_event.set()
    published = asyncio.Event()
    monkeypatch.setitem(sessions, state.id, state)
    readiness = ConclusionReadiness(checked_round=3, scope="integration", missing=["core_claim"], fingerprint="fp")
    result = RoundResult(round_number=3, phase="integration", result_identity_key="integration:3",
                         conclusion_readiness=readiness)
    state.round_results.append(result)

    async def save(current, *, force=False):
        if current.escalations[-1].resolution_phase == "consumed":
            raise RuntimeError("consumption save refused")
        published.set()
        return True

    harness.state_callback = save
    task = asyncio.create_task(harness._ask_integration_conclusion_readiness(
        {"analysis_state": state}, state, result, readiness,
    ))
    try:
        await asyncio.wait_for(published.wait(), timeout=1)
        row = state.escalations[-1]
        state.status = TaskStatus.PAUSED
        harness._pause_event.clear()
        row.status, row.answered_by, row.resolution_phase = "answered", "user", "received"
        row.answer = {"action": "finalize_with_limitations"}
        harness._batch_review_event.set()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert row.resolution_phase == "received"
        state.status = TaskStatus.WAITING_INPUT
        harness._pause_event.set()
        with pytest.raises(RuntimeError, match="consumption save refused"):
            await asyncio.wait_for(task, timeout=1)
        assert row.resolution_phase == "received"
        assert not state.final_report_requested
        assert not result.evidence_notes and not readiness.ready
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_missing_conclusion_answer_owner_cannot_finalize():
    from backend.models.schemas import RoundResult
    from backend.models.schema_parts.review import ConclusionReadiness
    from backend.tests.test_integration_synthesis_node import _Harness, _state_with_batch
    from backend.workflow.helpers import WorkflowSupersededError

    state = _state_with_batch()
    harness = _Harness([])
    result = RoundResult(round_number=3, phase="integration", result_identity_key="integration:3")
    readiness = ConclusionReadiness(checked_round=3, scope="integration", missing=["core_claim"], fingerprint="fp")
    with pytest.raises(WorkflowSupersededError):
        await harness._ask_integration_conclusion_readiness({"analysis_state": state}, state, result, readiness)
    assert not state.final_report_requested
    assert state.escalations[-1].status == "open"
    assert state.escalations[-1].resolution_phase != "consumed"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["stop_integration", "integrate_available"])
async def test_cold_input_readiness_consumes_saved_answer_with_its_effect(monkeypatch, action):
    from types import SimpleNamespace
    from backend.models.schemas import AnalysisState
    from backend.state import sessions
    from backend.tests.test_integration_synthesis_node import _Harness
    from backend.tests.test_phase2_review_fixes import _integration_state, _wait_for_integration_row

    state = _integration_state()
    harness = _Harness([])
    harness._batch_review_event = asyncio.Event()
    readiness = SimpleNamespace(prepared={"available": ["a"], "required": ["a", "b"]},
                                missing=["b"], fingerprint="inputs")
    task = asyncio.create_task(harness._ask_integration_readiness({}, state, readiness, []))
    try:
        row = await _wait_for_integration_row(state)
        cold = AnalysisState.model_validate_json(state.model_dump_json())
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    row = cold.escalations[-1]
    row.status, row.answered_by, row.resolution_phase = "answered", "user", "received"
    row.answer = {"action": action}
    monkeypatch.setitem(sessions, cold.id, cold)
    restored = _Harness([])
    restored._batch_review_event = asyncio.Event()
    snapshots = []

    async def persist(current, *, force=False):
        snapshots.append(current.model_dump_json())
        return True

    restored.state_callback = persist
    decision = await asyncio.wait_for(restored._ask_integration_readiness({}, cold, readiness, []), timeout=0.3)
    assert decision == ("stop" if action == "stop_integration" else "integrate_available")
    assert len(cold.escalations) == 1
    durable = AnalysisState.model_validate_json(snapshots[-1])
    assert durable.escalations[0].resolution_phase == "consumed"
    if action == "stop_integration":
        assert durable.final_report_requested and durable.round_loop.user_summary_requested
    else:
        assert durable.sandbox_state["integration_scope_waivers"] == ["b"]
