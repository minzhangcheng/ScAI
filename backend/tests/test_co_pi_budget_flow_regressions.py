"""Budget and reviewer transitions found by the cross-phase audit."""
import asyncio
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisPhase, RunBudget, TaskStatus
from backend.tests.test_phase2_graph_acceptance import _GraphHarness, _graph_state


@pytest.mark.asyncio
@pytest.mark.parametrize("start_paused", [False, True])
async def test_dispatch_budget_question_is_published_and_answerable(monkeypatch, start_paused):
    from backend.routes import interaction
    from backend.services.escalations import host_question_ready
    from backend.state import sessions

    state = _graph_state()
    state.id = "flow-dispatch-publication"
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 120
    harness = _GraphHarness(state, [])
    wf = harness.wf
    monkeypatch.setitem(sessions, state.id, state)
    gs = wf._make_initial_workflow_state(state, current_round=state.current_round)
    result = await wf._bioinformatics_analysis.__wrapped__(wf, gs)
    row = state.escalations[-1]
    assert result["_resume_loop_target"] == "run_budget_gate"
    published = asyncio.Event()

    async def message(msg):
        if msg.type == "state_sync" and host_question_ready(row):
            published.set()

    wf.message_callback = message
    monkeypatch.setitem(interaction.workflows, state.id, wf)
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    if start_paused:
        state.status = TaskStatus.PAUSED
        wf._pause_event.clear()
    task = asyncio.create_task(wf._run_budget_gate(result))
    try:
        if start_paused:
            await asyncio.sleep(0.02)
            assert state.status == TaskStatus.PAUSED
            assert not published.is_set()
            state.status = TaskStatus.RUNNING
            wf._pause_event.set()
        await asyncio.wait_for(published.wait(), timeout=1)
        assert state.status == TaskStatus.WAITING_INPUT
        reply = await interaction._answer_run_budget_locked(
            state.id, state, row, action={"action": "extend_run_budget", "limit_kind": "wall_clock",
                                         "extra_wall_clock_minutes": 30},
        )
        assert reply.success
        resumed = await asyncio.wait_for(task, timeout=1)
        assert resumed["_resume_loop_target"] == "bioinformatics_analysis"
        assert row.resolution_phase == "consumed"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert harness.wf.bioinformatics_agent.execution_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["stage1", "stage2"])
@pytest.mark.parametrize("phase", ["exploration", "innovation"])
async def test_direction_round_limit_only_requires_admission_for_innovation(stage, phase):
    from backend.workflow.agent_nodes.bioinformatics_dispatch import _bind_bioinformatics_dispatch_boundary

    state = _graph_state()
    state.analysis_phase = AnalysisPhase(phase)
    state.current_plan.phase = phase
    state.current_plan.stage = stage
    state.research_mandate.budget = RunBudget(max_direction_rounds=3)
    harness = _GraphHarness(state, [])
    blocked = await _bind_bioinformatics_dispatch_boundary(
        harness.wf, {}, state, stage, AsyncMock(return_value=True),
    )
    if phase == "innovation":
        assert blocked and blocked.get("run_budget_gate")
        assert not state.round_loop.additional_execution_dispatches
    else:
        assert blocked is None
        assert len(state.round_loop.additional_execution_dispatches) == 1
        assert not state.escalations


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["stop_run_budget", "accept_run_budget_limitations"])
async def test_terminal_budget_choice_cancels_pending_dispatch(monkeypatch, action):
    from backend.models.schema_parts.round_loop import PendingDispatchIntent
    from backend.services.run_budget import check_run_budget
    from backend.services.run_budget_gate import build_run_budget_row, mark_answered
    from backend.state import sessions
    from backend.workflow.agent_nodes.run_budget_gate import run_budget_gate_node
    from backend.workflow.loop_state import loop_entry_target, resolve_loop_entry

    state = _graph_state()
    state.id = "flow-budget-stop"
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 120
    plan = state.current_plan
    state.round_loop.pending_text_revision_dispatch = PendingDispatchIntent(
        dispatch_id="not-yet-dispatched", plan_id=plan.id, plan_version=plan.id,
        stage=plan.stage, budget_scope="r2:full", kind="initial",
        mandate_snapshot=state.research_mandate.model_copy(deep=True),
    )
    row = build_run_budget_row(
        state, issues=check_run_budget(state, mandate=state.research_mandate),
        admission_identity=("main", 2), resume_target="bioinformatics_analysis",
        plan_id=plan.id, intent_dispatch_id="not-yet-dispatched", budget_scope="r2:full", stage=plan.stage,
    )
    state.escalations = [row]
    mark_answered(row, {"action": action})
    monkeypatch.setitem(sessions, state.id, state)
    harness = _GraphHarness(state, [])
    assert loop_entry_target(resolve_loop_entry(state, {})) == "bioinformatics_analysis"
    result = await run_budget_gate_node(harness.wf, {"analysis_state": state})
    assert result["_resume_loop_target"] == "generate_final_report"
    assert state.round_loop.pending_text_revision_dispatch is None
    assert loop_entry_target(resolve_loop_entry(state, {})) == "generate_final_report"
    from backend.models.schemas import AnalysisState

    cold = AnalysisState.model_validate_json(harness.snapshots[-1])
    assert loop_entry_target(resolve_loop_entry(cold, {})) == "generate_final_report"


@pytest.mark.asyncio
async def test_pause_keeps_settled_reviewer_agreement_reusable(monkeypatch):
    from backend.services import independent_review as service
    from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate
    from backend.state import sessions
    from backend.tests.test_phase4_review_fixes import _Provider, _WF

    state = _graph_state()
    state.id = "flow-reviewer-pause"
    state.independent_reviewer_enabled = True
    context = begin_gate_context(state, "direction", round_number=2, stage="full")
    bind_gate_mandate(state, "direction")
    monkeypatch.setitem(sessions, state.id, state)
    monkeypatch.setattr(service, "_persist", AsyncMock(return_value=state))
    provider = _Provider()
    wf = _WF(provider)
    kwargs = dict(kind="direction", proposal={"action": {"action": "select"}},
                  gate="direction", gate_instance_id=context["instance_id"], round_number=2,
                  mandate=state.research_mandate, owner_cursor={"proposal": 1})
    task = asyncio.create_task(service.review_decision(wf, state, **kwargs))
    try:
        await asyncio.wait_for(provider.started.wait(), timeout=1)
        state.status = TaskStatus.PAUSED
        provider.release.set()
        record = await asyncio.wait_for(task, timeout=1)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert record.status == "settled" and record.outcome == "agree"
    assert record.stale_reason == ""
    with pytest.raises(service.ReviewerBusy):
        await service.validate_review_for_application(wf, state, record)
    state.status = TaskStatus.RUNNING
    assert await service.validate_review_for_application(wf, state, record) is state
    assert await service.review_decision(wf, state, **kwargs) is record
    assert provider.calls == 1
