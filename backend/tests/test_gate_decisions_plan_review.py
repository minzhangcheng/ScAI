"""Plan-review gate decisions: actor, action, save ordering, stop suppression."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisPlan, AnalysisState, PlanStep, TaskStatus
from backend.services.gate_decisions import (
    begin_gate_context,
    ensure_gate_context,
    gate_context,
    mark_gate_context,
    record_gate_decision,
)
from backend.workflow import SingleCellAnalysisWorkflow


def _plan():
    return AnalysisPlan(
        phase="exploration",
        stage="stage1",
        overview="test",
        body="# Test plan\n\nQC the cells.",
        cohort_declaration_draft={"scope": "full"},
        steps=[],
        status="user_reviewing",
    )


def _state():
    state = AnalysisState(
        user_id="owner",
        current_round=1,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        plan_format="text",
    )
    state.current_plan = _plan()
    return state


def _workflow():
    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._settings_provider = None
    wf._plan_review_event = asyncio.Event()
    wf._plan_review_action = None
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf._wait_for_llm_intervention = AsyncMock()
    return wf


def _ctx(state, actor="user", action=None):
    ensure_gate_context(
        state, "plan_review", round_number=1, stage="stage1",
        plan_id=state.current_plan.id,
    )
    mark_gate_context(
        state, "plan_review",
        pending_actor=actor,
        pending_action=action or {"action": "approve"},
    )


@pytest.mark.asyncio
async def test_real_approve_records_before_existing_save():
    state = _state()
    wf = _workflow()
    _ctx(state)

    async def sync(*args, **kwargs):
        assert len(state.gate_decision_records) == 1

    wf._send_state_sync = AsyncMock(side_effect=sync)
    assert await wf._approve_plan(
        {"plan_approved": False}, state.current_plan, state, "approved",
    ) is True
    record = state.gate_decision_records[0]
    assert (record.gate, record.actor, record.action) == (
        "plan_review", "user", {"action": "approve"},
    )
    assert state.current_plan.status == "approved"


@pytest.mark.asyncio
async def test_real_scope_validation_failure_records_applied_false_before_save(
    monkeypatch,
):
    from backend.services.plan_approval import PlanPreparationError

    state = _state()
    wf = _workflow()
    _ctx(state)

    def reject(*args, **kwargs):
        raise PlanPreparationError("bad cohort declaration")

    monkeypatch.setattr(
        "backend.workflow.planning_parts.review.prepare_plan_approval",
        reject,
    )

    async def sync(*args, **kwargs):
        assert state.gate_decision_records[0].action["applied"] is False

    wf._send_state_sync = AsyncMock(side_effect=sync)
    assert await wf._approve_plan(
        {"plan_approved": False}, state.current_plan, state, "approved",
    ) is False
    assert state.gate_decision_records[0].action == {
        "action": "approve", "applied": False,
    }


@pytest.mark.asyncio
async def test_timer_skip_records_timer_actor():
    state = _state()
    state.round_wait_seconds = 0
    state.plan_review_wait_seconds = 0
    wf = _workflow()
    state_dict = {"analysis_state": state, "planning_stage": "stage1"}
    await asyncio.wait_for(wf._user_review_gate(state_dict), 2)
    record = state.gate_decision_records[0]
    assert record.actor == "timer"
    assert record.action == {"action": "skip"}
    assert state.current_plan.status == "approved"


@pytest.mark.asyncio
async def test_user_skip_records_user_actor():
    state = _state()
    wf = _workflow()
    state_dict = {"analysis_state": state, "planning_stage": "stage1"}
    task = asyncio.create_task(wf._user_review_gate(state_dict))
    await asyncio.sleep(0)
    wf.signal_plan_review("skip")
    await asyncio.wait_for(task, 2)
    record = state.gate_decision_records[0]
    assert record.actor == "user"
    assert record.action == {"action": "skip"}
    assert state.current_plan.status == "approved"


@pytest.mark.asyncio
async def test_countdown_origin_skip_records_timer_actor():
    """A browser countdown that fires the frozen skip is the server timer."""
    state = _state()
    wf = _workflow()
    state_dict = {"analysis_state": state, "planning_stage": "stage1"}
    task = asyncio.create_task(wf._user_review_gate(state_dict))
    await asyncio.sleep(0)
    wf.signal_plan_review("skip", origin="client_countdown")
    await asyncio.wait_for(task, 2)
    record = state.gate_decision_records[0]
    assert record.actor == "timer"
    assert record.action == {"action": "skip"}


@pytest.mark.asyncio
async def test_stop_record_survives_approval_validation_failure(monkeypatch):
    from backend.services.plan_approval import PlanPreparationError

    state = _state()
    ensure_gate_context(
        state, "plan_review", round_number=1, stage="stage1",
        plan_id=state.current_plan.id,
    )
    from backend.routes.lifecycle_parts import run_resume

    run_resume._record_stop_decision(
        state, "plan_review",
        {"action": "skip", "reason": "stop_and_summarize"},
    )

    def reject(*args, **kwargs):
        raise PlanPreparationError("bad cohort declaration")

    monkeypatch.setattr(
        "backend.workflow.planning_parts.review.prepare_plan_approval",
        reject,
    )
    wf = _workflow()
    assert await wf._approve_plan(
        {"plan_approved": False}, state.current_plan, state, "skipped",
    ) is False
    assert len(state.gate_decision_records) == 1
    assert state.gate_decision_records[0].action["reason"] == "stop_and_summarize"


@pytest.mark.asyncio
@pytest.mark.parametrize("first_action", ["approve", "stop"])
async def test_fresh_review_same_round_stage_gets_new_decision_id(first_action):
    state = _state()
    wf = _workflow()
    state_dict = {"analysis_state": state, "planning_stage": "stage1"}

    first = asyncio.create_task(wf._user_review_gate(state_dict))
    await asyncio.sleep(0)
    if first_action == "stop":
        from backend.routes.lifecycle_parts import run_resume
        run_resume._record_stop_decision(
            state, "plan_review", {"action": "skip", "reason": "stop_and_summarize"},
        )
        wf.signal_plan_review("skip")
    else:
        wf.signal_plan_review("approve")
    await asyncio.wait_for(first, 2)
    first_record = state.gate_decision_records[0]

    state.current_plan.status = "user_reviewing"
    second = asyncio.create_task(wf._user_review_gate(state_dict))
    await asyncio.sleep(0)
    wf.signal_plan_review("skip")
    await asyncio.wait_for(second, 2)

    assert len(state.gate_decision_records) == 2
    second_record = state.gate_decision_records[1]
    assert second_record.actor == "user"
    assert second_record.action == {"action": "skip"}
    assert second_record.id != first_record.id


@pytest.mark.asyncio
async def test_stage2_plan_review_does_not_reuse_stage1_stop(monkeypatch):
    from backend.routes.lifecycle_parts import run_resume

    state = _state()
    state.current_round = 1
    first_plan = state.current_plan
    ensure_gate_context(
        state, "plan_review", round_number=1, stage="stage1",
        plan_id=first_plan.id,
    )
    run_resume._record_stop_decision(
        state, "plan_review",
        {"action": "skip", "reason": "stop_and_summarize"},
    )
    stop_record = state.gate_decision_records[0]

    # A Stage 2 plan is an Innovation plan: approval needs a resolved Stage 1
    # foundation inventory. This test exercises gate identity, so supply the
    # technical identity the Host would normally have captured.
    from backend.models.schemas import (
        AcceptedFoundationInventory,
        AcceptedFoundationStep,
    )

    state.accepted_foundation_inventories = [AcceptedFoundationInventory(
        inventory_id="foundation-v1-r1",
        round_number=1,
        plan_id=first_plan.id,
        planning_stage="stage1",
        lineage_id="main",
        adata_checkpoint_id="checkpoint-r1",
        steps=[AcceptedFoundationStep(
            plan_step_id=1,
            title="Baseline",
            method="scanpy.pp.filter_cells",
            evidence_execution_ids=["receipt-r1"],
        )],
    )]
    state.current_plan = _plan()
    state.current_plan.stage = "stage2"
    wf = _workflow()
    state_dict = {"analysis_state": state, "planning_stage": "stage2"}
    task = asyncio.create_task(wf._user_review_gate(state_dict))
    await asyncio.sleep(0)
    wf.signal_plan_review("skip")
    await asyncio.wait_for(task, 2)

    assert len(state.gate_decision_records) == 2
    review_record = state.gate_decision_records[1]
    assert review_record.id != stop_record.id
    assert review_record.action == {"action": "skip"}
    assert stop_record.action["reason"] == "stop_and_summarize"


@pytest.mark.asyncio
async def test_modify_proceed_records_only_final_outcome():
    state = _state()
    wf = _workflow()
    wf.pi_agent = SimpleNamespace(
        process_user_plan_feedback=AsyncMock(
            return_value={"action": "proceed_to_execution"},
        ),
    )
    state_dict = {"analysis_state": state, "planning_stage": "stage1"}
    task = asyncio.create_task(wf._user_review_gate(state_dict))
    await asyncio.sleep(0)
    wf.signal_plan_review("modify", "change it")
    await asyncio.wait_for(task, 2)
    assert len(state.gate_decision_records) == 1
    assert state.gate_decision_records[0].action == {
        "action": "modify", "outcome": "proceed",
    }


@pytest.mark.asyncio
async def test_clarify_does_not_record_until_final_approval():
    state = _state()
    wf = _workflow()
    wf.pi_agent = SimpleNamespace(
        process_user_plan_feedback=AsyncMock(
            return_value={"action": "clarify_with_user", "clarification_question": "why?"},
        ),
    )
    state_dict = {"analysis_state": state, "planning_stage": "stage1"}
    task = asyncio.create_task(wf._user_review_gate(state_dict))
    await asyncio.sleep(0)
    wf.signal_plan_review("modify", "change it")
    for _ in range(20):
        if not task.done() and sum(
            call.args and call.args[0] == "plan_review"
            for call in wf._send_message.await_args_list
        ) >= 2:
            break
        await asyncio.sleep(0)
    assert state.gate_decision_records == []
    wf.signal_plan_review("approve")
    await asyncio.wait_for(task, 2)
    assert len(state.gate_decision_records) == 1
    assert state.gate_decision_records[0].action == {"action": "approve"}


@pytest.mark.asyncio
async def test_stop_and_summarize_records_once_and_approval_does_not_duplicate(monkeypatch):
    from backend.routes.lifecycle_parts import run_resume

    state = _state()
    wf = _workflow()
    state_dict = {"analysis_state": state, "planning_stage": "stage1"}
    task = asyncio.create_task(wf._user_review_gate(state_dict))
    await asyncio.sleep(0)
    run_resume._record_stop_decision(
        state, "plan_review", {"action": "skip", "reason": "stop_and_summarize"},
    )
    wf.signal_plan_review("skip")
    await asyncio.wait_for(task, 2)
    assert len(state.gate_decision_records) == 1
    assert state.gate_decision_records[0].action["reason"] == "stop_and_summarize"


@pytest.mark.asyncio
async def test_no_workflow_plan_route_records_user(monkeypatch):
    from backend.routes import interaction

    state = _state()
    state.status = TaskStatus.WAITING_PLAN_REVIEW
    from backend.services.gate_decisions import prepare_gate_presentation

    begin_gate_context(state, "plan_review", round_number=1, stage="stage1")
    presentation, created = prepare_gate_presentation(
        state, "plan_review", wait_seconds=30,
    )
    assert created is True
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))

    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", AsyncMock())
    response = await interaction.submit_plan_review(
        state.id, request, interaction.PlanReviewRequest(
            action="approve",
            origin="user",
            gate_instance_id=presentation["instance_id"],
            presentation_revision=presentation["presentation_revision"],
        ),
    )
    assert response.success is True
    assert state.gate_decision_records[0].actor == "user"
    assert state.gate_decision_records[0].action == {"action": "approve"}
