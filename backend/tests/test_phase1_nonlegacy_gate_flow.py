"""Nonlegacy gate orchestration: real model decisions, hard triggers, no bypass."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.constants import (
    GATE_DIRECTION_SELECTION,
    GATE_INTEGRATION_SELECTION,
    GATE_ROUND_WAIT,
)
from backend.models.schemas import (
    AnalysisPhase,
    AnalysisPlan,
    AnalysisState,
    AnnotationConfirmationState,
    ClusterAnnotation,
    EscalationOption,
    EscalationQuestion,
    GateDecision,
    PlanStep,
    ResearchMandate,
    RunBudget,
    TaskStatus,
)
from backend.services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    gate_context,
)
from backend.workflow import SingleCellAnalysisWorkflow
from backend.workflow.annotation_parts import callback
from backend.workflow.synthesis_parts import phases


def _plan():
    return AnalysisPlan(
        phase="exploration",
        stage="stage1",
        overview="test",
        body="# Plan\n\nQC the cells.",
        cohort_declaration_draft={"scope": "full"},
        steps=[],
        status="user_reviewing",
    )


def _annotation_state():
    return AnnotationConfirmationState(
        cluster_annotations=[
            ClusterAnnotation(
                cluster_id="0", cell_type="T cell", confidence="high",
            ),
        ],
        annotation_source={"partition_digest": "digest"},
        validation_status="completed",
        pending=True,
    )


def _plan_workflow(decision):
    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._settings_provider = None
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._plan_review_event = asyncio.Event()
    wf._plan_review_action = None
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf.pi_agent = SimpleNamespace(
        review_bioinfo_plan=AsyncMock(return_value=decision),
    )
    return wf


def _gate_workflow(decision, method):
    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._continue_event = asyncio.Event()
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf._run_supplementary_analysis = AsyncMock()
    wf._set_status = lambda analysis_state, status: setattr(
        analysis_state, "status", status,
    )
    wf.pi_agent = SimpleNamespace(**{method: AsyncMock(return_value=decision)})
    return wf


@pytest.mark.asyncio
async def test_tiered_plan_gate_applies_model_decision_without_dialog():
    state = AnalysisState(
        user_id="owner",
        plan_format="text",
        current_round=1,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        research_mandate=ResearchMandate(
            objective="x", autonomy="tiered",
        ),
    )
    state.current_plan = _plan()
    decision = GateDecision(
        gate="plan_review",
        outcome="decide",
        action={"action": "approve"},
        rationale="plan is bounded",
    )
    wf = _plan_workflow(decision)
    await wf._user_review_gate(
        {"analysis_state": state, "planning_stage": "stage1"},
    )
    record = state.gate_decision_records[0]
    assert record.actor == "co_pi"
    assert record.action == {"action": "approve"}
    assert record.mode == "tiered"
    assert record.mandate_version == 1
    assert record.rationale == "plan is bounded"
    assert state.current_plan.status == "approved"
    assert state.escalations == []
    wf.pi_agent.review_bioinfo_plan.assert_awaited_once()

@pytest.mark.asyncio
async def test_manual_plan_gate_persists_question_and_waits():
    state = AnalysisState(
        user_id="owner",
        plan_format="text",
        current_round=1,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        research_mandate=ResearchMandate(
            objective="x", autonomy="manual",
        ),
    )
    state.current_plan = _plan()
    question = EscalationQuestion(
        text="Approve this plan?",
        options=[
            EscalationOption(label="Approve", action={"action": "approve"}),
            EscalationOption(label="Skip", action={"action": "skip"}),
        ],
        recommended=0,
    )
    decision = GateDecision(
        gate="plan_review",
        outcome="escalate",
        question=question,
        rationale="PI owns the plan",
    )
    wf = _plan_workflow(decision)
    task = asyncio.create_task(wf._user_review_gate(
        {"analysis_state": state, "planning_stage": "stage1"},
    ))
    for _ in range(50):
        await asyncio.sleep(0)
        if state.escalations:
            break
    assert state.escalations
    row = state.escalations[0]
    assert row.status == "open"
    assert row.question.text == "Approve this plan?"
    assert row.mode == "manual"
    assert row.gate_instance_id == gate_context(
        state, "plan_review",
    )["instance_id"]
    assert state.status == TaskStatus.WAITING_PLAN_REVIEW
    assert state.public_gate_protocol()["ready"] is True
    assert state.gate_decision_records == []
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_tiered_annotation_gate_uses_model_accept_decision():
    state = AnalysisState(
        user_id="owner",
        current_round=1,
        status=TaskStatus.WAITING_ANNOTATION,
        research_mandate=ResearchMandate(
            objective="x", autonomy="tiered",
        ),
    )
    state.annotation_state = _annotation_state()
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    bind_gate_mandate(state, "annotation")
    decision = GateDecision(
        gate="annotation",
        outcome="decide",
        action={"action": "accept_pi_labels"},
        rationale="validation complete",
    )
    wf = SimpleNamespace(
        pi_agent=SimpleNamespace(
            review_cluster_annotations=AsyncMock(return_value=decision),
        ),
    )
    action = await callback._annotation_gate_action(wf, state)
    assert action["kind"] == "auto_accept"
    assert action["decision"].rationale == "validation complete"
    wf.pi_agent.review_cluster_annotations.assert_awaited_once()


@pytest.mark.asyncio
async def test_annotation_hard_trigger_skips_model_call():
    state = AnalysisState(
        user_id="owner",
        current_round=1,
        status=TaskStatus.WAITING_ANNOTATION,
        research_mandate=ResearchMandate(
            objective="x", autonomy="tiered",
        ),
    )
    state.annotation_state = _annotation_state()
    state.detected_sample_counts = [
        SimpleNamespace(
            group_id="g1", group_name="G1", section="sequencing",
            data_type="scRNA-seq", detected_count=2, declared_count=3,
            conflicts=True,
        ),
    ]
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    bind_gate_mandate(state, "annotation")
    wf = SimpleNamespace(
        pi_agent=SimpleNamespace(
            review_cluster_annotations=AsyncMock(),
        ),
    )
    action = await callback._annotation_gate_action(wf, state)
    assert action["kind"] == "escalation"
    assert action["row"].category == "hard"
    assert action["row"].hard_trigger == "sample_count_conflict"
    assert action["row"].question.recommended is None
    wf.pi_agent.review_cluster_annotations.assert_not_called()


def _direction_state(*, autonomy="tiered", phase=AnalysisPhase.EXPLORATION, budget=None):
    state = AnalysisState(
        user_id="owner",
        current_round=1,
        status=TaskStatus.WAITING_INPUT,
        analysis_phase=phase,
        research_mandate=ResearchMandate(
            objective="x", autonomy=autonomy, budget=budget,
        ),
    )
    state.exploration_report = SimpleNamespace(
        research_direction_candidates=[
            {"direction": "A", "notes": ""},
            {"direction": "B", "notes": ""},
        ],
        direction_literature_evidence=[],
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    return state


@pytest.mark.asyncio
async def test_tiered_direction_gate_applies_model_selection(monkeypatch):
    state = _direction_state()
    decision = GateDecision(
        gate="direction",
        outcome="decide",
        action={
            "action": "select",
            "selections": [{"direction": "A", "notes": ""}],
            "decision_outcome": "selected",
        },
        rationale="A is tractable",
    )
    wf = _gate_workflow(decision, "select_best_directions")
    capture = AsyncMock(return_value="snap")
    monkeypatch.setattr(phases, "capture_decision_snapshot", capture)
    result = await wf._nonlegacy_wait_gate(
        {"analysis_state": state}, state, GATE_DIRECTION_SELECTION,
        "direction", context=gate_context(state, "direction"),
        active_resolved=False,
    )
    record = state.gate_decision_records[0]
    assert record.actor == "co_pi"
    assert record.mode == "tiered"
    assert record.snapshot_id == "snap"
    assert state.directions_queue[0]["direction"] == "A"
    assert state.pending_human_input is None
    assert state.user_chosen_direction is None
    assert result["analysis_state"].status == TaskStatus.RUNNING
    capture.assert_awaited_once()


@pytest.mark.asyncio
async def test_round_stop_early_trigger_escalates_instead_of_applying(monkeypatch):
    state = AnalysisState(
        user_id="owner",
        current_round=2,
        max_rounds=3,
        status=TaskStatus.WAITING_INPUT,
        analysis_phase=AnalysisPhase.INNOVATION,
        research_mandate=ResearchMandate(
            objective="x", autonomy="tiered",
        ),
    )
    state.user_chosen_directions = [{"direction": "A", "notes": ""}]
    state.active_direction_batch = [{"direction": "A", "notes": ""}]
    state.directions_queue = [{"direction": "A", "notes": ""}]
    begin_gate_context(
        state, "round_acceptance", round_number=2, stage="round",
    )
    bind_gate_mandate(state, "round_acceptance")
    decision = GateDecision(
        gate="round_acceptance",
        outcome="decide",
        action={"action": "stop"},
        rationale="no further signal",
    )
    wf = _gate_workflow(decision, "review_round_acceptance")
    capture = AsyncMock(return_value="snap")
    monkeypatch.setattr(phases, "capture_decision_snapshot", capture)
    task = asyncio.create_task(wf._nonlegacy_wait_gate(
        {"analysis_state": state}, state, GATE_ROUND_WAIT,
        "round_acceptance", context=gate_context(
            state, "round_acceptance",
        ), active_resolved=False,
    ))
    for _ in range(100):
        await asyncio.sleep(0)
        if state.escalations:
            break
    assert state.escalations
    row = state.escalations[0]
    assert row.category == "hard"
    assert row.hard_trigger == "selected_directions_incomplete"
    assert state.gate_decision_records == []
    assert state.user_chosen_directions[0]["direction"] == "A"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_tiered_integration_gate_applies_model_select(monkeypatch):
    state = AnalysisState(
        user_id="owner",
        current_round=2,
        status=TaskStatus.WAITING_INPUT,
        analysis_phase=AnalysisPhase.INTEGRATION,
        integration_cycle=1,
        research_mandate=ResearchMandate(
            objective="x", autonomy="tiered",
        ),
    )
    state.integration_gate_candidates = [{"direction": "B", "notes": ""}]
    begin_gate_context(
        state, "integration", round_number=2, stage="integration",
    )
    bind_gate_mandate(state, "integration")
    decision = GateDecision(
        gate="integration",
        outcome="decide",
        action={
            "action": "select",
            "selections": [{"direction": "B", "notes": ""}],
            "decision_outcome": "selected",
        },
        rationale="one cycle is enough",
    )
    wf = _gate_workflow(decision, "select_integration_directions")
    monkeypatch.setattr(
        phases, "capture_decision_snapshot", AsyncMock(return_value="snap"),
    )
    result = await wf._nonlegacy_wait_gate(
        {"analysis_state": state}, state, GATE_INTEGRATION_SELECTION,
        "integration", context=gate_context(state, "integration"),
        active_resolved=False,
    )
    record = state.gate_decision_records[0]
    assert record.actor == "co_pi"
    assert record.gate == "integration"
    assert state.analysis_phase == AnalysisPhase.INNOVATION
    assert state.directions_queue[0]["direction"] == "B"
    assert state.integration_gate_candidates == []
    assert result["should_continue"] is True


def _no_cycles_direction_state():
    return _direction_state(budget=RunBudget(max_additional_cycles=0))


@pytest.mark.asyncio
async def test_direction_supplementary_budget_refusal_returns_to_gate(monkeypatch):
    state = _no_cycles_direction_state()
    decision = GateDecision(
        gate="direction",
        outcome="decide",
        action={
            "action": "supplementary",
            "request_text": "Explore direction A with a new batch.",
        },
        rationale="A needs extra evidence",
    )
    wf = _gate_workflow(decision, "select_best_directions")
    capture = AsyncMock(return_value="snap")
    monkeypatch.setattr(phases, "capture_decision_snapshot", capture)
    task = asyncio.create_task(wf._nonlegacy_wait_gate(
        {"analysis_state": state}, state, GATE_DIRECTION_SELECTION,
        "direction", context=gate_context(state, "direction"),
        active_resolved=False,
    ))
    for _ in range(100):
        await asyncio.sleep(0)
        if state.escalations:
            break
    assert state.escalations, "budget refusal must ask the original gate"
    row = state.escalations[0]
    assert row.category == "hard"
    assert row.hard_trigger == "supplementary_cycle_budget_exhausted"
    summary = row.result_summary or {}
    assert summary.get("budget_blocked") == "supplementary_cycle_budget_exhausted"
    assert summary.get("return_to_gate") is True
    assert "shared budget refused" in summary.get("trigger_detail", "")
    assert state.status == TaskStatus.WAITING_INPUT
    assert state.gate_decision_records == []
    assert state.round_loop.supplementary_charges == []
    assert not (state.sandbox_state or {}).get("supplementary_requests_v1")
    wf._run_supplementary_analysis.assert_not_awaited()
    assert any(
        call.args and call.args[0] == "status"
        for call in wf._send_message.await_args_list
    )
    # The refusal rolls back the apply and falls through to the original
    # gate, which captures a fresh snapshot that includes the new row.
    assert capture.await_count >= 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_tiered_host_lineage_skip_approves_as_the_user(monkeypatch):
    """A user choosing 'approve as brand-new' after a Co-PI Host failure must
    be the approval actor, not hand the gate back to another Co-PI attempt."""
    from backend.constants import LlmFailureAction

    state = AnalysisState(
        user_id="owner",
        plan_format="text",
        current_round=1,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        research_mandate=ResearchMandate(objective="x", autonomy="tiered"),
    )
    plan = _plan()
    plan.revision_of = "ghost-predecessor"
    plan.lineage_contract = 1
    state.current_plan = plan
    decision = GateDecision(
        gate="plan_review",
        outcome="decide",
        action={"action": "approve"},
        rationale="plan is bounded",
    )
    wf = _plan_workflow(decision)
    wf._set_status = lambda analysis_state, status: setattr(
        analysis_state, "status", status,
    )
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.SKIP)

    await wf._user_review_gate(
        {"analysis_state": state, "planning_stage": "stage1"},
    )

    assert plan.status == "approved"
    assert plan.revision_of is None
    # The gate must not re-run the model after the user's explicit choice.
    assert wf.pi_agent.review_bioinfo_plan.await_count == 1
    assert wf._drive_hitl_gate.await_count == 1
    record = state.gate_decision_records[-1]
    assert record.actor == "user"
    assert record.action["lineage_override"] == "fresh"
    assert record.action["unresolved_revision_of"] == "ghost-predecessor"
