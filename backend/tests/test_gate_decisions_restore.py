"""Restored-gate snapshot linkage, including delayed co-PI and /resume continuation."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.constants import (
    GATE_DIRECTION_SELECTION,
    GATE_ROUND_WAIT,
    PI_DECIDE_SIGNAL,
)
from backend.models.api_requests import DirectionChoice
from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    DirectionSelectionRecord,
    TaskStatus,
)
from backend.services.gate_decisions import (
    begin_gate_context,
    gate_context,
    record_gate_decision,
)
from backend.workflow.planning_parts import pi as planning_pi


def _restored_state(gate):
    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
    )
    state.restore_resume_kind = "semantic_gate"
    state.restore_resume_gate = gate
    state.last_restored_snapshot_id = "restored-snap"
    return state


def test_restored_snapshot_takes_priority_over_captured_context():
    state = _restored_state(GATE_DIRECTION_SELECTION)
    begin_gate_context(
        state, "direction", round_number=1, stage="exploration",
        snapshot_id="older-captured",
    )
    record = record_gate_decision(
        state, gate="direction", actor="user",
        action={"selections": []}, decision_id="d1",
    )
    assert record.snapshot_id == "restored-snap"


def test_delayed_co_pi_record_uses_restored_snapshot_and_user_delegation():
    state = _restored_state(GATE_DIRECTION_SELECTION)
    begin_gate_context(
        state, "direction", round_number=1, stage="exploration",
        snapshot_id="restored-snap", delegated_by="user",
    )
    rec = DirectionSelectionRecord(
        round_number=1, phase="exploration", event_type="pi_decide",
        pi_selected=[{"direction": "A", "notes": ""}],
    )
    planning_pi._record_selected_directions(state, rec, "direction")
    record = state.gate_decision_records[0]
    assert record.snapshot_id == "restored-snap"
    assert record.delegated_by == "user"
    assert record.round_number == rec.round_number
    assert rec.decision_id == record.id


@pytest.mark.asyncio
@pytest.mark.parametrize("semantic_gate, gate", [
    (GATE_ROUND_WAIT, "round_acceptance"),
    (GATE_DIRECTION_SELECTION, "direction"),
    ("integration_selection", "integration"),
])
async def test_restored_resume_reopens_the_exact_gate_without_a_decision(semantic_gate, gate):
    import backend.routes.lifecycle as lifecycle
    from backend.routes.lifecycle_parts import run_resume

    state = _restored_state(semantic_gate)
    run_resume.bind_facade(lifecycle)
    bindings = SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state),
        workflows={},
        assert_recovery_clear=lambda *args, **kwargs: None,
        _update_session_cache=AsyncMock(),
        async_save_session=AsyncMock(return_value=True),
    )
    previous = run_resume.bindings
    run_resume.bindings = bindings
    try:
        response = await run_resume._resume_analysis_locked("s", "owner")
    finally:
        run_resume.bindings = previous
    assert response.success is True
    assert response.data["needs_reconnect"]
    assert state.gate_decision_records == []
    assert gate_context(state, gate).get("snapshot_id") == "restored-snap"
    assert not gate_context(state, gate).get("delegated_by")
    assert state.restore_resume_kind == "graph_node"
    assert state.restore_resume_node == "wait_for_user_input"


@pytest.mark.asyncio
async def test_waiting_annotation_resume_does_not_claim_a_confirmation(monkeypatch):
    import backend.routes.lifecycle as lifecycle
    from backend.routes.lifecycle_parts import run_resume
    from backend.models.schemas import AnnotationConfirmationState

    state = _restored_state("annotation_confirmation")
    state.status = TaskStatus.WAITING_ANNOTATION
    state.annotation_state = AnnotationConfirmationState(pending=True)
    before = state.annotation_state.model_dump()
    run_resume.bind_facade(lifecycle)
    monkeypatch.setattr(run_resume, "_pause_and_restart_ws", AsyncMock())
    monkeypatch.setattr(
        run_resume, "bindings",
        SimpleNamespace(
            require_session_ownership=AsyncMock(return_value=state),
            workflows={},
            assert_recovery_clear=lambda *args, **kwargs: None,
            _update_session_cache=AsyncMock(),
            async_save_session=AsyncMock(return_value=True),
            _pause_and_restart_ws=AsyncMock(),
        ),
    )
    response = await run_resume._resume_analysis_locked("s", "owner")
    assert response.success is True
    assert state.gate_decision_records == []
    assert state.annotation_state.model_dump() == before


@pytest.mark.asyncio
async def test_restored_let_pi_decide_then_next_round_pi_records(monkeypatch):
    from backend.routes import interaction
    from backend.routes import _helpers
    from backend.models.schemas import ExplorationReport

    state = _restored_state(GATE_DIRECTION_SELECTION)
    state.current_round = 1
    state.analysis_phase = AnalysisPhase.INNOVATION

    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", AsyncMock())
    monkeypatch.setattr(_helpers, "send_analysis_json", AsyncMock())

    from backend.services.gate_presentation import prepare_stopped_gate
    from backend.services.gate_decisions import gate_context as _gate_context

    prepare_stopped_gate(state, "direction")
    _ctx = _gate_context(state, "direction")
    await interaction._choose_direction_locked(
        "s", "owner",
        DirectionChoice(
            let_pi_decide=True,
            origin="user",
            gate_instance_id=_ctx.get("instance_id"),
            presentation_revision=_ctx.get("presentation_revision"),
        ),
    )
    assert state.gate_decision_records == []
    assert state.restore_resume_kind == "graph_node"

    state.current_round = 2
    state.exploration_report = ExplorationReport()
    wf = SimpleNamespace(
        session_id="s",
        pi_agent=SimpleNamespace(
            select_best_directions=AsyncMock(return_value={
                "selected_directions": [{"direction": "A", "notes": ""}],
                "rejected_directions": [],
                "selection_rationale": "",
                "decision_outcome": "selected",
            }),
            innovation_instruction=AsyncMock(return_value={
                "pathology_tasks": [], "bioinformatics_tasks": [],
                "biochemistry_tasks": [], "literature_topics": [],
            }),
        ),
    )
    ctx = {"analysis_state": state, "adjusted_instructions": None,
           "human_guidance": None}
    import backend.workflow.planning as planning_facade

    planning_pi.bind_facade(planning_facade)
    await planning_pi.build_pi_instructions(wf, ctx, {"analysis_state": state})
    record = state.gate_decision_records[0]
    assert record.snapshot_id == "restored-snap"
    assert record.delegated_by == "user"
    rec = state.direction_selection_records[-1]
    assert record.round_number == rec.round_number
    assert rec.decision_id == record.id


@pytest.mark.asyncio
async def test_restored_direction_route_records_before_prepare(monkeypatch):
    from backend.routes import interaction
    from backend.routes import _helpers

    state = _restored_state(GATE_DIRECTION_SELECTION)
    state.analysis_phase = AnalysisPhase.INNOVATION
    state.current_round = 1

    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", AsyncMock())
    monkeypatch.setattr(_helpers, "send_analysis_json", AsyncMock())

    from backend.services.gate_presentation import prepare_stopped_gate
    from backend.services.gate_decisions import gate_context as _gate_context

    prepare_stopped_gate(state, "direction")
    _ctx = _gate_context(state, "direction")
    await interaction._choose_direction_locked(
        "s", "owner",
        DirectionChoice(
            directions=[{"direction": "A", "notes": ""}],
            origin="user",
            gate_instance_id=_ctx.get("instance_id"),
            presentation_revision=_ctx.get("presentation_revision"),
        ),
    )
    record = state.gate_decision_records[0]
    assert record.gate == "direction"
    assert record.snapshot_id == "restored-snap"
    assert state.restore_resume_kind == "graph_node"
    assert state.restore_resume_node == "check_convergence"
