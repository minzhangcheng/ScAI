"""A3 fixes: strict presentation identity, round gate, and countdown ownership.

Covers the review findings P1 (missing gate_instance_id must 409), P2 (round
gate must not skip identity validation for an old presentation), P3a/P3b (a
browser countdown only acts after the frozen deadline and records a timer
decision), and P3c (an old cold presentation is republished once instead of
being answered or silently refused).
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import (
    AnnotationConfirmation,
    DirectionChoice,
    HumanInputRequest,
)
from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    AnnotationConfirmationState,
    ClusterAnnotation,
    TaskStatus,
)
from backend.routes import _helpers
from backend.routes import interaction
from backend.services.gate_decisions import (
    begin_gate_context,
    gate_context,
    publish_gate_presentation,
)


def _request():
    return SimpleNamespace(state=SimpleNamespace(user_id="owner"))


def _patch_route(monkeypatch, state, workflow=None):
    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(
        interaction, "workflows",
        {"s": workflow if workflow is not None else MagicMock()},
    )
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(_helpers, "send_analysis_json", AsyncMock())


def _annotation_state():
    state = AnalysisState(
        plan_format="text",
        user_id="owner",
        current_round=1,
        analysis_phase=AnalysisPhase.EXPLORATION,
        status=TaskStatus.WAITING_ANNOTATION,
    )
    state.annotation_state = AnnotationConfirmationState(
        annotation_source={"partition_digest": "test-partition"},
        cluster_annotations=[
            ClusterAnnotation(
                cluster_id="0", cell_type="T cell", confidence="high",
            ),
            ClusterAnnotation(
                cluster_id="1", cell_type="B cell", confidence="low",
            ),
        ],
        pending=True,
    )
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    return state


def _identity(state, gate):
    context = gate_context(state, gate)
    if context.get("presentation_revision") is None:
        publish_gate_presentation(state, gate, wait_seconds=-1)
        context = gate_context(state, gate)
    return {
        "gate_instance_id": context.get("instance_id"),
        "presentation_revision": context.get("presentation_revision"),
    }


@pytest.mark.asyncio
async def test_annotation_route_requires_gate_instance_id(monkeypatch):
    state = _annotation_state()
    _patch_route(monkeypatch, state)
    identity = _identity(state, "annotation")

    with pytest.raises(HTTPException) as error:
        await interaction.confirm_annotations(
            "s", _request(),
            AnnotationConfirmation(
                annotations=[{"cluster_id": "0", "user_override": "T"}],
                origin="user",
                gate_instance_id=None,
                presentation_revision=identity["presentation_revision"],
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "stale_gate_instance"
    assert state.gate_decision_records == []


@pytest.mark.asyncio
async def test_direction_route_requires_gate_instance_id(monkeypatch):
    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
    )
    _patch_route(monkeypatch, state)
    identity = _identity(state, "direction")

    with pytest.raises(HTTPException) as error:
        await interaction._choose_direction_locked(
            "s", "owner",
            DirectionChoice(
                directions=[{"direction": "A", "notes": ""}],
                origin="user",
                gate_instance_id=None,
                presentation_revision=identity["presentation_revision"],
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "stale_gate_instance"
    assert state.gate_decision_records == []


@pytest.mark.asyncio
async def test_round_gate_without_published_presentation_rejects(monkeypatch):
    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
    )
    begin_gate_context(
        state, "round_acceptance", round_number=2, stage="innovation",
    )
    workflow = MagicMock()
    _patch_route(monkeypatch, state, workflow)

    with pytest.raises(HTTPException) as error:
        await interaction.send_human_input(
            "s", _request(),
            HumanInputRequest(message="do more", origin="user"),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "missing_presentation"
    workflow.signal_continue.assert_not_called()


@pytest.mark.asyncio
async def test_round_gate_without_context_keeps_recovery_bypass(monkeypatch):
    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
    )
    workflow = MagicMock()
    _patch_route(monkeypatch, state, workflow)

    response = await interaction.send_human_input(
        "s", _request(), HumanInputRequest(message="resume the round"),
    )
    assert response.success is True
    workflow.signal_continue.assert_called_once()


@pytest.mark.asyncio
async def test_annotation_countdown_before_deadline_rejects(monkeypatch):
    state = _annotation_state()
    publish_gate_presentation(state, "annotation", wait_seconds=60)
    _patch_route(monkeypatch, state)
    identity = _identity(state, "annotation")

    with pytest.raises(HTTPException) as error:
        await interaction.confirm_annotations(
            "s", _request(),
            AnnotationConfirmation(
                annotations=[],
                origin="client_countdown",
                **identity,
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "countdown_before_deadline"


@pytest.mark.asyncio
async def test_annotation_countdown_at_deadline_records_timer(monkeypatch):
    state = _annotation_state()
    publish_gate_presentation(state, "annotation", wait_seconds=0)
    _patch_route(monkeypatch, state)
    identity = _identity(state, "annotation")

    response = await interaction.confirm_annotations(
        "s", _request(),
        AnnotationConfirmation(
            annotations=[],
            origin="client_countdown",
            **identity,
        ),
    )
    assert response.success is True
    record = state.gate_decision_records[0]
    assert record.actor == "timer"
    assert record.action == {"accepted": "pi_labels"}
    assert state.annotation_record.auto_confirmed is True
    assert all(
        cluster.user_confirmed is False
        for cluster in state.annotation_state.cluster_annotations
    )


@pytest.mark.asyncio
async def test_direction_countdown_cannot_select(monkeypatch):
    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
    )
    publish_gate_presentation(state, "direction", wait_seconds=0)
    _patch_route(monkeypatch, state)
    identity = _identity(state, "direction")

    with pytest.raises(HTTPException) as error:
        await interaction._choose_direction_locked(
            "s", "owner",
            DirectionChoice(
                directions=[{"direction": "A", "notes": ""}],
                origin="client_countdown",
                **identity,
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "countdown_not_allowed"


@pytest.mark.asyncio
async def test_cold_annotation_missing_presentation_is_republished_once(
    monkeypatch,
):
    state = _annotation_state()
    _patch_route(monkeypatch, state, workflow=None)
    monkeypatch.setattr(interaction, "workflows", {})

    with pytest.raises(HTTPException) as error:
        await interaction.confirm_annotations(
            "s", _request(),
            AnnotationConfirmation(
                annotations=[{"cluster_id": "0"}],
                origin="user",
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "presentation_republished"
    context = gate_context(state, "annotation")
    assert context.get("presentation_revision") == 1
    assert context.get("instance_id")
    assert state.gate_decision_records == []
