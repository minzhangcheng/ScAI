"""Nonlegacy native clicks retain their displayed identity and replay after a restart."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import (
    AnnotationConfirmation, DirectionChoice, HumanInputRequest, IntegrationFinalizeRequest,
)
from backend.models.schemas import (
    AnalysisPhase, AnalysisState, AnnotationConfirmationState, ClusterAnnotation,
    EscalationOption, TaskStatus,
)
from backend.routes import interaction
from backend.services.gate_decisions import publish_gate_presentation
from backend.services.gate_receipts import answer_receipts, route_receipts
from backend.state import sessions
from backend.tests.test_phase1_escalation_routes import _request, _state
from backend.tests.test_round3_batch_serialization import session_disk  # noqa: F401
from backend.tests.test_t6_route_receipts_cold_report import _bind_routes


@pytest.mark.asyncio
@pytest.mark.parametrize(("gate", "route", "body"), [
    ("annotation", interaction.confirm_annotations, AnnotationConfirmation(
        annotations=[{"cluster_id": "0", "user_override": "T cells"}],
    )),
    ("direction", interaction.choose_direction, DirectionChoice(direction="A")),
    ("integration", interaction.finalize_from_integration, IntegrationFinalizeRequest()),
    ("round_acceptance", interaction.send_human_input, HumanInputRequest(message="Continue QC")),
])
async def test_native_click_replays_once_after_reload(monkeypatch, session_disk, gate, route, body):
    state, row = _state(
        gate=gate, category="hard",
        status=TaskStatus.WAITING_ANNOTATION if gate == "annotation" else TaskStatus.WAITING_INPUT,
    )
    if gate == "annotation":
        state.annotation_state = AnnotationConfirmationState(
            pending=True, validation_status="completed",
            annotation_source={"partition_digest": "digest"},
            cluster_annotations=[ClusterAnnotation(cluster_id="0", cell_type="T", confidence="high")],
        )
    elif gate == "integration":
        state.analysis_phase = AnalysisPhase.INTEGRATION

    if gate != "direction":
        action = {"annotation": "confirm", "integration": "finalize", "round_acceptance": "continue"}[gate]
        row.question.options = [EscalationOption(label=action, action={"action": action})]

    def display():
        published = publish_gate_presentation(state, gate, wait_seconds=-1, hard_wait=True)
        return body.model_copy(update={
            "origin": "user", "hard_wait_confirmed": True, "client_request_id": "first-click",
            "gate_instance_id": published["instance_id"],
            "presentation_revision": published["presentation_revision"],
        })

    stale_click = display()
    current_click = display()
    monkeypatch.setitem(sessions, state.id, state)
    signal = Mock()
    workflow = SimpleNamespace(signal_continue=signal, signal_annotation_confirmed=signal)
    _bind_routes(monkeypatch, state.id, live=workflow)
    path, writes = session_disk

    async def submit(click):
        return await route(state.id, _request(), click)

    for invalid, detail in (
        (stale_click, "stale_presentation_revision"),
        (current_click.model_copy(update={"hard_wait_confirmed": False}), "hard_wait_confirmation_required"),
    ):
        with pytest.raises(HTTPException) as error:
            await submit(invalid)
        assert (error.value.status_code, error.value.detail) == (409, detail)
    assert row.status == "open"
    assert not writes
    signal.assert_not_called()

    first = await submit(current_click)
    assert first.success
    signal.assert_called_once()
    assert writes == [state.id]
    cold = AnalysisState.model_validate_json(path.read_bytes())
    assert cold.status == TaskStatus.RUNNING
    record, = cold.gate_decision_records
    receipt, = answer_receipts(cold, gate)
    native_receipt, = route_receipts(cold, gate)
    for saved in (receipt, native_receipt):
        assert saved["client_request_id"] == current_click.client_request_id
        assert saved["instance_id"] == current_click.gate_instance_id
        assert saved["presentation_revision"] == current_click.presentation_revision
        assert saved["decision_id"] == record.id
    assert receipt["origin"] == "user"
    assert receipt["hard_wait_confirmed"] is True

    monkeypatch.setitem(sessions, cold.id, cold)
    replay = await submit(current_click)
    assert replay.success
    assert replay.data == first.data
    with pytest.raises(HTTPException) as conflict:
        await submit(current_click.model_copy(update={"hard_wait_confirmed": False}))
    assert (conflict.value.status_code, conflict.value.detail) == (409, "client_request_id_conflict")
    signal.assert_called_once()
    assert writes == [state.id]
    assert [item.id for item in cold.gate_decision_records] == [record.id]
