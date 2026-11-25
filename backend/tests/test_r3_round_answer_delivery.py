"""The first successful receipt survives disconnection and owns the whole round decision."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import HumanInputRequest
from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes import interaction
from backend.services.gate_decisions import begin_gate_context, gate_context, publish_gate_presentation
from backend.tests.test_gate_decisions_round import _Harness, _state


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False])
async def test_round_receipt_freezes_identity_and_defers_effects(monkeypatch, tmp_path, live):
    state = _state(id="s", max_rounds=8, directions_queue=[{"direction": "a"}, {"direction": "b"}])
    begin_gate_context(state, "round_acceptance", round_number=2, stage="innovation")
    publish_gate_presentation(state, "round_acceptance", wait_seconds=60)
    original = gate_context(state, "round_acceptance")
    req = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    data = dict(origin="user", gate_instance_id=original["instance_id"],
                presentation_revision=original["presentation_revision"], client_request_id="submit-123",
                message="retain this note", clear_queue=True,
                uploaded_files=[{"type": "file", "filename": "note.txt", "id": "file-1"}])
    disk = tmp_path / "session.json"
    workflow = _Harness()
    workflow.signal_continue = MagicMock(side_effect=workflow._continue_event.set)
    monkeypatch.setattr(interaction, "workflows", {state.id: workflow} if live else {})
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())
    async def owner(**kwargs):
        return state
    async def persist(_id, current, *, force):
        assert force
        disk.write_text(current.model_dump_json())
        return True
    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "async_save_session", persist)
    def body(**updates):
        return HumanInputRequest(**{**data, **updates})

    response = await interaction.send_human_input(state.id, req, body())
    assert response.success and disk.exists()
    if live:
        workflow.signal_continue.assert_called_once()
    else:
        assert response.data["resume_required"] is True
        state = AnalysisState.model_validate_json(disk.read_bytes())
    assert state.status == TaskStatus.WAITING_INPUT
    assert not state.pending_human_input and not state.pending_uploaded_files
    assert state.max_rounds == 8 and [d["direction"] for d in state.directions_queue] == ["a", "b"]
    assert len(state.human_messages) == 1 and not state.gate_decision_records

    prepared = await interaction.prepare_gate_presentation_route(state.id, req)
    assert prepared.data["instance_id"] == data["gate_instance_id"]
    assert prepared.data["presentation_revision"] == data["presentation_revision"]
    assert prepared.data["resume_required"] is (not live)
    for change in ({"clear_queue": False}, {"uploaded_files": []}, {"message": "replace it"}):
        with pytest.raises(HTTPException) as error:
            await interaction.send_human_input(state.id, req, body(**change))
        assert error.value.status_code == 409
    assert (await interaction.send_human_input(state.id, req, body())).success
    assert len(state.human_messages) == 1

    async def sync(current, change, **kwargs):
        await persist(current.id, current, force=True)
        return True
    workflow._send_state_sync = sync
    await asyncio.wait_for(workflow._wait_for_user_input({"analysis_state": state}), 2)
    state = AnalysisState.model_validate_json(disk.read_bytes())
    assert state.status == TaskStatus.RUNNING and state.max_rounds == 3
    assert state.directions_queue == []
    assert [record.actor for record in state.gate_decision_records] == ["user"]
    assert len(state.human_messages) == 1 and state.human_messages[0]["uploaded_files"][0]["id"] == "file-1"
    assert (await interaction.send_human_input(state.id, req, body())).success
    assert len(state.human_messages) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("gate,status", [
    ("round_acceptance", TaskStatus.WAITING_INPUT),
    ("annotation", TaskStatus.WAITING_ANNOTATION),
])
async def test_generic_resume_preserves_an_unanswered_live_native_gate(monkeypatch, gate, status):
    from backend.routes import lifecycle

    state = _state(id="s", status=status, round_wait_seconds=-1)
    begin_gate_context(state, gate, round_number=state.current_round, stage="innovation")
    presentation = publish_gate_presentation(state, gate, wait_seconds=-1)
    identity = (presentation["instance_id"], presentation["presentation_revision"])
    workflow = MagicMock()
    monkeypatch.setattr(lifecycle, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(lifecycle, "workflows", {state.id: workflow})
    monkeypatch.setattr(lifecycle, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(lifecycle, "async_save_session", AsyncMock())
    response = await lifecycle.resume_analysis(state.id, SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)))
    assert response.success
    workflow.signal_continue.assert_not_called()
    workflow.signal_annotation_confirmed.assert_not_called()
    assert state.status == status and not state.gate_decision_records
    current = gate_context(state, gate)
    assert (current["instance_id"], current["presentation_revision"]) == identity
