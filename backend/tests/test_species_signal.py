"""Tests for species event signal mechanism in workflow core."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import asyncio
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from backend.models.api_requests import SpeciesInputRequest
from backend.models.schemas import AnalysisState, TaskStatus


def test_species_request_accepts_typed_submit_and_skip():
    submit = SpeciesInputRequest(
        action="submit", input="  Mus musculus  ",
        prompt_id="p1", client_request_id="r1",
    )
    assert submit.input == "Mus musculus"
    assert submit.prompt_id == "p1"

    skip = SpeciesInputRequest(action="skip", prompt_id="p1")
    assert skip.input is None

    with pytest.raises(ValidationError):
        SpeciesInputRequest(action="skip", input="text")
    with pytest.raises(ValidationError):
        SpeciesInputRequest(action="submit", input="   ")


class _FakeWorkflow:
    def __init__(self):
        self.signal_species_called_with = None
        self.resume_called = False
    def signal_species_input(self, text):
        self.signal_species_called_with = text
    def signal_resume(self):
        self.resume_called = True


@pytest.mark.asyncio
async def test_resume_from_paused_restores_waiting_species_input(monkeypatch):
    """Resume from PAUSED whose pre_pause_status was WAITING_SPECIES_INPUT must restore that
    status (not become RUNNING)."""
    from backend.routes.lifecycle import _resume_analysis_locked
    from backend.state import workflows

    sid = "sess-species-paused"
    st = AnalysisState(plan_format="text", user_id="u1", session_id=sid)
    st.status = TaskStatus.PAUSED
    st.pre_pause_status = TaskStatus.WAITING_SPECIES_INPUT

    fake_wf = _FakeWorkflow()
    workflows[sid] = fake_wf

    async def _fake_owner(**kwargs):
        return st
    monkeypatch.setattr("backend.routes.lifecycle.require_session_ownership", _fake_owner)
    monkeypatch.setattr("backend.routes.lifecycle._update_session_cache",
                        lambda *_a, **_k: asyncio.sleep(0))
    monkeypatch.setattr("backend.routes.lifecycle.async_save_session",
                        AsyncMock(return_value=True))

    try:
        resp = await _resume_analysis_locked(sid, "u1")
        assert resp.success is True
        assert st.status == TaskStatus.WAITING_SPECIES_INPUT
        assert st.pre_pause_status is None
        assert fake_wf.resume_called is True
    finally:
        workflows.pop(sid, None)


@pytest.mark.asyncio
async def test_cancel_after_species_write_wakes_live_consumer(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from backend.routes import interaction
    from backend.services.state_transaction import mark_state_commit_confirmed

    st = AnalysisState(id="species-committed", user_id="owner", plan_format="text",
                       status=TaskStatus.WAITING_SPECIES_INPUT, species_input_info={"prompt_id": "p"})
    workflow = SimpleNamespace(signal_species_input=MagicMock())
    monkeypatch.setattr(interaction, "workflows", {st.id: workflow})
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=st))
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())
    archive = tmp_path / "session.json"

    async def commit_then_cancel(session_id, state, *, force):
        assert force
        archive.write_text(state.model_dump_json())
        exc = asyncio.CancelledError()
        mark_state_commit_confirmed(exc)
        raise exc

    monkeypatch.setattr(interaction, "async_save_session", commit_then_cancel)
    with pytest.raises(asyncio.CancelledError):
        await interaction.species_input(st.id, SimpleNamespace(state=SimpleNamespace(user_id=st.user_id)),
                                       SpeciesInputRequest(action="skip", prompt_id="p", client_request_id="once"))
    saved = AnalysisState.model_validate_json(archive.read_bytes())
    assert saved.species_input_info["answered"] and saved.species_input_info["client_request_id"] == "once"
    workflow.signal_species_input.assert_called_once_with("", action="skip", prompt_id="p", client_request_id="once")
