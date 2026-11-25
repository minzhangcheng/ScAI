"""Legacy supplementary admission returns a durable result across loss of the HTTP response."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import SupplementaryAnalysisRequest
from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes import interaction
from backend.services.gate_decisions import begin_gate_context, publish_gate_presentation
from backend.tests.test_gate_decisions_round import _state
from backend.workflow.core_parts.supplementary import _compact_terminal_requests


@pytest.mark.asyncio
@pytest.mark.parametrize("condition", ["save_failure", "retry_running", "retry_compacted"])
async def test_legacy_supplementary_request_is_atomic_and_replayable(monkeypatch, tmp_path, condition):
    state = _state()
    begin_gate_context(state, "round_acceptance", round_number=2, stage="innovation")
    ctx = publish_gate_presentation(state, "round_acceptance", wait_seconds=-1)
    req = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    body_args = dict(request_text="Recheck the existing summary", target="round",
                     gate_instance_id=ctx["instance_id"], presentation_revision=ctx["presentation_revision"],
                     client_request_id="one-user-click")
    path = tmp_path / "session.json"
    def get_body(**updates):
        return SupplementaryAnalysisRequest(**{**body_args, **updates})
    async def owner(**kwargs):
        return state
    async def store(_id, value, *, force):
        assert force
        if condition == "save_failure":
            raise OSError("no room")
        path.write_text(value.model_dump_json())
        return True
    signal = MagicMock()
    monkeypatch.setattr(interaction, "workflows", {state.id: SimpleNamespace(signal_supplementary_analysis=signal)})
    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "async_save_session", store)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    if condition == "save_failure":
        with pytest.raises(HTTPException) as error:
            await interaction.request_supplementary_analysis(state.id, req, get_body())
        assert error.value.status_code == 503
        assert not state.round_loop.supplementary_charges
        assert not (state.sandbox_state or {}).get("supplementary_requests_v1")
        signal.assert_not_called()
        return
    first = await interaction.request_supplementary_analysis(state.id, req, get_body())
    state = AnalysisState.model_validate_json(path.read_bytes())
    records = state.sandbox_state["supplementary_requests_v1"]
    assert len(records) == len(state.round_loop.supplementary_charges) == 1
    request_id = next(iter(records))
    assert first.success
    if condition == "retry_compacted":
        records[request_id].update(status="settled", updated_at="2026-01-01")
        records.update({f"later-{i}": {"status": "settled", "updated_at": "2026-01-02"} for i in range(101)})
        assert _compact_terminal_requests(state, records) and records[request_id]["compacted"]
    state.status = TaskStatus.RUNNING
    # Simulate reconnect after processing, with no surviving workflow object.
    path.write_text(state.model_dump_json())
    state = AnalysisState.model_validate_json(path.read_bytes())
    monkeypatch.setattr(interaction, "workflows", {})
    again = await interaction.request_supplementary_analysis(state.id, req, get_body())
    assert again.success and again.data == first.data
    assert len(state.round_loop.supplementary_charges) == 1 and signal.call_count == 1
    with pytest.raises(HTTPException) as conflict:
        await interaction.request_supplementary_analysis(state.id, req, get_body(request_text="a different request"))
    assert conflict.value.status_code == 409
