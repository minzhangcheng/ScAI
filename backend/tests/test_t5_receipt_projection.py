"""Exercise both public reconnect projections from a saved round answer."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisState
from backend.routes import sessions as routes
from backend.routes import websockets
from backend.services.gate_decisions import begin_gate_context, publish_gate_presentation
from backend.services.gate_receipts import record_pending_answer
from backend.state import workflows
from backend.tests.test_gate_decisions_round import _state


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [False, True])
async def test_saved_round_receipt_is_consistently_projected_on_load_and_reconnect(monkeypatch, tmp_path, live):
    state = _state(id="t5-projection")
    gate = "round_acceptance"
    begin_gate_context(state, gate, round_number=state.current_round, stage="round")
    display = publish_gate_presentation(state, gate, wait_seconds=-1)
    record_pending_answer(state, gate, instance_id=display["instance_id"],
        presentation_revision=display["presentation_revision"], digest="digest",
        action={"action": "continue"}, client_request_id="round-click")
    disk = tmp_path / "session.json"
    disk.write_text(state.model_dump_json())
    loaded = AnalysisState.model_validate_json(disk.read_bytes())
    if live:
        monkeypatch.setitem(workflows, loaded.id, object())
    monkeypatch.setattr(routes, "require_session_read_ownership", AsyncMock(return_value=loaded))
    request = SimpleNamespace(state=SimpleNamespace(user_id=loaded.user_id))
    data = await routes.load_session(loaded.id, request)
    expected = data["gate_protocol"]
    assert expected["answer_state"] == "answer_received"
    assert expected["resume_required"] is (not live)
    socket = SimpleNamespace(send_json=AsyncMock())
    await websockets._resend_wait_input_state_sync(socket, loaded, loaded.id, live=live)
    socket.send_json.assert_awaited_once()
    emitted = socket.send_json.await_args.args[0]["content"]["gate_protocol"]
    assert emitted["resume_required"] is (not live)
    assert emitted["client_request_id"] == expected["client_request_id"]
