"""A refused plan-approval write must leave the durable decision unapplied."""
from unittest.mock import AsyncMock

import pytest

from backend.tests.test_gate_decisions_plan_review import _ctx, _state, _workflow


@pytest.mark.asyncio
async def test_legacy_plan_cannot_advance_past_an_uncommitted_approval(tmp_path):
    state = _state()
    _ctx(state)
    workflow = _workflow()
    graph = {"analysis_state": state, "plan_approved": False}
    snapshot = tmp_path / "session.json"
    snapshot.write_text(state.model_dump_json())
    before = state.model_dump(mode="json")

    async def save_fails(current, change_type, **kwargs):
        if change_type == "plan_approved" and kwargs.get("raise_on_save_error"):
            raise OSError("forced plan approval write refused")
        # With failure propagation disabled the ordinary state callback logs
        # the failure and returns. Neither path has written to the file.

    workflow._send_state_sync = AsyncMock(side_effect=save_fails)
    with pytest.raises((OSError, RuntimeError)):
        await workflow._approve_plan(graph, state.current_plan, state, "approved")
    assert state.current_plan.status == before["current_plan"]["status"]
    assert not state.gate_decision_records
    assert not graph["plan_approved"]
    assert state.model_validate_json(snapshot.read_bytes()).model_dump(mode="json") == before
    assert not any(
        call.args and call.args[0] == "plan_approved"
        for call in workflow._send_message.await_args_list
    )
