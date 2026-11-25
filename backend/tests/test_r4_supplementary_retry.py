"""Legacy supplementary admission returns a durable result across loss of the HTTP response."""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from backend.models.api_requests import SupplementaryAnalysisRequest
from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes import interaction
from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate, publish_gate_presentation
from backend.tests.test_gate_decisions_round import _state
from backend.workflow.core_parts.supplementary import _compact_terminal_requests


@pytest.mark.asyncio
@pytest.mark.parametrize("condition", [
    "save_failure",
    "save_refused",
    "save_cancelled",
    "cache_failure",
    "retry_queued_live",
    "retry_running",
    "retry_compacted",
    "restored_copy",
])
async def test_legacy_supplementary_request_is_atomic_and_replayable(monkeypatch, tmp_path, condition):
    state = _state()
    begin_gate_context(state, "round_acceptance", round_number=2, stage="innovation")
    bind_gate_mandate(state, "round_acceptance")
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
    events: list[str] = []
    async def store(_id, value, *, force):
        assert force
        events.append("save")
        if condition == "save_failure":
            raise OSError("no room")
        if condition == "save_refused":
            return False
        if condition == "save_cancelled":
            raise asyncio.CancelledError()
        path.write_text(value.model_dump_json())
        return True
    def signal(*_args, **_kwargs):
        events.append("signal")
    async def cache(*_args, **_kwargs):
        events.append("cache")
        if condition == "cache_failure":
            raise RuntimeError("cache down")
    monkeypatch.setattr(interaction, "workflows", {state.id: SimpleNamespace(signal_supplementary_analysis=signal)})
    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "async_save_session", store)
    monkeypatch.setattr(interaction, "_update_session_cache", cache)
    if condition in {"save_failure", "save_refused"}:
        with pytest.raises(HTTPException) as error:
            await interaction.request_supplementary_analysis(state.id, req, get_body())
        assert error.value.status_code == 503
        assert events == ["save"]
        assert not state.round_loop.supplementary_charges
        assert not (state.sandbox_state or {}).get("supplementary_requests_v1")
        return
    if condition == "save_cancelled":
        # Cancellation is not an HTTP failure: roll the unpersisted admission
        # back and let the cancellation reach the caller.
        with pytest.raises(asyncio.CancelledError):
            await interaction.request_supplementary_analysis(state.id, req, get_body())
        assert events == ["save"]
        assert not state.round_loop.supplementary_charges
        assert not (state.sandbox_state or {}).get("supplementary_requests_v1")
        return
    if condition == "cache_failure":
        # The disk write succeeded, so the gate must be woken before the cache
        # refresh fails; only the HTTP response is lost.
        with pytest.raises(RuntimeError, match="cache down"):
            await interaction.request_supplementary_analysis(state.id, req, get_body())
        assert events == ["save", "signal", "cache"]
        durable = AnalysisState.model_validate_json(path.read_bytes())
        durable_records = durable.sandbox_state["supplementary_requests_v1"]
        assert len(durable_records) == len(durable.round_loop.supplementary_charges) == 1
        request_id = next(iter(durable_records))
        again = await interaction.request_supplementary_analysis(state.id, req, get_body())
        assert again.success and again.data == durable_records[request_id]["client_result"]
        assert events == ["save", "signal", "cache"]
        return
    first = await interaction.request_supplementary_analysis(state.id, req, get_body())
    assert events == ["save", "signal", "cache"]
    state = AnalysisState.model_validate_json(path.read_bytes())
    records = state.sandbox_state["supplementary_requests_v1"]
    assert len(records) == len(state.round_loop.supplementary_charges) == 1
    request_id = next(iter(records))
    assert first.success
    if condition == "retry_queued_live":
        # A duplicate user click / lost response while the request is still
        # queued and the workflow is live resolves from the durable record.
        again = await interaction.request_supplementary_analysis(state.id, req, get_body())
        assert again.success and again.data == first.data
        assert events == ["save", "signal", "cache"]
        assert len(state.round_loop.supplementary_charges) == 1
        return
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
    assert len(state.round_loop.supplementary_charges) == 1
    assert events == ["save", "signal", "cache"]
    # The same key with another body, gate instance or revision is refused.
    for changed in (
        dict(request_text="a different request"),
        dict(gate_instance_id="other-gate"),
        dict(presentation_revision=(ctx["presentation_revision"] or 0) + 1),
    ):
        with pytest.raises(HTTPException) as conflict:
            await interaction.request_supplementary_analysis(state.id, req, get_body(**changed))
        assert conflict.value.status_code == 409
        assert conflict.value.detail["code"] == "client_request_conflict"
    if condition == "restored_copy":
        # An imported results copy has a fresh session id but can retain main
        # lineage and all the source request records, including their receipts.
        state.id = "new-session"
        with pytest.raises(HTTPException) as foreign:
            await interaction.request_supplementary_analysis(state.id, req, get_body())
        assert foreign.value.status_code in {400, 409}
        assert len(state.round_loop.supplementary_charges) == 1
        assert events == ["save", "signal", "cache"]
        return
    # A different lineage (branch restore) also names a different terminal
    # membership even when every displayed field matches.
    state.restore_branch_id = "restored-branch"
    with pytest.raises(HTTPException) as conflict:
        await interaction.request_supplementary_analysis(state.id, req, get_body())
    assert conflict.value.status_code == 409
    assert conflict.value.detail["code"] == "client_request_conflict"


@pytest.mark.asyncio
@pytest.mark.parametrize("gate_state", ["answer_received", "retired", "different_active_gate", "budget_blocked", "missing_policy"])
async def test_new_supplement_requires_the_gate_to_still_accept_work(monkeypatch, gate_state):
    from unittest.mock import AsyncMock, Mock
    from backend.services.gate_receipts import answer_digest, record_pending_answer

    state = _state()
    gate = "round_acceptance"
    begin_gate_context(state, gate, round_number=2, stage="innovation")
    if gate_state != "missing_policy":
        bind_gate_mandate(state, gate)
    ctx = publish_gate_presentation(state, gate, wait_seconds=-1)
    identity = dict(instance_id=ctx["instance_id"], presentation_revision=ctx["presentation_revision"])
    if gate_state == "answer_received":
        record_pending_answer(state, gate, **identity, text="Continue", digest=answer_digest(text="Continue"))
    elif gate_state == "retired":
        ctx["presentation_resolved"] = True
    elif gate_state == "different_active_gate":
        begin_gate_context(state, "direction", round_number=2, stage="innovation")
        publish_gate_presentation(state, "direction", wait_seconds=-1)
    elif gate_state == "budget_blocked":
        ctx["supplementary_budget_blocked"] = True
    save = AsyncMock(return_value=True)
    signal = Mock()
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "workflows", {state.id: SimpleNamespace(signal_supplementary_analysis=signal)})
    request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    body = SupplementaryAnalysisRequest(request_text="Review the summary", target="round",
                                        gate_instance_id=identity["instance_id"],
                                        presentation_revision=identity["presentation_revision"],
                                        client_request_id="fresh-click")
    with pytest.raises(HTTPException) as conflict:
        await interaction.request_supplementary_analysis(state.id, request, body)
    assert conflict.value.status_code == 409
    save.assert_not_awaited()
    signal.assert_not_called()
    assert not state.round_loop.supplementary_charges
