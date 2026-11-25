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

    prior_version = state.state_version
    response = await interaction.send_human_input(state.id, req, body())
    assert response.success and disk.exists()
    assert AnalysisState.model_validate_json(disk.read_bytes()).state_version > prior_version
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

    # Replacing the same gate's context in the next round must retain the
    # first click's receipt without accepting it as an answer to the new gate.
    next_round = state.current_round + 1
    state.current_round = next_round
    state.status = TaskStatus.WAITING_INPUT
    begin_gate_context(state, "round_acceptance", round_number=next_round, stage="innovation")
    next_display = publish_gate_presentation(state, "round_acceptance", wait_seconds=-1)
    assert next_display["instance_id"] != data["gate_instance_id"]
    await persist(state.id, state, force=True)
    state = AnalysisState.model_validate_json(disk.read_bytes())
    before = state.model_dump(mode="json")
    assert (await interaction.send_human_input(state.id, req, body())).success
    assert state.model_dump(mode="json") == before
    with pytest.raises(HTTPException) as conflict:
        await interaction.send_human_input(state.id, req, body(
            gate_instance_id=next_display["instance_id"],
            presentation_revision=next_display["presentation_revision"],
        ))
    assert conflict.value.status_code == 409
    assert state.model_dump(mode="json") == before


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
    monkeypatch.setattr(lifecycle, "async_save_session", AsyncMock(return_value=True))
    response = await lifecycle.resume_analysis(state.id, SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)))
    assert response.success
    workflow.signal_continue.assert_not_called()
    workflow.signal_annotation_confirmed.assert_not_called()
    assert state.status == status and not state.gate_decision_records
    current = gate_context(state, gate)
    assert (current["instance_id"], current["presentation_revision"]) == identity


@pytest.mark.asyncio
async def test_pending_round_answer_waits_for_durable_resume_after_restart(monkeypatch, tmp_path):
    state = _state(id="s", round_wait_seconds=0)
    begin_gate_context(state, "round_acceptance", round_number=2, stage="innovation")
    display = publish_gate_presentation(state, "round_acceptance", wait_seconds=0)
    disk = tmp_path / "session.json"

    async def save(_id, current, *, force):
        assert force
        disk.write_text(current.model_dump_json())
        return True

    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())
    body = HumanInputRequest(
        message="my feedback", origin="user", gate_instance_id=display["instance_id"],
        presentation_revision=display["presentation_revision"], client_request_id="before-pause",
    )
    req = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    assert (await interaction.send_human_input(state.id, req, body)).success
    state.status, state.pre_pause_status = TaskStatus.PAUSED, TaskStatus.WAITING_INPUT
    await save(state.id, state, force=True)
    state = AnalysisState.model_validate_json(disk.read_bytes())
    workflow = _Harness()
    # A freshly constructed workflow starts with a set event. This alone
    # cannot release the Pause recorded on disk.
    workflow._pause_event = asyncio.Event()
    workflow._pause_event.set()
    workflow._pause_transition_event = asyncio.Event()

    async def sync(current, _change, **kwargs):
        if kwargs.get("persist", True):
            await save(current.id, current, force=True)
    workflow._send_state_sync = sync
    task = asyncio.create_task(workflow._wait_for_user_input({"analysis_state": state}))
    try:
        await asyncio.sleep(0.1)
        assert not task.done()
        restored = AnalysisState.model_validate_json(disk.read_bytes())
        assert restored.status == TaskStatus.PAUSED and not restored.gate_decision_records
        state.pre_pause_status = None
        state.status = TaskStatus.WAITING_INPUT
        await save(state.id, state, force=True)
        workflow._pause_event.set()
        await asyncio.wait_for(task, 2)
        restored = AnalysisState.model_validate_json(disk.read_bytes())
        assert restored.status == TaskStatus.RUNNING
        assert [record.actor for record in restored.gate_decision_records] == ["user"]
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", ["instance", "request", "lineage"])
async def test_browser_receipt_resume_rejects_a_different_owner(monkeypatch, stale):
    import httpx
    from fastapi import FastAPI
    from backend.routes import lifecycle
    from backend.services.gate_receipts import record_pending_answer

    state = _state(id="s", status=TaskStatus.WAITING_INPUT)
    begin_gate_context(state, "round_acceptance", round_number=2, stage="innovation")
    display = publish_gate_presentation(state, "round_acceptance", wait_seconds=-1)
    record_pending_answer(
        state, "round_acceptance", instance_id=display["instance_id"],
        presentation_revision=display["presentation_revision"], digest="accepted",
        client_request_id="current-click", text="accepted",
    )
    before = state.model_dump(mode="json")
    # This is the serialized browser payload (resumeExpectation).
    body = dict(gate="round_acceptance", gate_instance_id=display["instance_id"],
                presentation_revision=display["presentation_revision"], lineage_id="main",
                client_request_id="current-click")
    key = {"instance": "gate_instance_id", "request": "client_request_id", "lineage": "lineage_id"}[stale]
    body[key] = "previous-display"
    wf = MagicMock()
    monkeypatch.setattr(lifecycle, "workflows", {state.id: wf})
    monkeypatch.setattr(lifecycle, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(lifecycle, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(lifecycle, "_update_session_cache", AsyncMock())
    app = FastAPI()
    app.include_router(lifecycle.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://scai.test") as client:
        reply = await client.post("/api/session/s/resume", json=body)
    assert reply.status_code == 409
    assert state.model_dump(mode="json") == before
    wf.signal_continue.assert_not_called()
    wf.signal_resume.assert_not_called()


@pytest.mark.asyncio
async def test_cold_round_http_resume_starts_the_exact_graph_owner_after_restart(monkeypatch, tmp_path):
    from backend.models.api_requests import ResumeRequest
    from backend.routes import lifecycle, websockets
    from backend.routes.websocket_parts import analysis_connection
    from backend.services import session_store
    from backend.tests.test_phase1_cold_gate_recovery import _compile, _workflow

    state = _state(id="cold-round", round_wait_seconds=-1)
    begin_gate_context(state, "round_acceptance", round_number=state.current_round, stage="innovation")
    display = publish_gate_presentation(state, "round_acceptance", wait_seconds=-1)
    identity = dict(gate_instance_id=display["instance_id"], presentation_revision=display["presentation_revision"],
                    client_request_id="cold-click")
    disk = tmp_path / "session.json"
    async def save(_id, current, *, force=False):
        disk.write_text(current.model_dump_json())
        return True
    async def owner(*args, **kwargs):
        return state
    req = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    for route in (lifecycle, interaction):
        monkeypatch.setattr(route, "workflows", {})
        monkeypatch.setattr(route, "require_session_ownership", owner)
        monkeypatch.setattr(route, "_update_session_cache", AsyncMock())
        monkeypatch.setattr(route, "async_save_session", save)
    monkeypatch.setattr(session_store, "update_session_cache", AsyncMock())
    monkeypatch.setattr(session_store, "async_save_session", save)
    close_socket = AsyncMock()
    monkeypatch.setattr("backend.utils.websocket_delivery.close_analysis_websocket", close_socket)
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())
    monkeypatch.setattr(lifecycle, "is_live_runtime_continuation_safe", lambda *args: True)
    response = await interaction.send_human_input(
        state.id, req, HumanInputRequest(message="recheck the summary", origin="user", **identity),
    )
    assert response.data["resume_required"]
    state = AnalysisState.model_validate_json(disk.read_bytes())
    resume = ResumeRequest(gate="round_acceptance", lineage_id="main", **identity)
    received = disk.read_bytes()
    with monkeypatch.context() as blocked:
        blocked.setattr(lifecycle, "async_save_session", AsyncMock(return_value=False))
        with pytest.raises(HTTPException) as error:
            await lifecycle.resume_analysis(state.id, req, resume)
        assert error.value.status_code == 503
        assert state.status == TaskStatus.WAITING_INPUT and disk.read_bytes() == received
        assert not gate_context(state, "round_acceptance")["pending_answer"].get("resume_requested_at")
        close_socket.assert_not_awaited()
    response = await lifecycle.resume_analysis(state.id, req, resume)
    assert response.success and response.data["needs_reconnect"]
    admitted = disk.read_bytes()
    assert (await lifecycle.resume_analysis(state.id, req, resume)).data["needs_reconnect"]
    assert disk.read_bytes() == admitted
    close_socket.assert_awaited_once()
    # A second tab can explicitly Pause before the reconnect starts the
    # consumer. Refreshing or replaying the automatic Resume cannot undo it.
    assert (await lifecycle.pause_analysis(state.id, req)).success
    state = AnalysisState.model_validate_json(disk.read_bytes())
    assert state.status == TaskStatus.PAUSED
    assert not state.public_gate_protocol(live=False)["resume_required"]
    with pytest.raises(HTTPException) as error:
        await lifecycle.resume_analysis(state.id, req, resume)
    assert error.value.status_code == 409 and not state.gate_decision_records
    assert (await lifecycle.resume_analysis(state.id, req)).data["needs_reconnect"]
    state = AnalysisState.model_validate_json(disk.read_bytes())
    analysis_connection.bind_facade(websockets)
    held = await asyncio.wait_for(analysis_connection._handle_existing_or_held_connection(
        AsyncMock(), state.id, state, object(), snapshot_operation_running=False,
        workflow_running=False, workflow_initializing=False, report_task_running=False,
        report_workflow_running=False, report_tasks={}, _discard_captured_initializing=AsyncMock(),
    ), 2)
    assert not held
    wf, _ = _workflow(monkeypatch, state)
    wf.config = SimpleNamespace(max_rounds=5)
    seen = []
    async def sync(current, change_type, **kwargs):
        if kwargs.get("persist", True):
            await save(current.id, current, force=True)
    wf._send_state_sync = sync
    _compile(wf, wf._wait_for_user_input, "wait_for_user_input", "pi_planning", seen)
    result = await asyncio.wait_for(wf.resume(state.id, state), 3)
    assert len(seen) == 1 and result.status == TaskStatus.COMPLETED
    restored = AnalysisState.model_validate_json(disk.read_bytes())
    assert [row.actor for row in restored.gate_decision_records] == ["user"]
    assert len(restored.human_messages) == 1 and restored.human_messages[0]["message"] == "recheck the summary"


@pytest.mark.asyncio
async def test_failed_round_receipt_and_withdrawn_queue_intent(monkeypatch, tmp_path):
    from backend.models.api_requests import HumanInputWithdrawRequest

    queue = [{"direction": "a"}, {"direction": "b"}]
    state = _state(id="withdraw-round", directions_queue=queue, max_rounds=8)
    begin_gate_context(state, "round_acceptance", round_number=state.current_round, stage="innovation")
    display = publish_gate_presentation(state, "round_acceptance", wait_seconds=-1)
    disk = tmp_path / "session.json"
    disk.write_text(state.model_dump_json())
    req = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    original = dict(gate_instance_id=display["instance_id"], presentation_revision=display["presentation_revision"],
                    client_request_id="first-click")
    body = HumanInputRequest(message="clear the queue", clear_queue=True, origin="user", **original)

    async def owner(**kwargs):
        return state

    async def persist(_id, current, *, force):
        assert force
        disk.write_text(current.model_dump_json())
        return True

    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=False))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    notify = AsyncMock()
    monkeypatch.setattr(interaction, "send_analysis_json", notify)
    with pytest.raises(HTTPException) as err:
        await interaction.send_human_input(state.id, req, body)
    assert err.value.status_code == 503
    assert state.model_dump(mode="json") == AnalysisState.model_validate_json(disk.read_bytes()).model_dump(mode="json")
    notify.assert_not_awaited()

    monkeypatch.setattr(interaction, "async_save_session", persist)
    assert (await interaction.send_human_input(state.id, req, body)).success
    state = AnalysisState.model_validate_json(disk.read_bytes())
    workflow = _Harness()

    async def fail_apply(current, change, **kwargs):
        if change == "answer_applied":
            raise OSError("refused at apply")

    workflow._send_state_sync = fail_apply
    with pytest.raises(OSError, match="refused at apply"):
        await asyncio.wait_for(workflow._wait_for_user_input({"analysis_state": state}), 2)
    assert state.directions_queue == queue and state.max_rounds == 8
    state = AnalysisState.model_validate_json(disk.read_bytes())
    withdraw = HumanInputWithdrawRequest(**original, reason="keep the directions")
    assert (await interaction.withdraw_human_input(state.id, req, withdraw)).success
    state = AnalysisState.model_validate_json(disk.read_bytes())
    revised = await interaction.prepare_gate_presentation_route(state.id, req)
    assert revised.data["presentation_revision"] != original["presentation_revision"]
    replacement = HumanInputRequest(
        origin="user", message="keep the queue", clear_queue=False, client_request_id="second-click",
        gate_instance_id=revised.data["instance_id"], presentation_revision=revised.data["presentation_revision"],
    )
    assert (await interaction.send_human_input(state.id, req, replacement)).success
    state = AnalysisState.model_validate_json(disk.read_bytes())
    assert not state.pending_human_input and state.directions_queue == queue and state.max_rounds == 8
    assert [item["answer_state"] for item in state.human_messages] == [
        "answer_received", "answer_withdrawn", "answer_received",
    ]

    async def sync(current, change, **kwargs):
        if kwargs.get("persist", True):
            await persist(current.id, current, force=True)
        return True

    workflow._send_state_sync = sync
    await asyncio.wait_for(workflow._wait_for_user_input({"analysis_state": state}), 2)
    restored = AnalysisState.model_validate_json(disk.read_bytes())
    assert restored.directions_queue == queue and restored.max_rounds == 8
    assert restored.pending_human_input == "keep the queue"
    assert [row.actor for row in restored.gate_decision_records] == ["user"]


@pytest.mark.asyncio
async def test_live_consumer_cannot_apply_an_answer_before_its_receipt_commits(monkeypatch, tmp_path):
    state = _state(id="round-commit-race", round_wait_seconds=-1)
    begin_gate_context(state, "round_acceptance", round_number=state.current_round, stage="innovation")
    display = publish_gate_presentation(state, "round_acceptance", wait_seconds=-1)
    disk = tmp_path / "session.json"
    disk.write_text(state.model_dump_json())
    saving, release = asyncio.Event(), asyncio.Event()
    consumed = asyncio.Event()
    workflow = _Harness()
    workflow.session_id = state.id
    workflow.signal_continue = MagicMock(side_effect=workflow._continue_event.set)

    async def refuse(*args, **kwargs):
        saving.set()
        await release.wait()
        return False

    async def sync(current, change, **kwargs):
        if change == "answer_applied":
            consumed.set()
        if kwargs.get("persist", True):
            disk.write_text(current.model_dump_json())
        return True

    workflow._send_state_sync = sync
    monkeypatch.setattr(interaction, "workflows", {state.id: workflow})
    monkeypatch.setattr(interaction, "async_save_session", refuse)
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    req = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    body = HumanInputRequest(message="uncommitted", origin="user", gate_instance_id=display["instance_id"],
                             presentation_revision=display["presentation_revision"], client_request_id="wait-for-save")
    submit = asyncio.create_task(interaction.send_human_input(state.id, req, body))
    await asyncio.wait_for(saving.wait(), 2)
    consumer = asyncio.create_task(workflow._wait_for_user_input({"analysis_state": state}))
    try:
        await asyncio.sleep(0.05)
        release.set()
        with pytest.raises(HTTPException) as error:
            await asyncio.wait_for(submit, 2)
        assert error.value.status_code == 503
        await asyncio.sleep(0.05)
        assert not consumed.is_set()
        restored = AnalysisState.model_validate_json(disk.read_bytes())
        assert restored.status == TaskStatus.WAITING_INPUT and not restored.gate_decision_records
        assert not restored.pending_human_input and not restored.human_messages
        workflow.signal_continue.assert_not_called()
    finally:
        release.set()
        consumer.cancel()
        await asyncio.gather(consumer, submit, return_exceptions=True)
