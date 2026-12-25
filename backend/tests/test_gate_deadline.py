"""Server-owned gate deadlines for HITL countdowns."""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from fastapi import WebSocketDisconnect

from backend.constants import WaitInputReason
from backend.models.schemas import AnalysisState, TaskStatus
from backend.state import workflows
from backend.workflow import helpers
from backend.workflow.core import SingleCellAnalysisWorkflow
from backend.workflow.messaging import MessagingMixin


class _FakeWebSocket:
    def __init__(self):
        self.sent = []

    async def send_json(self, data):
        self.sent.append(data)


def test_gate_deadline_defaults_to_none_and_old_session_payload_loads():
    state = AnalysisState(user_id="test")
    assert state.gate_deadline_at is None

    old_payload = state.model_dump(mode="json")
    old_payload.pop("gate_deadline_at")
    restored = AnalysisState.model_validate(old_payload)
    assert restored.gate_deadline_at is None


def test_format_gate_deadline_serializes_none_naive_and_aware():
    from backend.utils.gate_deadline import format_gate_deadline

    aware = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
    naive = datetime(2026, 12, 21, 5, 0)
    assert format_gate_deadline(aware) == aware.isoformat()
    assert format_gate_deadline(naive) == naive.isoformat()
    assert format_gate_deadline(None) is None


@pytest.mark.asyncio
async def test_send_gate_action_received_publishes_no_deadline(monkeypatch):
    from backend.routes import _helpers

    state = AnalysisState(user_id="test", status=TaskStatus.WAITING_INPUT)
    state.gate_deadline_at = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
    sent = []

    async def capture(session_id, payload):
        sent.append((session_id, payload))

    monkeypatch.setattr(_helpers, "send_analysis_json", capture)

    await _helpers.mark_gate_action_received(state)
    await _helpers.send_gate_action_received("session-1", state, "gate_action_received")

    assert state.gate_deadline_at is None
    assert sent == [
        (
            "session-1",
            {
                "type": "state_sync",
                "agent": None,
                "content": {
                    "change_type": "gate_action_received",
                    "version": state.state_version,
                    "status": state.status.value,
                    "current_round": state.current_round,
                    "analysis_phase": state.analysis_phase,
                    "gate_deadline_at": None,
                    "timestamp": state.last_sync_timestamp.isoformat(),
                },
                "timestamp": sent[0][1]["timestamp"],
            },
        )
    ]


def test_gate_deadline_is_exposed_by_api_payload():
    deadline = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
    state = AnalysisState(user_id="test", status=TaskStatus.WAITING_PLAN_REVIEW)
    state.gate_deadline_at = deadline

    payload = state.to_api_dict()
    raw = payload["gate_deadline_at"]
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    assert parsed == deadline


def test_set_gate_deadline_uses_visible_wait_and_clears_for_manual_or_nowait(monkeypatch):
    now = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(helpers, "_utcnow", lambda: now)
    state = AnalysisState(user_id="test", status=TaskStatus.WAITING_INPUT)

    assert helpers.set_gate_deadline(state, 300) == now + timedelta(seconds=300)
    assert state.gate_deadline_at == now + timedelta(seconds=300)
    assert helpers.set_gate_deadline(state, -1) is None
    assert state.gate_deadline_at is None
    assert helpers.set_gate_deadline(state, 0) is None
    assert state.gate_deadline_at is None


@pytest.mark.asyncio
async def test_wait_with_skip_time_uses_remaining_server_deadline(monkeypatch):
    now = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(helpers, "_utcnow", lambda: now)
    state = AnalysisState(user_id="test", status=TaskStatus.WAITING_INPUT)
    deadline = helpers.set_gate_deadline(state, 300)

    # The visible deadline is 300 s; the server adds its own 60 s buffer and
    # enters the wait 5 s after publishing, leaving 355 s.
    monkeypatch.setattr(helpers, "_utcnow", lambda: now + timedelta(seconds=5))
    captured = []

    async def fake_wait_for(awaitable, timeout):
        captured.append(timeout)
        awaitable.close()
        raise asyncio.TimeoutError

    monkeypatch.setattr(helpers.asyncio, "wait_for", fake_wait_for)

    result = await helpers.wait_with_skip_time(
        asyncio.Event(), 300, "test", "plan_review", deadline_at=deadline,
    )

    assert result is False
    assert captured == [pytest.approx(355.0)]


@pytest.mark.asyncio
async def test_wait_without_deadline_keeps_legacy_buffer(monkeypatch):
    captured = []

    async def fake_wait_for(awaitable, timeout):
        captured.append(timeout)
        awaitable.close()
        raise asyncio.TimeoutError

    monkeypatch.setattr(helpers.asyncio, "wait_for", fake_wait_for)

    result = await helpers.wait_with_skip_time(
        asyncio.Event(), 300, "test", "legacy",
    )

    assert result is False
    assert captured == [pytest.approx(360.0)]


@pytest.mark.asyncio
async def test_state_sync_payload_carries_gate_deadline():
    workflow = MessagingMixin()
    workflow.session_id = "test"
    workflow.state_callback = None
    sent = []

    async def capture(message):
        sent.append(message)

    workflow.message_callback = capture
    state = AnalysisState(user_id="test", status=TaskStatus.WAITING_INPUT)
    deadline = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
    state.gate_deadline_at = deadline

    await workflow._send_state_sync(state, "waiting_input")

    assert sent[0].content["gate_deadline_at"] == deadline.isoformat()


def test_set_status_clears_gate_deadline_when_leaving_wait():
    state = AnalysisState(user_id="test", status=TaskStatus.WAITING_INPUT)
    state.gate_deadline_at = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)

    SingleCellAnalysisWorkflow._set_status(state, TaskStatus.RUNNING)

    assert state.gate_deadline_at is None


@pytest.mark.asyncio
async def test_resend_wait_input_state_sync_without_workflow_omits_deadline(monkeypatch):
    from backend.routes.websockets import _resend_wait_input_state_sync

    session_id = "resend-no-workflow"
    monkeypatch.delitem(workflows, session_id, raising=False)
    state = AnalysisState(user_id="test", session_id=session_id, status=TaskStatus.WAITING_INPUT)
    state.wait_input_reason = WaitInputReason.LLM_FAILURE.value
    state.gate_deadline_at = datetime(2020, 1, 1, 5, 0, tzinfo=timezone.utc)
    ws = _FakeWebSocket()

    await _resend_wait_input_state_sync(ws, state, session_id)

    assert ws.sent[0]["content"]["gate_deadline_at"] is None


@pytest.mark.asyncio
async def test_resend_wait_input_state_sync_with_live_workflow_keeps_deadline(monkeypatch):
    from backend.routes.websockets import _resend_wait_input_state_sync

    session_id = "resend-live-workflow"
    monkeypatch.setitem(workflows, session_id, object())
    state = AnalysisState(user_id="test", session_id=session_id, status=TaskStatus.WAITING_INPUT)
    state.wait_input_reason = WaitInputReason.LLM_FAILURE.value
    deadline = datetime(2026, 12, 22, 5, 0, tzinfo=timezone.utc)
    state.gate_deadline_at = deadline
    ws = _FakeWebSocket()

    await _resend_wait_input_state_sync(ws, state, session_id)

    assert ws.sent[0]["content"]["gate_deadline_at"] == deadline.isoformat()


@pytest.mark.asyncio
async def test_hitl_hold_clears_persisted_gate_deadline(monkeypatch):
    from backend.routes import websockets as ws_module
    from backend.routes.websocket_parts import analysis_connection

    session_id = "hitl-hold-expired-deadline"
    monkeypatch.delitem(workflows, session_id, raising=False)
    monkeypatch.setattr(ws_module, "unregister_websocket", AsyncMock())
    analysis_connection.bind_facade(ws_module)
    state = AnalysisState(user_id="test", session_id=session_id, status=TaskStatus.WAITING_INPUT)
    state.wait_input_reason = WaitInputReason.LLM_FAILURE.value
    state.gate_deadline_at = datetime(2020, 1, 1, 5, 0, tzinfo=timezone.utc)
    ws = _FakeWebSocket()

    async def receive_text():
        raise WebSocketDisconnect(code=1000)

    ws.receive_text = receive_text

    handled = await analysis_connection._handle_existing_or_held_connection(
        ws, session_id, state, ws,
        snapshot_operation_running=False,
        workflow_running=False,
        workflow_initializing=False,
        report_task_running=False,
        report_workflow_running=False,
        report_tasks={},
        _discard_captured_initializing=AsyncMock(),
    )

    assert handled is True
    assert state.gate_deadline_at is None
    assert ws.sent[0]["content"]["gate_deadline_at"] is None


@pytest.mark.asyncio
async def test_load_session_drops_gate_deadline_without_live_workflow(monkeypatch):
    from backend.routes import sessions as session_routes

    session_id = "load-deadline-without-workflow"
    monkeypatch.delitem(workflows, session_id, raising=False)
    state = AnalysisState(
        id=session_id, user_id="owner", status=TaskStatus.WAITING_INPUT,
    )
    state.wait_input_reason = WaitInputReason.LLM_FAILURE.value
    state.gate_deadline_at = datetime(2020, 1, 1, 5, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(
        session_routes,
        "require_session_read_ownership",
        AsyncMock(return_value=state),
        raising=False,
    )

    payload = await session_routes.load_session(
        session_id, SimpleNamespace(state=SimpleNamespace(user_id="owner")),
    )

    assert payload["gate_deadline_at"] is None


@pytest.mark.asyncio
async def test_load_session_keeps_gate_deadline_for_live_workflow(monkeypatch):
    from backend.routes import sessions as session_routes

    session_id = "load-deadline-with-workflow"
    monkeypatch.setitem(workflows, session_id, object())
    state = AnalysisState(
        id=session_id, user_id="owner", status=TaskStatus.WAITING_INPUT,
    )
    state.wait_input_reason = WaitInputReason.LLM_FAILURE.value
    deadline = datetime(2026, 12, 22, 5, 0, tzinfo=timezone.utc)
    state.gate_deadline_at = deadline
    monkeypatch.setattr(
        session_routes,
        "require_session_read_ownership",
        AsyncMock(return_value=state),
        raising=False,
    )

    payload = await session_routes.load_session(
        session_id, SimpleNamespace(state=SimpleNamespace(user_id="owner")),
    )

    assert datetime.fromisoformat(
        payload["gate_deadline_at"].replace("Z", "+00:00"),
    ) == deadline


@pytest.mark.asyncio
async def test_restore_state_sync_omits_deadline_without_workflow(monkeypatch):
    from backend.routes.websockets import _send_restore_state_sync

    session_id = "restore-sync-no-workflow"
    monkeypatch.delitem(workflows, session_id, raising=False)
    state = AnalysisState(user_id="test", session_id=session_id)
    state.restore_resume_kind = "graph_node"
    state.gate_deadline_at = datetime(2020, 1, 1, 5, 0, tzinfo=timezone.utc)
    ws = _FakeWebSocket()

    await _send_restore_state_sync(ws, state, session_id)

    assert ws.sent[0]["content"]["gate_deadline_at"] is None
