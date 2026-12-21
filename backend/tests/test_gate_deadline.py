"""Server-owned gate deadlines for HITL countdowns."""
import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from backend.models.schemas import AnalysisState, TaskStatus
from backend.workflow import helpers
from backend.workflow.core import SingleCellAnalysisWorkflow
from backend.workflow.messaging import MessagingMixin


def test_gate_deadline_defaults_to_none_and_old_session_payload_loads():
    state = AnalysisState(user_id="test")
    assert state.gate_deadline_at is None

    old_payload = state.model_dump(mode="json")
    old_payload.pop("gate_deadline_at")
    restored = AnalysisState.model_validate(old_payload)
    assert restored.gate_deadline_at is None


def test_gate_deadline_is_exposed_by_api_payload():
    deadline = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
    state = AnalysisState(user_id="test", status=TaskStatus.WAITING_PLAN_REVIEW)
    state.gate_deadline_at = deadline

    payload = state.to_api_dict()
    raw = payload["gate_deadline_at"]
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    assert parsed == deadline


def test_set_gate_deadline_adds_buffer_and_clears_for_manual_or_nowait(monkeypatch):
    now = datetime(2026, 12, 21, 5, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(helpers, "_utcnow", lambda: now)
    state = AnalysisState(user_id="test", status=TaskStatus.WAITING_INPUT)

    assert helpers.set_gate_deadline(state, 300) == now + timedelta(seconds=360)
    assert state.gate_deadline_at == now + timedelta(seconds=360)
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

    # The snapshot between publishing the gate and entering the wait took 5 s.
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
