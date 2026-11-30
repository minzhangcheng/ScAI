"""Deadline changes use the answer locks and the same durable clock as the waiter."""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from backend.models.api_requests import DeadlineExtensionRequest
from backend.models.schemas import AnalysisState, ResearchMandate, TaskStatus
from backend.routes import interaction
from backend.services.gate_decisions import gate_context, publish_gate_presentation
from backend.tests.test_phase1_escalation_routes import _request, _state
from backend.workflow.gate_protocol import wait_for_escalation_or_pause, wait_for_gate_presentation_or_pause


def _setup(monkeypatch, tmp_path, row_clock):
    mode = "tiered" if row_clock else "legacy"
    state, row = _state(gate="direction", mandate=ResearchMandate(autonomy=mode))
    if not row_clock:
        state.escalations.clear()
    shown = publish_gate_presentation(state, "direction", wait_seconds=45)
    ctx = gate_context(state, "direction")
    deadline = datetime.fromisoformat(ctx["deadline_at"])
    if row_clock:
        row.deadline_at = deadline
        row.soft_timeout_seconds = 45
    body = DeadlineExtensionRequest(
        client_request_id=uuid4(), observed_deadline=deadline, gate="direction", gate_instance_id=shown["instance_id"],
        presentation_revision=shown["presentation_revision"],
        escalation_id=row.id if row_clock else None, question_revision=row.question_revision if row_clock else None,
    )
    path = tmp_path / "state.json"
    owner = [state]

    async def save(_, value, *, force):
        assert force
        path.write_text(value.model_dump_json())
        return True

    async def load(*, session_id, user_id):
        assert (session_id, user_id) == (state.id, "owner")
        return owner[0]

    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "require_session_ownership", load)
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    return owner, state, row, deadline, body, path


@pytest.mark.asyncio
@pytest.mark.parametrize("row_clock", [False, True])
async def test_one_extension_survives_retry_reload_and_concurrent_click(monkeypatch, tmp_path, row_clock):
    owner, state, row, deadline, body, path = _setup(monkeypatch, tmp_path, row_clock)
    async def click():
        return await interaction.extend_deadline(state.id, _request(), body)
    first, repeated = await asyncio.gather(click(), click())
    assert first.data == repeated.data
    assert datetime.fromisoformat(first.data["deadline_at"]) == deadline + timedelta(seconds=45)
    owner[0] = AnalysisState.model_validate_json(path.read_bytes())
    assert (await click()).data == first.data
    assert gate_context(owner[0], "direction")["deadline_at"] == first.data["deadline_at"]
    if row_clock:
        assert owner[0].escalations[0].deadline_at == deadline + timedelta(seconds=45)
    interaction._send_gate_state_sync.assert_awaited_once()
    with pytest.raises(HTTPException) as second_tab:
        await interaction.extend_deadline(state.id, _request(), body.model_copy(update={"client_request_id": uuid4()}))
    assert second_tab.value.detail == "stale_deadline"
    with pytest.raises(HTTPException) as stale:
        await interaction.extend_deadline(state.id, _request(), body.model_copy(update={"presentation_revision": 829}))
    assert stale.value.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("inactive", ["paused", "expired", "manual", "answered", "not_published"])
async def test_inactive_row_never_restarts_a_clock(monkeypatch, tmp_path, inactive):
    _, state, row, _, body, path = _setup(monkeypatch, tmp_path, True)
    if inactive == "paused":
        state.status = TaskStatus.PAUSED
    elif inactive == "expired":
        row.deadline_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    elif inactive == "manual":
        row.soft_timeout_seconds = -1
    elif inactive == "answered":
        row.status = "answered"
    else:
        row._publication_pending = True
    with pytest.raises(HTTPException) as error:
        await interaction.extend_deadline(state.id, _request(), body)
    assert error.value.status_code == 409
    assert not path.exists()
    with pytest.raises(ValidationError):
        DeadlineExtensionRequest.model_validate({**body.model_dump(), "extend_to": "2099-12-31"})


@pytest.mark.asyncio
@pytest.mark.parametrize("row_clock", [False, True])
async def test_waiter_rechecks_deadline_after_the_original_timeout(monkeypatch, tmp_path, row_clock):
    _, state, row, _, body, _ = _setup(monkeypatch, tmp_path, row_clock)
    deadline = datetime.now(timezone.utc) + timedelta(milliseconds=100)
    gate_context(state, "direction")["deadline_at"] = deadline.isoformat()
    row.deadline_at = deadline
    body = body.model_copy(update={"observed_deadline": deadline})
    event = asyncio.Event()
    workflow = SimpleNamespace(_pause_transition_event=asyncio.Event())
    wait = (wait_for_escalation_or_pause(workflow, event, state, row) if row_clock
            else wait_for_gate_presentation_or_pause(workflow, event, state, "direction"))
    owner = asyncio.create_task(wait)
    try:
        await asyncio.sleep(0)
        await interaction.extend_deadline(state.id, _request(), body)
        await asyncio.sleep(.13)
        assert not owner.done()
        event.set()
        assert await owner == "signaled"
    finally:
        owner.cancel()
        await asyncio.gather(owner, return_exceptions=True)


@pytest.mark.asyncio
async def test_failed_persistence_keeps_old_clock_and_allows_identical_retry(monkeypatch, tmp_path):
    _, state, _, deadline, body, path = _setup(monkeypatch, tmp_path, False)
    save = interaction.async_save_session
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=False))
    with pytest.raises(HTTPException) as error:
        await interaction.extend_deadline(state.id, _request(), body)
    assert error.value.status_code == 503
    assert datetime.fromisoformat(gate_context(state, "direction")["deadline_at"]) == deadline
    assert not path.exists()
    interaction._send_gate_state_sync.assert_not_awaited()
    monkeypatch.setattr(interaction, "async_save_session", save)
    answer = await interaction.extend_deadline(state.id, _request(), body)
    assert datetime.fromisoformat(answer.data["deadline_at"]) == deadline + timedelta(seconds=45)
