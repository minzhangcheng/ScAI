"""R2-04: the three Pause outcomes and their rollback semantics.

The lock tests use real ``asyncio.Lock`` objects and the real ``pause()`` from
the workflow facade. A held tail lock and a held turn lock must both give up at
one shared monotonic deadline, and a request that never acquired them must put
the freeze, the landing marker, the clocks and the runtime gate back.
"""
from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.constants import (
    PAUSE_REASON_NOT_ACQUIRED,
    PAUSE_REASON_RUNTIME_NOT_PERSISTED,
    PAUSE_REASON_STATE_SAVE_FAILED,
)
from backend.models.schemas import AnalysisState, TaskStatus
from backend.services.gate_decisions import (
    begin_gate_context,
    gate_presentation_deadline,
    gate_presentation_remaining,
    publish_gate_presentation,
)
from backend.state import get_session_lock
from backend.tests.test_r1_pause_wait_loop import _landing_workflow
from backend.workflow.core_parts import execution
from backend.workflow.gate_protocol import pause_in_progress


def _pause_state(state_id: str) -> AnalysisState:
    state = AnalysisState(
        id=state_id,
        user_id="owner",
        current_round=1,
        status=TaskStatus.WAITING_INPUT,
        plan_format="text",
    )
    begin_gate_context(
        state, "round_acceptance", round_number=1, stage="exploration",
    )
    publish_gate_presentation(state, "round_acceptance", wait_seconds=60)
    return state


def _workflow(state: AnalysisState) -> SimpleNamespace:
    workflow = _landing_workflow(state)
    workflow._pause_bioinformatics_tail_lock = None
    workflow.bioinformatics_agent = SimpleNamespace(
        _pause_turn_lock=asyncio.Lock(),
        _pause_event=workflow._pause_event,
    )
    return workflow


def _bind_pause_route(monkeypatch, state, workflow, save):
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume

    run_resume.bind_facade(lifecycle)
    monkeypatch.setattr(
        run_resume,
        "bindings",
        SimpleNamespace(
            validate_session_id=lambda _session_id: None,
            require_session_ownership=AsyncMock(return_value=state),
            workflows={state.id: workflow},
            _update_session_cache=AsyncMock(),
            async_save_session=save,
        ),
    )
    return run_resume


def _request(state: AnalysisState) -> SimpleNamespace:
    return SimpleNamespace(
        state=SimpleNamespace(user_id=state.user_id),
    )


def _sandbox(*, save_session, persistence_status="current"):
    return SimpleNamespace(
        save_session=save_session,
        sync_runtime_persistence_state=lambda _state: {
            "status": persistence_status,
        },
        notebook_state=SimpleNamespace(save=MagicMock()),
    )


async def _assert_session_lock_released(state: AnalysisState) -> None:
    lock = get_session_lock(state.id)
    assert await asyncio.wait_for(lock.acquire(), timeout=0.2) is True
    lock.release()


@pytest.mark.asyncio
async def test_held_tail_lock_returns_pause_not_acquired_and_rolls_back(monkeypatch):
    state = _pause_state("r2-pause-tail")
    workflow = _workflow(state)
    tail_lock = asyncio.Lock()
    workflow._pause_bioinformatics_tail_lock = tail_lock
    save = AsyncMock(return_value=True)
    run_resume = _bind_pause_route(monkeypatch, state, workflow, save)
    monkeypatch.delenv("SCAI_PAUSE_LOCK_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(execution, "PAUSE_LOCK_TIMEOUT_SECONDS", 0.15)
    before_deadline = gate_presentation_deadline(state, "round_acceptance")
    before_remaining = gate_presentation_remaining(state, "round_acceptance")

    await tail_lock.acquire()
    started = time.monotonic()
    try:
        response = await run_resume.pause_analysis(state.id, _request(state))
    finally:
        elapsed = time.monotonic() - started
        tail_lock.release()

    assert elapsed >= 0.12
    assert response.success is False
    assert response.data["reason"] == PAUSE_REASON_NOT_ACQUIRED
    assert response.data["status"] == TaskStatus.WAITING_INPUT.value

    # Execution keeps running: status, both clocks and the cooperative gate
    # were restored, and the landing marker no longer suppresses waiters.
    assert state.status == TaskStatus.WAITING_INPUT
    assert state.pre_pause_status is None
    # The original deadline, not a fresh one, is what keeps running.
    assert gate_presentation_deadline(state, "round_acceptance") == before_deadline
    assert before_deadline is not None
    after_remaining = gate_presentation_remaining(state, "round_acceptance")
    assert before_remaining is not None and after_remaining is not None
    assert after_remaining > 0
    assert workflow._pause_landing is False
    assert workflow._pause_event.is_set()
    assert pause_in_progress(workflow, state) is False
    assert state.budget_usage.parked_reasons == {}
    save.assert_not_awaited()
    await _assert_session_lock_released(state)


@pytest.mark.asyncio
async def test_turn_lock_uses_the_remaining_shared_deadline(monkeypatch):
    """Tail time is charged against the same deadline as the turn wait."""
    state = _pause_state("r2-pause-turn")
    workflow = _workflow(state)
    tail_lock = asyncio.Lock()
    turn_lock = workflow.bioinformatics_agent._pause_turn_lock
    workflow._pause_bioinformatics_tail_lock = tail_lock
    save = AsyncMock(return_value=True)
    run_resume = _bind_pause_route(monkeypatch, state, workflow, save)
    monkeypatch.delenv("SCAI_PAUSE_LOCK_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(execution, "PAUSE_LOCK_TIMEOUT_SECONDS", 0.6)

    # Record the remaining deadline each lock acquisition is given. A
    # per-lock timeout would hand the turn lock a fresh ~0.6s; the shared
    # deadline must only leave it the tail wait's remainder.
    observed_remaining = []
    real_acquire = execution._acquire_pause_lock

    async def recording_acquire(lock, deadline):
        observed_remaining.append(
            (lock, deadline - asyncio.get_running_loop().time()),
        )
        await real_acquire(lock, deadline)

    monkeypatch.setattr(execution, "_acquire_pause_lock", recording_acquire)

    await tail_lock.acquire()
    await turn_lock.acquire()

    async def release_tail_after_part_of_the_deadline():
        await asyncio.sleep(0.35)
        tail_lock.release()

    releaser = asyncio.create_task(release_tail_after_part_of_the_deadline())
    started = time.monotonic()
    try:
        response = await run_resume.pause_analysis(state.id, _request(state))
    finally:
        elapsed = time.monotonic() - started
        await asyncio.gather(releaser, return_exceptions=True)
        if turn_lock.locked():
            turn_lock.release()
        if tail_lock.locked():
            tail_lock.release()

    assert elapsed >= 0.5
    assert len(observed_remaining) == 2
    assert observed_remaining[0][0] is tail_lock
    assert observed_remaining[1][0] is turn_lock
    first_remaining = observed_remaining[0][1]
    second_remaining = observed_remaining[1][1]
    assert first_remaining > 0.45
    # At least the 0.35s spent on the tail lock is gone from the turn budget.
    assert second_remaining < first_remaining - 0.2
    assert second_remaining < 0.4
    assert response.success is False
    assert response.data["reason"] == PAUSE_REASON_NOT_ACQUIRED
    assert state.status == TaskStatus.WAITING_INPUT
    assert state.budget_usage.parked_reasons == {}
    save.assert_not_awaited()
    await _assert_session_lock_released(state)


@pytest.mark.asyncio
async def test_kernel_save_failure_pauses_and_reports_runtime_not_persisted(
    monkeypatch, tmp_path,
):
    state = _pause_state("r2-pause-kernel")
    workflow = _workflow(state)

    async def failing_save():
        raise OSError("kernel dump failed")

    notebook_save = MagicMock()
    workflow.sandbox = _sandbox(
        save_session=failing_save, persistence_status="failed",
    )
    workflow.sandbox.notebook_state.save = notebook_save
    persisted = tmp_path / "session.json"

    async def save(session_id, saved_state, *, force=False):
        assert force
        persisted.write_text(saved_state.model_dump_json())
        return True

    run_resume = _bind_pause_route(monkeypatch, state, workflow, save)
    response = await run_resume.pause_analysis(state.id, _request(state))

    assert response.success is True
    assert response.data["reason"] == PAUSE_REASON_RUNTIME_NOT_PERSISTED
    assert response.data["status"] == TaskStatus.PAUSED.value
    assert response.data["warning"]
    assert state.status == TaskStatus.PAUSED
    reloaded = AnalysisState.model_validate_json(persisted.read_bytes())
    assert reloaded.status == TaskStatus.PAUSED
    assert reloaded.to_api_dict(include_messages=False)["pause_warning"] == "runtime_not_persisted"
    assert response.data["state_version"] == reloaded.state_version > 0
    duplicate = await run_resume.pause_analysis(state.id, _request(state))
    assert duplicate.data == response.data
    # The notebook is saved independently of the failed kernel dump.
    notebook_save.assert_called_once()
    await _assert_session_lock_released(state)


@pytest.mark.asyncio
async def test_state_save_failure_rolls_back_pause_and_budget_park(monkeypatch):
    state = _pause_state("r2-pause-disk")
    workflow = _workflow(state)
    wait_started = datetime(2026, 11, 24, tzinfo=timezone.utc)
    state.waiting_input_started_at = wait_started
    workflow.signal_continue()

    async def save_session():
        return True

    workflow.sandbox = _sandbox(save_session=save_session)
    before_deadline = gate_presentation_deadline(state, "round_acceptance")
    before_remaining = gate_presentation_remaining(state, "round_acceptance")

    async def failing_state_save(session_id, saved_state, *, force=False):
        raise OSError("disk full")

    run_resume = _bind_pause_route(
        monkeypatch, state, workflow, failing_state_save,
    )
    with pytest.raises(HTTPException) as raised:
        await run_resume.pause_analysis(state.id, _request(state))

    error = raised.value
    assert error.status_code == 500
    assert state.waiting_input_started_at == wait_started
    assert workflow._continue_event.is_set()
    assert error.detail["reason"] == PAUSE_REASON_STATE_SAVE_FAILED
    assert error.detail["code"] == PAUSE_REASON_STATE_SAVE_FAILED

    assert state.status == TaskStatus.WAITING_INPUT
    assert state.pre_pause_status is None
    assert gate_presentation_deadline(state, "round_acceptance") == before_deadline
    assert before_deadline is not None
    after_remaining = gate_presentation_remaining(state, "round_acceptance")
    assert before_remaining is not None and after_remaining is not None
    assert after_remaining > 0
    # The run clock stopped while pause() owned the session; a refused save
    # must release that park or a RUNNING session silently stops accruing.
    assert state.budget_usage.parked_reasons == {}
    assert workflow._pause_landing is False
    assert workflow._pause_event.is_set()
    assert pause_in_progress(workflow, state) is False
    await _assert_session_lock_released(state)
