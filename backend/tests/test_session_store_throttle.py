"""Throttled saves must never lose the newest state (D10/D8)."""
import asyncio

import pytest
import pytest_asyncio

from backend.config import ensure_session_dirs
from backend.models.schemas import AnalysisState, TaskStatus
from backend.services import session_store
from backend.state import last_save_times


def _make_state(session_id: str, name: str = "before") -> AnalysisState:
    return AnalysisState(id=session_id, user_id="u-1", name=name)


@pytest_asyncio.fixture(autouse=True)
async def _flush_pending_trailing_saves():
    yield
    await session_store.flush_trailing_saves()


@pytest.mark.parametrize(
    "status",
    [s for s in TaskStatus if s.value.startswith("waiting_")]
    + [TaskStatus.PAUSED, TaskStatus.STOPPED, TaskStatus.COMPLETED, TaskStatus.FAILED],
)
def test_force_save_covers_every_gate_and_terminal_status(status):
    assert status in session_store._FORCE_SAVE_STATUSES


@pytest.mark.asyncio
async def test_throttled_save_is_flushed_after_interval(monkeypatch):
    sid = "throttle-trailing-flush"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 0.05)
    state = _make_state(sid)
    state.status = TaskStatus.RUNNING

    await session_store.async_save_session(sid, state)
    state.name = "after"
    await session_store.async_save_session(sid, state)

    await asyncio.sleep(0.3)

    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None
    assert loaded.name == "after"


@pytest.mark.asyncio
async def test_trailing_save_skipped_after_session_deleted(monkeypatch):
    sid = "throttle-trailing-deleted"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 0.05)
    state = _make_state(sid)
    state.status = TaskStatus.RUNNING

    await session_store.async_save_session(sid, state)
    state.name = "after"
    await session_store.async_save_session(sid, state)
    last_save_times.pop(sid, None)

    await asyncio.sleep(0.3)

    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None
    assert loaded.name == "before"
    assert sid not in session_store._TRAILING_SAVE_TASKS


@pytest.mark.asyncio
async def test_flush_trailing_saves_writes_pending_state_on_shutdown(monkeypatch):
    sid = "throttle-shutdown-flush"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 5.0)
    state = _make_state(sid)
    state.status = TaskStatus.RUNNING

    await session_store.async_save_session(sid, state)
    state.name = "after"
    await session_store.async_save_session(sid, state)

    await session_store.flush_trailing_saves()

    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None
    assert loaded.name == "after"
    assert session_store._TRAILING_SAVE_TASKS == {}
