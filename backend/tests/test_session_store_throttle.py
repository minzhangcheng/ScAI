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


@pytest.mark.asyncio
async def test_forced_save_clears_stale_pending_trailing_save(monkeypatch):
    """A newer durable write must invalidate an older pending trailing save."""
    sid = "throttle-forced-replacement"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 5.0)
    state = _make_state(sid, "first")
    state.status = TaskStatus.RUNNING

    await session_store.async_save_session(sid, state, force=True)
    state.name = "pending-old"
    await session_store.async_save_session(sid, state)
    replacement = state.model_copy(deep=True)
    replacement.name = "replacement"
    await session_store.async_save_session(sid, replacement, force=True)

    await session_store.flush_trailing_saves()

    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None
    assert loaded.name == "replacement"
    assert sid not in session_store._TRAILING_SAVE_STATES
    assert sid not in session_store._TRAILING_SAVE_TASKS


@pytest.mark.asyncio
async def test_trailing_flush_reads_pending_state_after_waiting_for_lock(monkeypatch):
    """A throttled save refreshed while the flush waits must not be lost."""
    from backend.services.session_lifecycle import get_lifecycle_lock

    sid = "throttle-trailing-lock-refresh"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 5.0)
    initial = _make_state(sid, "initial")
    initial.status = TaskStatus.RUNNING
    await session_store.async_save_session(sid, initial, force=True)

    lock = get_lifecycle_lock(sid)
    await lock.acquire()
    try:
        old = _make_state(sid, "old")
        old.status = TaskStatus.RUNNING
        session_store._schedule_trailing_save(sid, old, 0.0)
        await asyncio.sleep(0.05)
        latest = _make_state(sid, "latest")
        latest.status = TaskStatus.RUNNING
        session_store._TRAILING_SAVE_STATES[sid] = latest
    finally:
        lock.release()

    task = session_store._TRAILING_SAVE_TASKS.get(sid)
    if task is not None:
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2)
    await session_store.flush_trailing_saves()

    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None
    assert loaded.name == "latest"


@pytest.mark.asyncio
async def test_shutdown_flush_reads_pending_state_after_waiting_for_lock(monkeypatch):
    """Shutdown flush must not write a snapshot of pending state taken earlier."""
    from backend.services.session_lifecycle import get_lifecycle_lock

    sid = "throttle-shutdown-lock-refresh"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 5.0)
    initial = _make_state(sid, "initial")
    initial.status = TaskStatus.RUNNING
    await session_store.async_save_session(sid, initial, force=True)

    old = _make_state(sid, "old")
    old.status = TaskStatus.RUNNING
    session_store._schedule_trailing_save(sid, old, 0.0)
    lock = get_lifecycle_lock(sid)
    await lock.acquire()
    try:
        flushing = asyncio.create_task(session_store.flush_trailing_saves())
        await asyncio.sleep(0.05)
        latest = _make_state(sid, "latest")
        latest.status = TaskStatus.RUNNING
        session_store._TRAILING_SAVE_STATES[sid] = latest
    finally:
        lock.release()
    await asyncio.wait_for(flushing, 2)

    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None
    assert loaded.name == "latest"
