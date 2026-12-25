"""Throttled saves must never lose the newest state (D10/D8)."""
import asyncio
import logging
import time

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
    assert session_store._saver_for(sid).task is None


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
    assert session_store._saver_for(sid).task is None
    assert session_store._saver_for(sid).pending_state is None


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
    assert session_store._saver_for(sid).pending_state is None
    assert session_store._saver_for(sid).task is None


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
        session_store._saver_for(sid).pending_state = latest
    finally:
        lock.release()

    task = session_store._saver_for(sid).task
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
        session_store._saver_for(sid).pending_state = latest
    finally:
        lock.release()
    await asyncio.wait_for(flushing, 2)

    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None
    assert loaded.name == "latest"


@pytest.mark.asyncio
async def test_entering_forced_status_saves_immediately_then_throttles(monkeypatch):
    sid = "throttle-forced-entry"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 5.0)
    state = _make_state(sid, "running")
    state.status = TaskStatus.RUNNING
    await session_store.async_save_session(sid, state, force=True)

    state.name = "waiting"
    state.status = TaskStatus.WAITING_INPUT
    await session_store.async_save_session(sid, state)
    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "waiting"

    state.name = "later"
    await session_store.async_save_session(sid, state)
    still = session_store.load_session_from_disk(sid)
    assert still is not None and still.name == "waiting"

    await session_store.flush_trailing_saves()
    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "later"


@pytest.mark.asyncio
async def test_forced_status_change_within_forced_set_saves_immediately(monkeypatch):
    sid = "throttle-forced-transition"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 5.0)
    state = _make_state(sid, "running")
    state.status = TaskStatus.RUNNING
    await session_store.async_save_session(sid, state, force=True)
    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "running"

    state.name = "generating"
    state.status = TaskStatus.GENERATING_REPORT
    await session_store.async_save_session(sid, state)
    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "generating"

    state.name = "completed"
    state.status = TaskStatus.COMPLETED
    await session_store.async_save_session(sid, state)
    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "completed"


@pytest.mark.asyncio
async def test_reentering_gate_after_throttled_running_saves_immediately(monkeypatch):
    sid = "throttle-reenter-gate"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 5.0)
    state = _make_state(sid, "waiting-1")
    state.status = TaskStatus.WAITING_INPUT
    await session_store.async_save_session(sid, state)
    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "waiting-1"

    state.name = "running"
    state.status = TaskStatus.RUNNING
    await session_store.async_save_session(sid, state)
    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "waiting-1"

    state.name = "waiting-2"
    state.status = TaskStatus.WAITING_INPUT
    await session_store.async_save_session(sid, state)
    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "waiting-2"


@pytest.mark.asyncio
async def test_failed_forced_write_retries_force(monkeypatch):
    sid = "throttle-force-retry"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 5.0)
    real_run = session_store.run_in_owned_thread
    attempts = {"count": 0}

    async def flaky_run(fn, _sid, *args, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("disk busy")
        return await real_run(fn, _sid, *args, **kwargs)

    monkeypatch.setattr(session_store, "run_in_owned_thread", flaky_run)
    state = _make_state(sid, "waiting")
    state.status = TaskStatus.WAITING_INPUT

    with pytest.raises(RuntimeError, match="disk busy"):
        await session_store.async_save_session(sid, state)

    state.name = "waiting-retry"
    await session_store.async_save_session(sid, state)
    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "waiting-retry"


@pytest.mark.asyncio
async def test_failed_state_dump_retries_force(monkeypatch):
    sid = "throttle-dump-retry"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 5.0)
    real_dump = session_store._durable_state_dump
    attempts = {"count": 0}

    def flaky_dump(state, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("dump failed")
        return real_dump(state, **kwargs)

    monkeypatch.setattr(session_store, "_durable_state_dump", flaky_dump)
    state = _make_state(sid, "waiting")
    state.status = TaskStatus.WAITING_INPUT

    with pytest.raises(RuntimeError, match="dump failed"):
        await session_store.async_save_session(sid, state)

    state.name = "waiting-retry"
    await session_store.async_save_session(sid, state)
    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "waiting-retry"


@pytest.mark.asyncio
async def test_throttled_saves_merge_latest_state(monkeypatch):
    sid = "throttle-merge-latest"
    ensure_session_dirs(sid)
    monkeypatch.setattr(session_store, "_MIN_SAVE_INTERVAL", 5.0)
    initial = _make_state(sid, "initial")
    initial.status = TaskStatus.RUNNING
    await session_store.async_save_session(sid, initial, force=True)
    old = _make_state(sid, "old")
    old.status = TaskStatus.RUNNING
    await session_store.async_save_session(sid, old)
    latest = _make_state(sid, "latest")
    latest.status = TaskStatus.RUNNING
    await session_store.async_save_session(sid, latest)

    await session_store.flush_trailing_saves()

    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "latest"


@pytest.mark.asyncio
async def test_flush_trailing_saves_runs_sessions_concurrently(monkeypatch):
    a, b = "throttle-flush-concurrent-a", "throttle-flush-concurrent-b"
    for sid in (a, b):
        ensure_session_dirs(sid)
        last_save_times[sid] = time.monotonic()
    a_started, b_finished, release = (
        asyncio.Event(), asyncio.Event(), asyncio.Event()
    )
    real_run = session_store.run_in_owned_thread

    async def fake_run(fn, sid, *args, **kwargs):
        if sid == a:
            a_started.set()
            await release.wait()
        result = await real_run(fn, sid, *args, **kwargs)
        if sid == b:
            b_finished.set()
        return result

    monkeypatch.setattr(session_store, "run_in_owned_thread", fake_run)
    session_store._schedule_trailing_save(a, _make_state(a, "a-after"), 30.0)
    session_store._schedule_trailing_save(b, _make_state(b, "b-after"), 30.0)

    flushing = asyncio.create_task(session_store.flush_trailing_saves())
    try:
        await asyncio.wait_for(b_finished.wait(), 0.5)
        assert a_started.is_set()
    finally:
        release.set()
        await asyncio.wait_for(flushing, 2)

    for sid, name in ((a, "a-after"), (b, "b-after")):
        loaded = session_store.load_session_from_disk(sid)
        assert loaded is not None and loaded.name == name


@pytest.mark.asyncio
async def test_shutdown_flush_refills_pending_state_after_failure(
    monkeypatch, caplog
):
    sid = "throttle-flush-failure-refill"
    ensure_session_dirs(sid)
    last_save_times[sid] = time.monotonic()
    real_run = session_store.run_in_owned_thread

    async def failing_run(fn, _sid, *args, **kwargs):
        raise RuntimeError("disk busy")

    monkeypatch.setattr(session_store, "run_in_owned_thread", failing_run)
    session_store._schedule_trailing_save(sid, _make_state(sid, "after"), 30.0)

    with caplog.at_level(logging.WARNING):
        await session_store.flush_trailing_saves()
    assert "Shutdown flush failed for" in caplog.text

    monkeypatch.setattr(session_store, "run_in_owned_thread", real_run)
    await session_store.flush_trailing_saves()

    loaded = session_store.load_session_from_disk(sid)
    assert loaded is not None and loaded.name == "after"


@pytest.mark.asyncio
async def test_flush_after_discard_does_not_recreate_saver():
    """Deleting a session while its flush is in flight must not revive the saver."""
    sid = "throttle-flush-after-discard"
    ensure_session_dirs(sid)
    last_save_times[sid] = time.monotonic()
    session_store._saver_for(sid).pending_state = _make_state(sid, "pending")

    flushing = asyncio.create_task(
        session_store._flush_pending_save(
            sid, failure_message="Flush failed for %s",
        )
    )
    session_store.discard_session_saver(sid)
    last_save_times.pop(sid, None)
    await flushing

    assert sid not in session_store._SESSION_SAVERS
