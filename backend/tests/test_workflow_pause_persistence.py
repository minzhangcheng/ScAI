"""Pause must persist PAUSED before its runtime save finishes (D8)."""
import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.models.schemas import AnalysisState, TaskStatus
from backend.utils.sandbox_parts import runtime_save
from backend.workflow.core import SingleCellAnalysisWorkflow
from backend.workflow.core_parts import execution


def _make_state(sid: str) -> AnalysisState:
    return AnalysisState(
        id=sid,
        name="Test Pause Persistence",
        user_id="user-1",
        initial_instruction="test",
        status=TaskStatus.RUNNING,
    )


def _make_workflow(state, sandbox, state_callback=None):
    workflow = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    workflow.session_id = state.id
    pause_event = asyncio.Event()
    pause_event.set()
    workflow._pause_event = pause_event
    workflow._continue_event = asyncio.Event()
    workflow._annotation_event = asyncio.Event()
    workflow._plan_review_event = asyncio.Event()
    workflow._species_event = asyncio.Event()
    workflow._species_user_response = None
    workflow.bioinformatics_agent = None
    workflow.sandbox = sandbox
    workflow.compiled_graph = SimpleNamespace(
        aget_state=AsyncMock(return_value=SimpleNamespace(values={}))
    )
    if state_callback is not None:
        workflow.state_callback = state_callback
    return workflow


def _pause_background_task(sid: str):
    return next(
        (
            task
            for task in asyncio.all_tasks()
            if task.get_name() == f"pause-runtime-save:{sid}"
        ),
        None,
    )


def _hanging_sandbox(never: asyncio.Event):
    async def hanging_save():
        await never.wait()
        return True

    return SimpleNamespace(
        save_session=hanging_save,
        sync_runtime_persistence_state=lambda analysis_state: {"status": "committed"},
        notebook_state=SimpleNamespace(save=MagicMock()),
    )


async def _cancel_pause_task(workflow):
    task = _pause_background_task(workflow.session_id)
    if task is not None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_pause_persists_paused_before_runtime_save_finishes(monkeypatch):
    sid = "pause-persists-before-runtime-save"
    state = _make_state(sid)
    never = asyncio.Event()
    sandbox = _hanging_sandbox(never)
    calls = []

    async def record_status(analysis_state, **kwargs):
        calls.append((analysis_state.status, dict(kwargs)))

    workflow = _make_workflow(state, sandbox, AsyncMock(side_effect=record_status))
    monkeypatch.setattr(execution, "PAUSE_RUNTIME_SAVE_WAIT_SECONDS", 0.1)

    result = await asyncio.wait_for(
        workflow.pause(sid, analysis_state=state), 2
    )

    try:
        assert result["runtime_save"] == "pending"
        assert state.status is TaskStatus.PAUSED
        assert any(
            status is TaskStatus.PAUSED and kwargs.get("force") is True
            for status, kwargs in calls
        ), calls
        assert _pause_background_task(sid) is not None
        assert not hasattr(workflow, "_pause_runtime_save_task")
    finally:
        await _cancel_pause_task(workflow)


@pytest.mark.asyncio
async def test_pause_runtime_save_within_wait_reports_completed(monkeypatch):
    sid = "pause-runtime-save-completes"
    state = _make_state(sid)
    sandbox = SimpleNamespace(
        save_session=AsyncMock(return_value=True),
        sync_runtime_persistence_state=lambda analysis_state: {"status": "committed"},
        notebook_state=SimpleNamespace(save=MagicMock()),
    )
    callback = AsyncMock()
    workflow = _make_workflow(state, sandbox, callback)
    monkeypatch.setattr(execution, "PAUSE_RUNTIME_SAVE_WAIT_SECONDS", 5.0)

    result = await asyncio.wait_for(
        workflow.pause(sid, analysis_state=state), 2
    )
    for _ in range(20):
        await asyncio.sleep(0)

    assert result["runtime_save"] == "completed"
    assert _pause_background_task(sid) is None
    assert not hasattr(workflow, "_pause_runtime_save_task")
    assert callback.await_count == 1


@pytest.mark.asyncio
async def test_cancelled_pause_keeps_background_save_tracked(monkeypatch):
    sid = "pause-cancelled-keeps-background-save"
    state = _make_state(sid)
    never = asyncio.Event()
    sandbox = _hanging_sandbox(never)
    calls = []

    async def record_status(analysis_state, **kwargs):
        calls.append((analysis_state.status, dict(kwargs)))

    workflow = _make_workflow(state, sandbox, AsyncMock(side_effect=record_status))
    monkeypatch.setattr(execution, "PAUSE_RUNTIME_SAVE_WAIT_SECONDS", 5.0)

    pause_task = asyncio.create_task(workflow.pause(sid, analysis_state=state))
    try:
        await asyncio.sleep(0.05)
        pause_task.cancel()
        await asyncio.gather(pause_task, return_exceptions=True)

        background = _pause_background_task(sid)
        assert background is not None
        assert not background.done()
        calls_before_completion = len(calls)

        never.set()
        await asyncio.wait_for(
            asyncio.gather(background, return_exceptions=True), 2
        )
        for _ in range(10):
            await asyncio.sleep(0)

        assert len(calls) > calls_before_completion
        status, kwargs = calls[-1]
        assert status is TaskStatus.PAUSED
        assert kwargs.get("force") is True
        assert _pause_background_task(sid) is None
    finally:
        if not pause_task.done():
            pause_task.cancel()
            await asyncio.gather(pause_task, return_exceptions=True)
        await _cancel_pause_task(workflow)


@pytest.mark.asyncio
async def test_resume_while_pause_runtime_save_pending_does_not_deadlock(monkeypatch):
    sid = "pause-resume-while-runtime-save-pending"
    state = _make_state(sid)
    never = asyncio.Event()
    sandbox = _hanging_sandbox(never)
    workflow = _make_workflow(state, sandbox, AsyncMock())
    monkeypatch.setattr(execution, "PAUSE_RUNTIME_SAVE_WAIT_SECONDS", 0.1)

    result = await asyncio.wait_for(
        workflow.pause(sid, analysis_state=state), 2
    )
    try:
        assert result["runtime_save"] == "pending"
        workflow.signal_resume()
        resumed = await asyncio.wait_for(
            workflow.resume(sid, analysis_state=state), 2
        )
        assert workflow._pause_event.is_set()
        assert resumed is not None
        assert _pause_background_task(sid) is not None
    finally:
        await _cancel_pause_task(workflow)


def test_record_save_phase_tracks_current_phase_and_logs(caplog):
    sandbox = SimpleNamespace(session_id="phase-session")
    recorder = runtime_save.SavePhaseRecorder(sandbox)
    with caplog.at_level(
        logging.INFO, logger="backend.utils.sandbox_parts.runtime_save"
    ):
        recorder.enter_phase("digest")
        recorder.enter_phase("commit")
    assert sandbox._save_phase == "commit"
    assert isinstance(sandbox._save_phase_started, float)
    assert "[phase-session] Runtime save phase digest started" in caplog.text
    assert "[phase-session] Runtime save phase digest finished" in caplog.text
    assert "[phase-session] Runtime save phase commit started" in caplog.text


@pytest.mark.asyncio
async def test_failed_pause_runtime_save_is_reported_once(monkeypatch, caplog):
    sid = "pause-runtime-save-failure"
    state = _make_state(sid)
    sandbox = SimpleNamespace(
        save_session=AsyncMock(return_value=True),
        sync_runtime_persistence_state=lambda analysis_state: {
            "status": "committed"
        },
        notebook_state=SimpleNamespace(save=MagicMock()),
    )

    async def explode(workflow, analysis_state):
        raise RuntimeError("runtime save exploded")

    monkeypatch.setattr(execution, "_pause_runtime_save", explode)
    monkeypatch.setattr(execution, "PAUSE_RUNTIME_SAVE_WAIT_SECONDS", 5.0)
    callback = AsyncMock()
    workflow = _make_workflow(state, sandbox, callback)

    with caplog.at_level(logging.WARNING):
        result = await asyncio.wait_for(
            workflow.pause(sid, analysis_state=state), 2
        )
    for _ in range(10):
        await asyncio.sleep(0)

    assert result["runtime_save"] == "failed"
    assert "Background pause runtime save failed" in caplog.text
    assert "Pause runtime save raised" not in caplog.text
    assert _pause_background_task(sid) is None
    assert callback.await_count == 1


@pytest.mark.asyncio
async def test_pending_pause_runtime_save_persists_latest_state_when_finished(
    monkeypatch,
):
    """The background save's completion callback must write the current state."""
    from backend.config import ensure_session_dirs
    from backend.services import session_store

    sid = "pause-runtime-save-finishes-latest"
    ensure_session_dirs(sid)
    state = _make_state(sid)
    never = asyncio.Event()
    sandbox = _hanging_sandbox(never)

    async def persist(analysis_state, **kwargs):
        await session_store.async_save_session(
            sid, analysis_state, force=kwargs.get("force", False)
        )

    callback = AsyncMock(side_effect=persist)
    workflow = _make_workflow(state, sandbox, callback)
    monkeypatch.setattr(execution, "PAUSE_RUNTIME_SAVE_WAIT_SECONDS", 0.1)

    result = await asyncio.wait_for(workflow.pause(sid, analysis_state=state), 2)
    try:
        assert result["runtime_save"] == "pending"
        paused = session_store.load_session_from_disk(sid)
        assert paused is not None
        assert paused.status is TaskStatus.PAUSED

        background = _pause_background_task(sid)
        assert background is not None
        state.name = "Latest after runtime save"
        never.set()
        await asyncio.wait_for(
            asyncio.gather(background, return_exceptions=True), 2
        )
        for _ in range(200):
            loaded = session_store.load_session_from_disk(sid)
            if loaded is not None and loaded.name == "Latest after runtime save":
                break
            await asyncio.sleep(0.01)
        assert loaded is not None
        assert loaded.name == "Latest after runtime save"
        assert loaded.status is TaskStatus.PAUSED
        assert callback.await_count == 2
    finally:
        await _cancel_pause_task(workflow)
