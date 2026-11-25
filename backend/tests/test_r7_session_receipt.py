"""Only an actual disk write acknowledges a session checkpoint."""
import pytest
from backend.config import ensure_session_dirs
from backend.models.schemas import AnalysisState, TaskStatus
from backend.services import session_store


@pytest.mark.asyncio
async def test_receipt_distinguishes_commit_throttle_and_failure(monkeypatch):
    state = AnalysisState(user_id="owner", status=TaskStatus.RUNNING, name="first")
    ensure_session_dirs(state.id)
    assert await session_store.async_save_session(state.id, state, force=True) is True
    state.name = "second"
    assert await session_store.async_save_session(state.id, state) is False
    assert session_store.load_session_from_disk(state.id).name == "first"
    assert await session_store.async_save_session(state.id, state, force=True) is True
    assert session_store.load_session_from_disk(state.id).name == "second"

    session_store.last_save_times.pop(state.id, None)
    state.name = "third"
    def fail(*args, **kwargs):
        raise OSError("write refused")
    with monkeypatch.context() as m:
        m.setattr(session_store, "_externalize_and_write", fail)
        with pytest.raises(OSError, match="write refused"):
            await session_store.async_save_session(state.id, state)
    assert session_store.load_session_from_disk(state.id).name == "second"
    assert await session_store.async_save_session(state.id, state) is True
    assert session_store.load_session_from_disk(state.id).name == "third"


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt", [None, False])
async def test_resume_requires_positive_ack_before_releasing_pause(monkeypatch, receipt):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from fastapi import HTTPException
    from backend.routes.lifecycle_parts import run_resume

    state = AnalysisState(user_id="owner", status=TaskStatus.PAUSED, pre_pause_status=TaskStatus.WAITING_INPUT)
    wake = asyncio.Event()
    workflow = SimpleNamespace(_pause_event=wake, signal_resume=wake.set)
    monkeypatch.setattr(run_resume, "bindings", SimpleNamespace(async_save_session=AsyncMock(return_value=receipt)))
    with pytest.raises(HTTPException):
        await run_resume._commit_pause_exit(state.id, state, TaskStatus.WAITING_INPUT, workflow)
    assert state.status == TaskStatus.PAUSED and state.pre_pause_status == TaskStatus.WAITING_INPUT
    assert not wake.is_set()


@pytest.mark.asyncio
async def test_refused_headless_save_preserves_the_published_state(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    import backend.workflow as workflow_module
    from backend.services import workflow_runner

    state = AnalysisState(user_id="owner", name="published")
    owner_registry = {}
    monkeypatch.setitem(workflow_runner.sessions, state.id, state)
    monkeypatch.setattr(workflow_runner, "resolve_config_for_user", AsyncMock(return_value=object()))
    monkeypatch.setattr(workflow_module, "SingleCellAnalysisWorkflow", lambda **parts: SimpleNamespace(**parts))
    monkeypatch.setattr(workflow_runner, "_async_save_session_under_lifecycle", AsyncMock(return_value=False))
    workflow, _ = await workflow_runner._build_workflow_for_session(state.id, owner_registry=owner_registry)
    owner_registry[state.id] = workflow
    modified = state.model_copy(update={"name": "uncommitted"})
    assert await workflow.state_callback(modified, force=True) is False
    assert workflow_runner.sessions[state.id] is state
