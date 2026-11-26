import asyncio

import pytest

from backend.models.api_requests import StopAnalysisRequest
from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes import lifecycle
from backend.services import session_store
from backend.services.report import paths
from backend.services.report.output_generation import (
    CURRENT_GENERATION_POINTER,
    ReportGenerationTransaction,
    report_publication_owner,
    commit_session_report,
)
from backend.services.restart_intent import active_restart_intent, arm_restart_intent, begin_report_generation
from backend.state import sessions
from backend.tests.test_report_generation_transaction import _fill_generation
from backend.tests.test_round3_batch_serialization import session_disk  # noqa: F401
from backend.tests.test_t3_handoff import _bind_lifecycle
from backend.tests.test_t6_route_receipts_cold_report import _integration_state, _request


@pytest.mark.asyncio
@pytest.mark.parametrize("publish_first", [False, True])
@pytest.mark.parametrize("source", ["cold", "partial_report_approval", "generate_final_report"])
async def test_stop_and_report_publication_order(monkeypatch, session_disk, publish_first, source):
    disk, _ = session_disk
    state, _ = _integration_state("cold-report-stop-order")
    state.status = TaskStatus.GENERATING_REPORT
    if source == "cold":
        await arm_restart_intent(state, "cold_report", decision_id="accepted-finalize")
    begin_report_generation(state, source=source)
    state.final_report_requested = True
    monkeypatch.setitem(sessions, state.id, state)
    assert await session_store.async_save_session(state.id, state, force=True)
    _bind_lifecycle(monkeypatch, state)
    root = disk.parent / "report"
    monkeypatch.setattr(paths, "get_session_reports", lambda _: root)
    transaction = ReportGenerationTransaction(root)
    report = _fill_generation(transaction, "stop-order")
    owner = report_publication_owner(state)
    assert owner
    if publish_first:
        await commit_session_report(transaction, report, state.id, owner)

    response = await lifecycle.stop_analysis(state.id, _request(state), StopAnalysisRequest(action="immediate"))
    assert response.success
    saved = AnalysisState.model_validate_json(disk.read_bytes())
    assert active_restart_intent(saved) is None
    assert not saved.final_report_requested
    assert saved.status == (TaskStatus.COMPLETED if publish_first else TaskStatus.PAUSED)
    assert saved.report_generation["status"] == ("completed" if publish_first else "cancelled")
    if not publish_first:
        with pytest.raises(asyncio.CancelledError):
            await commit_session_report(transaction, report, state.id, owner)
        transaction.abort()
    assert (root / CURRENT_GENERATION_POINTER).exists() == publish_first


@pytest.mark.asyncio
@pytest.mark.parametrize("summarize", [False, True])
async def test_stop_during_cold_dispatch(monkeypatch, session_disk, summarize):
    from backend.models.schema_parts.round_loop import PendingDispatchIntent
    from backend.services.restart_intent import connection_start_action

    disk, writes = session_disk
    st, _ = _integration_state("stopping-cold-dispatch")
    pending = PendingDispatchIntent(dispatch_id="dispatch-one", plan_id="plan",
                                    plan_version="v1", stage="full", budget_scope="r1:full")
    st.round_loop.pending_text_revision_dispatch = pending
    original = await arm_restart_intent(st, "cold_plan_decision", target_node="bioinformatics_analysis",
                                        dispatch_intent_id=pending.dispatch_id)
    monkeypatch.setitem(sessions, st.id, st)
    _bind_lifecycle(monkeypatch, st)
    stop = StopAnalysisRequest(action="summarize" if summarize else "immediate")
    assert (await lifecycle.stop_analysis(st.id, _request(st), stop)).success
    assert original.revoked_at
    saved = AnalysisState.model_validate_json(disk.read_bytes())
    assert saved.round_loop.pending_text_revision_dispatch is None
    assert saved.stop_decisions[-1]["intent_id"] == original.id
    assert connection_start_action(saved) == ("report_only" if summarize else "hold")
    if summarize:
        assert active_restart_intent(saved).kind == "cold_report"
    else:
        count = len(writes)
        assert (await lifecycle.stop_analysis(st.id, _request(st), stop)).success
        assert len(writes) == count


@pytest.mark.asyncio
async def test_refused_stop_keeps_cold_report_and_its_task(monkeypatch, session_disk):
    from unittest.mock import AsyncMock
    from backend.services.workflow_runner import _report_tasks

    disk, _ = session_disk
    st, _ = _integration_state("stop-rollback")
    await arm_restart_intent(st, "cold_report", decision_id="original")
    begin_report_generation(st)
    monkeypatch.setitem(sessions, st.id, st)
    assert await session_store.async_save_session(st.id, st, force=True)
    before = disk.read_bytes()
    _bind_lifecycle(monkeypatch, st)
    monkeypatch.setattr(lifecycle, "async_save_session", AsyncMock(return_value=False))
    task = asyncio.create_task(asyncio.Event().wait())
    monkeypatch.setitem(_report_tasks, st.id, task)
    try:
        with pytest.raises(RuntimeError, match="persist"):
            await lifecycle.stop_analysis(st.id, _request(st), StopAnalysisRequest(action="immediate"))
        assert active_restart_intent(st).decision_id == "original"
        assert disk.read_bytes() == before
        assert not task.cancelling()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["pi_inference", "gene_validation"])
async def test_species_summary_survives_lost_wakeup(monkeypatch, session_disk, source):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from backend.services.restart_intent import connection_start_action

    disk, _ = session_disk
    st, _ = _integration_state("stop-species")
    st.status = TaskStatus.WAITING_SPECIES_INPUT
    st.species_input_info = {"prompt_id": "p", "source": source, "round": st.current_round}
    monkeypatch.setitem(sessions, st.id, st)
    _bind_lifecycle(monkeypatch, st)
    signal = Mock(side_effect=RuntimeError("lost wakeup"))
    monkeypatch.setitem(lifecycle.workflows, st.id, SimpleNamespace(signal_species_input=signal))
    assert (await lifecycle.stop_analysis(st.id, _request(st), StopAnalysisRequest(action="summarize"))).success
    signal.assert_called_once_with("", action="skip", prompt_id="p", client_request_id="stop_and_summarize:p")
    saved = AnalysisState.model_validate_json(disk.read_bytes())
    assert saved.species_input_info["answer_action"] == "skip"
    assert saved.round_loop.user_summary_requested
    assert connection_start_action(saved) == "report_only"

@pytest.mark.asyncio
async def test_explicit_new_start_after_cancelled_report_uses_new_generation(monkeypatch, session_disk):
    from backend.services.restart_intent import report_generation_is_stopped

    disk, _ = session_disk
    st, _ = _integration_state("new-start-after-stop")
    await arm_restart_intent(st, "cold_report", decision_id="old-report")
    begin_report_generation(st)
    monkeypatch.setitem(sessions, st.id, st)
    _bind_lifecycle(monkeypatch, st)
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as conflict:
        await lifecycle.run_analysis(st.id, _request(st))
    assert conflict.value.status_code == 409
    assert (await lifecycle.stop_analysis(st.id, _request(st), StopAnalysisRequest(action="immediate"))).success
    assert report_generation_is_stopped(st)
    monkeypatch.setattr(lifecycle, "assert_recovery_clear", lambda *_a, **_kw: None)
    assert (await lifecycle.run_analysis(st.id, _request(st))).success
    saved = AnalysisState.model_validate_json(disk.read_bytes())
    assert saved.restore_start_intent == "explicit_start"
    assert not report_generation_is_stopped(saved)
    generation, created = begin_report_generation(saved)
    assert created and generation["id"] != "old-report"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["cold", "ordinary", "partial", "unregistered", "stranded"])
async def test_resume_after_stopped_report_publishes_fresh_generation(monkeypatch, session_disk, kind):
    from backend.models.api_requests import ResumeRequest
    from backend.services import workflow_runner
    from backend.services.restart_intent import connection_start_action
    from backend.tests.test_t6_route_receipts_cold_report import _bind_report_runner, _drain_report_task
    from fastapi import HTTPException

    disk, _ = session_disk
    state, _ = _integration_state("resume-report")
    state.status = TaskStatus.GENERATING_REPORT
    if kind == "cold":
        await arm_restart_intent(state, "cold_report", decision_id="old-generation")
    if kind == "partial":
        state.allow_partial_report = True
    if kind != "unregistered":
        begin_report_generation(state, source="partial_report_approval" if kind == "partial" else "generate_final_report")
    monkeypatch.setitem(sessions, state.id, state)
    _bind_lifecycle(monkeypatch, state)
    await lifecycle.stop_analysis(state.id, _request(state), StopAnalysisRequest(action="immediate"))
    stopped = AnalysisState.model_validate_json(disk.read_bytes())
    old_id = stopped.report_generation_id
    assert old_id and stopped.report_generation["status"] == "cancelled"
    assert connection_start_action(stopped) == "hold"
    sessions[state.id] = stopped
    with pytest.raises(HTTPException) as auto:
        await lifecycle.resume_analysis(state.id, _request(state), ResumeRequest(client_request_id="late"))
    assert auto.value.status_code == 409
    if kind == "stranded":
        stopped.status = TaskStatus.RUNNING  # 68955e7d already accepted Resume
    result = await lifecycle.resume_analysis(state.id, _request(state))
    assert result.success and result.data["needs_reconnect"]
    resumed = AnalysisState.model_validate_json(disk.read_bytes())
    assert connection_start_action(resumed) == "report_only"
    assert resumed.status == TaskStatus.GENERATING_REPORT
    assert resumed.allow_partial_report == (kind == "partial")
    assert resumed.report_generation_id != old_id
    sessions[state.id] = resumed
    assert (await lifecycle.resume_analysis(state.id, _request(state))).success
    assert resumed.report_generation_id == sessions[state.id].report_generation_id
    probe = _bind_report_runner(monkeypatch)
    assert await workflow_runner.start_report_generation(state.id)
    await _drain_report_task(state.id)
    assert probe.published == [resumed.report_generation_id]
    final = AnalysisState.model_validate_json(disk.read_bytes())
    assert final.status == TaskStatus.COMPLETED
    assert final.current_round == state.current_round


@pytest.mark.asyncio
async def test_report_resume_waits_for_stop_cleanup_and_saves_once(monkeypatch, session_disk):
    from unittest.mock import AsyncMock
    from fastapi import HTTPException
    from backend.services.workflow_runner import _report_tasks
    from backend.state import get_session_lock

    disk, _ = session_disk
    state, _ = _integration_state("join-stopped-report")
    state.status = TaskStatus.GENERATING_REPORT
    begin_report_generation(state)
    monkeypatch.setitem(sessions, state.id, state)
    _bind_lifecycle(monkeypatch, state)
    closing = asyncio.Event()
    release = asyncio.Event()

    async def worker():
        try:
            await asyncio.Event().wait()
        finally:
            closing.set()
            await release.wait()
            async with get_session_lock(state.id):
                pass

    old = asyncio.create_task(worker())
    monkeypatch.setitem(_report_tasks, state.id, old)
    await asyncio.sleep(0)
    await lifecycle.stop_analysis(state.id, _request(state), StopAnalysisRequest(action="immediate"))
    await closing.wait()
    before = disk.read_bytes()
    with monkeypatch.context() as failing:
        failing.setattr(lifecycle, "async_save_session", AsyncMock(return_value=False))
        failed = asyncio.create_task(lifecycle.resume_analysis(state.id, _request(state)))
        await asyncio.sleep(0)
        assert not failed.done()
        release.set()
        with pytest.raises(HTTPException) as refused:
            await asyncio.wait_for(failed, 2)
        assert refused.value.status_code == 500
    assert state.status == TaskStatus.PAUSED and disk.read_bytes() == before
    assert state.report_generation["status"] == "cancelled"
    first, second = await asyncio.gather(*(lifecycle.resume_analysis(state.id, _request(state)) for _ in range(2)))
    assert first.data["state_version"] == second.data["state_version"]
    assert AnalysisState.model_validate_json(disk.read_bytes()).report_generation["status"] == "running"


@pytest.mark.asyncio
async def test_stopped_report_resume_notifies_after_committed_cancellation(monkeypatch, session_disk):
    from unittest.mock import AsyncMock
    from backend.routes.lifecycle_parts import run_resume
    from backend.services.state_transaction import mark_state_commit_confirmed

    disk, _ = session_disk
    state, _ = _integration_state("resume-report-lost-response")
    state.status = TaskStatus.GENERATING_REPORT
    begin_report_generation(state)
    monkeypatch.setitem(sessions, state.id, state)
    _bind_lifecycle(monkeypatch, state)
    await lifecycle.stop_analysis(state.id, _request(state), StopAnalysisRequest(action="immediate"))
    async def save_then_cancel(sid, current, *, force):
        assert await session_store.async_save_session(sid, current, force=force)
        interrupted = asyncio.CancelledError()
        mark_state_commit_confirmed(interrupted)
        raise interrupted

    wake = AsyncMock()
    monkeypatch.setattr(run_resume, "notify_reconnect", wake)
    monkeypatch.setattr(lifecycle, "async_save_session", save_then_cancel)
    with pytest.raises(asyncio.CancelledError):
        await lifecycle.resume_analysis(state.id, _request(state))
    wake.assert_awaited_once_with(state.id)
    saved = AnalysisState.model_validate_json(disk.read_bytes())
    assert saved.status == TaskStatus.GENERATING_REPORT
    assert saved.report_generation_id == state.report_generation_id
