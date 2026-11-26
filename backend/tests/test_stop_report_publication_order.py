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
    cold_report_publication,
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
async def test_stop_and_cold_report_publication_order(monkeypatch, session_disk, publish_first):
    disk, _ = session_disk
    state, _ = _integration_state("cold-report-stop-order")
    await arm_restart_intent(state, "cold_report", decision_id="accepted-finalize")
    begin_report_generation(state, source="generate_report")
    state.final_report_requested = True
    monkeypatch.setitem(sessions, state.id, state)
    assert await session_store.async_save_session(state.id, state, force=True)
    _bind_lifecycle(monkeypatch, state)
    root = disk.parent / "report"
    monkeypatch.setattr(paths, "get_session_reports", lambda _: root)
    transaction = ReportGenerationTransaction(root)
    report = _fill_generation(transaction, "stop-order")
    owner = cold_report_publication(state)
    if publish_first:
        await commit_session_report(transaction, report, state.id, owner)

    response = await lifecycle.stop_analysis(state.id, _request(state), StopAnalysisRequest(action="immediate"))
    assert response.success
    saved = AnalysisState.model_validate_json(disk.read_bytes())
    assert active_restart_intent(saved) is None
    assert not saved.final_report_requested
    assert saved.status == (TaskStatus.COMPLETED if publish_first else TaskStatus.PAUSED)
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
