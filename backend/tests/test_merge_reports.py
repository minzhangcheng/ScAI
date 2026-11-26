"""M3: report requests and report-generation identity.

Covers the disk-backed contract without a real compiled graph:

* a new analysis retires the previous *published* generation, so the next
  report is a new report rather than a replay of "already published";
* a real partial-report approval persists the approval and the generation it
  authorizes in one save, starts exactly one report task, and repeats as the
  same decision (same id, no second task) while running or after completion;
* a running generation recovered after a restart is adopted by its exact id;
* a foreign report owner makes a new approval a conflict, and a refused
  approval leaves no accepted response and no mutation.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes.reports_parts import publication
from backend.services import session_store, workflow_runner as wr
from backend.tests.test_round3_batch_serialization import session_disk
from backend.services.restart_intent import (
    PARTIAL_REPORT_SOURCE,
    REPORT_STATUS_COMPLETED,
    REPORT_STATUS_RUNNING,
    partial_report_generation_record,
    publish_report_generation,
    report_generation_record,
    reset_report_generation_for_new_analysis,
)
from backend.state import (
    _run_tasks,
    detailed_report_tasks,
    report_workflows,
    sessions,
    workflows,
)


@pytest.fixture(autouse=True)
def _clear_owner_registries():
    registries = (_run_tasks, detailed_report_tasks, report_workflows)
    sessions.clear()
    workflows.clear()
    for registry in registries:
        registry.clear()
    wr._report_tasks.clear()
    yield
    sessions.clear()
    workflows.clear()
    for registry in registries:
        registry.clear()
    wr._report_tasks.clear()


class _BlockingReportProbe:
    """A report producer that only publishes when the test releases it."""

    def __init__(self, release: asyncio.Event | None = None):
        self.release = release
        self.calls = []
        self.published = []

    async def generate_report(self, state, session_id):
        self.calls.append(session_id)
        if self.release is not None:
            await self.release.wait()
        record = report_generation_record(state)
        assert record is not None, "the report must be registered before it runs"
        assert record["status"] == REPORT_STATUS_RUNNING
        assert record["id"] == state.report_generation_id
        state.status = TaskStatus.COMPLETED
        state.final_summary = "partial report published"
        assert publish_report_generation(state) is True
        assert await wr.async_save_session(session_id, state, force=True) is True
        self.published.append(record["id"])
        return state

    async def close(self, save_runtime=True):
        return None


def _bind_report_path(monkeypatch, session_id, probe):
    async def owner(*args, **kwargs):
        return sessions.get(session_id)

    monkeypatch.setattr(publication, "require_session_ownership", owner)
    monkeypatch.setattr(
        publication, "assert_generation_writable", lambda *a, **k: None,
    )
    monkeypatch.setattr(
        publication,
        "_async_save_session_under_lifecycle",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        wr, "assert_generation_writable", lambda *a, **k: None,
    )
    monkeypatch.setattr(wr, "async_save_session", AsyncMock(return_value=True))

    async def build(current_session_id, **kwargs):
        return probe, sessions.get(current_session_id)

    monkeypatch.setattr(wr, "_build_workflow_for_session", build)


def _request():
    return SimpleNamespace(state=SimpleNamespace(user_id="owner"))


async def _drain(session_id: str) -> None:
    task = wr._report_tasks.get(session_id)
    if task is not None:
        await asyncio.gather(task, return_exceptions=True)
    for _ in range(200):
        if session_id not in wr._report_tasks:
            return
        await asyncio.sleep(0.005)


def _completed_report_state(session_id: str):
    return AnalysisState(
        id=session_id,
        user_id="owner",
        status=TaskStatus.COMPLETED,
        lifecycle_generation=1,
        plan_format="text",
        report_generation_id="generation-published",
        report_generation={
            "id": "generation-published",
            "status": REPORT_STATUS_COMPLETED,
            "source": "standalone_report_task",
            "attempts": 1,
        },
    )


def test_reset_retires_the_previous_generation_and_its_approval():
    state = _completed_report_state("merge-reset")
    state.allow_partial_report = True
    state.partial_report_requested_at = state.created_at
    state.final_report_requested = True
    state.report_generation = {
        "id": "generation-published",
        "status": REPORT_STATUS_COMPLETED,
        "source": PARTIAL_REPORT_SOURCE,
        "attempts": 1,
    }

    assert reset_report_generation_for_new_analysis(state) is True
    assert state.report_generation_id is None
    assert state.report_generation is None
    assert state.allow_partial_report is False
    assert state.partial_report_requested_at is None
    assert state.final_report_requested is False
    # A second reset is a no-op, not a state mutation.
    assert reset_report_generation_for_new_analysis(state) is False


@pytest.mark.asyncio
async def test_new_partial_approval_after_published_report_starts_a_new_generation(
    monkeypatch, session_disk,
):
    session_id = "merge-partial-new"
    release = asyncio.Event()
    probe = _BlockingReportProbe(release)
    _bind_report_path(monkeypatch, session_id, probe)
    state = _completed_report_state(session_id)
    sessions[session_id] = state

    monkeypatch.setattr(publication, "_async_save_session_under_lifecycle", session_store._async_save_session_under_lifecycle)
    monkeypatch.setattr(wr, "async_save_session", session_store.async_save_session)
    response, concurrent = await asyncio.gather(*(
        publication.approve_partial_report(session_id, _request(), "owner") for _ in range(2)
    ))
    assert concurrent.data["report_generation_id"] == response.data["report_generation_id"]
    assert response.success and response.data["needs_reconnect"] is True
    generation = response.data["report_generation_id"]
    assert generation and generation != "generation-published"
    assert response.data["report_status"] == REPORT_STATUS_RUNNING

    committed = sessions[session_id]
    assert committed is not state
    assert committed.allow_partial_report is True
    assert committed.partial_report_requested_at is not None
    assert committed.report_generation_id == generation
    disk, _ = session_disk
    from backend.services.restart_intent import connection_start_action
    saved = AnalysisState.model_validate_json(disk.read_bytes())
    assert saved.report_generation_id == generation and saved.allow_partial_report
    assert connection_start_action(saved) == "report_only"
    record = report_generation_record(committed)
    assert record["id"] == generation
    assert record["status"] == REPORT_STATUS_RUNNING
    assert record["source"] == PARTIAL_REPORT_SOURCE
    assert partial_report_generation_record(committed) is not None
    assert len(probe.calls) == 1

    # The same submission while that report runs is the same decision: no
    # second task, no approval rewrite, same generation.
    replay = await publication.approve_partial_report(
        session_id, _request(), "owner",
    )
    assert replay.success
    assert replay.data["report_generation_id"] == generation
    assert replay.data["report_status"] == REPORT_STATUS_RUNNING
    assert len(probe.calls) == 1
    assert sessions[session_id] is committed
    assert committed.partial_report_requested_at is not None

    release.set()
    await _drain(session_id)
    assert probe.published == [generation]
    final = sessions[session_id]
    assert report_generation_record(final)["status"] == REPORT_STATUS_COMPLETED

    # After publication the repeated submission replays the real result and
    # still starts nothing.
    completed = await publication.approve_partial_report(
        session_id, _request(), "owner",
    )
    assert completed.success
    assert completed.data["report_generation_id"] == generation
    assert completed.data["report_status"] == REPORT_STATUS_COMPLETED
    assert len(probe.calls) == 1
    await asyncio.sleep(0)
    assert session_id not in wr._report_tasks


@pytest.mark.asyncio
async def test_new_analysis_allows_the_next_partial_approval_to_be_new(
    monkeypatch,
):
    session_id = "merge-partial-after-reanalysis"
    release = asyncio.Event()
    release.set()
    probe = _BlockingReportProbe(release)
    _bind_report_path(monkeypatch, session_id, probe)
    state = _completed_report_state(session_id)
    sessions[session_id] = state

    first = await publication.approve_partial_report(
        session_id, _request(), "owner",
    )
    first_generation = first.data["report_generation_id"]
    await _drain(session_id)
    committed = sessions[session_id]
    assert report_generation_record(committed)["status"] == REPORT_STATUS_COMPLETED

    # Re-analysis retires the report request; the next approval is a new one.
    from backend.routes import lifecycle
    monkeypatch.setattr(lifecycle, "require_session_ownership", AsyncMock(return_value=committed))
    monkeypatch.setattr(lifecycle, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(lifecycle, "teardown_running_workflow", AsyncMock(return_value=True))
    assert (await lifecycle.resume_analysis(session_id, _request())).success
    assert committed.restore_start_intent == "completed_reanalysis"
    assert committed.report_generation_id is None

    with pytest.raises(HTTPException) as conflict:
        await publication.approve_partial_report(session_id, _request(), "owner")
    assert conflict.value.status_code == 409
    # The started analysis finishes the next round and reaches report approval.
    committed.restore_start_intent = None
    committed.current_round += 1
    committed.status = TaskStatus.COMPLETED

    second = await publication.approve_partial_report(
        session_id, _request(), "owner",
    )
    second_generation = second.data["report_generation_id"]
    assert second.success
    assert second_generation and second_generation != first_generation
    await _drain(session_id)
    assert probe.published == [first_generation, second_generation]
    assert report_generation_record(sessions[session_id])["id"] == second_generation
    assert report_generation_record(sessions[session_id])["status"] == (
        REPORT_STATUS_COMPLETED
    )


@pytest.mark.asyncio
async def test_running_generation_is_adopted_by_the_same_id_after_restart(
    monkeypatch,
):
    session_id = "merge-partial-recovered"
    state = AnalysisState(
        id=session_id,
        user_id="owner",
        status=TaskStatus.GENERATING_REPORT,
        lifecycle_generation=1,
        allow_partial_report=True,
        report_generation_id="generation-recovered",
        report_generation={
            "id": "generation-recovered",
            "status": REPORT_STATUS_RUNNING,
            "source": PARTIAL_REPORT_SOURCE,
            "attempts": 1,
        },
    )
    sessions[session_id] = state
    probe = _BlockingReportProbe()
    _bind_report_path(monkeypatch, session_id, probe)

    response = await publication.approve_partial_report(
        session_id, _request(), "owner",
    )
    assert response.success
    assert response.data["report_generation_id"] == "generation-recovered"
    await _drain(session_id)

    assert probe.published == ["generation-recovered"]
    final = sessions[session_id]
    assert final.report_generation_id == "generation-recovered"
    record = report_generation_record(final)
    assert record["id"] == "generation-recovered"
    assert record["status"] == REPORT_STATUS_COMPLETED
    assert record.get("last_source") == "standalone_report_task"


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_present", [False, True])
async def test_partial_approval_conflicts_with_a_foreign_report_owner(monkeypatch, worker_present):
    session_id = "merge-partial-conflict"
    state = _completed_report_state(session_id)
    state.report_generation_id = "generation-foreign"
    state.report_generation = {
        "id": "generation-foreign",
        "status": REPORT_STATUS_RUNNING,
        "source": "standalone_report_task",
        "attempts": 1,
    }
    sessions[session_id] = state
    probe = _BlockingReportProbe()
    _bind_report_path(monkeypatch, session_id, probe)
    if worker_present:
        report_workflows[session_id] = object()

    with pytest.raises(HTTPException) as error:
        await publication.approve_partial_report(
            session_id, _request(), "owner",
        )
    assert error.value.status_code == 409
    assert state.allow_partial_report is False
    assert state.partial_report_requested_at is None
    assert state.report_generation_id == "generation-foreign"
    assert report_generation_record(state)["status"] == REPORT_STATUS_RUNNING
    assert session_id not in wr._report_tasks
    assert probe.calls == []


@pytest.mark.asyncio
async def test_partial_approval_save_failure_is_not_accepted(monkeypatch):
    session_id = "merge-partial-refused"
    state = _completed_report_state(session_id)
    sessions[session_id] = state
    probe = _BlockingReportProbe()
    _bind_report_path(monkeypatch, session_id, probe)
    monkeypatch.setattr(
        publication,
        "_async_save_session_under_lifecycle",
        AsyncMock(side_effect=OSError("disk full")),
    )

    with pytest.raises(OSError, match="disk full"):
        await publication.approve_partial_report(
            session_id, _request(), "owner",
        )
    await asyncio.sleep(0)
    assert sessions[session_id] is state
    assert state.allow_partial_report is False
    assert state.report_generation_id == "generation-published"
    assert report_generation_record(state)["status"] == REPORT_STATUS_COMPLETED
    assert session_id not in wr._report_tasks
    assert probe.calls == []

@pytest.mark.asyncio
async def test_cold_finalize_keeps_its_decision_id_after_earlier_report():
    from backend.services.restart_intent import arm_restart_intent, begin_report_generation

    state = _completed_report_state("later-cold-finalize")
    await arm_restart_intent(state, "cold_report", decision_id="new-finalize")
    record, created = begin_report_generation(state)
    assert created and record["id"] == state.report_generation_id == "new-finalize"

@pytest.mark.asyncio
async def test_partial_approval_replays_while_cold_graph_owns_its_report(monkeypatch):
    state = _completed_report_state("partial-cold-owner")
    state.status = TaskStatus.GENERATING_REPORT
    state.allow_partial_report = True
    state.report_generation.update(source=PARTIAL_REPORT_SOURCE, status=REPORT_STATUS_RUNNING)
    sessions[state.id] = state
    workflows[state.id] = SimpleNamespace(_state=state)
    probe = _BlockingReportProbe()
    _bind_report_path(monkeypatch, state.id, probe)
    result = await publication.approve_partial_report(state.id, _request(), "owner")
    assert result.data["report_generation_id"] == state.report_generation_id
    assert result.data["report_status"] == "running"
    assert not probe.calls


@pytest.mark.asyncio
async def test_partial_click_after_stop_and_late_retries(monkeypatch, session_disk):
    from backend.models.api_requests import PartialReportApprovalRequest, StopAnalysisRequest
    from backend.routes import lifecycle
    from backend.tests.test_t3_handoff import _bind_lifecycle

    sid = "partial-reapproval"
    disk, _ = session_disk
    release = asyncio.Event()
    probe = _BlockingReportProbe(release)
    _bind_report_path(monkeypatch, sid, probe)
    sessions[sid] = _completed_report_state(sid)
    _bind_lifecycle(monkeypatch, sessions[sid])
    monkeypatch.setattr(publication, "_async_save_session_under_lifecycle", session_store._async_save_session_under_lifecycle)
    monkeypatch.setattr(wr, "async_save_session", session_store.async_save_session)

    async def click(key):
        body = PartialReportApprovalRequest(client_request_id=key) if key else None
        return await publication.approve_partial_report(sid, _request(), "owner", body)

    first, replay = await asyncio.gather(click("click-1"), click("click-1"))
    assert first.data["report_generation_id"] == replay.data["report_generation_id"]
    with pytest.raises(HTTPException) as busy:
        await click("click-2")
    assert busy.value.status_code == 409
    await lifecycle.stop_analysis(sid, _request(), StopAnalysisRequest(action="immediate"))
    await _drain(sid)
    sessions[sid] = AnalysisState.model_validate_json(disk.read_bytes())
    for key in (None, "click-1"):
        with pytest.raises(HTTPException) as cancelled:
            await click(key)
        assert cancelled.value.status_code == 409
    second = await click("click-2")
    generation = second.data["report_generation_id"]
    assert generation != first.data["report_generation_id"]
    release.set()
    await _drain(sid)
    sessions[sid] = AnalysisState.model_validate_json(disk.read_bytes())
    completed = await click("click-2")
    assert completed.data["report_status"] == REPORT_STATUS_COMPLETED
    assert not completed.data["needs_reconnect"]
    with pytest.raises(HTTPException) as late:
        await click("click-1")
    assert late.value.status_code == 409
    assert probe.published == [generation]
    assert len(probe.calls) == 2
