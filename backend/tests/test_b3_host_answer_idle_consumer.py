"""A durable host answer wakes exactly one consumer past a residual idle owner."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiosqlite
import pytest

from backend.models.schemas import AnalysisState
from backend.services import restart_intent, workflow_runner
from backend.services.session_lifecycle import SessionGoneError
from backend.state import (
    _run_tasks,
    initializing_sessions,
    report_workflows,
    workflows,
)
from backend.tests.test_b3_host_answer_restart import _bind, _fixture, _submit
from backend.tests.test_round3_batch_serialization import session_disk  # noqa: F401
from backend.workflow.helpers import WorkflowSupersededError


async def _consume_receipt(state, row, session_disk, consumed):
    """Narrow graph-owner stand-in: consume the durable receipt it resumed for."""
    path, _writes = session_disk
    durable = AnalysisState.model_validate_json(path.read_bytes())
    intent = restart_intent.active_restart_intent(durable)
    assert intent is not None
    assert intent.host_answer.escalation_id == row.id
    assert restart_intent.matching_host_answer(durable, intent)
    assert restart_intent.connection_start_action(durable) == "resume"

    row.resolution_phase = "consumed"
    restart_intent.settle_host_answer(state, row)
    consumed.append(state.id)


@pytest.mark.asyncio
async def test_api_submit_consumes_receipt_past_idle_owner_exactly_once(
    monkeypatch, session_disk,
):
    """Normal submit + durable receipt + idle registered object + no socket."""
    state, row = _fixture("run_budget")
    real_start = workflow_runner.start_workflow_if_needed
    idle, reconnect = _bind(monkeypatch, state)
    started = []
    reserved_tasks = []

    async def start(session_id, **kwargs):
        result = await real_start(session_id, **kwargs)
        started.append((session_id, kwargs.get("expected_state"), result))
        reserved_tasks.append(_run_tasks.get(session_id))
        return result

    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", start)

    consumed = []
    workflow = SimpleNamespace(
        session_id=state.id,
        compiled_graph=object(),
        close=AsyncMock(return_value=True),
    )

    async def resume(session_id, owner):
        assert owner is state
        idle.close.assert_awaited_once_with(save_runtime=False)
        await _consume_receipt(state, row, session_disk, consumed)

    workflow.resume = AsyncMock(side_effect=resume)
    build = AsyncMock(return_value=(workflow, state))
    monkeypatch.setattr(workflow_runner, "_build_workflow_for_session", build)

    response = await _submit(state, row)
    assert response.success
    reconnect.assert_awaited_once_with(state.id)
    assert started == [(state.id, state, True)]
    assert idle._restore_superseded is True
    task = reserved_tasks[0]
    assert task is not None
    await task
    idle.close.assert_awaited_once_with(save_runtime=False)
    assert build.await_count == 1
    workflow.resume.assert_awaited_once_with(state.id, state)
    assert consumed == [state.id]
    assert row.resolution_phase == "consumed"
    assert restart_intent.active_restart_intent(state) is None
    assert state.id not in workflows
    assert state.id not in _run_tasks

    # Duplicate submission replays the same durable receipt and starts nothing.
    retry = await _submit(state, row)
    assert retry.success
    assert started == [(state.id, state, True)]
    assert build.await_count == 1
    workflow.resume.assert_awaited_once()


@pytest.mark.asyncio
async def test_concurrent_wakes_reserve_one_consumer(monkeypatch, session_disk):
    state, row = _fixture("run_budget")
    real_start = workflow_runner.start_workflow_if_needed
    _bind(monkeypatch, state)
    assert (await _submit(state, row)).success

    # Another crashed owner leaves an idle object behind while the receipt is
    # still received, and two wake paths race to claim it.
    residual = SimpleNamespace(
        compiled_graph=None, session_id=state.id,
        signal_batch_review_answer=Mock(), close=AsyncMock(return_value=True),
    )
    monkeypatch.setitem(workflows, state.id, residual)

    consumed = []
    workflow = SimpleNamespace(
        session_id=state.id,
        compiled_graph=object(),
        close=AsyncMock(return_value=True),
    )

    async def resume(session_id, owner):
        assert owner is state
        await _consume_receipt(state, row, session_disk, consumed)

    workflow.resume = AsyncMock(side_effect=resume)
    build = AsyncMock(return_value=(workflow, state))
    monkeypatch.setattr(workflow_runner, "_build_workflow_for_session", build)
    reserved_tasks = []

    async def start(session_id, **kwargs):
        result = await real_start(session_id, **kwargs)
        if result:
            reserved_tasks.append(_run_tasks.get(session_id))
        return result

    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", start)

    results = await asyncio.gather(
        workflow_runner.start_host_answer_consumer_if_needed(
            state.id, expected_state=state, escalation_id=row.id,
        ),
        workflow_runner.start_host_answer_consumer_if_needed(
            state.id, expected_state=state, escalation_id=row.id,
        ),
    )
    assert sorted(results) == [False, True]
    assert residual._restore_superseded is True
    assert len(reserved_tasks) == 1
    await reserved_tasks[0]
    assert build.await_count == 1
    assert consumed == [state.id]
    assert restart_intent.active_restart_intent(state) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["live", "initializing", "report"])
async def test_existing_owners_are_preserved(monkeypatch, session_disk, owner):
    state, row = _fixture("run_budget")
    real_start = workflow_runner.start_workflow_if_needed
    _bind(monkeypatch, state)
    assert (await _submit(state, row)).success
    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", real_start)

    kept = None
    idle_owner = None
    if owner == "live":
        kept = SimpleNamespace(compiled_graph=object(), session_id=state.id)
        monkeypatch.setitem(workflows, state.id, kept)
    elif owner == "initializing":
        initializing_sessions.add(state.id)
    else:
        kept = object()
        monkeypatch.setitem(report_workflows, state.id, kept)
        idle_owner = SimpleNamespace(compiled_graph=None, session_id=state.id)
        monkeypatch.setitem(workflows, state.id, idle_owner)

    try:
        claimed = await workflow_runner.start_host_answer_consumer_if_needed(
            state.id, expected_state=state, escalation_id=row.id,
        )
        assert claimed is False
        assert state.id not in _run_tasks
        if owner == "initializing":
            assert state.id in initializing_sessions
        elif owner == "report":
            assert report_workflows.get(state.id) is kept
            assert workflows.get(state.id) is idle_owner
            assert not getattr(idle_owner, "_restore_superseded", False)
        else:
            assert workflows.get(state.id) is kept
            assert getattr(kept, "_restore_superseded", False) is False
        assert restart_intent.active_restart_intent(state) is not None
    finally:
        if owner == "initializing":
            initializing_sessions.discard(state.id)


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", ["orphan", "closed", "superseded"])
async def test_only_unconsumable_registered_owners_are_released(
    monkeypatch, session_disk, variant,
):
    state, row = _fixture("run_budget")
    real_start = workflow_runner.start_workflow_if_needed
    _bind(monkeypatch, state)
    assert (await _submit(state, row)).success
    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", real_start)

    if variant == "orphan":
        stale = SimpleNamespace(compiled_graph=None, session_id=state.id)
    elif variant == "closed":
        stale = SimpleNamespace(
            compiled_graph=object(), _close_complete=True, session_id=state.id,
        )
    else:
        stale = SimpleNamespace(
            compiled_graph=object(), _restore_superseded=True, session_id=state.id,
        )
    stale.close = AsyncMock(return_value=True)
    monkeypatch.setitem(workflows, state.id, stale)

    driver = AsyncMock()
    monkeypatch.setattr(workflow_runner, "_headless_workflow_runner", driver)
    assert await workflow_runner.start_host_answer_consumer_if_needed(
        state.id, expected_state=state, escalation_id=row.id,
    )
    assert stale._restore_superseded
    await _run_tasks[state.id]
    assert state.id not in workflows
    driver.assert_awaited_once()
    assert restart_intent.active_restart_intent(state) is not None


@pytest.mark.asyncio
async def test_reservation_refuses_when_receipt_is_no_longer_current(
    monkeypatch, session_disk,
):
    state, row = _fixture("run_budget")
    real_start = workflow_runner.start_workflow_if_needed
    _bind(monkeypatch, state)
    assert (await _submit(state, row)).success

    # A competing consumer finished after the wake's first check but before
    # this reservation: the receipt is consumed, so the claim must do nothing.
    row.resolution_phase = "consumed"
    restart_intent.settle_host_answer(state, row)
    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", real_start)

    assert await workflow_runner.start_host_answer_consumer_if_needed(
        state.id, expected_state=state, escalation_id=row.id,
    ) is False
    assert state.id not in _run_tasks
    assert state.id not in initializing_sessions
    assert not getattr(workflows[state.id], "_restore_superseded", False)


@pytest.mark.asyncio
async def test_non_matching_intent_keeps_idle_owner_and_starts_nothing(
    monkeypatch, session_disk,
):
    state, row = _fixture("run_budget")
    real_start = workflow_runner.start_workflow_if_needed
    _bind(monkeypatch, state)
    assert (await _submit(state, row)).success
    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", real_start)

    state.restart_intent.host_answer.escalation_id = "another-question"
    stale = SimpleNamespace(compiled_graph=None, session_id=state.id)
    monkeypatch.setitem(workflows, state.id, stale)

    assert await workflow_runner.start_host_answer_consumer_if_needed(
        state.id, expected_state=state, escalation_id=row.id,
    ) is False
    assert workflows.get(state.id) is stale
    assert getattr(stale, "_restore_superseded", False) is False
    assert state.id not in _run_tasks


@pytest.mark.asyncio
async def test_other_generation_keeps_idle_owner_and_starts_nothing(
    monkeypatch, session_disk,
):
    state, row = _fixture("run_budget")
    real_start = workflow_runner.start_workflow_if_needed
    _bind(monkeypatch, state)
    assert (await _submit(state, row)).success
    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", real_start)

    other_generation = state.model_copy(deep=True)
    stale = SimpleNamespace(compiled_graph=None, session_id=state.id)
    monkeypatch.setitem(workflows, state.id, stale)

    assert await workflow_runner.start_host_answer_consumer_if_needed(
        state.id, expected_state=other_generation, escalation_id=row.id,
    ) is False
    assert workflows.get(state.id) is stale
    assert state.id not in _run_tasks


@pytest.mark.asyncio
async def test_deleted_generation_keeps_idle_owner_and_starts_nothing(
    monkeypatch, session_disk,
):
    state, row = _fixture("run_budget")
    real_start = workflow_runner.start_workflow_if_needed
    _bind(monkeypatch, state)
    assert (await _submit(state, row)).success
    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", real_start)
    stale = SimpleNamespace(compiled_graph=None, session_id=state.id)
    monkeypatch.setitem(workflows, state.id, stale)

    def gone(session_id, expected_state):
        raise SessionGoneError(session_id, state.user_id, state.lifecycle_generation)

    monkeypatch.setattr(workflow_runner, "assert_generation_writable", gone)

    assert await workflow_runner.start_host_answer_consumer_if_needed(
        state.id, expected_state=state, escalation_id=row.id,
    ) is False
    assert workflows.get(state.id) is stale
    assert state.id not in _run_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["none", "cancel_before_start", "cancel", "receipt_changed", "replacement"])
async def test_idle_close_retry_precedes_takeover(monkeypatch, session_disk, interruption):
    from backend.tests.test_workflow_close import _workflow_for_close

    state, row = _fixture("run_budget")
    start = workflow_runner.start_workflow_if_needed
    _bind(monkeypatch, state)
    assert (await _submit(state, row)).success
    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", start)
    prior = _workflow_for_close()
    prior.session_id = state.id
    prior.compiled_graph = None
    prior._current_analysis_state = state
    prior._db_conn = await aiosqlite.connect(":memory:")
    conn = prior._db_conn
    entered, release = asyncio.Event(), asyncio.Event()

    async def close_sandbox(*, save):
        assert not save
        if not entered.is_set():
            entered.set()
            raise RuntimeError("transient close failure")
        await release.wait()

    prior.sandbox.stop.side_effect = close_sandbox
    monkeypatch.setitem(workflows, state.id, prior)
    driver = AsyncMock()
    monkeypatch.setattr(workflow_runner, "_headless_workflow_runner", driver)
    try:
        assert await start(state.id, expected_state=state, host_answer_id=row.id)
        task = _run_tasks[state.id]
        if interruption == "cancel_before_start":
            task.cancel()
        await asyncio.wait_for(entered.wait(), 3)
        assert workflows[state.id] is prior
        driver.assert_not_awaited()
        if interruption == "cancel":
            task.cancel()
        elif interruption == "receipt_changed":
            row.resolution_phase = "consumed"
            restart_intent.settle_host_answer(state, row)
        elif interruption == "replacement":
            replacement = object()
            monkeypatch.setitem(workflows, state.id, replacement)
        release.set()
        result, = await asyncio.gather(task, return_exceptions=True)
        # Cancellation of the replacement runner must not cancel the owned close.
        if interruption in {"cancel", "cancel_before_start"}:
            assert isinstance(result, asyncio.CancelledError)
            await asyncio.wait_for(prior._close_task, 3)
            if prior._close_retry_task is not None:
                await asyncio.wait_for(prior._close_retry_task, 3)
        if interruption in {"receipt_changed", "replacement"}:
            assert isinstance(result, WorkflowSupersededError)
        assert prior._close_complete
        with pytest.raises(ValueError, match="[Cc]onnection"):
            await conn.execute_fetchall("SELECT 1")
        if interruption == "none":
            assert result is None
            driver.assert_awaited_once()
        else:
            driver.assert_not_awaited()
        if interruption == "replacement":
            assert workflows[state.id] is replacement
    finally:
        release.set()
        await conn.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("first_attempt_fails", [False, True])
async def test_takeover_reports_retry_only_after_failed_close(
    monkeypatch, session_disk, tmp_path, first_attempt_fails,
):
    from backend.tests.test_b5a_decision_clients import _job
    from scai_client import JobCleanupPending
    from scai_client.cli.commands import _watch
    from backend.state import session_has_live_gate_consumer
    from backend.tests.test_workflow_close import _workflow_for_close

    state, row = _fixture("run_budget")
    start = workflow_runner.start_workflow_if_needed
    _bind(monkeypatch, state)
    assert (await _submit(state, row)).success
    job, _ = _job(monkeypatch, state, tmp_path)
    prior = _workflow_for_close()
    prior.session_id, prior.compiled_graph = state.id, None
    prior._current_analysis_state = state
    monkeypatch.setitem(workflows, state.id, prior)
    driver = AsyncMock()
    monkeypatch.setattr(workflow_runner, "_headless_workflow_runner", driver)
    first_attempt, finish_first = asyncio.Event(), asyncio.Event()
    retry, recover = asyncio.Event(), asyncio.Event()

    async def stop(*, save):
        assert not save
        if prior.sandbox.stop.await_count == 1:
            first_attempt.set()
            await finish_first.wait()
            if first_attempt_fails:
                raise OSError("sandbox cleanup unavailable")
        elif prior.sandbox.stop.await_count == 2:
            retry.set()
            raise OSError("sandbox cleanup still unavailable")
        else:
            await recover.wait()

    prior.sandbox.stop.side_effect = stop
    assert await start(state.id, expected_state=state, host_answer_id=row.id)
    reserved = _run_tasks[state.id]
    try:
        client = SimpleNamespace(get_job=lambda _: job)
        # Check both the reservation gap and an initial close that is still in flight.
        for entered in (False, True):
            if entered:
                await asyncio.wait_for(first_attempt.wait(), 3)
            assert not session_has_live_gate_consumer(state.id)
            status = job.status()
            assert status["run_state"] == "running" and status["blocking"] is None
            assert not status.get("prepare_presentation")
            with pytest.raises(TimeoutError):
                job.wait(timeout=0)
            assert _watch(client, state.id, poll=1, timeout=0) == 2
        if first_attempt_fails:
            finish_first.set()
            await asyncio.wait_for(retry.wait(), 4)
            with pytest.raises(JobCleanupPending) as caught:
                job.wait(timeout=0)
            assert caught.value.status["run_state"] == "cleanup_pending"
            assert caught.value.status["blocking"] is None
            assert _watch(client, state.id, poll=1, timeout=0) == 5
        assert restart_intent.matching_host_answer(state, restart_intent.active_restart_intent(state))
        assert not await start(state.id, expected_state=state, host_answer_id=row.id)
        driver.assert_not_awaited()
    finally:
        finish_first.set()
        recover.set()
        await asyncio.wait_for(reserved, 4)
    assert prior._close_complete and state.id not in workflows
    driver.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("supersede_receipt", [False, True])
async def test_answer_arriving_in_headless_finally_wakes_after_driver_exit(
    monkeypatch, session_disk, supersede_receipt,
):
    state, row = _fixture("run_budget")
    start = workflow_runner.start_workflow_if_needed
    prior, _ = _bind(monkeypatch, state)
    assert (await _submit(state, row)).success
    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", start)
    release, settled = asyncio.Event(), asyncio.Event()
    driver = AsyncMock()
    monkeypatch.setattr(workflow_runner, "_headless_workflow_runner", driver)
    real_wake = workflow_runner.start_host_answer_consumer_if_needed

    wake_tasks = []

    async def wake(*args, **kwargs):
        wake_tasks.append(asyncio.current_task())
        assert wake_tasks[-1] in workflow_runner._deferred_host_answer_tasks
        claimed = await real_wake(*args, **kwargs)
        if claimed:
            await _run_tasks[state.id]
        settled.set()

    wake_spy = AsyncMock(side_effect=wake)
    monkeypatch.setattr(workflow_runner, "start_host_answer_consumer_if_needed", wake_spy)
    async def old_driver():
        await release.wait()
        prior._close_complete = True
        workflows.pop(state.id)
        _run_tasks.pop(state.id)

    prior._close_task = asyncio.create_task(old_driver())
    monkeypatch.setitem(_run_tasks, state.id, prior._close_task)
    try:
        for _ in range(2):
            assert not await start(state.id, expected_state=state, host_answer_id=row.id)
        driver.assert_not_awaited()
        if supersede_receipt:
            row.resolution_phase = "consumed"
            restart_intent.settle_host_answer(state, row)
        release.set()
        await asyncio.wait_for(settled.wait(), 3)
        await asyncio.sleep(0)  # let the wake task's completion callbacks run
        assert wake_tasks[0] not in workflow_runner._deferred_host_answer_tasks
        wake_spy.assert_awaited_once()
        if supersede_receipt:
            driver.assert_not_awaited()
        else:
            driver.assert_awaited_once()
    finally:
        release.set()
        await prior._close_task
