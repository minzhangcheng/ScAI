"""R1/H1: pause detection, the gate wait loop, and stale pause markers.

A persisted ``pre_pause_status`` is historical resume information, not evidence
that a Pause is landing.  Treating it as one made
``wait_for_gate_presentation_or_pause`` await an already-set ``_pause_event``
forever without yielding, which froze the whole backend.  The waiting tests use
a subprocess timeout so the busy loop cannot hang pytest.
"""
from __future__ import annotations

import asyncio
import multiprocessing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.models.schemas import AnalysisState, TaskStatus
from backend.services.gate_decisions import (
    begin_gate_context,
    gate_presentation_deadline,
    gate_presentation_remaining,
    publish_gate_presentation,
)
from backend.services.legacy_state_sanitizer import sanitize_legacy_state
from backend.workflow.core import SingleCellAnalysisWorkflow
from backend.workflow.gate_protocol import (
    pause_in_progress,
    wait_for_gate_presentation_or_pause,
)

def _run_with_watchdog(target, *args):
    # A coroutine that continuously awaits an already-set event will also
    # starve an in-process timeout. Give the parent an independent deadline.
    child = multiprocessing.get_context("fork").Process(target=target, args=args)
    child.start()
    try:
        child.join(8)
        assert not child.is_alive(), "the gate wait starved its event loop"
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.terminate()
            child.join(3)
        child.close()


async def _exercise_gate_wait(stale_marker):
    from backend.workflow.gate_protocol import clear_pause_markers, wait_until_resumed

    state = AnalysisState(user_id="owner", status=TaskStatus.WAITING_PLAN_REVIEW,
                          pre_pause_status=TaskStatus.WAITING_PLAN_REVIEW)
    publish_gate_presentation(state, "plan_review", plan_id="p1", wait_seconds=60)
    workflow = _landing_workflow(state)
    gate_event = asyncio.Event()
    if stale_marker:
        waiter = asyncio.create_task(wait_for_gate_presentation_or_pause(
            workflow, gate_event, state, "plan_review",
        ))
    else:
        workflow.begin_pause_landing()
        waiter = asyncio.create_task(wait_until_resumed(workflow, state))

    # If the waiter spins, none of these independent scheduled ticks run.
    for _ in range(6):
        await asyncio.sleep(0.02)
        assert not waiter.done()
    if stale_marker:
        gate_event.set()
        assert await asyncio.wait_for(waiter, timeout=2) == "signaled"
    else:
        clear_pause_markers(state, workflow)
        workflow.signal_resume()
        await asyncio.wait_for(waiter, timeout=2)
        assert not pause_in_progress(workflow, state)


def _gate_wait_child(stale_marker):
    asyncio.run(_exercise_gate_wait(stale_marker))


def test_pause_in_progress_uses_status_and_landing_only():
    """A stale persisted restart field must not look like an active Pause."""
    stale = AnalysisState(
        user_id="owner",
        status=TaskStatus.WAITING_PLAN_REVIEW,
        pre_pause_status=TaskStatus.WAITING_PLAN_REVIEW,
    )
    workflow = SimpleNamespace(
        _pause_event=asyncio.Event(),
        _pause_transition_event=asyncio.Event(),
    )
    workflow._pause_event.set()
    assert pause_in_progress(workflow, stale) is False

    # The two real signals still count.
    paused = stale.model_copy(deep=True)
    paused.status = TaskStatus.PAUSED
    assert pause_in_progress(workflow, paused) is True

    landing = SimpleNamespace(
        _pause_event=asyncio.Event(),
        _pause_transition_event=asyncio.Event(),
    )
    landing._pause_transition_event.set()
    assert pause_in_progress(landing, stale) is True
    landing._pause_event.set()
    assert pause_in_progress(landing, stale) is True


def test_sanitize_legacy_state_clears_pre_pause_status_outside_paused():
    state = AnalysisState(
        id="r1-h1-sanitize",
        user_id="owner",
        status=TaskStatus.WAITING_INPUT,
        plan_format="text",
        pre_pause_status=TaskStatus.WAITING_INPUT,
    )
    assert sanitize_legacy_state(state) is True
    assert state.pre_pause_status is None

    paused = AnalysisState(
        id="r1-h1-sanitize-paused",
        user_id="owner",
        status=TaskStatus.PAUSED,
        plan_format="text",
        pre_pause_status=TaskStatus.WAITING_PLAN_REVIEW,
    )
    assert sanitize_legacy_state(paused) is False
    assert paused.pre_pause_status == TaskStatus.WAITING_PLAN_REVIEW


def test_stale_pause_marker_does_not_block_the_gate_wait_event_loop():
    _run_with_watchdog(_gate_wait_child, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("round_trip", [False, True])
async def test_run_analysis_clears_stale_pause_markers(monkeypatch, round_trip):
    """R1-02/R1-03: Start/Re-run and an imported paused export clear them."""
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume

    run_resume.bind_facade(lifecycle)
    state = AnalysisState(
        id="r1-h1-run",
        user_id="owner",
        current_round=0,
        status=TaskStatus.PAUSED,
        plan_format="text",
        pre_pause_status=TaskStatus.WAITING_PLAN_REVIEW,
    )
    if round_trip:
        state = AnalysisState.model_validate_json(state.model_dump_json())
        assert state.pre_pause_status == TaskStatus.WAITING_PLAN_REVIEW

    save = AsyncMock(return_value=True)
    monkeypatch.setattr(
        run_resume,
        "bindings",
        SimpleNamespace(
            require_session_ownership=AsyncMock(return_value=state),
            workflows={},
            async_save_session=save,
            assert_recovery_clear=lambda *args, **kwargs: None,
        ),
    )
    monkeypatch.setattr(
        run_resume, "is_forward_resume_blocked", lambda *args, **kwargs: False,
    )

    response = await run_resume._run_analysis_locked(state.id, "owner")

    assert response.success is True
    assert state.status == TaskStatus.RUNNING
    assert state.pre_pause_status is None
    workflow = SimpleNamespace(
        _pause_event=asyncio.Event(),
        _pause_transition_event=asyncio.Event(),
    )
    workflow._pause_event.set()
    assert pause_in_progress(workflow, state) is False
    save.assert_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("save_fails", [False, True])
async def test_explicit_recover_does_not_leave_a_live_paused_waiter(monkeypatch, tmp_path, save_fails):
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume
    from backend.services.run_budget import park

    run_resume.bind_facade(lifecycle)
    state = _pause_state("r1-live-recover")
    workflow = _landing_workflow(state)
    state.pre_pause_status = state.status
    state.status = TaskStatus.PAUSED
    park(state, "pause", str(state.lifecycle_generation or 0))
    persisted = tmp_path / "session.json"
    persisted.write_text(state.model_dump_json())
    workflow._pause_transition_event.set()
    workflow._pause_event.clear()
    workflows = {state.id: workflow}
    writing, release = asyncio.Event(), asyncio.Event()

    async def save(session_id, current, *, force):
        assert force
        writing.set()
        await release.wait()
        if save_fails:
            raise OSError("recover write failed")
        persisted.write_text(current.model_dump_json())
        return True

    async def retire(session_id, **kwargs):
        workflows.pop(session_id)
        return True

    monkeypatch.setattr(run_resume, "bindings", SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state), workflows=workflows,
        async_save_session=save, teardown_running_workflow=retire,
        assert_recovery_clear=lambda *_args, **_kwargs: None,
    ))
    monkeypatch.setattr(run_resume, "is_forward_resume_blocked", lambda *_args, **_kwargs: False)
    task = asyncio.create_task(run_resume._run_analysis_locked(state.id, state.user_id))
    try:
        await asyncio.wait_for(writing.wait(), timeout=2)
        if state.id in workflows:
            assert not workflow._pause_event.is_set(), "Recover woke the waiter before the save"
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    if save_fails:
        with pytest.raises((OSError, HTTPException)):
            task.result()
        assert state.status == TaskStatus.PAUSED
        assert state.budget_usage.parked_reasons == AnalysisState.model_validate_json(
            persisted.read_bytes()
        ).budget_usage.parked_reasons
        return
    response = task.result()
    assert response.success
    if state.id in workflows:
        assert not pause_in_progress(workflow, state)
        assert workflow._pause_event.is_set()
        reloaded = AnalysisState.model_validate_json(persisted.read_bytes())
        assert reloaded.status == TaskStatus.WAITING_INPUT
        assert not reloaded.budget_usage.parked_reasons


def test_wait_until_resumed_yields_while_the_pause_is_landing():
    _run_with_watchdog(_gate_wait_child, False)


def _landing_workflow(state: AnalysisState) -> SingleCellAnalysisWorkflow:
    """A real workflow object with only the pause path's dependencies."""
    workflow = object.__new__(SingleCellAnalysisWorkflow)
    workflow.session_id = state.id
    workflow._pause_event = asyncio.Event()
    workflow._pause_event.set()
    workflow._pause_transition_event = asyncio.Event()
    workflow._continue_event = asyncio.Event()
    workflow._annotation_event = asyncio.Event()
    workflow._plan_review_event = asyncio.Event()
    workflow._species_event = asyncio.Event()
    workflow._species_user_response = None
    workflow._current_analysis_state = state
    workflow._current_graph_state = {}
    workflow.sandbox = None
    workflow.compiled_graph = SimpleNamespace(
        aget_state=AsyncMock(return_value=SimpleNamespace(values={})),
    )
    workflow.landing_calls = 0
    real_begin = getattr(SingleCellAnalysisWorkflow, "begin_pause_landing", None)

    def begin_pause_landing(capture=None):
        workflow.landing_calls += 1
        if real_begin is not None:
            real_begin(workflow, capture)

    workflow.begin_pause_landing = begin_pause_landing
    return workflow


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
    publish_gate_presentation(state, "round_acceptance", wait_seconds=1)
    return state


def test_pause_marks_the_landing_before_the_forced_save(tmp_path):
    _run_with_watchdog(_pause_save_child, tmp_path)


def _pause_save_child(tmp_path):
    with pytest.MonkeyPatch.context() as monkeypatch:
        asyncio.run(_exercise_pause_save(monkeypatch, tmp_path))


async def _exercise_pause_save(monkeypatch, tmp_path):
    """R1-04: a slow Pause save must freeze the gate, not let it expire."""
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume
    from backend.workflow import gate_protocol

    run_resume.bind_facade(lifecycle)
    state = _pause_state("r1-h1-pause-landing")
    workflow = _landing_workflow(state)
    workflow._send_state_sync = AsyncMock()
    saved_session = tmp_path / "session.json"
    save_entered = asyncio.Event()
    release_save = asyncio.Event()
    monkeypatch.setattr(gate_protocol, "PAUSE_WAIT_DIAGNOSTIC_SECONDS", 0.05)
    monkeypatch.setattr(run_resume, "is_live_runtime_continuation_safe", lambda *_: True)

    async def slow_save(session_id, saved_state, *, force=False):
        assert force
        save_entered.set()
        await release_save.wait()
        saved_session.write_text(saved_state.model_dump_json())
        return True

    monkeypatch.setattr(
        run_resume,
        "bindings",
        SimpleNamespace(
            require_session_ownership=AsyncMock(return_value=state),
            workflows={state.id: workflow},
            _update_session_cache=AsyncMock(),
            async_save_session=slow_save,
            assert_recovery_clear=lambda *_args, **_kwargs: None,
        ),
    )
    real_suspend = run_resume.suspend_gate_presentation

    def checked_suspend(*args, **kwargs):
        assert workflow.landing_calls == 1, (
            "begin_pause_landing must run before the gate clock is frozen"
        )
        return real_suspend(*args, **kwargs)

    monkeypatch.setattr(
        run_resume, "suspend_gate_presentation", checked_suspend,
    )

    gate_event = asyncio.Event()
    waiter = asyncio.create_task(
        wait_for_gate_presentation_or_pause(
            workflow, gate_event, state, "round_acceptance",
        )
    )
    ticks = {"n": 0}

    async def ticker():
        while True:
            ticks["n"] += 1
            await asyncio.sleep(0.01)

    tick_task = asyncio.create_task(ticker())
    pause_task = asyncio.create_task(
        run_resume._pause_analysis_locked(state.id, "owner")
    )
    try:
        try:
            await asyncio.wait_for(save_entered.wait(), timeout=2)
            assert workflow.landing_calls == 1, (
                "the Pause route must mark the landing before it freezes the "
                "clock and force-saves"
            )
            assert state.status == TaskStatus.PAUSED
            assert pause_in_progress(workflow, state) is True
            await asyncio.sleep(1.05)
            assert not waiter.done(), (
                "the gate deadline must not be consumed while the Pause is "
                "landing"
            )
            assert ticks["n"] >= 5
        finally:
            release_save.set()
            await asyncio.gather(pause_task, return_exceptions=True)

        response = pause_task.result()
        assert response.success is True
        assert state.status == TaskStatus.PAUSED
        assert not waiter.done()

        # Resume re-arms the same frozen remainder; only then may it expire,
        # and it expires exactly once.
        save_entered.clear()
        release_save.clear()
        resume_task = asyncio.create_task(run_resume._resume_analysis_locked(state.id, "owner"))
        try:
            await asyncio.wait_for(save_entered.wait(), timeout=2)
            await asyncio.sleep(1.05)
            assert AnalysisState.model_validate_json(saved_session.read_bytes()).status == TaskStatus.PAUSED
            assert not waiter.done()
        finally:
            release_save.set()
            await asyncio.wait_for(resume_task, timeout=2)
        assert resume_task.result().success
        assert AnalysisState.model_validate_json(saved_session.read_bytes()).status == TaskStatus.WAITING_INPUT
        assert await asyncio.wait_for(waiter, timeout=2) == "timeout"
        assert waiter.done()
    finally:
        tick_task.cancel()
        await asyncio.gather(tick_task, return_exceptions=True)
        if not waiter.done():
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)


@pytest.mark.asyncio
async def test_pause_save_failure_rolls_back_the_landing_and_rearms_the_clock(
    monkeypatch,
):
    """R1-04b: a refused Pause save restores the running gate clock."""
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume

    run_resume.bind_facade(lifecycle)
    state = _pause_state("r1-h1-pause-rollback")
    before_deadline = gate_presentation_deadline(state, "round_acceptance")
    workflow = _landing_workflow(state)
    save_entered = asyncio.Event()
    release_save = asyncio.Event()

    async def failing_save(session_id, saved_state, *, force=False):
        save_entered.set()
        await release_save.wait()
        raise RuntimeError("disk full")

    monkeypatch.setattr(
        run_resume,
        "bindings",
        SimpleNamespace(
            require_session_ownership=AsyncMock(return_value=state),
            workflows={state.id: workflow},
            _update_session_cache=AsyncMock(),
            async_save_session=failing_save,
        ),
    )

    gate_event = asyncio.Event()
    waiter = asyncio.create_task(
        wait_for_gate_presentation_or_pause(
            workflow, gate_event, state, "round_acceptance",
        )
    )
    pause_task = asyncio.create_task(
        run_resume._pause_analysis_locked(state.id, "owner")
    )
    try:
        try:
            await asyncio.wait_for(save_entered.wait(), timeout=2)
            assert workflow.landing_calls == 1
        finally:
            release_save.set()
            await asyncio.gather(pause_task, return_exceptions=True)

        with pytest.raises(HTTPException) as error:
            pause_task.result()
        assert error.value.status_code == 500

        assert state.status == TaskStatus.WAITING_INPUT
        assert state.pre_pause_status is None
        assert pause_in_progress(workflow, state) is False
        assert gate_presentation_deadline(state, "round_acceptance") is not None
        remaining = gate_presentation_remaining(state, "round_acceptance")
        assert remaining is not None and remaining >= 0
        assert before_deadline is not None

        # The rollback re-arms the original clock rather than leaving the gate
        # blocked behind the failed Pause.
        assert await asyncio.wait_for(waiter, timeout=2) == "timeout"
    finally:
        if not waiter.done():
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
