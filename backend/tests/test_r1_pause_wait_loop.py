"""R1/H1: pause detection, the gate wait loop, and stale pause markers.

A persisted ``pre_pause_status`` is historical resume information, not evidence
that a Pause is landing.  Treating it as one made
``wait_for_gate_presentation_or_pause`` await an already-set ``_pause_event``
forever without yielding, which froze the whole backend.  The waiting tests use
a subprocess timeout so the busy loop cannot hang pytest.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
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
    rearm_gate_presentation,
)
from backend.services.legacy_state_sanitizer import sanitize_legacy_state
from backend.workflow.core import SingleCellAnalysisWorkflow
from backend.workflow.gate_protocol import (
    pause_in_progress,
    wait_for_gate_presentation_or_pause,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


# The child process is the existing busy loop: on the unfixed code the
# coroutine never yields, so an in-process ``asyncio.wait_for`` could not
# interrupt it.  Only an OS-level timeout is safe.
_SIGNAL_WHILE_STALE_MARKER_CHILD = r"""
import asyncio
import sys
from types import SimpleNamespace

from backend.models.schemas import AnalysisState, TaskStatus
from backend.services.gate_decisions import (
    begin_gate_context, publish_gate_presentation,
)
from backend.workflow.gate_protocol import wait_for_gate_presentation_or_pause


async def main():
    state = AnalysisState(
        user_id="owner",
        current_round=1,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        pre_pause_status=TaskStatus.WAITING_PLAN_REVIEW,
    )
    begin_gate_context(
        state, "plan_review", round_number=1, stage="stage1", plan_id="p1",
    )
    publish_gate_presentation(
        state, "plan_review", wait_seconds=60, plan_id="p1",
    )
    pause_event = asyncio.Event()
    pause_event.set()
    workflow = SimpleNamespace(
        _pause_event=pause_event,
        _pause_transition_event=asyncio.Event(),
    )
    gate_event = asyncio.Event()
    ticks = {"n": 0}

    async def ticker():
        while True:
            ticks["n"] += 1
            await asyncio.sleep(0.01)

    tick_task = asyncio.create_task(ticker())
    waiter = asyncio.create_task(
        wait_for_gate_presentation_or_pause(
            workflow, gate_event, state, "plan_review",
        )
    )
    await asyncio.sleep(0.2)
    if waiter.done():
        print("waiter returned before the signal:", waiter.result())
        return 3
    if ticks["n"] < 5:
        print("event loop did not advance; ticks=", ticks["n"])
        return 4
    gate_event.set()
    try:
        outcome = await asyncio.wait_for(waiter, timeout=2)
    except asyncio.TimeoutError:
        print("waiter did not observe the gate signal")
        return 5
    tick_task.cancel()
    await asyncio.gather(tick_task, return_exceptions=True)
    if outcome != "signaled":
        print("unexpected outcome:", outcome)
        return 6
    print("ok", ticks["n"])
    return 0


sys.exit(asyncio.run(main()))
"""


def _run_child(script: str, *, timeout: float = 20.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_REPO_ROOT),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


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
    """R1-01: a leftover marker with ``_pause_event`` set must not spin."""
    try:
        result = _run_child(_SIGNAL_WHILE_STALE_MARKER_CHILD)
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            "wait_for_gate_presentation_or_pause never yielded while a stale "
            "pre_pause_status was present; the backend event loop is blocked. "
            f"stdout={exc.stdout!r} stderr={exc.stderr!r}"
        )
    assert result.returncode == 0, (
        f"child failed (rc={result.returncode})\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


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
async def test_wait_until_resumed_yields_while_the_pause_is_landing():
    """R1-04 semantics: landing is a yielding wait, not a spin."""
    from backend.workflow.gate_protocol import clear_pause_markers, wait_until_resumed

    state = AnalysisState(
        user_id="owner",
        current_round=1,
        status=TaskStatus.WAITING_INPUT,
        pre_pause_status=TaskStatus.WAITING_INPUT,
    )
    workflow = object.__new__(SingleCellAnalysisWorkflow)
    workflow._pause_event = asyncio.Event()
    workflow._pause_event.set()
    workflow._pause_transition_event = asyncio.Event()
    workflow.begin_pause_landing()
    assert pause_in_progress(workflow, state) is True

    ticks = {"n": 0}

    async def ticker():
        while True:
            ticks["n"] += 1
            await asyncio.sleep(0.01)

    tick_task = asyncio.create_task(ticker())
    waiter = asyncio.create_task(wait_until_resumed(workflow, state))
    try:
        await asyncio.sleep(0.25)
        assert not waiter.done(), "landing must keep the gate waiting"
        assert ticks["n"] >= 10, "the wait must yield to the event loop"

        # A Pause that fails is rolled back: the landing marker and the
        # transition are cleared and the stale pause event is set.
        clear_pause_markers(state, workflow)
        workflow._pause_transition_event.clear()
        workflow._pause_event.set()
        await asyncio.wait_for(waiter, timeout=2)
        assert pause_in_progress(workflow, state) is False
    finally:
        tick_task.cancel()
        await asyncio.gather(tick_task, return_exceptions=True)
        if not waiter.done():
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)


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

    def begin_pause_landing():
        workflow.landing_calls += 1
        if real_begin is not None:
            real_begin(workflow)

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
    publish_gate_presentation(state, "round_acceptance", wait_seconds=0.2)
    return state


@pytest.mark.asyncio
async def test_pause_marks_the_landing_before_the_forced_save(monkeypatch):
    """R1-04: a slow Pause save must freeze the gate, not let it expire."""
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume

    run_resume.bind_facade(lifecycle)
    state = _pause_state("r1-h1-pause-landing")
    workflow = _landing_workflow(state)
    save_entered = asyncio.Event()
    release_save = asyncio.Event()

    async def slow_save(session_id, saved_state, *, force=False):
        save_entered.set()
        await release_save.wait()
        return True

    monkeypatch.setattr(
        run_resume,
        "bindings",
        SimpleNamespace(
            require_session_ownership=AsyncMock(return_value=state),
            workflows={state.id: workflow},
            _update_session_cache=AsyncMock(),
            async_save_session=slow_save,
        ),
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
            await asyncio.sleep(0.15)
            assert not waiter.done(), (
                "the gate deadline must not be consumed while the Pause is "
                "landing"
            )
            assert ticks["n"] >= 5
        finally:
            release_save.set()
            if not pause_task.done():
                await asyncio.gather(pause_task, return_exceptions=True)

        response = pause_task.result()
        assert response.success is True
        assert state.status == TaskStatus.PAUSED
        assert not waiter.done()

        # Resume re-arms the same frozen remainder; only then may it expire,
        # and it expires exactly once.
        assert rearm_gate_presentation(state, "round_acceptance") is True
        state.status = TaskStatus.WAITING_INPUT
        workflow.signal_resume()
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
            if not pause_task.done():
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
