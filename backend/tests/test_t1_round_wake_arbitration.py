"""T1 plan §4.3: legacy round-gate wake arbitration (P2).

Every wake of the legacy round gate -- timer expiry, zero wait, or a bare
signal -- is decided by ``_decide_round_wake`` under the per-session receipt
lock.  These tests drive the production arbitration, the real receipt API, the
real Pause/Resume routes, and a real ``state_callback`` that writes the session
JSON to a temporary directory and reloads it from disk.  No arbitration step is
mocked; only the workflow shell (a real
``SingleCellAnalysisWorkflow`` allocated without its heavy constructor) and the
routing classifier are stood in.
"""
from __future__ import annotations

import asyncio
import logging
import json
from collections import deque
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.constants import GATE_DIRECTION_SELECTION, GATE_ROUND_WAIT
from backend.models.schemas import AnalysisPhase, AnalysisState, TaskStatus
from backend.services.gate_decisions import (
    begin_gate_context,
    gate_context,
    gate_presentation_remaining,
    publish_gate_presentation,
)
from backend.services.gate_presentation import presentation_error
from backend.services.gate_receipts import (
    answer_digest,
    pending_answer,
    record_pending_answer,
    withdraw_pending_answer,
)
from backend.state import get_receipt_lock, get_session_lock
from backend.workflow.core import SingleCellAnalysisWorkflow
from backend.workflow.synthesis_parts import phases

GATE = "round_acceptance"


@pytest.fixture(autouse=True)
def _phases_facade(monkeypatch, tmp_path):
    """Bind the small facade subset these paths read (production binds these)."""

    from backend.workflow import synthesis
    from backend.services import session_store
    from backend.routes import websockets
    from backend.routes.websocket_parts import analysis_connection

    phases.bind_facade(synthesis)
    analysis_connection.bind_facade(websockets)
    path = tmp_path / "session.json"

    def write(_session_id, payload):
        path.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(session_store, "_externalize_and_write", write)
    yield


class _Disk:
    """A real JSON session file used as the workflow's state callback."""

    def __init__(self, path):
        self.path = path
        self.writes = 0

    async def save(self, current):
        from backend.services.session_store import async_save_session
        assert await async_save_session(current.id, current, force=True)
        self.writes += 1
        return True

    def load(self):
        return AnalysisState.model_validate_json(self.path.read_text())


class _Harness(SingleCellAnalysisWorkflow):
    """A real workflow shell with only the wait/pause dependencies populated."""

    def __init__(self, state, disk):
        self.session_id = state.id
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        self._pause_transition_event = asyncio.Event()
        self._continue_event = asyncio.Event()
        self._annotation_event = asyncio.Event()
        self._plan_review_event = asyncio.Event()
        self._species_event = asyncio.Event()
        self._species_user_response = None
        self._current_analysis_state = state
        self._current_graph_state = {"analysis_state": state}
        self._pause_landing = False
        self._supplementary_queue = deque()
        self._native_presentation_seen = set()
        self._llm_failure_events = {}
        self._llm_failure_actions = {}
        self._llm_failure_generations = {}
        self.sandbox = None
        self.pi_agent = None
        self.config = SimpleNamespace(max_rounds=2)
        self.compiled_graph = SimpleNamespace(
            aget_state=AsyncMock(return_value=SimpleNamespace(values={})),
        )
        # Real seam: the workflow saves through its state callback.
        from backend.state import workflows, sessions
        from backend.routes.websocket_parts import analysis_connection
        sessions[state.id] = state
        workflows[state.id] = self
        self.state_callback = analysis_connection.make_workflow_state_callback(
            state.id, lambda: self, get_session_lock(state.id),
        )
        self.message_callback = AsyncMock()
        self._disk = disk
        self.bioinformatics_agent = SimpleNamespace(_pause_turn_lock=None)

    def _signal_resume_fallback(self):
        self._pause_transition_event.clear()
        self._pause_event.set()


def _force_legacy(state):
    mandate = getattr(state, "research_mandate", None)
    if mandate is not None and hasattr(mandate, "autonomy"):
        try:
            mandate.autonomy = "legacy"
        except (TypeError, ValueError):
            pass


def _round_state(state_id, *, wait_seconds=1):
    state = AnalysisState(
        id=state_id,
        user_id="owner",
        current_round=1,
        status=TaskStatus.WAITING_INPUT,
        plan_format="text",
    )
    _force_legacy(state)
    begin_gate_context(state, GATE, round_number=1, stage="exploration")
    publish_gate_presentation(state, GATE, wait_seconds=wait_seconds)
    return state


def _identity(state):
    context = gate_context(state, GATE)
    return (context["instance_id"], context["presentation_revision"])


def _due(state):
    """Make the frozen clock truly due without sleeping for it."""
    context = gate_context(state, GATE)
    context["deadline_at"] = (
        datetime.now(timezone.utc) - timedelta(seconds=0.5)
    ).isoformat()
    context["paused_remaining_seconds"] = None


def _actions(state):
    return [
        (record.actor, dict(record.action or {}).get("action"))
        for record in state.gate_decision_records
    ]


def _release_pause(workflow, state):
    from backend.workflow.gate_protocol import clear_pause_markers

    clear_pause_markers(state, workflow)
    workflow._pause_transition_event.clear()
    workflow._pause_event.set()


async def _wake(workflow, state, outcome, waited="current"):
    if waited == "current":
        waited = phases._round_wait_identity(state)
    return await phases._decide_round_wake(
        workflow, {"analysis_state": state}, state,
        waited=waited, outcome=outcome,
    )


async def _record_answer_locked(state, disk, *, text, client_request_id):
    """The durable half of ``/human-input`` while the caller owns the lock."""
    context = gate_context(state, GATE)
    answer = record_pending_answer(
        state, GATE,
        instance_id=context["instance_id"],
        presentation_revision=context["presentation_revision"],
        digest=answer_digest(text=text),
        text=text,
        client_request_id=client_request_id,
        actor="user",
    )
    await disk.save(state)
    return answer


async def _submit_human_input(workflow, state, disk, *, text, identity):
    from backend.models.api_requests import HumanInputRequest
    from backend.routes import interaction
    return await interaction.send_human_input(
        state.id, SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)),
        HumanInputRequest(message=text, origin="user", gate_instance_id=identity[0],
                          presentation_revision=identity[1], client_request_id="r3-race-click"),
    )


def _save_adapter(disk):
    async def save(_session_id, current, *, force=False):
        return await disk.save(current)

    return save


async def _pause_through_route(state):
    from backend.routes.lifecycle_parts import run_resume
    return await run_resume.pause_analysis(
        state.id, SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)),
    )


async def _resume_through_route(state):
    from backend.routes.lifecycle_parts import run_resume
    return await run_resume.resume_analysis(
        state.id, SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)),
    )


@pytest.mark.asyncio
async def test_t1_11_pause_queued_behind_receipt_lock_never_lets_timer_decide(
    monkeypatch, tmp_path,
):
    """T1-11: a queued Pause owns the gate; Resume expires the frozen remainder once."""
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume

    run_resume.bind_facade(lifecycle)
    state = _round_state("t1-11")
    disk = _Disk(tmp_path / "session.json")
    disk.path.write_text(state.model_dump_json())
    workflow = _Harness(state, disk)

    # A clock that is not yet due never decides.
    assert await _wake(workflow, state, "timeout") == phases.ROUND_WAKE_REWAIT
    assert not state.gate_decision_records

    monkeypatch.setattr(run_resume, "bindings", SimpleNamespace(
        validate_session_id=lambda sid: None,
        require_session_ownership=AsyncMock(return_value=state),
        workflows={state.id: workflow},
        _update_session_cache=AsyncMock(),
        async_save_session=_save_adapter(disk),
        assert_recovery_clear=lambda *_a, **_k: None,
    ))
    monkeypatch.setattr(
        run_resume, "is_live_runtime_continuation_safe", lambda *_: True,
    )

    # Another request holds the receipt lock while the Pause queues and the
    # deadline passes.
    lock = get_receipt_lock(state.id)
    await lock.acquire()
    pause_task = asyncio.create_task(_pause_through_route(state))
    try:
        await asyncio.sleep(1.15)
        assert not pause_task.done(), (
            "the Pause must stay queued behind the receipt lock"
        )
    finally:
        lock.release()
    response = await asyncio.wait_for(pause_task, 5)
    assert response.success is True
    assert state.status == TaskStatus.PAUSED
    assert disk.load().status == TaskStatus.PAUSED

    # The gate now takes the lock: the Pause outranks the expired clock.
    assert await _wake(workflow, state, "timeout") == phases.ROUND_WAKE_WAIT
    assert state.status == TaskStatus.PAUSED
    assert not state.gate_decision_records
    assert not disk.load().gate_decision_records

    resumed = await asyncio.wait_for(_resume_through_route(state), 5)
    assert resumed.success is True
    assert state.status != TaskStatus.PAUSED
    remaining = gate_presentation_remaining(state, GATE)
    assert remaining is not None and remaining <= 0.5

    assert await _wake(workflow, state, "timeout") == phases.ROUND_WAKE_DECIDED
    assert await _wake(workflow, state, "timeout") == phases.ROUND_WAKE_RECORDED
    assert _actions(state) == [("timer", "continue")]
    saved = disk.load()
    assert _actions(saved) == [("timer", "continue")]
    assert len(saved.gate_decision_records) == 1


@pytest.mark.asyncio
async def test_t1_12_pause_owned_receipt_defers_timer_and_applies_once(tmp_path):
    """T1-12: a paused pending answer is never consumed by the timer."""
    state = _round_state("t1-12")
    disk = _Disk(tmp_path / "session.json")
    workflow = _Harness(state, disk)
    context = gate_context(state, GATE)
    record_pending_answer(
        state, GATE,
        instance_id=context["instance_id"],
        presentation_revision=context["presentation_revision"],
        digest=answer_digest(text="keep both arms"),
        text="keep both arms",
        client_request_id="t1-12-click",
        actor="user",
    )
    disk.path.write_text(state.model_dump_json())
    _due(state)

    workflow._pause_landing = True
    workflow._pause_transition_event.set()
    assert await _wake(workflow, state, "timeout") == phases.ROUND_WAKE_WAIT
    assert not state.gate_decision_records
    assert pending_answer(state, GATE) is not None
    assert not disk.load().gate_decision_records

    _release_pause(workflow, state)
    assert await _wake(workflow, state, "timeout") == phases.ROUND_WAKE_APPLIED
    assert await _wake(workflow, state, "timeout") == phases.ROUND_WAKE_RECORDED
    assert _actions(state) == [("user", "continue")]
    assert pending_answer(state, GATE) is None
    saved = disk.load()
    assert _actions(saved) == [("user", "continue")]
    assert saved.pending_human_input == "keep both arms"


@pytest.mark.asyncio
async def test_t1_13_republished_presentation_retires_the_timers_clock(tmp_path):
    """T1-13: a withdrawal that republishes is not decided by the retired wait."""
    state = _round_state("t1-13")
    disk = _Disk(tmp_path / "session.json")
    workflow = _Harness(state, disk)
    context = gate_context(state, GATE)
    instance_id = context["instance_id"]
    revision = context["presentation_revision"]
    waited = (instance_id, revision)
    record_pending_answer(
        state, GATE,
        instance_id=instance_id, presentation_revision=revision,
        digest=answer_digest(text="withdraw me"),
        text="withdraw me", client_request_id="t1-13-click", actor="user",
    )
    withdraw_pending_answer(
        state, GATE,
        instance_id=instance_id, presentation_revision=revision,
        client_request_id="t1-13-click", reason="withdrawn",
    )
    fresh = publish_gate_presentation(state, GATE, wait_seconds=1)
    assert fresh["presentation_revision"] != revision
    disk.path.write_text(state.model_dump_json())
    _due(state)

    assert await _wake(
        workflow, state, "timeout", waited=waited,
    ) == phases.ROUND_WAKE_REWAIT
    assert not state.gate_decision_records
    assert not disk.load().gate_decision_records

    # Only a fresh wake of the new presentation may decide it.
    assert await _wake(workflow, state, "timeout") == phases.ROUND_WAKE_DECIDED
    assert _actions(state) == [("timer", "continue")]


@pytest.mark.asyncio
async def test_t1_14_zero_wait_does_not_continue_while_the_pause_lands(
    monkeypatch, tmp_path,
):
    """T1-14: zero wait waits out a landing Pause, then continues exactly once."""
    from backend.workflow import gate_recovery

    state = _round_state("t1-14", wait_seconds=0)
    state.round_wait_seconds = 0
    disk = _Disk(tmp_path / "session.json")
    workflow = _Harness(state, disk)
    monkeypatch.setattr(
        phases, "round_boundary_gate",
        lambda *_a, **_k: GATE_ROUND_WAIT, raising=False,
    )
    monkeypatch.setattr(
        gate_recovery, "bind_cold_gate_state",
        lambda _workflow, graph_state, _node: graph_state,
    )
    workflow._pause_landing = True
    workflow._pause_transition_event.set()

    task = asyncio.create_task(
        phases._wait_for_user_input(workflow, {"analysis_state": state})
    )
    try:
        await asyncio.sleep(0.15)
        assert not task.done(), (
            "zero wait continued while the Pause was still landing"
        )
        assert not state.gate_decision_records
        _release_pause(workflow, state)
        result = await asyncio.wait_for(task, 3)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert result["analysis_state"] is state
    assert _actions(state) == [("timer", "continue")]
    assert _actions(disk.load()) == [("timer", "continue")]
    assert len(disk.load().gate_decision_records) == 1


@pytest.mark.asyncio
async def test_t1_15_stop_and_summarize_signal_exits_without_a_continue(tmp_path):
    """T1-15: the signal a Stop leaves behind exits on the recorded stop."""
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume

    run_resume.bind_facade(lifecycle)
    state = _round_state("t1-15")
    disk = _Disk(tmp_path / "session.json")
    workflow = _Harness(state, disk)
    run_resume._record_stop_decision(state, GATE, {"action": "stop"})
    disk.path.write_text(state.model_dump_json())
    workflow._continue_event.set()

    assert await _wake(workflow, state, "signaled") == phases.ROUND_WAKE_RECORDED
    assert await _wake(workflow, state, "signaled") == phases.ROUND_WAKE_RECORDED
    assert _actions(state) == [("user", "stop")]
    saved = disk.load()
    assert _actions(saved) == [("user", "stop")]
    assert len(saved.gate_decision_records) == 1


@pytest.mark.asyncio
async def test_t1_16a_timer_committed_first_makes_the_late_answer_a_409(tmp_path):
    """T1-16 (timer first): the late click is refused and disk keeps one decision."""
    state = _round_state("t1-16a")
    disk = _Disk(tmp_path / "session.json")
    workflow = _Harness(state, disk)
    identity = _identity(state)
    disk.path.write_text(state.model_dump_json())
    _due(state)

    assert await _wake(workflow, state, "timeout") == phases.ROUND_WAKE_DECIDED
    committed = disk.load()
    assert _actions(committed) == [("timer", "continue")]

    with pytest.raises(HTTPException) as rejected:
        await _submit_human_input(
            workflow, state, disk, text="too late", identity=identity,
        )
    assert rejected.value.status_code == 409
    saved = disk.load()
    assert _actions(saved) == [("timer", "continue")]
    assert len(saved.gate_decision_records) == 1
    assert pending_answer(state, GATE) is None


@pytest.mark.asyncio
async def test_t1_16b_user_receipt_first_wins_the_receipt_lock(tmp_path):
    """T1-16 (user first): the gate applies the receipt, never a timer decision."""
    state = _round_state("t1-16b")
    disk = _Disk(tmp_path / "session.json")
    workflow = _Harness(state, disk)
    disk.path.write_text(state.model_dump_json())
    _due(state)

    lock = get_receipt_lock(state.id)
    await lock.acquire()
    try:
        timer = asyncio.create_task(_wake(workflow, state, "timeout"))
        await asyncio.sleep(0.02)
        assert not timer.done(), "the timer must wait for the receipt lock"
        # The user's /human-input commits its durable receipt first.
        await _record_answer_locked(
            state, disk, text="user first", client_request_id="t1-16b-click",
        )
    finally:
        lock.release()

    assert await asyncio.wait_for(timer, 3) == phases.ROUND_WAKE_APPLIED
    assert await _wake(workflow, state, "timeout") == phases.ROUND_WAKE_RECORDED
    saved = disk.load()
    assert _actions(saved) == [("user", "continue")]
    assert len(saved.gate_decision_records) == 1
    assert saved.pending_human_input == "user first"
