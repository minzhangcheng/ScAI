"""Manual-mode _wait_for_user_input signal handling regressions."""
import asyncio
import types

import pytest

from backend.models.schemas import AnalysisPhase, AnalysisState, TaskStatus
from backend.workflow.synthesis import SynthesisMixin


class _Harness(SynthesisMixin):
    def __init__(self):
        self.session_id = "sess"
        self.config = types.SimpleNamespace(max_rounds=5)
        self._continue_event = asyncio.Event()
        self._supplementary_queue = []
        self.sent = []

    async def _send_state_sync(self, state, change_type, **kwargs):
        self.sent.append((state.status, change_type))
        if change_type == "waiting_input" and self._continue_event.is_set():
            from backend.tests.test_gate_decisions_round import record_round_click
            record_round_click(state)

    def _set_status(self, state, status):
        state.status = status


@pytest.mark.asyncio
async def test_signal_during_supplementary_not_lost():
    from backend.workflow.synthesis import _consume_signal_then_clear

    event = asyncio.Event()
    event.set()
    await event.wait()
    _consume_signal_then_clear(event)
    assert not event.is_set()

    event.set()

    try:
        await asyncio.wait_for(event.wait(), timeout=0.2)
    except asyncio.TimeoutError:
        pytest.fail("Signal received during handling was lost — wait() blocked")


@pytest.mark.asyncio
async def test_received_continue_immediately_leaves_waiting_status():
    workflow = _Harness()
    state = AnalysisState(
        name="t",
        user_id="u",
        initial_instruction="o",
        current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
        round_wait_seconds=-1,
    )
    workflow._continue_event.set()

    await workflow._wait_for_user_input({"analysis_state": state})

    assert state.status == TaskStatus.RUNNING
    # The manual presentation is now persisted before the wait, so the
    # forwarded continue is the final event rather than the only one.
    assert workflow.sent[-1][0] == TaskStatus.RUNNING

@pytest.mark.asyncio
async def test_foundation_gate_rechecks_sources_and_resumes_the_same_round(monkeypatch):
    from unittest.mock import AsyncMock
    from backend.services import plan_scope
    from backend.workflow.routing import RoutingMixin

    workflow = _Harness()
    workflow._send_state_sync = AsyncMock()
    state = AnalysisState(
        user_id="u", current_round=2, analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT, round_wait_seconds=0,
        foundation_evidence_pending={"missing": ["Round 1 evidence"]},
    )
    # An early frontend signal alone cannot satisfy the missing prerequisite.
    workflow._continue_event.set()
    evidence = {"available": False}
    monkeypatch.setattr(plan_scope, "foundation_evidence_report", lambda _state: evidence)
    task = asyncio.create_task(workflow._wait_for_user_input({"analysis_state": state}))
    await asyncio.sleep(0)
    assert not task.done()
    assert not workflow._continue_event.is_set()
    from backend.routes._helpers import mark_gate_action_received

    await mark_gate_action_received(state)
    workflow._continue_event.set()
    await asyncio.sleep(0)
    assert not task.done()
    assert state.status == TaskStatus.WAITING_INPUT
    evidence["available"] = True
    workflow._continue_event.set()
    resumed = await asyncio.wait_for(task, timeout=1)
    assert state.current_round == 2
    assert RoutingMixin._after_input_wait(workflow, resumed) == "resume_planning"
    assert state.status == TaskStatus.RUNNING

@pytest.mark.asyncio
async def test_foundation_gate_save_failure_keeps_prior_wait_state(monkeypatch):
    from unittest.mock import AsyncMock
    from backend.services import plan_scope

    workflow = _Harness()
    workflow._send_state_sync = AsyncMock(side_effect=OSError("synthetic save failure"))
    state = AnalysisState(
        user_id="u", current_round=2, status=TaskStatus.WAITING_INPUT,
        foundation_evidence_pending={"missing": ["Round 1 evidence"]},
    )
    monkeypatch.setattr(plan_scope, "foundation_evidence_report", lambda _: {"available": True})
    with pytest.raises(OSError):
        await workflow._wait_for_user_input({"analysis_state": state})
    assert state.current_round == 2
    assert state.status == TaskStatus.WAITING_INPUT
