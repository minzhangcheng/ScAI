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
