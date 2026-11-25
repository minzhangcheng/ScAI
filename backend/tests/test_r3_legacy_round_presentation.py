"""Exercise round-gate presentation persistence and supplementary reentry."""
import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from backend.services import gate_decisions
from backend.tests.test_gate_decisions_round import _Harness, _state, record_round_click


@pytest.mark.asyncio
async def test_supplement_reopens_round_with_a_new_instance_or_revision(monkeypatch):
    workflow = _Harness()
    state = _state(round_wait_seconds=60)
    clock = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(gate_decisions, "_utcnow", lambda: clock)
    completed = asyncio.Event()
    first = None

    async def supplement(current, request_id, target):
        nonlocal clock, first
        assert (request_id, target) == ("supp_test", "round")
        first = dict(gate_decisions.gate_context(current, "round_acceptance"))
        current.sandbox_state["supplementary_requests_v1"][request_id]["status"] = "settled"
        clock += timedelta(seconds=61)
        completed.set()

    async def sync(*args, **kwargs):
        return None

    workflow._send_state_sync = sync
    workflow._run_supplementary_analysis = supplement
    state.sandbox_state = {"supplementary_requests_v1": {
        "supp_test": {"request_id": "supp_test", "target": "round"},
    }}
    workflow._supplementary_queue.append(("supp_test", "round"))
    workflow._continue_event.set()
    waiter = asyncio.create_task(workflow._wait_for_user_input({"analysis_state": state}))
    try:
        await asyncio.wait_for(completed.wait(), timeout=3)
        for _ in range(50):
            await asyncio.sleep(0.01)
            current = gate_decisions.gate_context(state, "round_acceptance")
            if waiter.done() or current.get("deadline_at") != first.get("deadline_at"):
                break
        assert not waiter.done(), "an expired clock decided the next presentation"
        assert (current["instance_id"], current["presentation_revision"]) != (
            first["instance_id"], first["presentation_revision"],
        )
        assert gate_decisions.gate_presentation_remaining(state, "round_acceptance") == 60
        record_round_click(state)
        workflow._continue_event.set()
        await asyncio.wait_for(waiter, timeout=2)
        assert not any(record.actor == "timer" for record in state.gate_decision_records)
    finally:
        if not waiter.done():
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)


@pytest.mark.asyncio
async def test_waiting_round_persists_presentation_before_it_can_accept_input():
    workflow = _Harness()
    state = _state(round_wait_seconds=60)
    attempts = []

    async def refuse(current, change_type, **kwargs):
        context = gate_decisions.gate_context(current, "round_acceptance")
        if context.get("presentation_revision") and kwargs.get("raise_on_save_error"):
            attempts.append(context["instance_id"])
            raise OSError("presentation storage unavailable")

    workflow._send_state_sync = refuse
    workflow._continue_event.set()
    with pytest.raises(OSError, match="presentation storage unavailable"):
        await asyncio.wait_for(workflow._wait_for_user_input({"analysis_state": state}), 3)
    assert len(attempts) == 1
    assert not state.gate_decision_records
    assert not gate_decisions.gate_context(state, "round_acceptance").get("presentation_revision")
