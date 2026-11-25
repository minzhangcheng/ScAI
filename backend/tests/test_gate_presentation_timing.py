"""Server-owned gate presentation timing: one frozen deadline, pause-aware."""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from backend.models.schemas import AnalysisState, TaskStatus
from backend.services.gate_decisions import (
    begin_gate_context,
    gate_presentation_deadline,
    gate_presentation_error,
    gate_presentation_remaining,
    publish_gate_presentation,
    rearm_gate_presentation,
    suspend_gate_presentation,
)
from backend.workflow.gate_protocol import (
    pause_in_progress,
    wait_for_escalation_or_pause,
    wait_for_gate_presentation_or_pause,
)


def _state() -> AnalysisState:
    state = AnalysisState(user_id="owner", current_round=1)
    begin_gate_context(
        state, "plan_review", round_number=1, stage="stage1", plan_id="p1",
    )
    return state


def _publish(state, wait_seconds=30):
    return publish_gate_presentation(
        state, "plan_review", wait_seconds=wait_seconds, plan_id="p1",
    )


def test_publish_freezes_one_deadline_without_grace():
    state = _state()
    before = datetime.now(timezone.utc)
    context = _publish(state, wait_seconds=30)
    after = datetime.now(timezone.utc)
    deadline = gate_presentation_deadline(state, "plan_review")
    assert deadline is not None
    assert (
        before.timestamp() + 29 <= deadline.timestamp() <= after.timestamp() + 31
    )
    assert context["presentation_revision"] == 1
    assert context["origin_required"] is True
    assert context["requires_explicit_user"] is False
    assert gate_presentation_remaining(state, "plan_review") <= 31
    assert gate_presentation_remaining(state, "plan_review") > 25

    republished = _publish(state, wait_seconds=10)
    assert republished["presentation_revision"] == 2
    remaining = gate_presentation_remaining(state, "plan_review")
    assert 8 <= remaining <= 11


def test_manual_wait_has_no_deadline():
    state = _state()
    context = _publish(state, wait_seconds=-1)
    assert context["deadline_at"] is None
    assert gate_presentation_remaining(state, "plan_review") is None


def test_hard_wait_forces_manual_deadline():
    state = _state()
    context = publish_gate_presentation(
        state, "plan_review", wait_seconds=30, plan_id="p1",
        hard_wait=True, hard_wait_reason="cohort",
    )
    assert context["deadline_at"] is None
    assert context["hard_wait"] is True
    assert context["requires_explicit_user"] is True


def test_pause_freezes_the_remainder_and_resume_reads_it_back():
    state = _state()
    _publish(state, wait_seconds=60)
    remaining_before = gate_presentation_remaining(state, "plan_review")
    assert suspend_gate_presentation(state, "plan_review") is True
    assert gate_presentation_deadline(state, "plan_review") is None
    frozen = gate_presentation_remaining(state, "plan_review")
    assert frozen == pytest.approx(remaining_before, abs=1.0)

    assert rearm_gate_presentation(state, "plan_review") is True
    rearmed = gate_presentation_remaining(state, "plan_review")
    # Resume re-arms the same remainder; it does not add time.
    assert rearmed <= frozen + 0.5
    assert rearmed >= frozen - 1.0


def test_presentation_error_requires_current_instance_and_revision():
    state = _state()
    context = _publish(state, wait_seconds=30)
    instance = context["instance_id"]

    assert gate_presentation_error(
        state, "plan_review",
        instance_id=None, presentation_revision=1,
    ) == "stale_gate_instance"
    assert gate_presentation_error(
        state, "plan_review",
        instance_id=instance, presentation_revision=context["presentation_revision"],
    ) is None
    assert gate_presentation_error(
        state, "plan_review",
        instance_id="other", presentation_revision=1,
    ) == "stale_gate_instance"
    assert gate_presentation_error(
        state, "plan_review",
        instance_id=instance, presentation_revision=0,
    ) == "stale_presentation_revision"
    assert gate_presentation_error(
        state, "plan_review",
        instance_id=instance,
        presentation_revision=context["presentation_revision"],
        plan_id="other",
    ) == "stale_presentation_plan"


def test_missing_context_is_reported_as_missing_presentation():
    state = AnalysisState(user_id="owner", current_round=1)
    assert gate_presentation_error(
        state, "plan_review",
        instance_id="x", presentation_revision=1,
    ) == "missing_presentation"


@pytest.mark.asyncio
async def test_expiry_is_rejected_when_pause_lands_while_the_clock_runs():
    state = _state()
    _publish(state, wait_seconds=0.05)
    workflow = SimpleNamespace(
        _pause_event=asyncio.Event(),
        _pause_transition_event=asyncio.Event(),
    )
    workflow._pause_event.set()
    gate_event = asyncio.Event()

    waiter = asyncio.create_task(
        wait_for_gate_presentation_or_pause(
            workflow, gate_event, state, "plan_review",
        )
    )
    await asyncio.sleep(0)

    # Pause lands before the deadline fires and freezes the remainder.
    assert suspend_gate_presentation(state, "plan_review") is True
    state.status = TaskStatus.PAUSED
    workflow._pause_event.clear()
    workflow._pause_transition_event.set()

    await asyncio.sleep(0.2)
    assert not waiter.done(), "expiry must not act behind an active pause"
    assert pause_in_progress(workflow, state)

    # Resume re-arms the same remainder; only then may the clock expire.
    assert rearm_gate_presentation(state, "plan_review") is True
    state.status = TaskStatus.WAITING_PLAN_REVIEW
    workflow._pause_transition_event.clear()
    workflow._pause_event.set()
    assert await asyncio.wait_for(waiter, timeout=2) == "timeout"


@pytest.mark.asyncio
@pytest.mark.parametrize("already_signaled", [False, True])
async def test_gate_signal_arriving_during_pause_is_delivered_after_resume(already_signaled):
    from backend.workflow.core import SingleCellAnalysisWorkflow

    state = _state()
    _publish(state, wait_seconds=60)
    assert suspend_gate_presentation(state, "plan_review") is True
    state.status = TaskStatus.PAUSED
    workflow = SimpleNamespace(
        _pause_event=asyncio.Event(),
        _pause_transition_event=asyncio.Event(),
    )
    workflow._pause_transition_event.set()
    gate_event = asyncio.Event()
    if already_signaled:
        gate_event.set()

    waiter = asyncio.create_task(
        wait_for_gate_presentation_or_pause(
            workflow, gate_event, state, "plan_review",
        )
    )
    await asyncio.sleep(0)
    assert not waiter.done()

    gate_event.set()
    await asyncio.sleep(0)
    assert not waiter.done()
    state.status = TaskStatus.WAITING_PLAN_REVIEW
    SingleCellAnalysisWorkflow.signal_resume(workflow)
    assert await asyncio.wait_for(waiter, timeout=2) == "signaled"


@pytest.mark.asyncio
async def test_expiry_during_pause_landing_returns_paused(monkeypatch):
    """A deadline expiring while a Pause lands must not consume the gate."""
    import backend.workflow.gate_protocol as gp

    state = AnalysisState(
        user_id="owner", current_round=1, status=TaskStatus.RUNNING,
    )
    begin_gate_context(
        state, "annotation", round_number=1, stage="stage1",
    )
    row = SimpleNamespace(
        status="open",
        gate="annotation",
        deadline_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        paused_remaining_seconds=None,
    )
    workflow = SimpleNamespace(
        _pause_event=asyncio.Event(),
        _pause_transition_event=asyncio.Event(),
    )

    async def fake_wait(tasks, timeout=None, return_when=None):
        # The Pause lands in the same tick as the expiry check.
        state.status = TaskStatus.PAUSED
        return set(), set()

    monkeypatch.setattr(gp.asyncio, "wait", fake_wait)
    outcome = await asyncio.wait_for(
        wait_for_escalation_or_pause(workflow, asyncio.Event(), state, row),
        timeout=2,
    )
    assert outcome == "paused"


@pytest.mark.asyncio
async def test_expiry_wait_respects_the_pause_landing_gap():
    """The route marks the landing before it freezes the clock.

    A deadline that fires in the await gap must not let the expiry path
    consume the row.  ``pre_pause_status`` is restart bookkeeping, not a
    landing signal; the workflow's in-memory marker owns that role.
    """
    from backend.workflow.core import SingleCellAnalysisWorkflow
    from backend.workflow.gate_protocol import clear_pause_markers

    state = _state()
    _publish(state, wait_seconds=0.05)
    workflow = object.__new__(SingleCellAnalysisWorkflow)
    workflow._pause_event = asyncio.Event()
    workflow._pause_transition_event = asyncio.Event()
    workflow.begin_pause_landing()
    # The cooperative gate can still look "set" while the Pause is landing.
    workflow._pause_event.set()
    assert pause_in_progress(workflow, state) is True

    gate_event = asyncio.Event()
    waiter = asyncio.create_task(
        wait_for_gate_presentation_or_pause(
            workflow, gate_event, state, "plan_review",
        )
    )
    await asyncio.sleep(0)
    # Now the freeze lands, before workflow.pause() sets its transition event.
    assert suspend_gate_presentation(state, "plan_review") is True
    await asyncio.sleep(0.15)
    assert not waiter.done(), "expiry must wait while the pause is landing"

    # Resume clears the landing marker and releases the waiter; only then may
    # the frozen/overshot clock report a timeout.
    assert rearm_gate_presentation(state, "plan_review") is True
    state.status = TaskStatus.WAITING_PLAN_REVIEW
    clear_pause_markers(state, workflow)
    workflow._pause_transition_event.clear()
    workflow._pause_event.set()
    assert await asyncio.wait_for(waiter, timeout=2) == "timeout"
