"""R1/H7: a pause freezes batch-review timers, including a zero remainder.

``paused_remaining_seconds`` is written for every Pause, so a wait that only
honours the pause when that field is missing never waits at all.  A frozen
remainder of ``0.0`` is still a freeze: the answer may only be applied after
the Resume is durable.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    EscalationOption,
    EscalationQuestion,
    ResearchMandate,
    RoundLoopState,
    TaskStatus,
)
from backend.models.schema_parts.round_loop import PendingBatchReview
from backend.services.escalations import (
    build_batch_review_escalation,
    rearm_paused_timer,
)
from backend.workflow.agent_nodes import text_plan_batch


def _state() -> AnalysisState:
    return AnalysisState(
        user_id="u",
        plan_format="text",
        current_round=1,
        status=TaskStatus.WAITING_INPUT,
        round_loop=RoundLoopState(phase="reviewing"),
        current_plan=AnalysisPlan(
            id="plan-1",
            phase="exploration",
            stage="stage1",
            body="# Plan\n\nQC and cluster.",
            steps=[],
            status="approved",
        ),
    )


def _pending() -> PendingBatchReview:
    return PendingBatchReview(
        batch_id="batch-1",
        dispatch_id="dispatch-1",
        round_number=1,
        budget_scope="r1:stage1",
        plan_id="plan-1",
        review_id="review-1",
        mandate_snapshot=ResearchMandate(
            autonomy="legacy", soft_escalation_timeout_seconds=-1,
        ),
    )


def _row(*, paused_remaining=None):
    state = _state()
    row = build_batch_review_escalation(
        state,
        dispatch_id="dispatch-1",
        review_id="review-1",
        batch_id="batch-1",
        question=EscalationQuestion(
            text="Review the batch",
            options=[
                EscalationOption(
                    label="Continue to Stage 2",
                    description="",
                    action={
                        "control_action": "close_review",
                        "continuation": "stage2_planning",
                    },
                ),
            ],
            recommended=0,
            why_asking="The batch needs a decision.",
            impact_if_wrong="The wrong choice spends work.",
        ),
        mandate=ResearchMandate(
            autonomy="legacy", soft_escalation_timeout_seconds=-1,
        ),
        proposed_category="judgement",
        round_number=1,
        stage="stage1",
        round_wait_seconds=0,
    )
    if paused_remaining is not None:
        row.paused_remaining_seconds = float(paused_remaining)
        row.deadline_at = None
    return state, row


def _workflow(*, paused_landing: bool):
    workflow = SimpleNamespace(
        _pause_event=asyncio.Event(),
        _pause_transition_event=asyncio.Event(),
        _batch_review_event=asyncio.Event(),
    )
    if paused_landing:
        workflow._pause_transition_event.set()
    else:
        workflow._pause_event.set()
    return workflow


async def _persist(owner, state):
    return True


@pytest.mark.asyncio
async def test_failed_timer_save_cannot_undo_concurrent_pause(monkeypatch, tmp_path):
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume

    state, row = _row()
    state.escalations.append(row)
    saving = asyncio.Event()
    finish = asyncio.Event()
    snapshot = tmp_path / "session.json"

    async def failed_timer_write(owner, saved_state):
        saving.set()
        await finish.wait()
        return False

    async def save_pause(session_id, saved_state, *, force):
        assert force
        snapshot.write_text(saved_state.model_dump_json())
        return True

    run_resume.bind_facade(lifecycle)
    monkeypatch.setattr(run_resume, "bindings", SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state), workflows={},
        validate_session_id=lambda _: None, _update_session_cache=AsyncMock(),
        async_save_session=save_pause,
    ))
    monkeypatch.setattr(text_plan_batch, "persist_review_state", failed_timer_write)
    timer = asyncio.create_task(text_plan_batch._wait_for_batch_answer(
        _workflow(paused_landing=False), state, row, _pending(),
    ))
    await asyncio.wait_for(saving.wait(), timeout=2)
    pause = asyncio.create_task(run_resume.pause_analysis(
        state.id, SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)),
    ))
    try:
        await asyncio.sleep(0)
    finally:
        finish.set()
    timer_outcome, response = await asyncio.wait_for(
        asyncio.gather(timer, pause, return_exceptions=True), timeout=3,
    )
    assert isinstance(timer_outcome, RuntimeError)
    assert response.success
    reloaded = AnalysisState.model_validate_json(snapshot.read_bytes())
    assert state.status == reloaded.status == TaskStatus.PAUSED
    assert row.status == reloaded.escalations[0].status == "open"
    assert row.paused_remaining_seconds == reloaded.escalations[0].paused_remaining_seconds == 0.0


@pytest.mark.asyncio
async def test_zero_remaining_timer_waits_while_the_pause_is_landing(
    monkeypatch,
):
    """R1-12: a frozen 0.0 remainder must not be consumed during the Pause."""
    state, row = _row(paused_remaining=0.0)
    state.escalations.append(row)
    pending = _pending()
    workflow = _workflow(paused_landing=True)
    monkeypatch.setattr(text_plan_batch, "persist_review_state", _persist)

    waiter = asyncio.create_task(
        text_plan_batch._wait_for_batch_answer(workflow, state, row, pending)
    )
    try:
        await asyncio.sleep(0.2)
        assert row.status == "open", "the timer consumed the answer during Pause"
        assert not waiter.done()
        assert row.answered_by is None

        # Resume is durable: re-arm the frozen remainder, then release the
        # pause gate.  The timer may expire exactly once after that.
        rearm_paused_timer(row)
        workflow._pause_transition_event.clear()
        workflow._pause_event.set()
        await asyncio.wait_for(waiter, timeout=2)
    finally:
        if not waiter.done():
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)

    assert row.status == "timed_out"
    assert row.answered_by == "timer"
    assert row.answer["control_action"] == "close_review"
    assert row.resolution_phase == "received"


@pytest.mark.asyncio
async def test_paused_thirty_second_timer_waits_for_resume_without_polling(
    monkeypatch,
):
    """R1-13: while paused it waits on the pause, not a one-second poll."""
    state, row = _row(paused_remaining=30.0)
    state.escalations.append(row)
    pending = _pending()

    class _CountingEvent(asyncio.Event):
        def __init__(self):
            super().__init__()
            self.wait_calls = 0

        async def wait(self):
            self.wait_calls += 1
            return await super().wait()

    review_event = _CountingEvent()
    workflow = _workflow(paused_landing=True)
    workflow._batch_review_event = review_event
    monkeypatch.setattr(text_plan_batch, "persist_review_state", _persist)

    waiter = asyncio.create_task(
        text_plan_batch._wait_for_batch_answer(workflow, state, row, pending)
    )
    try:
        await asyncio.sleep(1.25)
        assert row.status == "open"
        assert not waiter.done()
        assert review_event.wait_calls <= 1, (
            "a paused batch wait must not poll its event every second"
        )
        assert row.answered_by is None

        # Resume keeps the remaining 30 seconds; it does not expire now.
        rearm_paused_timer(row)
        workflow._pause_transition_event.clear()
        workflow._pause_event.set()
        await asyncio.sleep(0.2)
        assert row.status == "open"
        assert not waiter.done()
    finally:
        if not waiter.done():
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
