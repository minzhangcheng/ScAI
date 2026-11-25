"""T2-01/02/03/04/07 at the route layer: a committed write outlives its cancel.

Every test drives the *actual* HTTP route function -- ``submit_plan_review``,
``pause_analysis``, ``withdraw_human_input``, ``send_human_input`` and
``resume_analysis`` -- against the real ``async_save_session`` writing a
temporary session directory.  Only the owned-thread executor is gated, so the
caller is cancelled while its forced write is provably submitted but still
queued: the window PLAN §5.1 calls "committed".

The harness is reused, never re-implemented:
* ``backend.tests.test_round3_committed_cancel`` -- the gated single-worker
  executor, the event-loop ticker watchdog, and the durable seed/reload
  helpers (disk is re-read with the cache dropped);
* ``backend.tests.test_round2_pause_results`` -- the Pause route bindings and
  the real landing-workflow fixture.

Each test fails for its claimed reason: memory keeps the committed effect,
``session.json`` agrees, and the success-path signal fires exactly once.
"""
from __future__ import annotations

import asyncio
import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.models.api_requests import (
    HumanInputRequest, HumanInputWithdrawRequest, PlanReviewRequest,
)
from backend.models.schemas import TaskStatus
from backend.routes import interaction
from backend.services import session_store
from backend.services.gate_decisions import (
    begin_gate_context, gate_context, publish_gate_presentation,
)
from backend.services.gate_receipts import (
    ANSWER_WITHDRAWN, pending_answer, record_pending_answer,
)
from backend.services.run_budget import park
from backend.services.state_transaction import durable_state_commit_confirmed
from backend.state import workflows
from backend.tests.test_round2_pause_results import (
    _assert_session_lock_released, _bind_pause_route, _pause_state, _request,
    _sandbox, _workflow,
)
from backend.tests.test_round3_committed_cancel import (  # noqa: F401 - fixture
    _let_cancellation_be_delivered, _LoopTicker, _reload_after_dropping_cache,
    _seed_durable, _state, _tick_until, queued_owned_executor,
)
from backend.workflow.gate_protocol import (
    pause_in_progress, wait_for_gate_presentation_or_pause,
)


class _CountingEvent(asyncio.Event):
    """An ``asyncio.Event`` that records how often the gate was woken."""

    def __init__(self) -> None:
        super().__init__()
        self.sets = 0

    def set(self) -> None:
        self.sets += 1
        super().set()


async def _cancel_during_the_queued_write(route, executor):
    """Cancel ``route`` once its forced save is submitted but still queued.

    Returns whatever the route raised, so the caller asserts the exact
    contract (a marked ``CancelledError``) instead of conflating it with the
    rollback it must not have performed.
    """
    async with _LoopTicker() as ticker:
        task = asyncio.create_task(route)
        await _tick_until(
            lambda: executor.submissions >= 1,
            what="the route's forced save to be submitted",
            abort=task,
        )
        assert not task.done(), "the route finished before its write was queued"
        task.cancel()
        await _let_cancellation_be_delivered(ticker)
        executor.release.set()
        try:
            await asyncio.wait_for(task, 5)
        except BaseException as exc:  # noqa: BLE001 - the outcome is the assertion
            return exc
    raise AssertionError("the route returned despite the cancelled queued write")


# --------------------------------------------------------------------------- #
# T2-01: live /plan-review modify -> one durable receipt, gate woken once
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_t2_01_live_plan_modify_cancel_keeps_the_receipt(
    monkeypatch, queued_owned_executor,
):
    session_id = "t2-01-live-plan-modify"
    text = "keep the paired design"
    state = _state(session_id, status=TaskStatus.WAITING_PLAN_REVIEW)
    begin_gate_context(state, "plan_review", round_number=1, stage="exploration")
    shown = publish_gate_presentation(state, "plan_review", wait_seconds=60)
    _seed_durable(state)

    event = _CountingEvent()
    workflow = SimpleNamespace(_plan_review_event=event, signal_plan_review=MagicMock())
    monkeypatch.setitem(workflows, session_id, workflow)
    monkeypatch.setattr(
        interaction, "require_session_ownership", AsyncMock(return_value=state),
    )
    monkeypatch.setattr(
        interaction, "workflow_consumer_is_active", lambda owner: owner is not None,
    )
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())

    body = PlanReviewRequest(
        action="modify", origin="user", user_input=text,
        gate_instance_id=shown["instance_id"],
        presentation_revision=shown["presentation_revision"],
        client_request_id="t2-01-click",
    )
    exc = await _cancel_during_the_queued_write(
        interaction.submit_plan_review(session_id, _request(state), body),
        queued_owned_executor,
    )

    assert isinstance(exc, asyncio.CancelledError)
    assert durable_state_commit_confirmed(exc) is True
    # Memory: the receipt the queued write committed was not rolled back.
    answer = pending_answer(state, "plan_review")
    assert answer["action"] == {"action": "modify", "user_input": text}
    # The live gate is woken exactly once, after the receipt is durable.
    assert event.sets == 1
    # Disk: the same receipt, read back with the cache dropped.
    restored = _reload_after_dropping_cache(session_id)
    assert pending_answer(restored, "plan_review")["action"] == answer["action"]


# --------------------------------------------------------------------------- #
# T2-02: Pause final commit -> PAUSED in memory and on disk, gate held frozen
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_t2_02_pause_final_commit_cancel_stays_paused(
    monkeypatch, queued_owned_executor,
):
    state = _pause_state("t2-02-pause-final-commit")
    workflow = _workflow(state)
    workflow.sandbox = _sandbox(save_session=AsyncMock(return_value=True))
    _seed_durable(state)
    run_resume = _bind_pause_route(
        monkeypatch, state, workflow, session_store.async_save_session,
    )

    exc = await _cancel_during_the_queued_write(
        run_resume.pause_analysis(state.id, _request(state)),
        queued_owned_executor,
    )

    assert isinstance(exc, asyncio.CancelledError)
    assert durable_state_commit_confirmed(exc) is True
    # Memory: the paused projection and both clocks stay where the write put them.
    assert state.status is TaskStatus.PAUSED
    assert state.pre_pause_status is TaskStatus.WAITING_INPUT
    assert state.waiting_input_started_at is None
    assert f"pause:{state.lifecycle_generation}" in state.budget_usage.parked_reasons
    # The pause event stays cleared and the gate waiter does not advance.
    assert workflow._pause_event.is_set() is False
    assert workflow._pause_transition_event.is_set()  # wake waiters and hold until Resume
    assert workflow._pause_landing is False
    waiter = asyncio.create_task(wait_for_gate_presentation_or_pause(
        workflow, asyncio.Event(), state, "round_acceptance",
    ))
    try:
        await asyncio.sleep(0.05)
        assert not waiter.done(), "the committed Pause let the gate advance"
        assert pause_in_progress(workflow, state) is True
    finally:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
    await _assert_session_lock_released(state)
    # Disk: the same PAUSED session.
    restored = _reload_after_dropping_cache(state.id)
    assert restored.status is TaskStatus.PAUSED
    assert restored.pre_pause_status is TaskStatus.WAITING_INPUT


# --------------------------------------------------------------------------- #
# T2-03: plan answer withdrawal publishes a new revision before its save
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_t2_03_plan_withdraw_cancel_keeps_the_new_revision(
    monkeypatch, queued_owned_executor,
):
    session_id = "t2-03-plan-withdraw"
    state = _state(session_id, status=TaskStatus.WAITING_PLAN_REVIEW)
    begin_gate_context(state, "plan_revision", round_number=1, stage="exploration")
    shown = publish_gate_presentation(state, "plan_revision", wait_seconds=60)
    record_pending_answer(
        state, "plan_revision",
        instance_id=shown["instance_id"],
        presentation_revision=shown["presentation_revision"],
        digest=hashlib.sha256(b"t2-03").hexdigest(),
        text="draft feedback",
        action={"action": "modify", "user_input": "draft feedback"},
        actor="user", client_request_id="t2-03-click",
    )
    _seed_durable(state)
    baseline = gate_context(state, "plan_revision")["presentation_revision"]

    monkeypatch.setitem(workflows, session_id, SimpleNamespace(
        _plan_review_event=asyncio.Event(),
    ))
    monkeypatch.setattr(
        interaction, "require_session_ownership", AsyncMock(return_value=state),
    )
    monkeypatch.setattr(
        interaction, "workflow_consumer_is_active", lambda owner: owner is not None,
    )
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())

    body = HumanInputWithdrawRequest(
        gate="plan_revision", gate_instance_id=shown["instance_id"],
        presentation_revision=shown["presentation_revision"],
        client_request_id="t2-03-click", reason="user_changed_mind",
    )
    exc = await _cancel_during_the_queued_write(
        interaction.withdraw_human_input(session_id, _request(state), body),
        queued_owned_executor,
    )

    assert isinstance(exc, asyncio.CancelledError)
    assert durable_state_commit_confirmed(exc) is True
    # Memory: the freshly published revision and the withdrawal survive.
    revision = gate_context(state, "plan_revision")["presentation_revision"]
    assert revision > baseline
    assert pending_answer(state, "plan_revision") is None
    assert state.human_messages[-1]["answer_state"] == ANSWER_WITHDRAWN
    # Disk: the same revision, not the pre-withdrawal one.
    restored = _reload_after_dropping_cache(session_id)
    assert gate_context(restored, "plan_revision")["presentation_revision"] == revision
    assert pending_answer(restored, "plan_revision") is None


# --------------------------------------------------------------------------- #
# T2-04: round /human-input receipt -> pending answer + live consumer woken
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_t2_04_round_human_input_cancel_keeps_the_receipt_and_wakes(
    monkeypatch, queued_owned_executor,
):
    session_id = "t2-04-round-human-input"
    message = "retain this note"
    state = _state(session_id, status=TaskStatus.WAITING_INPUT)
    begin_gate_context(state, "round_acceptance", round_number=1, stage="innovation")
    shown = publish_gate_presentation(state, "round_acceptance", wait_seconds=60)
    _seed_durable(state)

    workflow = SimpleNamespace(signal_continue=MagicMock())
    monkeypatch.setitem(workflows, session_id, workflow)
    monkeypatch.setattr(
        interaction, "require_session_ownership", AsyncMock(return_value=state),
    )
    monkeypatch.setattr(
        interaction, "workflow_consumer_is_active", lambda owner: owner is not None,
    )
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())

    body = HumanInputRequest(
        origin="user", message=message, uploaded_files=[], clear_queue=False,
        gate_instance_id=shown["instance_id"],
        presentation_revision=shown["presentation_revision"],
        client_request_id="t2-04-click",
    )
    exc = await _cancel_during_the_queued_write(
        interaction.send_human_input(session_id, _request(state), body),
        queued_owned_executor,
    )

    assert isinstance(exc, asyncio.CancelledError)
    assert durable_state_commit_confirmed(exc) is True
    answer = pending_answer(state, "round_acceptance")
    assert answer["text"] == message
    assert answer["action"] == {"action": "continue", "has_input": True}
    # The live consumer was woken once, from the committed receipt.
    workflow.signal_continue.assert_called_once_with()
    restored = _reload_after_dropping_cache(session_id)
    assert pending_answer(restored, "round_acceptance")["text"] == message


# --------------------------------------------------------------------------- #
# T2-07: Resume commit -> restored in memory and on disk, signal_resume once
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_t2_07_resume_commit_cancel_resumes_the_live_workflow(
    monkeypatch, queued_owned_executor,
):
    state = _pause_state("t2-07-resume-commit")
    state.pre_pause_status = TaskStatus.WAITING_INPUT
    state.status = TaskStatus.PAUSED
    from backend.services.session_lifecycle import adopt_persisted_generation
    adopt_persisted_generation(state)
    park(state, "pause", str(state.lifecycle_generation))
    workflow = _workflow(state)
    workflow._pause_event.clear()
    resumed = []
    real_signal = workflow.signal_resume

    def signal_resume():
        resumed.append(1)
        return real_signal()

    workflow.signal_resume = signal_resume
    _seed_durable(state)
    run_resume = _bind_pause_route(
        monkeypatch, state, workflow, session_store.async_save_session,
    )
    run_resume.bindings.assert_recovery_clear = lambda *args, **kwargs: None
    monkeypatch.setattr(
        run_resume, "is_live_runtime_continuation_safe", lambda *args: True,
    )
    monkeypatch.setattr(
        run_resume, "is_forward_resume_blocked", lambda *args, **kwargs: False,
    )

    exc = await _cancel_during_the_queued_write(
        run_resume.resume_analysis(state.id, _request(state)),
        queued_owned_executor,
    )

    assert isinstance(exc, asyncio.CancelledError)
    assert durable_state_commit_confirmed(exc) is True
    # Memory: the resume target, the released park and the resumed waiter.
    assert state.status is TaskStatus.WAITING_INPUT
    assert state.pre_pause_status is None
    assert state.budget_usage.parked_reasons == {}
    assert resumed == [1]
    assert workflow._pause_event.is_set()
    assert pause_in_progress(workflow, state) is False
    # Disk: the restored session, not the paused one.
    restored = _reload_after_dropping_cache(state.id)
    assert restored.status is TaskStatus.WAITING_INPUT
    assert restored.pre_pause_status is None


@pytest.mark.asyncio
async def test_plan_notification_cancel_after_forced_save_keeps_published_revision(monkeypatch):
    from backend.routes import websockets
    from backend.routes.websocket_parts import analysis_connection
    from backend.tests.test_gate_presentation_prepare import _state as plan_state
    from backend.tests.test_t1_round_wake_arbitration import _Harness

    state = plan_state()
    analysis_connection.bind_facade(websockets)
    workflow = _Harness(state, None)
    workflow._settings_provider = None
    workflow._plan_review_action = None
    notifying = asyncio.Event()

    async def notify(msg):
        if msg.type == "state_sync":
            notifying.set()
            await asyncio.Event().wait()

    workflow.message_callback = notify
    async with asyncio.timeout(3):
        task = asyncio.create_task(workflow._user_review_gate(
            {"analysis_state": state, "planning_stage": "stage1"},
        ))
        signal = asyncio.create_task(notifying.wait())
        try:
            done, _ = await asyncio.wait((task, signal), return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                await task
                pytest.fail("plan review returned before publishing")
            task.cancel()
            with pytest.raises(asyncio.CancelledError) as caught:
                await task
            assert durable_state_commit_confirmed(caught.value)
        finally:
            for running in (task, signal):
                if not running.done():
                    running.cancel()
            await asyncio.gather(task, signal, return_exceptions=True)
    archived = _reload_after_dropping_cache(state.id)
    shown = gate_context(archived, "plan_review")
    assert shown["presentation_revision"] >= 1
    assert gate_context(state, "plan_review")["presentation_revision"] == shown["presentation_revision"]
