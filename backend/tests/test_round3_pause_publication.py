"""A question can be published while Pause waits for the analysis tail."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.models.schemas import TaskStatus
from backend.routes import websockets
from backend.routes.websocket_parts import analysis_connection
from backend.services import session_store
from backend.services.gate_decisions import gate_context, publish_gate_presentation
from backend.state import get_session_lock, sessions, workflows
from backend.tests.test_round2_pause_results import _bind_pause_route, _pause_state, _request, _workflow
from backend.tests.test_round3_batch_serialization import session_disk
from backend.utils.lock_order import workflow_lock
from backend.workflow.tail_lock import acquire_tail_respecting_pause, tail_lock_owner


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["saved", "turn_busy", "interrupted", "write_failed", "replaced"])
async def test_question_published_during_pause_is_recoverable(session_disk, monkeypatch, outcome):
    gate = "round_acceptance"
    state = _pause_state(f"round3-publication-{outcome}")
    await session_store.async_save_session(state.id, state, force=True)
    workflow = _workflow(state)
    tail = workflow_lock("tail")
    turn = workflow_lock("turn")
    workflow._pause_bioinformatics_tail_lock = tail
    workflow.bioinformatics_agent._pause_turn_lock = turn
    monkeypatch.setitem(sessions, state.id, state)
    monkeypatch.setitem(workflows, state.id, workflow)
    analysis_connection.bind_facade(websockets)
    write_state = analysis_connection.make_workflow_state_callback(
        state.id, lambda: workflow, get_session_lock(state.id),
    )
    route = _bind_pause_route(monkeypatch, state, workflow, session_store.async_save_session)
    monkeypatch.setenv("SCAI_PAUSE_LOCK_TIMEOUT_SECONDS", "0.25" if outcome == "turn_busy" else "2")
    if outcome == "write_failed":
        write = session_store._externalize_and_write

        import json
        from backend.services.runtime_persistence_projection import apply_runtime_persistence_projection
        from backend.tests.test_round2_pause_results import _sandbox
        sidecar = session_disk[0].parent / f"{state.id}_state.json"

        async def save_kernel():
            sidecar.write_text(json.dumps({
                "session_id": state.id,
                "runtime_persistence": {
                    "status": "current", "committed_revision": 7,
                    "lifecycle_generation": state.lifecycle_generation,
                },
            }))
            return True

        workflow.sandbox = _sandbox(save_session=save_kernel)
        workflow.sandbox.sync_runtime_persistence_state = lambda snapshot: (
            apply_runtime_persistence_projection(sidecar, state.id, snapshot)
        )

        def fail_pause(sid, dumped):
            if dumped["status"] == TaskStatus.PAUSED:
                raise OSError("injected failure on the final write")
            return write(sid, dumped)

        monkeypatch.setattr(session_store, "_externalize_and_write", fail_pause)

    # Both tasks run the real acquisition protocol. The publisher may take
    # session while retaining tail; Pause must release session to let it write.
    async with asyncio.timeout(4):
        async with tail:
            if outcome == "turn_busy":
                await turn.acquire()
            pause = asyncio.create_task(route.pause_analysis(state.id, _request(state)))
            await workflow._pause_transition_event.wait()
            current = publish_gate_presentation(state, gate, wait_seconds=17)
            revision = current["presentation_revision"]
            deadline = current["deadline_at"]
            assert await write_state(state, force=True) is not False
            saved = session_store.load_session_from_disk(state.id)
            assert saved.status == TaskStatus.WAITING_INPUT
            assert gate_context(saved, gate)["deadline_at"] == deadline
            assert gate_context(saved, gate)["paused_remaining_seconds"] is None
            if outcome == "interrupted":
                pause.cancel()
            elif outcome == "replaced":
                route.bindings.require_session_ownership = AsyncMock(return_value=state.model_copy())

        try:
            if outcome == "interrupted":
                with pytest.raises(asyncio.CancelledError):
                    await pause
            elif outcome in {"write_failed", "replaced"}:
                with pytest.raises(HTTPException) as exc:
                    await pause
                assert exc.value.status_code == (500 if outcome == "write_failed" else 409)
            else:
                response = await pause
                assert response.success == (outcome == "saved")
        finally:
            if outcome == "turn_busy":
                turn.release()

    assert not workflow._pause_landing
    for version in (state, session_store.load_session_from_disk(state.id)):
        context = gate_context(version, gate)
        assert context["presentation_revision"] == revision
        if outcome == "write_failed":
            assert version.runtime_persistence["committed_revision"] == 7
        if outcome == "saved":
            assert version.status == TaskStatus.PAUSED
            assert version.pre_pause_status == TaskStatus.WAITING_INPUT
            assert context["deadline_at"] is None
            assert 0 < context["paused_remaining_seconds"] <= 17
        else:
            assert version.status == TaskStatus.WAITING_INPUT
            assert context["deadline_at"] == deadline
            assert context["paused_remaining_seconds"] is None


@pytest.mark.asyncio
async def test_tail_reacquisition_waits_outside_lock_and_preserves_current_holder():
    workflow = SimpleNamespace(
        _pause_bioinformatics_tail_lock=workflow_lock("tail"),
        _pause_event=asyncio.Event(), _pause_landing=True,
        _pause_transition_event=asyncio.Event(),
    )
    state = _pause_state("round3-first-tail")
    owner = tail_lock_owner(workflow)
    node = asyncio.create_task(acquire_tail_respecting_pause(workflow, state, owner=owner))
    await asyncio.sleep(0)
    async with asyncio.timeout(1):
        async with workflow._pause_bioinformatics_tail_lock:
            assert not node.done()
            workflow._pause_landing = False
            workflow._pause_event.set()
            await asyncio.sleep(0)
            node.cancel()
            with pytest.raises(asyncio.CancelledError):
                await node
            assert workflow._pause_bioinformatics_tail_lock.locked()
        await acquire_tail_respecting_pause(workflow, state, owner=owner)
        assert owner.held
        owner.release()


@pytest.mark.asyncio
@pytest.mark.parametrize("timed", [False, True])
async def test_batch_wait_yields_tail_across_real_pause_and_resume(session_disk, monkeypatch, timed):
    from backend.models.schemas import ResearchMandate
    from backend.routes import interaction
    from backend.state import get_receipt_lock
    from backend.tests.test_round2_pause_results import _sandbox
    from backend.tests.test_round3_batch_serialization import _batch_open_row, _batch_pending, _batch_state
    from backend.workflow.agent_nodes import text_plan_batch

    state = _batch_state(f"round3-tail-batch-{timed}")
    mandate = ResearchMandate(autonomy="legacy", soft_escalation_timeout_seconds=-1)
    pending = _batch_pending(state, mandate)
    row = _batch_open_row(state, pending, mandate, round_wait=1 if timed else -1)
    await session_store.async_save_session(state.id, state, force=True)
    workflow = _workflow(state)
    workflow._pause_bioinformatics_tail_lock = workflow_lock("tail")
    workflow._batch_review_event = asyncio.Event()
    workflow.sandbox = _sandbox(save_session=AsyncMock(return_value=True))
    monkeypatch.setitem(sessions, state.id, state)
    monkeypatch.setitem(workflows, state.id, workflow)
    analysis_connection.bind_facade(websockets)
    workflow.state_callback = analysis_connection.make_workflow_state_callback(
        state.id, lambda: workflow, get_session_lock(state.id),
    )
    workflow._send_state_sync = AsyncMock()
    route = _bind_pause_route(monkeypatch, state, workflow, session_store.async_save_session)
    route.bindings.assert_recovery_clear = lambda *args, **kwargs: None
    monkeypatch.setattr(route, "is_live_runtime_continuation_safe", lambda *args, **kwargs: True)
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    workflow.signal_batch_review = lambda *args, **kwargs: workflow._batch_review_event.set()

    owner = tail_lock_owner(workflow)
    entered = asyncio.Event()

    async def review():
        await acquire_tail_respecting_pause(workflow, state, owner=owner)
        entered.set()
        try:
            await text_plan_batch._wait_for_batch_answer(workflow, state, row, pending)
            assert owner.held and workflow.bioinformatics_agent._pause_gate_deferred
        finally:
            owner.release()

    async with asyncio.timeout(5):
        waiter = asyncio.create_task(review())
        try:
            await entered.wait()
            response = await route.pause_analysis(state.id, _request(state))
            assert response.success
            workflow.sandbox.save_session.assert_awaited_once()
            if timed:
                await asyncio.sleep(1.05)
            assert row.status == "open"
            assert session_store.load_session_from_disk(state.id).status == TaskStatus.PAUSED
            assert (await route.resume_analysis(state.id, _request(state))).success
            if not timed:
                async with get_receipt_lock(state.id), get_session_lock(state.id):
                    await interaction._answer_batch_review_locked(
                        state.id, state, row, action=row.question.options[0].action,
                    )
                workflow._batch_review_event.set()
            await waiter
            assert session_store.load_session_from_disk(state.id).escalations[0].status == (
                "timed_out" if timed else "answered"
            )
        finally:
            if not waiter.done():
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)


@pytest.mark.asyncio
async def test_pause_while_batch_question_is_being_force_saved(session_disk, monkeypatch):
    from backend.models.schema_parts.round_loop import PendingDispatchIntent
    from backend.models.schemas import ResearchMandate
    from backend.services.execution_cycles import record_dispatch
    from backend.tests.test_round3_batch_serialization import _batch_pending, _batch_question, _batch_state
    from backend.workflow.agent_nodes.text_plan_batch import ask_batch_review_question

    state = _batch_state("round3-live-question-publication")
    state.round_wait_seconds = -1
    mandate = ResearchMandate(autonomy="legacy")
    pending = _batch_pending(state, mandate)
    record_dispatch(state, intent=PendingDispatchIntent(
        dispatch_id=pending.dispatch_id, plan_id=pending.plan_id, plan_version=pending.plan_id,
        stage="stage1", budget_scope=pending.budget_scope, kind="initial", mandate_snapshot=mandate,
    ))
    await session_store.async_save_session(state.id, state, force=True)
    workflow = _workflow(state)
    workflow._pause_bioinformatics_tail_lock = workflow_lock("tail")
    workflow._batch_review_event = asyncio.Event()
    monkeypatch.setenv("SCAI_PAUSE_LOCK_TIMEOUT_SECONDS", "1")
    monkeypatch.setitem(sessions, state.id, state)
    monkeypatch.setitem(workflows, state.id, workflow)
    analysis_connection.bind_facade(websockets)
    write = analysis_connection.make_workflow_state_callback(state.id, lambda: workflow, get_session_lock(state.id))
    publishing = asyncio.Event()

    async def save_after_pause_starts(value, *, force=False):
        publishing.set()
        await workflow._pause_transition_event.wait()
        return await write(value, force=force)

    workflow.state_callback = save_after_pause_starts
    route = _bind_pause_route(monkeypatch, state, workflow, session_store.async_save_session)
    owner = tail_lock_owner(workflow)

    async def ask():
        await acquire_tail_respecting_pause(workflow, state, owner=owner)
        try:
            return await ask_batch_review_question(
                workflow, state, pending, question=_batch_question(), mandate=mandate,
            )
        finally:
            owner.release()

    async with asyncio.timeout(3):
        node = asyncio.create_task(ask())
        try:
            await publishing.wait()
            result = await route.pause_analysis(state.id, _request(state))
            assert result.success, result.data
            archived = session_store.load_session_from_disk(state.id)
            assert archived.status == TaskStatus.PAUSED and len(archived.escalations) == 1
            assert archived.escalations[0].id == pending.escalation_id
        finally:
            node.cancel()
            await asyncio.gather(node, return_exceptions=True)
