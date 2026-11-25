"""Third-round batch deadlines, queue promotion and durable UI replies."""
from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    EscalationOption,
    EscalationQuestion,
    EscalationRequest,
    ResearchMandate,
    RoundLoopState,
    TaskStatus,
)
from backend.models.schema_parts.round_loop import (
    MidBatchPark,
    PendingBatchReview,
    PendingDispatchIntent,
)
from backend.services.escalations import (
    build_batch_review_escalation,
    rearm_paused_timer,
    utcnow,
)
from backend.services.execution_cycles import record_dispatch
from backend.state import (
    get_receipt_lock,
    get_session_lock,
    sessions,
    workflows,
)
from backend.workflow.agent_nodes import mid_batch, text_plan_batch


# ---------------------------------------------------------------------------
# P1/P14: production state callback, receipt lock and real per-session disk.
# ---------------------------------------------------------------------------


@pytest.fixture
def session_disk(monkeypatch, tmp_path):
    """A real atomic JSON write through the production save pipeline.

    ``async_save_session``, the durable dump and the cache update stay real;
    only the bottom blocking writer is redirected into the test's temp dir so
    the test can read the exact bytes that reached disk.
    """
    from backend.services import session_store

    path = tmp_path / "session.json"
    writes: list[str] = []

    def _write(session_id: str, dumped: dict) -> None:
        writes.append(session_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(dumped, ensure_ascii=False), encoding="utf-8",
        )
        tmp.replace(path)

    monkeypatch.setattr(session_store, "_externalize_and_write", _write)
    monkeypatch.setattr(
        session_store, "get_session_metadata_path", lambda _sid: path,
    )
    monkeypatch.setattr(
        session_store, "resolve_session_metadata_path", lambda _sid: path,
    )
    monkeypatch.setattr(
        session_store, "get_session_states", lambda _sid: tmp_path,
    )
    return path, writes


def _reload(path) -> AnalysisState:
    return AnalysisState.model_validate_json(path.read_text(encoding="utf-8"))


def _production_workflow(state: AnalysisState) -> SimpleNamespace:
    """Build the real callback factory with the real persistence functions."""
    from backend.routes.websocket_parts import analysis_connection
    from backend.services import session_store

    sessions[str(state.id)] = state
    workflow = SimpleNamespace(
        session_id=str(state.id),
        _pause_landing=False,
        _pause_event=asyncio.Event(),
        _pause_transition_event=asyncio.Event(),
        _batch_review_event=asyncio.Event(),
        _send_state_sync=AsyncMock(return_value=True),
        _set_status=lambda target, status: setattr(target, "status", status),
    )
    workflows[str(state.id)] = workflow
    from backend.routes import websockets
    analysis_connection.bind_facade(websockets)
    workflow.state_callback = analysis_connection.make_workflow_state_callback(
        state.id, lambda: workflow, get_session_lock(state.id),
    )
    return workflow


def _batch_state(session_id: str = "t1-batch") -> AnalysisState:
    return AnalysisState(
        id=session_id,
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


def _batch_question() -> EscalationQuestion:
    return EscalationQuestion(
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
    )


def _batch_pending(
    state: AnalysisState, mandate: ResearchMandate,
) -> PendingBatchReview:
    pending = PendingBatchReview(
        batch_id="batch-1",
        dispatch_id="dispatch-1",
        round_number=1,
        budget_scope="r1:stage1",
        plan_id="plan-1",
        review_id="review-1",
        mandate_snapshot=mandate,
    )
    state.round_loop.pending_execution_review = pending
    state.pending_gate_context[
        "batch:dispatch-1:review-1"
    ] = {
        "instance_id": "batch:dispatch-1:review-1",
        "ready": True,
        "terminal_recorded": False,
        "stop_recorded": False,
    }
    return pending


def _batch_open_row(
    state: AnalysisState, pending: PendingBatchReview,
    mandate: ResearchMandate, *, round_wait: int = 0,
):
    row = build_batch_review_escalation(
        state,
        dispatch_id=pending.dispatch_id,
        review_id=pending.review_id,
        batch_id=pending.batch_id,
        question=_batch_question(),
        mandate=mandate,
        proposed_category="judgement",
        round_number=1,
        stage="stage1",
        round_wait_seconds=round_wait,
    )
    row.status = "open"
    state.escalations.append(row)
    return row


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mandate,round_wait",
    [
        (
            ResearchMandate(
                autonomy="legacy", soft_escalation_timeout_seconds=-1,
            ),
            0,
        ),
        (
            ResearchMandate(
                autonomy="tiered", soft_escalation_timeout_seconds=1,
            ),
            0,
        ),
    ],
    ids=["legacy_inherited_wait_zero", "soft_timeout_one_second"],
)
async def test_production_callback_batch_timer_commits_once_to_disk(
    session_disk, mandate, round_wait,
):
    """T1-01: the real callback + real wait commit one timer decision."""
    path, writes = session_disk
    state = _batch_state()
    pending = _batch_pending(state, mandate)
    row = _batch_open_row(state, pending, mandate, round_wait=round_wait)
    workflow = _production_workflow(state)

    await asyncio.wait_for(
        text_plan_batch._wait_for_batch_answer(
            workflow, state, row, pending,
        ),
        timeout=2.0,
    )

    assert row.status == "timed_out"
    assert row.answered_by == "timer"
    assert row.answer["control_action"] == "close_review"
    reloaded = _reload(path)
    assert reloaded.escalations[0].status == "timed_out"
    assert reloaded.escalations[0].answered_by == "timer"
    assert writes == [state.id], "the timer must save exactly once"
    assert not get_session_lock(state.id).locked(), (
        "the production callback must release the session lock"
    )
    assert not get_receipt_lock(state.id).locked()


@pytest.mark.asyncio
async def test_production_callback_keeps_superseded_owner_check(
    session_disk, monkeypatch,
):
    """The extracted factory still refuses a superseded workflow's write."""
    path, writes = session_disk
    state = _batch_state("t1-superseded")
    workflow = _production_workflow(state)
    workflows[state.id] = SimpleNamespace(session_id=state.id)

    assert await workflow.state_callback(state, force=True) is False
    assert writes == []
    assert not path.exists()


def _mid_batch_state(
    session_id: str = "t1-mid-batch", *, row_status: str = "open",
) -> tuple[AnalysisState, EscalationRequest, MidBatchPark]:
    question = EscalationQuestion(
        text="How should the parked batch continue?",
        options=[
            EscalationOption(
                label="Continue",
                description="",
                action={"action": "continue", "guidance": "keep going"},
            ),
        ],
        recommended=0,
        why_asking="The executor is parked.",
        impact_if_wrong="The next executor turn would be wrong.",
    )
    state = AnalysisState(
        id=session_id,
        user_id="u",
        plan_format="text",
        current_round=1,
        status=TaskStatus.WAITING_INPUT,
        round_loop=RoundLoopState(phase="reviewing"),
        current_plan=AnalysisPlan(
            id="plan-mb",
            phase="exploration",
            stage="stage1",
            body="# Plan\n\nRun the batch.",
            steps=[],
            status="approved",
        ),
    )
    row = EscalationRequest(
        id="mb-row",
        context="mid_batch",
        gate=None,
        gate_instance_id=None,
        dispatch_id="dispatch-mb",
        round_number=1,
        stage="stage1",
        question=question,
        hard_trigger=None,
        category="judgement",
        status=row_status,
        question_revision=1,
        soft_timeout_seconds=0,
        deadline_at=utcnow() - timedelta(seconds=1),
        result_summary={"subcontext": "mid_batch", "phase": "ready"},
    )
    question_digest = hashlib.sha256(
        question.model_dump_json().encode("utf-8")
    ).hexdigest()
    park = MidBatchPark(
        id="mb-park",
        park_key="park-key",
        dispatch_id="dispatch-mb",
        round_number=1,
        stage="stage1",
        lineage_id="main",
        question=question,
        question_revision=1,
        question_digest=question_digest,
        escalation_id=row.id,
        checkpoint_name="checkpoint-mb",
        plan_id="plan-mb",
        plan_version="plan-mb",
        status="pending",
    )
    if row_status == "queued":
        row.deadline_at = None
        row.soft_timeout_seconds = None
    state.escalations.append(row)
    state.round_loop.mid_batch_parks = [park]
    state.round_loop.pending_mid_batch_park_id = park.id
    return state, row, park


def _bind_interaction_real_persistence(monkeypatch) -> None:
    from backend.routes import interaction
    from backend.services import session_store

    monkeypatch.setattr(
        interaction, "async_save_session", session_store.async_save_session,
    )
    monkeypatch.setattr(
        interaction, "_update_session_cache",
        session_store.update_session_cache,
    )
    monkeypatch.setattr(
        interaction, "_send_gate_state_sync", AsyncMock(return_value=None),
    )
    monkeypatch.setattr(interaction, "workflows", {})


async def _answer_mid_batch_ui(state, row) -> None:
    from backend.routes import interaction

    async with get_receipt_lock(state.id), get_session_lock(state.id):
        await interaction._answer_mid_batch_locked(
            state.id, state, row,
            action={"action": "continue", "guidance": "keep going"},
        )


@pytest.mark.asyncio
async def test_mid_batch_ui_answer_commits_once_to_disk(
    session_disk, monkeypatch,
):
    """T1-02 (UI): the real answer path persists one canonical user answer."""
    path, writes = session_disk
    state, row, park = _mid_batch_state()
    record_dispatch(
        state,
        intent=PendingDispatchIntent(
            dispatch_id="dispatch-mb",
            plan_id="plan-mb",
            plan_version="plan-mb",
            stage="stage1",
            budget_scope="r1:stage1",
            kind="initial",
            mandate_snapshot=ResearchMandate(),
        ),
    )
    sessions[state.id] = state
    _bind_interaction_real_persistence(monkeypatch)

    await _answer_mid_batch_ui(state, row)

    assert row.status == "answered"
    assert row.answered_by == "user"
    assert park.status == "answered"
    assert park.answered_by == "user"
    assert row.answer_digest == park.answer_digest
    reloaded = _reload(path)
    assert reloaded.escalations[0].status == "answered"
    assert reloaded.escalations[0].answer["action"] == {"action": "continue", "guidance": "keep going"}
    assert reloaded.round_loop.mid_batch_parks[0].status == "answered"
    version = state.state_version
    before = path.read_bytes()

    # An identical retry replays the durable answer without another write.
    await _answer_mid_batch_ui(state, row)

    assert state.state_version == version
    assert path.read_bytes() == before
    assert writes == [state.id]


@pytest.mark.asyncio
async def test_mid_batch_timer_commits_once_through_production_callback(
    session_disk,
):
    """T1-02 (timer): the owner timer saves one decision via the real callback."""
    path, writes = session_disk
    state, row, park = _mid_batch_state()
    workflow = _production_workflow(state)

    await asyncio.wait_for(
        mid_batch.mid_batch_park_node(
            workflow, {"analysis_state": state},
        ),
        timeout=2.0,
    )

    assert row.status == "timed_out"
    assert row.answered_by == "timer"
    assert park.status == "answered"
    assert park.answer_digest == row.answer_digest
    reloaded = _reload(path)
    assert reloaded.escalations[0].status == "timed_out"
    assert reloaded.escalations[0].answered_by == "timer"
    assert writes == [state.id]
    assert not get_session_lock(state.id).locked()


@pytest.mark.asyncio
async def test_mid_batch_stale_timer_loses_to_a_committed_user_answer(
    session_disk, monkeypatch,
):
    """T1-02b: user answer wins; the later timer writes and rolls back nothing."""
    path, writes = session_disk
    state, row, park = _mid_batch_state()
    record_dispatch(
        state,
        intent=PendingDispatchIntent(
            dispatch_id="dispatch-mb",
            plan_id="plan-mb",
            plan_version="plan-mb",
            stage="stage1",
            budget_scope="r1:stage1",
            kind="initial",
            mandate_snapshot=ResearchMandate(),
        ),
    )
    sessions[state.id] = state
    _bind_interaction_real_persistence(monkeypatch)
    await _answer_mid_batch_ui(state, row)
    memory_before = state.model_dump_json()
    disk_before = path.read_bytes()
    writes_before = list(writes)

    called = []
    workflow = SimpleNamespace(_pause_landing=False, _pause_transition_event=None)

    def _stale_timer_change():
        called.append(True)
        park.status = "answered"
        park.answered_by = "timer"
        row.status = "timed_out"
        row.answered_by = "timer"

    committed = await mid_batch._persist_mid_batch_mutation(
        workflow, state, _stale_timer_change,
        park_id=park.id,
        expected_question_revision=1,
    )

    assert committed is False
    assert called == [], "a stale timer must not mutate the row"
    assert state.model_dump_json() == memory_before
    assert path.read_bytes() == disk_before
    assert writes == writes_before
    reloaded = _reload(path)
    assert reloaded.round_loop.mid_batch_parks[0].answered_by == "user"
    assert reloaded.escalations[0].answer["action"] == {"action": "continue", "guidance": "keep going"}


@pytest.mark.asyncio
async def test_mid_batch_stale_timer_does_not_overwrite_a_landed_pause(
    session_disk,
):
    """T1-02c: a durable Pause wins; the timer exits without write or rollback."""
    from backend.services import session_store

    path, writes = session_disk
    state, row, park = _mid_batch_state()
    state.status = TaskStatus.PAUSED
    row.deadline_at = None
    row.paused_remaining_seconds = 0.0
    sessions[state.id] = state
    assert await session_store.async_save_session(
        state.id, state, force=True,
    ) is True
    memory_before = state.model_dump_json()
    disk_before = path.read_bytes()
    writes_before = list(writes)

    called = []
    workflow = SimpleNamespace(_pause_landing=False, _pause_transition_event=None)

    def _stale_timer_change():
        called.append(True)
        park.status = "answered"
        row.status = "timed_out"
        row.deadline_at = utcnow()
        row.paused_remaining_seconds = None

    committed = await mid_batch._persist_mid_batch_mutation(
        workflow, state, _stale_timer_change,
        park_id=park.id,
        expected_question_revision=1,
    )

    assert committed is False
    assert called == []
    assert state.model_dump_json() == memory_before
    assert path.read_bytes() == disk_before
    assert writes == writes_before
    reloaded = _reload(path)
    assert reloaded.status == TaskStatus.PAUSED
    assert reloaded.escalations[0].status == "open"
    assert reloaded.escalations[0].paused_remaining_seconds == 0.0
    assert reloaded.escalations[0].deadline_at is None


@pytest.mark.asyncio
async def test_competing_batch_and_mid_batch_promotion_commit_once(session_disk):
    """T1-02d: two promotion owners race; exactly one commits."""
    path, writes = session_disk
    state, row, park = _mid_batch_state(row_status="queued")
    workflow = _production_workflow(state)

    async def _batch_promotion():
        return await text_plan_batch.promote_next_queued_question(
            workflow, state,
        )

    def _promote_mid_batch_row():
        promoted = text_plan_batch.promote_next_queued_escalation(state)
        assert promoted is row
        mid_batch.republish_mid_batch_readiness(state)
        state.status = TaskStatus.WAITING_INPUT

    async def _mid_batch_promotion():
        return await mid_batch._persist_mid_batch_mutation(
            workflow, state, _promote_mid_batch_row,
            park_id=park.id,
            expected_question_revision=1,
            require_open=False,
            require_promotable=True,
        )

    batch_result, mid_result = await asyncio.wait_for(
        asyncio.gather(_batch_promotion(), _mid_batch_promotion()),
        timeout=3.0,
    )

    assert (batch_result is not None) ^ (mid_result is True)
    assert row.status == "open"
    assert len(writes) == 1, "only the winning promoter may save"
    reloaded = _reload(path)
    assert reloaded.escalations[0].status == "open"


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["timer", "answer"])
async def test_batch_timer_and_escalation_answer_exactly_one_commit(
    session_disk, monkeypatch, first,
):
    """T1-04: expiry and /escalations/{id}/answer re-read under one lock."""
    from fastapi import HTTPException
    from backend.routes import interaction
    from backend.services import session_store

    path, writes = session_disk
    mandate = ResearchMandate(
        autonomy="legacy", soft_escalation_timeout_seconds=-1,
    )
    state = _batch_state(f"t1-race-{first}")
    pending = _batch_pending(state, mandate)
    row = _batch_open_row(state, pending, mandate, round_wait=0)
    workflow = _production_workflow(state)
    monkeypatch.setattr(
        interaction, "async_save_session", session_store.async_save_session,
    )
    monkeypatch.setattr(
        interaction, "_update_session_cache",
        session_store.update_session_cache,
    )
    monkeypatch.setattr(
        interaction, "_send_gate_state_sync", AsyncMock(return_value=None),
    )
    monkeypatch.setattr(interaction, "workflows", {state.id: workflow})

    async def _timer():
        await text_plan_batch._wait_for_batch_answer(
            workflow, state, row, pending,
        )
        return "timer"

    async def _answer():
        async with get_receipt_lock(state.id), get_session_lock(state.id):
            try:
                await interaction._answer_batch_review_locked(
                    state.id, state, row,
                    action={
                        "control_action": "close_review",
                        "continuation": "stage2_planning",
                    },
                )
            except HTTPException as exc:
                return exc.status_code
            return "answer"

    async with get_receipt_lock(state.id):
        if first == "timer":
            timer_task = asyncio.create_task(_timer())
            answer_task = asyncio.create_task(_answer())
        else:
            answer_task = asyncio.create_task(_answer())
            timer_task = asyncio.create_task(_timer())
        await asyncio.sleep(0.05)

    timer_outcome, answer_outcome = await asyncio.wait_for(
        asyncio.gather(timer_task, answer_task), timeout=3.0,
    )

    assert timer_outcome == "timer"
    reloaded = _reload(path)
    decisions = [
        item for item in reloaded.escalations
        if item.status in {"answered", "timed_out"}
    ]
    assert len(decisions) == 1, "exactly one owner may decide the row"
    assert len(writes) == 1
    if first == "timer":
        assert reloaded.escalations[0].status == "timed_out"
        assert answer_outcome == 409
        assert state.escalations[0].answered_by == "timer"
    else:
        assert reloaded.escalations[0].status == "answered"
        assert reloaded.escalations[0].answered_by == "user"
        assert state.escalations[0].answered_by == "user"
        assert state.escalations[0].status == "answered"
