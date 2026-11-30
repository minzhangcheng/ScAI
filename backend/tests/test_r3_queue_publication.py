"""Ownerless questions cannot start a countdown through a queue shortcut."""
import pytest

from backend.models.schemas import AnnotationConfirmationState, EscalationQuestion, EscalationRequest
from backend.services.escalations import enqueue_escalation, promote_queued_escalation
from backend.tests.test_phase4_review_fixes import _state, _question


def _timer_eligible_annotation(state):
    state.annotation_state = AnnotationConfirmationState(
        cluster_annotations=[{"cluster_id": "0", "cell_type": "T cell", "confidence": "high"}],
        annotation_source={"cluster_key": "groups", "partition_digest": "partition-r3"},
        validation_status="completed",
    )
    return EscalationQuestion(
        text="Accept these verified annotations?",
        options=[
            {"label": "Accept", "action": {"action": "confirm", "overrides": []}},
            {"label": "Review", "action": {"action": "supplementary", "request_text": "Review labels."}},
        ],
        recommended=0,
    )


@pytest.mark.parametrize("entry", ["new", "duplicate", "direct"])
def test_no_owner_keeps_row_queued_without_starting_its_clock(entry):
    state = _state()
    row = EscalationRequest(
        id="future", context="gate", gate="plan_review", gate_instance_id="absent-owner",
        question=_question(), status="queued", soft_timeout_seconds=30,
    )
    if entry != "new":
        state.escalations = [row]
    if entry == "direct":
        assert promote_queued_escalation(state, "plan_review", "absent-owner") is None
    else:
        enqueue_escalation(state, row if entry == "new" else row.model_copy(deep=True))
    assert len(state.escalations) == 1
    assert state.escalations[0].status == "queued"
    assert state.escalations[0].deadline_at is None


def test_saved_batch_context_cannot_open_a_question_after_its_dispatch_finished():
    from backend.services.escalations import batch_review_context_key, promote_next_queued_escalation

    state = _state()
    row = EscalationRequest(
        id="former-row", context="batch_review", dispatch_id="former-dispatch", review_id="former-review",
        question=_question(), status="queued", soft_timeout_seconds=10,
    )
    state.escalations = [row]
    state.pending_gate_context[batch_review_context_key(row.dispatch_id, row.review_id)] = {
        "dispatch_id": row.dispatch_id, "review_id": row.review_id, "escalation_id": row.id, "ready": False,
    }
    assert state.round_loop.pending_execution_review is None
    assert promote_next_queued_escalation(state) is None
    assert row.status == "queued" and row.deadline_at is None


def test_first_publication_uses_the_full_window_and_duplicate_keeps_it(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from backend.services import escalations
    from backend.services.gate_decisions import begin_gate_context

    state = _state()
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(escalations, "utcnow", lambda: start)
    owner = begin_gate_context(state, "annotation")
    draft = EscalationRequest(
        gate="annotation", gate_instance_id=owner["instance_id"], question=_timer_eligible_annotation(state),
        deadline_at=start - timedelta(minutes=1), soft_timeout_seconds=30,
    )
    row = enqueue_escalation(state, draft)
    assert row.status == "open" and row.deadline_at == start + timedelta(seconds=30)
    original = row.deadline_at
    start += timedelta(seconds=10)
    assert enqueue_escalation(state, draft).deadline_at == original


@pytest.mark.asyncio
@pytest.mark.parametrize("refuse", [False, True])
async def test_answer_and_successor_are_committed_and_published_together(monkeypatch, tmp_path, refuse):
    from unittest.mock import MagicMock

    from fastapi import HTTPException

    from backend.models.api_requests import EscalationAnswerRequest
    from backend.models.schemas import AnalysisState
    from backend.routes import interaction
    from backend.services.gate_decisions import begin_gate_context, gate_context
    from backend.tests import test_phase1_escalation_routes as routes

    state, first = routes._state()
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    owner = gate_context(state, "annotation")
    next_row = EscalationRequest(
        id="next-row", context="gate", gate="annotation", gate_instance_id=owner["instance_id"],
        question=_timer_eligible_annotation(state), status="queued", soft_timeout_seconds=30,
    )
    enqueue_escalation(state, next_row)
    routes.mark_gate_protocol_ready(
        state, first.gate, ready=True, escalation_id=first.id,
        question_revision=first.question_revision, instance_id=first.gate_instance_id,
    )
    assert next_row.status == "queued" and next_row.deadline_at is None

    writes, notifications = [], []
    disk = tmp_path / "session.json"
    disk.write_text(state.model_dump_json())

    async def save(_id, current, *, force):
        assert force
        writes.append(current.model_dump_json())
        if refuse:
            raise OSError("save refused")
        disk.write_text(writes[-1])
        return True

    async def notify(*args):
        notifications.append(disk.read_text())

    workflow = MagicMock()
    routes._patch_answer_route(monkeypatch, state, workflow, save)
    monkeypatch.setattr(interaction, "_send_gate_state_sync", notify)
    body = EscalationAnswerRequest(**routes._identity(first), action=first.question.options[0].action)
    if refuse:
        with pytest.raises(HTTPException) as failure:
            await interaction.answer_escalation("s", first.id, routes._request(), body)
        assert failure.value.status_code == 503
        assert first.status == "open" and next_row.status == "queued" and next_row.deadline_at is None
        assert not notifications and not state.gate_decision_records
    else:
        assert (await interaction.answer_escalation("s", first.id, routes._request(), body)).success
        assert notifications and notifications[0] == disk.read_text()
    assert len(writes) == 1
    attempted = AnalysisState.model_validate_json(writes[0])
    assert attempted.escalations[0].status == "answered" and len(attempted.gate_decision_records) == 1
    assert attempted.escalations[1].status == "open" and attempted.escalations[1].deadline_at is not None
    projection = gate_context(attempted, "annotation")
    assert projection["protocol_ready"] and projection["escalation_id"] == next_row.id


@pytest.mark.asyncio
async def test_waiting_behind_open_row_takes_no_state_snapshots(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import Mock
    from backend.workflow.agent_nodes import text_plan_batch

    state = _state()
    opened = EscalationRequest(id="already-open", context="gate", gate="annotation", question=_question())
    queued = EscalationRequest(
        id="waiting", context="batch_review", dispatch_id="d", review_id="r",
        question=_question(), status="queued",
    )
    state.escalations = [opened, queued]
    snapshot = Mock(wraps=text_plan_batch.StateTransaction)
    monkeypatch.setattr(text_plan_batch, "StateTransaction", snapshot)
    workflow = SimpleNamespace(_pause_event=asyncio.Event())
    workflow._pause_event.set()
    waiter = asyncio.create_task(text_plan_batch._wait_for_batch_answer(workflow, state, queued))
    try:
        await asyncio.sleep(0.15)
        assert not waiter.done()
        assert not snapshot.called
    finally:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
