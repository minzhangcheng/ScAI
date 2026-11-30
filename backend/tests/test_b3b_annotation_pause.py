import asyncio

import pytest

from backend.models.schemas import (
    AnalysisState, AnnotationConfirmationState, ClusterAnnotation, EscalationOption,
    EscalationQuestion, ResearchMandate, TaskStatus,
)
from backend.routes import interaction
from backend.services.escalations import enqueue_escalation, escalation_from_question, suspend_open_timer
from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate
from backend.tests.test_phase1_cold_gate_recovery import _workflow
from backend.workflow.annotation_parts import callback
from backend.workflow.gate_protocol import clear_pause_markers, wait_until_resumed


@pytest.mark.asyncio
async def test_annotation_landing_yields_and_rearms_same_question_after_resume(monkeypatch):
    state = AnalysisState(
        user_id="owner", current_round=1, plan_format="text", status=TaskStatus.WAITING_ANNOTATION,
        research_mandate=ResearchMandate(autonomy="tiered", soft_escalation_timeout_seconds=60),
        annotation_state=AnnotationConfirmationState(
            pending=True, validation_status="completed", annotation_source={"partition_digest": "digest"},
            cluster_annotations=[ClusterAnnotation(cluster_id="0", cell_type="T", confidence="high")],
        ),
    )
    context = begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    bind_gate_mandate(state, "annotation")
    confirm = {"action": "confirm", "overrides": []}
    question = EscalationQuestion(text="Accept the labels?", recommended=0, options=[
        EscalationOption(label="Confirm", action=confirm),
        EscalationOption(label="Review markers", action={"action": "supplementary", "request_text": "Check markers"}),
    ])
    row = enqueue_escalation(state, escalation_from_question(state, "annotation", question, context=context))
    wf, _ = _workflow(monkeypatch, state)
    waiting, landing, rearmed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    real_gate_wait = callback.wait_for_escalation_or_pause

    async def observe_wait(*args):
        (rearmed if waiting.is_set() else waiting).set()
        return await real_gate_wait(*args)

    async def observe_resume(*args):
        landing.set()
        await wait_until_resumed(*args)

    async def reject_wait_on_set_event():
        pytest.fail("annotation awaited an already-set pause event during landing")

    monkeypatch.setattr(callback, "wait_for_escalation_or_pause", observe_wait)
    monkeypatch.setattr(callback, "wait_until_resumed", observe_resume)
    # Catch the previous busy loop without letting it monopolize pytest's event loop.
    monkeypatch.setattr(wf._pause_event, "wait", reject_wait_on_set_event)
    task = asyncio.create_task(callback.resume_parked_annotation_confirmation(wf, state))
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        assert row.deadline_at is not None
        wf.begin_pause_landing()
        suspend_open_timer(state)
        await asyncio.wait_for(landing.wait(), 2)
        remaining = row.paused_remaining_seconds
        await asyncio.sleep(0)
        assert wf._pause_event.is_set() and wf._pause_landing
        assert remaining > 0 and row.deadline_at is None and not task.done()
        clear_pause_markers(state, wf)
        wf.signal_resume()
        await asyncio.wait_for(rearmed.wait(), 2)
        assert row.paused_remaining_seconds is None and row.deadline_at is not None
        await interaction._answer_escalation_locked(state.id, state, row, action=confirm)
        await asyncio.wait_for(task, 2)
        assert state.annotation_state.confirmed
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
