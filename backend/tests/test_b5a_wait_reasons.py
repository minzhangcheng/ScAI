import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import EscalationQuestion, ResearchMandate
from backend.services import escalations, research_mandate
from backend.tests.test_phase1_mandate_escalation_core import _annotation_state
from backend.tests.test_phase2_batch_review import _text_state
from backend.tests.test_phase4_review_fixes import _question, _state
from backend.workflow.agent_nodes import mid_batch, text_plan_batch


def test_annotation_and_sample_reasons_survive_reserved_primary():
    state = _state()
    state.annotation_state = _annotation_state()
    state.annotation_state.validation_status = "partial"
    state.annotation_state.annotation_source = {}
    state.detected_sample_counts = [SimpleNamespace(
        conflicts=True, group_name="A", section="sequencing", data_type="RNA",
        detected_count=2, declared_count=3,
    )]
    result = research_mandate.evaluate_predecision_triggers(
        state, "annotation", ResearchMandate(reserved_decisions=["annotation"]),
    )
    assert result["code"] == "reserved_decision"
    reasons = {r["code"]: r for r in result["reasons"]}
    assert {"reserved_decision", "sample_count_conflict", "annotation_low_confidence",
            "annotation_validation_failed", "annotation_partition_unverified"} <= reasons.keys()
    # Known quality limitations are disclosed, not user-authorization holds.
    assert not reasons["annotation_validation_failed"]["requires_human"]
    assert reasons["annotation_validation_failed"]["quality"]
    assert not reasons["annotation_partition_unverified"]["requires_human"]
    assert reasons["annotation_partition_unverified"]["quality"]
    assert not reasons["annotation_low_confidence"]["requires_human"]
    assert not reasons["annotation_low_confidence"]["quality"]


@pytest.mark.parametrize(("why", "trigger", "reserved", "code"), [
    ("[red_line:r1] and [red_line:missing]", None, [], "unknown_authority_reference"),
    ("Routine choice", None, ["round_acceptance"], "reserved_decision"),
    ("Routine choice", "new_trigger", [], "new_trigger"),
    ("Routine choice", "recovery_requires_user", [], "recovery_requires_user"),
])
def test_native_gate_withholds_human_timer_on_issue_and_restored_expiry(why, trigger, reserved, code):
    state = _state(current_round=1)
    mandate = ResearchMandate(autonomy="tiered", soft_escalation_timeout_seconds=0,
        red_lines=[{"id": "r1", "text": "Obtain approval"}], reserved_decisions=reserved)
    question = EscalationQuestion(text="Continue?", why_asking=why, recommended=0, options=[
        {"label": "Continue", "action": {"action": "continue"}},
        {"label": "Stop", "action": {"action": "stop"}},
    ])
    from backend.services.gate_decisions import begin_gate_context
    context = begin_gate_context(state, "round_acceptance", round_number=1, stage="stage1")
    row = escalations.escalation_from_question(state, "round_acceptance", question, mandate=mandate,
                                               context=context, hard_trigger=trigger)
    row = escalations.enqueue_escalation(state, row)
    assert row.deadline_at is None
    reasons = research_mandate.blocking_reasons(state, row)
    assert any(reason["code"] == code and reason["requires_human"] for reason in reasons)
    if code == "unknown_authority_reference":
        assert any(reason["code"] == "authority_reference" and "r1" in reason["detail"] for reason in reasons)
    row.deadline_at = escalations.utcnow() - timedelta(seconds=1)
    assert escalations.apply_expiry_checks(state, row)
    assert row.status == "open" and row.deadline_at is None and row.answered_by is None


@pytest.mark.asyncio
@pytest.mark.parametrize("unknown", [False, True])
async def test_batch_owner_rechecks_expired_saved_question(monkeypatch, unknown):
    from backend.models.schema_parts.round_loop import PendingBatchReview

    state = _text_state()
    mandate = ResearchMandate(autonomy="tiered", soft_escalation_timeout_seconds=0)
    pending = PendingBatchReview(batch_id="batch", dispatch_id="dispatch", round_number=1, budget_scope="r1:stage1",
        plan_id=state.current_plan.id, review_id="review", mandate_snapshot=mandate)
    state.round_loop.pending_execution_review = pending
    question = EscalationQuestion(text="Close?", why_asking="[red_line:missing]" if unknown else "Routine review",
        recommended=0, options=[{"label": "Close", "action": {"control_action": "close_review", "continuation": "stage2_planning"}},
                                {"label": "Stop", "action": {"control_action": "close_review", "continuation": "end_analysis"}}])
    row = escalations.build_batch_review_escalation(state, dispatch_id="dispatch", review_id="review",
        batch_id="batch", question=question, mandate=mandate)
    assert (row.deadline_at is None) == unknown
    state.escalations = [row]
    row.deadline_at = escalations.utcnow() - timedelta(seconds=1)
    monkeypatch.setattr(text_plan_batch, "persist_review_state", AsyncMock(return_value=True))
    await text_plan_batch._wait_for_batch_answer(SimpleNamespace(), state, row, pending)
    assert row.status == ("open" if unknown else "timed_out")
    assert row.deadline_at is None and row.answered_by == (None if unknown else "timer")


@pytest.mark.asyncio
@pytest.mark.parametrize("unknown", [False, True])
async def test_mid_batch_issue_and_cold_park_reject_unknown_authority(monkeypatch, unknown):
    state = _text_state()
    mandate = ResearchMandate(autonomy="tiered", soft_escalation_timeout_seconds=0)
    question = _question()
    question.why_asking = "[red_line:missing]" if unknown else "Routine guidance"
    info = {"park_id": "park", "park_key": "key", "question": question, "question_digest": "digest",
            "checkpoint_name": "cp", "dispatch_id": "dispatch", "plan_id": state.current_plan.id,
            "plan_version": state.current_plan.id, "round_number": state.current_round, "lineage_id": "main",
            "stage": "stage1", "tool_call_id": "call", "runtime_pair_acknowledged": True,
            "runtime_identity": {"runtime_revision": 1}, "mandate_snapshot": mandate.model_dump(mode="json")}
    wf = SimpleNamespace(_send_state_sync=AsyncMock(), _set_status=lambda st, status: setattr(st, "status", status))
    monkeypatch.setattr(text_plan_batch, "persist_review_state", AsyncMock(return_value=True))
    await mid_batch.persist_mid_batch_park(wf, state, {"status": "mid_batch_park", "mid_batch_park": info},
        {"dispatch_id": "dispatch"})
    row = state.escalations[0]
    assert (row.deadline_at is None) == unknown
    row.deadline_at = escalations.utcnow() - timedelta(seconds=1)
    restored = type(state).model_validate_json(state.model_dump_json())
    saved = restored.escalations[0]
    wf._batch_review_event = asyncio.Event()
    task = asyncio.create_task(mid_batch.mid_batch_park_node(wf, {"analysis_state": restored}))
    try:
        if unknown:
            for _ in range(100):
                if saved.deadline_at is None or task.done():
                    break
                await asyncio.sleep(.002)
            assert saved.status == "open" and saved.deadline_at is None and saved.answered_by is None
            assert not task.done()
        else:
            await asyncio.wait_for(task, 2)
            assert saved.status == "timed_out" and saved.answered_by == "timer"
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_rowless_due_clock_keeps_legacy_zero_wait_for_masked_quality_reason():
    from backend.models.schemas import RoundResult
    from backend.services.gate_decisions import begin_gate_context, publish_gate_presentation
    from backend.tests.test_phase4_review_readiness_budget import _claim, _link

    state = _state(current_round=2, round_wait_seconds=0)
    state.claims = [_claim("core", core=True)]
    state.evidence_links = [_link("link", "core", source_valid=False)]
    state.round_results = [RoundResult(round_number=2, phase="innovation", claim_ids=["core"])]
    state.detected_sample_counts = [SimpleNamespace(
        conflicts=True, group_name="A", section="sequencing", data_type="RNA",
        detected_count=2, declared_count=3,
    )]
    context = begin_gate_context(state, "round_acceptance", round_number=2)
    projected = research_mandate.blocking_reasons(state, {**context, "gate": "round_acceptance"})
    assert not state.ledger_triggers
    by_code = {r["code"]: r for r in projected}
    assert {"sample_count_conflict", "core_claim_contradiction"} <= by_code.keys()
    # A masked quality limitation is disclosed but no longer a human hold.
    assert by_code["core_claim_contradiction"]["quality"]
    assert not by_code["core_claim_contradiction"]["requires_human"]
    assert research_mandate.evaluate_predecision_triggers(
        state, "round_acceptance", state.research_mandate,
    )["code"] == "sample_count_conflict"
    # With B5b off, a quality reason alone keeps the legacy native rule: the
    # zero-wait timeout still executes.
    published = publish_gate_presentation(state, "round_acceptance", wait_seconds=0)
    assert not published["hard_wait"] and published["wait_seconds"] == 0
    assert published["deadline_at"]


def test_assessment_error_is_quality_even_with_another_trigger(monkeypatch):
    from backend.services import conclusion_readiness
    state = _state(current_round=1)
    readiness = SimpleNamespace(ready=False, missing=["assessment_unavailable:unreadable"],
                                scope="direction", target_claim_ids=[], fingerprint="fp")
    monkeypatch.setattr(conclusion_readiness, "current_round_readiness", lambda state: (None, readiness))
    reasons = research_mandate.blocking_reasons(state, {
        "gate": "round_acceptance", "trigger_code": "run_budget_exhausted",
    })
    by_code = {r["code"]: (r["requires_human"], r["quality"]) for r in reasons}
    assert by_code == {
        "conclusion_readiness_assessment_failed": (False, True),
        "run_budget_exhausted": (False, False),
    }


def test_mixed_objectives_and_red_lines_keep_every_reference():
    mandate = ResearchMandate(red_lines=[{"id": "r1", "text": "approval"}])
    citations = research_mandate.scan_citations(
        mandate, "[objective] [objective:other] [red_line:r1] [red_line:absent]",
    )
    assert citations["cited_red_lines"] == ["r1"] and citations["cited_objective_id"] == "objective"
    assert set(citations["unknown_authority_ids"]) == {"objective:other", "absent"}


def test_resume_clears_legacy_expired_deadline_even_without_a_frozen_remainder():
    from backend.services.gate_decisions import begin_gate_context, rearm_gate_presentation

    state = _state(current_round=1)
    ctx = begin_gate_context(state, "round_acceptance", round_number=1)
    expired = (escalations.utcnow() - timedelta(seconds=1)).isoformat()
    ctx.update(recovery_requires_user=True, deadline_at=expired, paused_remaining_seconds=None)
    assert rearm_gate_presentation(state, "round_acceptance")
    assert ctx["deadline_at"] is None and ctx["hard_wait_reason"] == "recovery_requires_user"


@pytest.mark.asyncio
async def test_received_authority_timer_is_reopened_for_a_new_answer(monkeypatch):
    from backend.tests.test_phase1_cold_gate_recovery import _plan_state, _until, _workflow

    state = _plan_state()
    row = state.escalations[0]
    row.question.why_asking = "[objective]"
    row.status = "timed_out"
    row.answered_by = "timer"
    row.answer = {"action": "approve"}
    row.answer_digest = "archived-receipt"
    row.resolution_phase = "received"
    wf, _ = _workflow(monkeypatch, state)
    task = asyncio.create_task(wf._user_review_gate({"analysis_state": state, "planning_stage": "full"}))
    try:
        await _until(lambda: row.status == "open" and row.hard_trigger == "timer_recovery_invalid", task)
        assert not task.done() and row.answer_digest is None and row.answered_by is None
        assert row.answer is None and row.resolution_phase is None
        assert row.result_summary["rejected_timer_answer"]["answer_digest"] == "archived-receipt"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
