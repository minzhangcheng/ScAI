import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schema_parts.review import ConclusionReadiness
from backend.models.schema_parts.round_loop import PendingBatchReview
from backend.models.schemas import EscalationQuestion, EscalationRequest, ResearchMandate, RoundResult, RunBudget, TaskStatus
from backend.services import escalations, unattended_policy
from backend.services.gate_decisions import begin_gate_context, mark_gate_protocol_ready
from backend.services.run_budget import check_run_budget
from backend.services.run_budget_gate import build_run_budget_row
from backend.tests.test_phase2_batch_review import _text_state
from backend.tests.test_phase4_review_fixes import _question
from backend.workflow.agent_nodes import mid_batch, text_plan_batch
from backend.workflow.agent_nodes.run_budget_gate import run_budget_gate_node


def _wf():
    return SimpleNamespace(
        _send_state_sync=AsyncMock(),
        _set_status=lambda state, status: setattr(state, "status", status),
        _batch_review_event=asyncio.Event(),
    )


def _budget(state):
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 61
    admission = ("main", state.current_round + 1)
    issues = check_run_budget(state, mandate=state.research_mandate, admission_identity=admission)
    assert [issue["code"] for issue in issues] == ["wall_clock_budget_exhausted"]
    return build_run_budget_row(state, issues=issues, admission_identity=admission,
                                resume_target="initialize_round", budget_scope="r2:stage1")


@pytest.mark.asyncio
async def test_real_budget_zero_publishes_and_reports_timer_without_extending(monkeypatch):
    state = _text_state()
    state.research_mandate = ResearchMandate(unattended_hard_wait_seconds=0)
    row = escalations.enqueue_escalation(state, _budget(state))
    assert row.status == "open" and row.deadline_at and unattended_policy.due_choice(state, row) is None
    saves = []
    async def persist(wf, session):
        saves.append((row.status, row.answered_by))
        return True
    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    wf = _wf()
    result = await asyncio.wait_for(run_budget_gate_node(wf, {"analysis_state": state}), 2)
    assert saves == [("open", None)] and result["_resume_loop_target"] == "generate_final_report"
    assert row.resolution_phase == "consumed" and row.answered_by == "timer"
    assert row.answer["action"] == "accept_run_budget_limitations" and not state.round_loop.budget_extensions
    code = row.result_summary["policy_code"]
    assert state.gate_decision_records[-1].policy_code == code
    assert state.sandbox_state["run_budget_limitation_records"][-1]["accepted_by"] == "timer"
    assert state.round_loop.summary_request_origin == state.round_loop.execution_review_continuation.origin == "timer"
    assert state.round_loop.execution_review_continuation.policy_code == code
    from backend.services.report.quality import build_quality_disclosures
    cautions = str(build_quality_disclosures(state))
    assert "Run budget limitation accepted by the timer" in cautions and code in cautions


@pytest.mark.parametrize("block", ["disabled", "reserved", "red_line", "unknown", "recovery", "unknown_trigger", "duplicate", "authority"])
def test_budget_policy_blocks_every_human_hold_and_nonunique_choice(block):
    state = _text_state()
    state.research_mandate = ResearchMandate(unattended_hard_wait_seconds=None if block == "disabled" else 0,
        red_lines=[{"id": "r", "text": "Require approval"}],
        reserved_decisions=["round_acceptance"] if block == "reserved" else [])
    row = _budget(state)
    if block in {"red_line", "unknown"}:
        row.question.why_asking = "[red_line:r]" if block == "red_line" else "[red_line:unlisted]"
    elif block in {"unknown_trigger", "recovery"}:
        row.result_summary["trigger_reasons"] = [{"code": "unlisted" if block == "unknown_trigger" else "recovery_requires_user"}]
    elif block == "duplicate":
        row.question.options.append(next(o for o in row.question.options if o.action["action"] == "accept_run_budget_limitations"))
    elif block == "authority":
        row.result_summary["proposed_category"] = "authority"
    row = escalations.enqueue_escalation(state, row)
    assert row.deadline_at is None and unattended_policy.choice(state, row) is None


@pytest.mark.asyncio
async def test_real_batch_takes_only_the_unique_end_option(monkeypatch):
    state = _text_state()
    mandate = ResearchMandate(unattended_hard_wait_seconds=0)
    state.research_mandate = mandate
    pending = PendingBatchReview(batch_id="b", dispatch_id="d", review_id="r", plan_id=state.current_plan.id,
                                 round_number=1, budget_scope="r1:stage1", mandate_snapshot=mandate)
    state.round_loop.pending_execution_review = pending
    question = EscalationQuestion(text="Budget exhausted", recommended=0, options=[
        {"label": "Advance", "action": {"control_action": "close_review", "continuation": "stage2_planning"}},
        {"label": "Report", "action": {"control_action": "close_review", "continuation": "end_analysis"}},
    ])
    row = escalations.build_batch_review_escalation(state, dispatch_id="d", review_id="r",
        batch_id="b", question=question, mandate=mandate, hard_trigger="execution_cycle_budget_exhausted")
    key = escalations.batch_review_context_key("d", "r")
    pending.escalation_id = row.id
    state.pending_gate_context[key] = {"instance_id": key, "ready": True, "escalation_id": row.id}
    row = escalations.enqueue_escalation(state, row)
    monkeypatch.setattr(text_plan_batch, "persist_review_state", AsyncMock(return_value=True))
    await asyncio.wait_for(text_plan_batch._wait_for_batch_answer(_wf(), state, row, pending), 2)
    assert row.status == "timed_out" and row.answered_by == "timer"
    assert row.answer == question.options[1].action
    assert row.result_summary["policy_code"] == "unattended:batch_review:execution_cycle_budget_exhausted"


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [False, True])
async def test_legacy_midbatch_bound_text_is_used_only_for_same_revision(monkeypatch, change):
    state = _text_state()
    mandate = ResearchMandate(autonomy="legacy", unattended_hard_wait_seconds=0)
    state.research_mandate = mandate
    info = {"park_id":"park", "park_key":"key", "question":_question(), "question_digest":"digest",
            "checkpoint_name":"cp", "dispatch_id":"dispatch", "plan_id":state.current_plan.id,
            "plan_version":state.current_plan.id, "round_number":state.current_round, "lineage_id":"main",
            "stage":"stage1", "tool_call_id":"call", "runtime_pair_acknowledged":True,
            "runtime_identity":{"runtime_revision":1}, "mandate_snapshot":mandate.model_dump(mode="json")}
    wf = _wf()
    monkeypatch.setattr(text_plan_batch, "persist_review_state", AsyncMock(return_value=True))
    await mid_batch.persist_mid_batch_park(wf, state, {"status":"mid_batch_park","mid_batch_park":info}, {"dispatch_id":"dispatch"})
    restored = type(state).model_validate_json(state.model_dump_json())
    row = restored.escalations[0]
    park = restored.round_loop.mid_batch_parks[0]
    assert row.deadline_at
    if change:
        row.question.options[0].action["guidance"] = "different guidance"
    task = asyncio.create_task(mid_batch.mid_batch_park_node(wf, {"analysis_state":restored}))
    try:
        if change:
            for _ in range(100):
                if row.deadline_at is None or task.done():
                    break
                await asyncio.sleep(.002)
            assert row.status == "open" and row.deadline_at is None and park.answered_by is None
        else:
            await asyncio.wait_for(task, 2)
            assert row.status == "timed_out" and park.answered_by == "timer"
            assert park.answer_action == {"guidance":"A"} and park.policy_code == "unattended:mid_batch:judgement"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_native_published_recommendation_rechecks_due_binding_and_discloses_limitation():
    from backend.services.gate_actions import apply_gate_action
    from backend.tests.test_phase1_mandate_escalation_core import _annotation_state
    state = _text_state()
    state.annotation_state = _annotation_state()
    mandate = ResearchMandate(unattended_hard_wait_seconds=0)
    state.research_mandate = mandate
    ctx = begin_gate_context(state, "annotation", round_number=1)
    row = escalations.build_safe_escalation(state, "annotation", reason="labels", context=ctx, mandate=mandate,
        hard_trigger="annotation_risk", recommendation={"action":"accept_pi_labels"})
    row = escalations.enqueue_escalation(state, row)
    assert row.deadline_at and unattended_policy.due_choice(state, row) is None
    mark_gate_protocol_ready(state, "annotation", ready=True, escalation_id=row.id,
                             question_revision=row.question_revision, instance_id=ctx["instance_id"])
    assert unattended_policy.due_choice(state, row)
    assert escalations.apply_expiry_checks(state, row) is None
    validated = escalations.recommended_timer_action(row, "annotation")
    assert validated == {"action":"accept_pi_labels"}
    result = apply_gate_action(state, "annotation", validated, actor="timer", decision_id="timer-id", escalation=row)
    assert result.record.policy_code == row.result_summary["policy_code"]
    assert state.sandbox_state["conclusion_limitations"][-1]["accepted_by"] == "timer"


@pytest.mark.asyncio
async def test_integration_owner_records_timer_limitations_and_evidence_text():
    from backend.workflow.integration import IntegrationMixin

    state = _text_state()
    state.research_mandate = ResearchMandate(unattended_hard_wait_seconds=0)
    readiness = ConclusionReadiness(checked_round=1, scope="integration", ready=False,
                                    missing=["no conclusion target"], fingerprint="fp")
    result = RoundResult(round_number=1, phase="integration", result_identity_key="rr",
                         conclusion_readiness=readiness)
    state.round_results = [result]
    wf = _wf()
    async def sync(state, change_type, **kwargs):
        # The real messaging owner acknowledges host questions after the durable save.
        escalations.acknowledge_host_questions(state)
    wf._send_state_sync = sync
    handled = await asyncio.wait_for(IntegrationMixin._ask_integration_conclusion_readiness(
        wf, {"analysis_state":state}, state, result, readiness), 2)
    assert handled == "finalize_with_limitations"
    row = state.escalations[-1]
    assert row.resolution_phase == "consumed" and row.answered_by == "timer"
    assert not result.conclusion_readiness.ready
    policy = "unattended:integration_conclusion_readiness:conclusion_not_ready"
    assert row.result_summary["policy_code"] == policy
    assert any(policy in note and "user explicitly finalized" not in note for note in result.evidence_notes)
    stored = state.sandbox_state["conclusion_limitations"][-1]
    assert stored["accepted_by"] == "timer" and stored["policy_code"] == policy
    from backend.services.report.quality import build_quality_disclosures
    assert f"Timer ({policy}) accepted a limitation" in str(build_quality_disclosures(state))


@pytest.mark.asyncio
async def test_pause_human_winner_and_save_failure_cannot_be_overwritten():
    state = _text_state()
    state.research_mandate = ResearchMandate(unattended_hard_wait_seconds=0)
    row = escalations.enqueue_escalation(state, _budget(state))
    escalations.acknowledge_host_questions(state)
    wf = _wf()
    state.status = TaskStatus.PAUSED
    assert not await unattended_policy.expire_host_question(wf, state, row)
    state.status = TaskStatus.WAITING_INPUT
    wf._send_state_sync.side_effect = RuntimeError("failed save")
    with pytest.raises(RuntimeError, match="failed save"):
        await unattended_policy.expire_host_question(wf, state, row)
    assert row.status == "open" and row.answered_by is None and not state.gate_decision_records
    row.status = "answered"
    row.answered_by = "user"
    row.answer = {"action":"stop_run_budget"}
    assert not await unattended_policy.expire_host_question(wf, state, row)
    assert row.answer == {"action":"stop_run_budget"} and row.answered_by == "user"


@pytest.mark.asyncio
async def test_unverified_host_receipt_reopens_without_applying_or_reviving_timer():
    state = _text_state()
    state.research_mandate = ResearchMandate(unattended_hard_wait_seconds=0)
    row = escalations.enqueue_escalation(state, _budget(state))
    escalations.acknowledge_host_questions(state)
    wf = _wf()
    assert await unattended_policy.expire_host_question(wf, state, row)
    row.question_revision += 1
    restored = type(state).model_validate_json(state.model_dump_json())
    old = restored.escalations[0]
    assert await unattended_policy.reopen_unverified_receipt(wf, restored, old)
    assert old.status == "open" and old.hard_trigger == "timer_recovery_invalid"
    assert old.answered_by is None and old.answer_digest is None and old.deadline_at is None
    assert old.result_summary["rejected_timer_answer"]["answer"]["action"] == "accept_run_budget_limitations"
    assert not restored.round_loop.summary_requested and not restored.sandbox_state.get("run_budget_limitation_records")


def test_duplicate_or_truncated_midbatch_options_never_fall_back_to_the_tiered_timer():
    from backend.models.schemas import EscalationOption
    state = _text_state()
    mandate = ResearchMandate(autonomy="tiered", soft_escalation_timeout_seconds=0,
                              unattended_hard_wait_seconds=0)
    state.research_mandate = mandate
    row = EscalationRequest(context="mid_batch", mandate_snapshot=mandate, question=_question(),
                            soft_timeout_seconds=0, deadline_at=escalations.utcnow())
    row.question.options.append(EscalationOption(label="same", action=row.question.options[0].action))
    assert not unattended_policy.arm(state, row)
    assert row.soft_timeout_seconds is None and row.deadline_at is None
    row.question.options.pop()
    row.question.options[0].action["guidance"] = "a"*8001
    assert not unattended_policy.choice(state, row)


@pytest.mark.asyncio
async def test_explicit_mandate_revocation_wins_over_persisted_and_reenabled_timer(monkeypatch):
    from backend.models.api_requests import MandateUpdateRequest
    from backend.routes import session_config

    state = _text_state()
    state.id = "b5b-mandate-revoke"
    state.research_mandate = ResearchMandate(unattended_hard_wait_seconds=120)
    row = escalations.enqueue_escalation(state, _budget(state))
    escalations.acknowledge_host_questions(state)
    previous_deadline = row.deadline_at
    assert previous_deadline and row.soft_timeout_seconds == 120
    # An unrelated, pre-existing tiered timer belongs to the ordinary policy.
    normal = EscalationRequest(context="batch_review", question=_question(), status="queued",
                               soft_timeout_seconds=30, mandate_snapshot=state.research_mandate.model_copy(deep=True))
    state.escalations.append(normal)
    monkeypatch.setattr(session_config, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(session_config, "update_session_cache", AsyncMock())
    monkeypatch.setattr(session_config, "async_save_session", AsyncMock(return_value=True))
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    async def update(value):
        await session_config.update_research_mandate(state.id, request, MandateUpdateRequest(
            objective="test", unattended_hard_wait_seconds=value))
    await update(None)
    assert normal.soft_timeout_seconds == 30
    assert row.deadline_at is None and row.result_summary["unattended_revoked"]
    assert row.mandate_snapshot.unattended_hard_wait_seconds == 120
    # A worker that already observed the old deadline still cannot apply it.
    row.deadline_at = escalations.utcnow() - timedelta(seconds=1)
    wf = _wf()
    assert not await unattended_policy.expire_host_question(wf, state, row)
    assert row.status == "open" and row.answered_by is None
    await update(0)
    assert not unattended_policy.arm(state, row) and row.deadline_at is None
    # An earlier question with a disabled mandate cannot gain opt-in from a later edit.
    normal.mandate_snapshot = ResearchMandate()
    assert unattended_policy.choice(state, normal) is None


@pytest.mark.asyncio
async def test_failed_mandate_revocation_rolls_back_original_clock(monkeypatch):
    from backend.models.api_requests import MandateUpdateRequest
    from backend.routes import session_config

    state = _text_state()
    state.id = "b5b-revoke-failure"
    state.research_mandate = ResearchMandate(unattended_hard_wait_seconds=120)
    row = escalations.enqueue_escalation(state, _budget(state))
    before = state.model_dump(mode="json")
    monkeypatch.setattr(session_config, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(session_config, "update_session_cache", AsyncMock())
    monkeypatch.setattr(session_config, "async_save_session", AsyncMock(return_value=False))
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as rejected:
        await session_config.update_research_mandate(state.id, SimpleNamespace(state=SimpleNamespace(user_id="owner")),
            MandateUpdateRequest(objective="test", unattended_hard_wait_seconds=None))
    assert rejected.value.status_code == 503
    assert row.deadline_at is not None and state.model_dump(mode="json") == before


@pytest.mark.asyncio
async def test_enabling_mandate_does_not_authorize_a_previously_published_budget_question(monkeypatch):
    from backend.models.api_requests import MandateUpdateRequest
    from backend.routes import session_config

    state = _text_state()
    state.id = "b5b-mandate-enable-existing"
    row = escalations.enqueue_escalation(state, _budget(state))
    escalations.acknowledge_host_questions(state)
    assert row.status == "open" and escalations.host_question_ready(row) and row.deadline_at is None
    monkeypatch.setattr(session_config, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(session_config, "update_session_cache", AsyncMock())
    monkeypatch.setattr(session_config, "async_save_session", AsyncMock(return_value=True))
    await session_config.update_research_mandate(state.id, SimpleNamespace(state=SimpleNamespace(user_id="owner")),
        MandateUpdateRequest(objective="test", unattended_hard_wait_seconds=0))
    assert not unattended_policy.arm(state, row)
    assert row.deadline_at is None and row.mandate_snapshot.unattended_hard_wait_seconds is None
    assert unattended_policy.choice(state, _budget(state))["action"] == {"action":"accept_run_budget_limitations"}


@pytest.mark.asyncio
async def test_disabling_after_the_timer_commits_keeps_the_existing_receipt_replayable(monkeypatch):
    from backend.models.api_requests import MandateUpdateRequest
    from backend.routes import session_config

    state = _text_state()
    state.id = "b5b-disable-after-receipt"
    state.research_mandate = ResearchMandate(unattended_hard_wait_seconds=0)
    row = escalations.enqueue_escalation(state, _budget(state))
    escalations.acknowledge_host_questions(state)
    wf = _wf()
    assert await unattended_policy.expire_host_question(wf, state, row)
    monkeypatch.setattr(session_config, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(session_config, "update_session_cache", AsyncMock())
    monkeypatch.setattr(session_config, "async_save_session", AsyncMock(return_value=True))
    await session_config.update_research_mandate(state.id, SimpleNamespace(state=SimpleNamespace(user_id="owner")),
        MandateUpdateRequest(objective="test", unattended_hard_wait_seconds=None))
    saved = type(state).model_validate_json(state.model_dump_json())
    receipt = saved.escalations[0]
    assert unattended_policy.choice(saved, receipt) is None
    assert unattended_policy.receipt_matches(saved, receipt) and not await unattended_policy.reopen_unverified_receipt(wf, saved, receipt)
    assert not await unattended_policy.expire_host_question(wf, saved, receipt)
    assert len(saved.gate_decision_records) == 1
