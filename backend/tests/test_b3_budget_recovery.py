"""Budget questions retain their limit scope and batch replies release their own clock."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import EscalationAnswerRequest
from backend.models.schema_parts.mandate import RunBudget
from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes import interaction
from backend.services import run_budget
from backend.services.escalations import acknowledge_host_questions, next_promotable_escalation
from backend.services.run_budget_gate import build_run_budget_row
from backend.tests.test_b1_proposal_ledger import CLAIM, _proposal, _question
from backend.tests.test_phase1_escalation_routes import _request
from backend.tests.test_phase2_review_fixes import _batch_pending, _review_state
from backend.workflow.agent_nodes import text_plan_batch as batch
from backend.workflow.agent_nodes.bioinformatics_dispatch import _bind_bioinformatics_dispatch_boundary
from backend.workflow.agent_nodes.run_budget_gate import run_budget_gate_node
from backend.workflow.planning_parts.dialogue import _approve_text_revision_directly


def _owner(state, monkeypatch):
    owner = SimpleNamespace(session_id=state.id, _send_state_sync=AsyncMock(),
                            _set_status=lambda s, status: setattr(s, "status", status))
    monkeypatch.setattr(interaction, "workflows", {state.id: owner})
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    return owner


def _budget_row(state):
    state.status = TaskStatus.WAITING_INPUT
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 60
    issues = run_budget.check_run_budget(state, mandate=state.research_mandate)
    row = build_run_budget_row(state, issues=issues, admission_identity=("main", 1),
                               resume_target="bioinformatics_analysis")
    state.escalations.append(row)
    return row


@pytest.mark.asyncio
@pytest.mark.parametrize("format_", ["scoped", "legacy_issue", "legacy_base", "legacy_snapshot"])
async def test_budget_admission_accepts_unrelated_edit_through_grant(monkeypatch, format_):
    state = _review_state()
    owner = _owner(state, monkeypatch)
    row = _budget_row(state)
    if format_ != "scoped":
        row.result_summary["policy_digest"] = run_budget.budget_policy_digest(state.research_mandate)
    issue = row.result_summary["issues"][0]
    if format_ in ("legacy_base", "legacy_snapshot"):
        del issue["policy_digest"]
    if format_ == "legacy_snapshot":
        del issue["base_limit_minutes"]
    if format_ == "legacy_base":
        row.mandate_snapshot = None
    state.research_mandate.budget.max_additional_cycles += 1
    row.status = "queued"
    assert next_promotable_escalation(state) is row
    row.status = "open"
    acknowledge_host_questions(state)
    owner.pi_agent = SimpleNamespace(interpret_escalation_answer=AsyncMock(return_value={"option_index": 0}))
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=state))
    body = EscalationAnswerRequest(text="Grant thirty minutes", hard_wait_confirmed=True)
    proposed = await interaction.answer_escalation(state.id, row.id, _request(), body)
    assert proposed.data["status"] == "needs_confirmation"
    assert row.status == "open" and not state.round_loop.budget_extensions
    proposal = proposed.data["proposal"]
    scope = proposal["scope"]
    confirmed = await interaction.answer_escalation(state.id, row.id, _request(), EscalationAnswerRequest(
        text=proposal["text"], confirmation_token=proposal["token"],
        client_request_id="confirm-grant", origin="user", hard_wait_confirmed=True,
        expected_gate_instance_id=scope["gate_instance_id"],
        expected_question_revision=scope["question_revision"],
        presentation_revision=scope["presentation_revision"],
    ))
    assert confirmed.success and row.resolution_phase == "received"
    owner.pi_agent.interpret_escalation_answer.assert_awaited_once()
    restored = AnalysisState.model_validate_json(state.model_dump_json())
    result = await run_budget_gate_node(owner, {"analysis_state": restored})
    assert result["_resume_loop_target"] == "bioinformatics_analysis"
    assert len(restored.round_loop.budget_extensions) == 1
    assert not run_budget.check_run_budget(restored, mandate=restored.research_mandate)


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", ["max_wall_clock_minutes", "max_direction_rounds"])
async def test_changing_either_displayed_limit_invalidates_multi_limit_question(changed):
    state = _review_state()
    state.status = TaskStatus.WAITING_INPUT
    state.research_mandate.budget = RunBudget(max_direction_rounds=0, max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 100
    issues = run_budget.check_run_budget(state, mandate=state.research_mandate, new_direction=True)
    row = build_run_budget_row(state, issues=issues, admission_identity=("main", 1),
                               resume_target="initialize_round")
    assert {issue["limit_kind"] for issue in issues} == {"wall_clock", "direction_rounds"}
    row.status = "open"
    state.escalations.append(row)
    acknowledge_host_questions(state)
    state.research_mandate.budget.max_additional_cycles += 1
    await interaction._validate_free_text_target(state, row)
    setattr(state.research_mandate.budget, changed, 7)
    with pytest.raises(HTTPException) as exc:
        await interaction._validate_free_text_target(state, row)
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_changed_exhausted_limit_refused_at_answer_and_at_consumption(monkeypatch):
    state = _review_state()
    owner = _owner(state, monkeypatch)
    row = _budget_row(state)
    row.status = "open"
    acknowledge_host_questions(state)
    await interaction._answer_run_budget_locked(state.id, state, row, option_index=0)
    state.research_mandate.budget.max_wall_clock_minutes = 5
    with pytest.raises(RuntimeError, match="policy changed"):
        await run_budget_gate_node(owner, {"analysis_state": state})
    assert not state.round_loop.budget_extensions
    row.status = "queued"
    assert next_promotable_escalation(state) is None
    row.status = "open"
    with pytest.raises(HTTPException) as exc:
        await interaction._answer_run_budget_locked(state.id, state, row, option_index=0)
    assert exc.value.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("other_wait", [False, True])
async def test_rejected_proposal_cold_reply_resumes_own_clock_and_dispatches_once(monkeypatch, other_wait):
    state = _review_state()
    state.research_mandate.autonomy = "tiered"
    owner = _owner(state, monkeypatch)
    monkeypatch.setattr(batch, "persist_review_state", AsyncMock(return_value=True))
    pending, _ = _batch_pending(state)
    batch._stored_review_proposal(state, pending, _proposal())
    snapshots = []

    async def receive(_owner, live_state, row, _pending):
        if other_wait:
            run_budget.park(live_state, "pause", "unrelated")
        await interaction._answer_batch_review_locked(live_state.id, live_state, row, option_index=1)
        snapshots.append(live_state.model_dump_json())

    monkeypatch.setattr(batch, "_wait_for_batch_answer", receive)
    await batch.ask_batch_review_question(owner, state, pending, question=_question(),
                                         mandate=pending.mandate_snapshot)
    state = AnalysisState.model_validate_json(snapshots[0])
    assert len(state.budget_usage.parked_reasons) == 2 + other_wait
    graph_state = {}
    result = await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state=graph_state)
    assert result["control_action"] == "request_changes"
    assert not state.claims
    assert any(record.origin == "proposal_rewrite" and record.proposed_claims == [CLAIM]
               for record in state.batch_reviews)
    assert set(state.budget_usage.parked_reasons) == ({"pause:unrelated"} if other_wait else set())
    assert (state.budget_usage.active_since is None) == other_wait
    if other_wait:
        return
    await batch.apply_text_continuation(owner, state, {}, result, graph_state=graph_state)
    old_plan = state.current_plan
    revision = old_plan.model_copy(update={
        "id": "plan-redo", "body": "# Review sample grouping", "revision_of": old_plan.id,
        "change_explanation": "Check the requested groups.", "status": "user_reviewing",
        "cohort_declaration_draft": {"scope": "full"},
    })
    assert await _approve_text_revision_directly(owner, graph_state, state, revision, previous_plan=old_plan)
    dispatch_id = state.round_loop.pending_text_revision_dispatch.dispatch_id
    for attempt in range(2):
        if attempt:
            state = AnalysisState.model_validate_json(state.model_dump_json())
        boundary = {}
        await _bind_bioinformatics_dispatch_boundary(owner, boundary, state, "stage1", AsyncMock(return_value=True))
        assert boundary["bound_dispatch_id"] == dispatch_id
    additional = [r.dispatch_id for r in state.round_loop.additional_execution_dispatches if r.kind == "additional"]
    assert additional == [dispatch_id]
    assert not state.claims
