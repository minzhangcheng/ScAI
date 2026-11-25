"""A supplementary request honors its gate and its frozen execution allowance."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.constants import GATE_ROUND_WAIT
from backend.models.api_requests import SupplementaryAnalysisRequest
from backend.models.schemas import GateDecision, ResearchMandate, TaskStatus
from backend.routes import interaction
from backend.services.escalations import build_safe_escalation
from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate
from backend.tests.test_r1_round_stop_recommendation import _Workflow
from backend.tests.test_supplementary_budget_charges import _exhaust_cycles, _state
from backend.tests.test_supplementary_request_persistence import (
    _capture_and_settle, _queued_state, _supplementary_workflow,
)
from backend.workflow.core_parts import supplementary


@pytest.mark.asyncio
async def test_executor_budget_exhaustion_preserves_receipts_and_skips_literature(monkeypatch):
    state = _queued_state()
    state.round_loop.supplementary_charges[0].mandate_snapshot = state.research_mandate
    literature = AsyncMock(return_value={"report": "unexpected"})
    wf = _supplementary_workflow(state, {
        "bioinformatics_tasks": ["review labels"], "literature_topics": ["check prior evidence"],
    }, literature)
    wf.bioinformatics_agent.run_autonomous_analysis.return_value.update(
        status="budget_exhausted", findings=["result before timeout"],
        run_budget_issues=[{"code": "wall_clock_budget_exhausted"}],
    )
    monkeypatch.setattr("backend.services.session_store.async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr("backend.workflow.adata_checkpoint_hooks.capture_and_persist_boundary", _capture_and_settle)
    await supplementary._run_supplementary_analysis(wf, state, "supp-request", "round")
    request = state.sandbox_state["supplementary_requests_v1"]["supp-request"]
    assert request["status"] == "budget_blocked"
    literature.assert_not_awaited()
    await supplementary._run_supplementary_analysis(wf, state, "supp-request", "round")
    wf.bioinformatics_agent.run_autonomous_analysis.assert_awaited_once()
    from backend.services.report.quality import build_quality_disclosures
    cautions = build_quality_disclosures(state)["cautions"]
    time_limits = [item.lower() for item in cautions
                   if "supplement" in item.lower() and ("time" in item.lower() or "clock" in item.lower())]
    assert len(time_limits) == 1


def _round_gate():
    state = _state(status=TaskStatus.WAITING_INPUT, research_mandate=ResearchMandate(autonomy="tiered"))
    context = begin_gate_context(state, "round_acceptance", round_number=state.current_round)
    bind_gate_mandate(state, "round_acceptance")
    row = build_safe_escalation(state, "round_acceptance", reason="review", context=context)
    state.escalations.append(row)
    return state, context, row


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False])
async def test_supplementary_route_defers_to_the_current_question(monkeypatch, live):
    state, _, row = _round_gate()
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(interaction, "workflows", {state.id: object()} if live else {})
    # Only the question-answer endpoint may record an answer for this row.
    answer = AsyncMock()
    monkeypatch.setattr(interaction, "_answer_escalation_locked", answer)
    with pytest.raises(HTTPException) as exc:
        await interaction.request_supplementary_analysis(
            state.id, SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)),
            SupplementaryAnalysisRequest(target="round", request_text="check the summary"),
        )
    assert exc.value.status_code == 409 and row.status == "open"
    detail = exc.value.detail
    assert detail["code"] == "use_escalation_answer"
    assert (detail["escalation_id"], detail["question_revision"], detail["gate_instance_id"]) == (
        row.id, row.question_revision, row.gate_instance_id,
    )
    assert not state.round_loop.supplementary_charges and not state.gate_decision_records
    answer.assert_not_awaited()


@pytest.mark.asyncio
async def test_delegated_supplement_after_budget_exhaustion_returns_to_round_gate():
    state, context, old = _round_gate()
    _exhaust_cycles(state)
    old.status = "answered"
    old.answer = {"action": "let_pi_decide"}
    context["delegation_requested"] = True
    workflow = _Workflow()
    workflow.pi_agent.review_round_acceptance.return_value = GateDecision(
        gate="round_acceptance", outcome="decide", rationale="inspect evidence",
        action={"action": "supplementary", "request_text": "check the labels"},
    )
    await workflow._apply_delegated_wait_decision(
        {"analysis_state": state}, state, "round_acceptance", GATE_ROUND_WAIT, context, old,
    )
    assert state.status == TaskStatus.WAITING_INPUT
    assert any(row.status == "open" and row.hard_trigger for row in state.escalations)
    assert len(state.round_loop.supplementary_charges) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("exhaust_at", ["before_plan", "during_plan", "after_first_topic"])
async def test_wall_clock_gates_each_literature_task_and_terminal_recovery(monkeypatch, tmp_path, exhaust_at):
    from backend.models.schemas import AnalysisState, RunBudget

    state = _queued_state()
    charge = state.round_loop.supplementary_charges[0]
    charge.mandate_snapshot = ResearchMandate(version=2, budget=RunBudget(max_wall_clock_minutes=1))
    state.research_mandate = ResearchMandate(version=3, budget=RunBudget(max_wall_clock_minutes=240))
    if exhaust_at == "before_plan":
        state.budget_usage.accumulated_active_seconds = 65

    async def plan(*args, **kwargs):
        if exhaust_at == "during_plan":
            state.budget_usage.accumulated_active_seconds = 65
        return {"bioinformatics_tasks": [], "literature_topics": ["first", "second"]}

    async def fetch(*args, **kwargs):
        state.budget_usage.accumulated_active_seconds = 65
        return {"report": "first topic evidence"}

    fetch_topic = AsyncMock(side_effect=fetch)
    wf = _supplementary_workflow(state, {}, fetch_topic)
    wf.pi_agent.plan_supplementary_analysis.side_effect = plan
    monkeypatch.setattr("backend.services.session_store.async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr("backend.workflow.adata_checkpoint_hooks.capture_and_persist_boundary", _capture_and_settle)
    await supplementary._run_supplementary_analysis(wf, state, "supp-request", "round")
    request = state.sandbox_state["supplementary_requests_v1"]["supp-request"]
    assert request["status"] == "budget_blocked"
    assert wf.pi_agent.plan_supplementary_analysis.await_count == (0 if exhaust_at == "before_plan" else 1)
    assert fetch_topic.await_count == (1 if exhaust_at == "after_first_topic" else 0)
    if exhaust_at == "after_first_topic":
        assert "first topic evidence" in str(wf._current_graph_state["literature_result"])
    wf.bioinformatics_agent.run_autonomous_analysis.assert_not_awaited()

    file = tmp_path / "session.json"
    file.write_text(state.model_dump_json())
    reloaded = AnalysisState.model_validate_json(file.read_bytes())
    wf = _supplementary_workflow(reloaded, {}, AsyncMock())
    await supplementary._run_supplementary_analysis(wf, reloaded, "supp-request", "round")
    wf.pi_agent.plan_supplementary_analysis.assert_not_awaited()
    assert len(reloaded.round_loop.supplementary_charges) == 1
    assert reloaded.sandbox_state["supplementary_requests_v1"]["supp-request"]["status"] == "budget_blocked"
