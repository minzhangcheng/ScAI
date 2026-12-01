"""Durable loop owners across restart, through the real initialize/router code."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    ResearchMandate,
    TaskStatus,
)
from backend.models.schema_parts.cohort import CohortDeclaration
from backend.models.schema_parts.round_loop import (
    DispatchRecord,
    PendingBatchReview,
    ReviewContinuation,
)
from backend.services.execution_cycles import (
    clear_user_summary_stop,
    record_user_summary_request,
)
from backend.services.plan_versions import bind_cohort_declaration
from backend.workflow.initialize import InitializeMixin
from backend.workflow.loop_state import loop_entry_target, resolve_loop_entry
from backend.workflow.routing import RoutingMixin


def _plan(stage: str = "stage1") -> AnalysisPlan:
    return AnalysisPlan(
        id=f"plan-{stage}",
        phase="exploration",
        stage=stage,
        overview="Restart test",
        body="# Plan\n\nQC, cluster and annotate.",
        cohort_declaration_draft={
            "scope": "full",
        },
        steps=[],
        status="approved",
        approved_by="co_pi",
    )


def _state(stage: str = "stage1") -> AnalysisState:
    state = AnalysisState(
        id="recovery-session",
        user_id="owner",
        current_round=3,
        status=TaskStatus.RUNNING,
        plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    state.current_plan = _plan(stage)
    bind_cohort_declaration(
        state,
        state.current_plan,
        {"scope": "full"},
        actor="user",
        decision_id="decision-1",
    )
    return state


def _dispatch(state: AnalysisState, dispatch_id: str = "dispatch-1") -> DispatchRecord:
    scope = f"r{state.current_round}:{state.current_plan.stage}"
    record = DispatchRecord(
        dispatch_id=dispatch_id,
        round_number=state.current_round,
        budget_scope=scope,
        stage=state.current_plan.stage,
        plan_id=state.current_plan.id,
        plan_version=state.current_plan.id,
        kind="initial",
        origin="user",
        state="completed",
        result_status="completed",
    )
    state.round_loop.additional_execution_dispatches.append(record)
    return record


def _pending(state: AnalysisState, review: dict) -> PendingBatchReview:
    record = _dispatch(state)
    pending = PendingBatchReview(
        batch_id=record.dispatch_id,
        dispatch_id=record.dispatch_id,
        round_number=state.current_round,
        budget_scope=record.budget_scope,
        plan_id=state.current_plan.id,
        plan_version_text=state.current_plan.id,
        batch={"status": "completed", "summary": "done"},
        review=review,
        review_id="review-1",
    )
    state.round_loop.pending_execution_review = pending
    return pending


class _Workflow(InitializeMixin, RoutingMixin):
    session_id = "recovery-session"


@pytest.mark.asyncio
async def test_pending_review_restart_preserves_round_plan_and_routes_owner():
    state = _state()
    _pending(
        state,
        {
            "control_action": "close_review",
            "continuation": "stage2_planning",
            "round_status_decision": {"decided": "completed"},
        },
    )
    entry = resolve_loop_entry(state)
    assert entry.preserve_round is True
    assert entry.pending_review_retry is True
    assert loop_entry_target(entry) == "bioinformatics_analysis"

    wf = _Workflow()
    returned = await wf._initialize_round(
        {"analysis_state": state, "current_round": state.current_round},
    )
    assert returned["_resume_loop_target"] == "bioinformatics_analysis"
    assert returned["current_round"] == 3
    assert state.current_round == 3
    assert state.current_plan is not None
    assert wf._should_continue_after_init(returned) == (
        "route_bioinformatics_analysis"
    )


@pytest.mark.asyncio
async def test_request_changes_restart_routes_discussion_with_context():
    state = _state()
    _pending(
        state,
        {
            "control_action": "request_changes",
            "requested_change": "Repeat the clustering with the declared resolution.",
            "issues": "resolution mismatch",
            "reasoning": "The batch used a different resolution.",
        },
    ).continuation_applied = True  # restart after the applied continuation
    wf = _Workflow()
    returned = await wf._initialize_round(
        {"analysis_state": state, "current_round": state.current_round},
    )
    assert returned["_resume_loop_target"] == "planning_dialogue"
    assert returned["plan_revision_needed"] is True
    assert returned["plan_revision_context"]["requested_change"].startswith(
        "Repeat the clustering"
    )
    assert returned["plan_approved"] is False
    assert state.current_round == 3
    assert wf._should_continue_after_init(returned) == "route_planning_dialogue"


@pytest.mark.asyncio
async def test_continuation_restart_routes_synthesis_without_review_replay():
    state = _state()
    _dispatch(state)
    state.round_loop.execution_review_continuation = ReviewContinuation(
        action="continue_workflow",
        review_id="review-1",
        dispatch_id="dispatch-1",
        reason="closed",
    )
    wf = _Workflow()
    returned = await wf._initialize_round(
        {"analysis_state": state, "current_round": state.current_round},
    )
    assert returned["_resume_loop_target"] == "literature_research"
    assert returned["current_round"] == 3
    assert wf._should_continue_after_init(returned) == (
        "route_literature_research"
    )


@pytest.mark.asyncio
async def test_summary_restart_routes_report_and_explicit_start_clears_stop():
    state = _state()
    record_user_summary_request(state, reason="stop now")
    assert resolve_loop_entry(state).preserve_round is True
    wf = _Workflow()
    returned = await wf._initialize_round(
        {"analysis_state": state, "current_round": state.current_round},
    )
    assert returned["human_stop_requested"] is True
    assert returned["should_continue"] is False
    assert returned["current_round"] == 3
    assert wf._should_continue_after_init(returned) == "stop"

    assert clear_user_summary_stop(state) is True
    assert state.round_loop.user_summary_requested is False
    assert state.round_loop.execution_review_continuation is None


@pytest.mark.asyncio
async def test_stage2_planning_continuation_survives_until_approved_intent():
    state = _state()
    _dispatch(state)
    state.round_loop.execution_review_continuation = ReviewContinuation(
        action="stage2_planning",
        review_id="review-1",
        dispatch_id="dispatch-1",
        reason="Stage 1 closed with a technical checkpoint.",
    )
    state.current_plan = None
    wf = _Workflow()
    returned = await wf._initialize_round(
        {"analysis_state": state, "current_round": state.current_round},
    )
    assert returned["_resume_loop_target"] == "planning_dialogue"
    assert returned["planning_stage"] == "stage2"
    assert returned["planning_context"]["pi_selected_continuation"] == (
        "stage2_planning"
    )
    assert state.round_loop.execution_review_continuation.consumed is False
    assert state.current_round == 3


@pytest.mark.asyncio
async def test_executing_dispatch_without_a_receipt_is_not_replayed(monkeypatch):
    from backend.workflow.agent_nodes import bioinformatics_node

    monkeypatch.setattr(
        bioinformatics_node, "cache_hit", lambda *a, **k: None, raising=False,
    )
    monkeypatch.setattr(
        bioinformatics_node, "cache_store", lambda *a, **k: None, raising=False,
    )
    state = _state()
    record = _dispatch(state)
    record.state = "executing"
    record.result_status = None
    wf = SimpleWorkflow()
    ctx = await bioinformatics_node._prepare_text_bioinformatics_instruction(
        wf, {"analysis_state": state}, state, "full",
    )
    assert ctx["dispatch_id"] == record.dispatch_id
    assert ctx["cached_result"]["outcome_uncertain"] is True
    assert ctx["cached_result"]["status"] == "partial"
    assert record.state == "completed"
    assert record.outcome_uncertain is True
    # No executor work was requested.
    assert ctx["instruction"] == ""
    assert ctx["max_steps"] == 0


class SimpleWorkflow:
    session_id = "recovery-session"
    state_callback = AsyncMock(return_value=True)
    _send_message = AsyncMock()
    config = type("C", (), {"bioinfo_max_steps": 10})()
    bioinformatics_agent = type("A", (), {})()

    def ensure_agent_ready(self, *args, **kwargs):
        return None


def test_stage1_close_continue_normalizes_to_stage2():
    from backend.workflow.agent_nodes.text_plan_batch import _legal_continuation

    assert _legal_continuation("stage1", "continue_workflow") == "stage2_planning"
    assert _legal_continuation("stage2", "continue_workflow") == "continue_workflow"
    assert _legal_continuation("stage2", "stage2_planning") is None
