"""Execution-requested text plan revisions: direct co-PI approval vs user gate."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    AcceptedFoundationInventory, AnalysisPlan, AnalysisState, ResearchMandate,
)
from backend.models.schema_parts.round_loop import (
    DispatchRecord, PendingBatchReview,
)
from backend.workflow.planning_parts.dialogue import (
    _approve_text_revision_directly,
)


def _state(autonomy: str) -> AnalysisState:
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=2,
        research_mandate=ResearchMandate(
            objective="x", autonomy=autonomy,
        ),
    )
    state.current_plan = AnalysisPlan(
        id="plan-1", phase="innovation", stage="stage2",
        body="# Old", status="approved",
    )
    state.accepted_foundation_inventories = [AcceptedFoundationInventory(
        inventory_id="foundation-v1-r1",
        round_number=1,
        plan_id="round1-plan",
        planning_stage="stage1",
        lineage_id="main",
        adata_checkpoint_id="checkpoint-r1",
        steps=[],
    )]
    state.round_loop.additional_execution_dispatches = [DispatchRecord(
        dispatch_id="d1", round_number=2, budget_scope="r2:stage2",
        stage="stage2", plan_id="plan-1", plan_version="plan-1",
        kind="initial", state="completed",
    )]
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="b1", dispatch_id="d1", round_number=2,
        budget_scope="r2:stage2", plan_id="plan-1",
        plan_version_text="plan-1", review_id="review-1",
        review={
            "control_action": "request_changes",
            "requested_change": "add the contrast",
            "reasoning": "missing contrast",
        },
    )
    return state


def _revision() -> AnalysisPlan:
    return AnalysisPlan(
        id="plan-2", phase="innovation", stage="stage2",
        body="# Revised\n\nAdd the contrast.", steps=[],
        status="user_reviewing", revision_of="plan-1",
        change_explanation="Added the requested contrast.",
        cohort_declaration_draft={"scope": "full"},
    )


@pytest.mark.asyncio
async def test_in_scope_tiered_revision_dispatches_without_user_gate():
    state = _state("tiered")
    plan = _revision()
    owner = SimpleNamespace(
        _send_state_sync=AsyncMock(), session_id="s",
    )
    approved = await _approve_text_revision_directly(
        owner, {}, state, plan, previous_plan=state.current_plan,
    )
    assert approved is True
    assert plan.status == "approved"
    assert plan.approved_by == "co_pi"
    assert state.current_plan is plan
    assert state.round_loop.pending_execution_review is None
    intent = state.round_loop.pending_text_revision_dispatch
    assert intent is not None and intent.kind == "additional"
    record = next(
        row for row in state.gate_decision_records
        if row.gate == "plan_revision"
    )
    assert record.dispatch_id == intent.dispatch_id
    assert record.action["review_id"] == "review-1"


@pytest.mark.asyncio
async def test_manual_revision_goes_to_user_gate_and_keeps_request():
    state = _state("manual")
    plan = _revision()
    owner = SimpleNamespace(
        _send_state_sync=AsyncMock(), session_id="s",
    )
    approved = await _approve_text_revision_directly(
        owner, {}, state, plan, previous_plan=state.current_plan,
    )
    assert approved is False
    assert plan.status == "user_reviewing"
    assert state.current_plan.id == "plan-1"
    assert state.round_loop.pending_execution_review is not None
    assert state.round_loop.pending_text_revision_dispatch is None


@pytest.mark.asyncio
async def test_authority_revision_keeps_native_hard_wait():
    from backend.models.schemas import RedLine
    from backend.services.gate_decisions import gate_context
    from backend.services.gate_presentation import plan_gate_presentation_spec
    from backend.workflow.planning_parts.review import _legacy_plan_hard_wait

    state = _state("tiered")
    state.research_mandate = ResearchMandate(
        objective="x", autonomy="tiered",
        red_lines=[RedLine(id="red-1", text="Do not change the cohort.")],
    )
    plan = _revision()
    plan.change_explanation += " [red_line:red-1]"
    owner = SimpleNamespace(
        _send_state_sync=AsyncMock(), session_id="s",
    )
    approved = await _approve_text_revision_directly(
        owner, {}, state, plan, previous_plan=state.current_plan,
    )
    assert approved is False
    context = gate_context(state, "plan_revision")
    assert context is not None
    assert context["forced_hard_trigger"]["code"] == "authority_reference"
    trigger = _legacy_plan_hard_wait(state, "plan_revision", plan)
    assert trigger["code"] == "authority_reference"
    (
        wait_seconds, hard, reason, spec_trigger, _plan_id, _question_revision,
    ) = plan_gate_presentation_spec(state, "plan_revision")
    assert wait_seconds == -1
    assert hard is True
    assert reason == "authority_reference"
    assert spec_trigger["code"] == "authority_reference"


@pytest.mark.asyncio
async def test_direct_approval_retires_the_revision_gate_context():
    from backend.models.schemas import TaskStatus
    from backend.routes.interaction import _current_plan_gate
    from backend.services.gate_decisions import begin_gate_context, gate_context

    state = _state("tiered")
    plan = _revision()
    owner = SimpleNamespace(_send_state_sync=AsyncMock(), session_id="s")
    before = begin_gate_context(
        state, "plan_revision", round_number=2, stage="stage2",
        plan_id="plan-1",
    )
    before["forced_hard_trigger"] = {
        "code": "authority_reference", "detail": "old gate",
    }

    approved = await _approve_text_revision_directly(
        owner, {}, state, plan, previous_plan=state.current_plan,
    )

    assert approved is True
    context = gate_context(state, "plan_revision")
    assert context
    assert context["terminal_recorded"] is True
    assert context["presentation_resolved"] is True
    assert "forced_hard_trigger" not in context

    state.status = TaskStatus.WAITING_PLAN_REVIEW
    begin_gate_context(
        state, "plan_review", round_number=2, stage="stage2",
        plan_id=str(getattr(state.current_plan, "id", "") or ""),
    )
    assert _current_plan_gate(state) == "plan_review"


@pytest.mark.asyncio
async def test_replan_continues_the_dialogue_from_the_committed_predecessor(
    monkeypatch,
):
    """A failed direct approval that the user wants to replan must not fall
    through to the user gate with the already-executed predecessor."""
    from backend.workflow import planning as planning_facade
    from backend.workflow.planning_parts import dialogue
    from backend.workflow.planning_parts import review as review_module

    dialogue.bind_facade(planning_facade)

    state = _state("tiered")
    # The revision names an unknown predecessor and its stage does not match
    # the pending review, so the Host cannot use the execution-review fallback.
    failed = _revision().model_copy(deep=True)
    failed.id = "plan-2-bad"
    failed.revision_of = "ghost-predecessor"
    failed.stage = "full"
    retry_plan = AnalysisPlan(
        id="plan-3", phase="innovation", stage="stage2",
        body="# Revised again\n\nAdd the contrast.", steps=[],
        status="draft", revision_of="plan-1",
        change_explanation="Added the contrast after replanning.",
        cohort_declaration_draft={"scope": "full"},
    )

    wf = SimpleNamespace(
        session_id="s",
        config=SimpleNamespace(max_rounds=5),
        _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(),
        _set_status=lambda analysis_state, status: setattr(
            analysis_state, "status", status,
        ),
        _unattended_gate_retries={},
        bioinformatics_agent=SimpleNamespace(
            revise_plan_incrementally=AsyncMock(
                side_effect=[failed, retry_plan],
            ),
        ),
        pi_agent=SimpleNamespace(
            review_bioinfo_plan=AsyncMock(return_value={
                "decision": "approved",
                "feedback": "",
                "modifications": [],
                "adata_source": None,
            }),
        ),
    )
    monkeypatch.setattr(
        review_module, "_ask_plan_host_integrity",
        AsyncMock(return_value="retry"),
    )

    graph = {
        "analysis_state": state,
        "planning_stage": "stage2",
        "plan_revision_needed": True,
        "should_continue": True,
    }
    ctx = {
        "analysis_state": state,
        "stage": "stage2",
        "phase": "innovation",
        "bioinf_tasks": [],
        "overview": "",
        "combined_previous": None,
        "execution_revision_feedback": "",
        "dialogue_history": [],
        "existing_plan": state.current_plan,
        "round_num": 1,
        "finalization_reason": None,
    }

    await dialogue.run_planning_dialogue_rounds(wf, ctx, graph)

    calls = wf.bioinformatics_agent.revise_plan_incrementally.await_args_list
    assert len(calls) == 2
    assert calls[1].kwargs["current_plan"].id == "plan-1"
    assert state.current_plan.id == "plan-3"
    assert state.current_plan.status == "approved"
    assert state.current_plan.approved_by == "co_pi"
    assert state.round_loop.pending_execution_review is None
    assert graph["plan_approved"] is True
    assert graph.get("plan_revision_needed") is False
    assert graph.get("plan_lineage_replan_requested") is None
    assert any(
        row.action.get("action") == "replan"
        for row in state.gate_decision_records
    )
