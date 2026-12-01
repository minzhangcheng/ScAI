"""Table cases for source plan-optimize-residual defects (T-SRC-RES)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisPlan, AnalysisState, ResearchMandate
from backend.models.schema_parts.round_loop import (
    PendingBatchReview, ReviewContinuation,
)
from backend.services.execution_status import normalize_round_status_decision


def _state(stage="stage1") -> AnalysisState:
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=2,
        research_mandate=ResearchMandate(),
    )
    state.current_plan = AnalysisPlan(
        id=f"plan-{stage}", phase="exploration", stage=stage,
        body="# Plan", status="approved",
    )
    return state


def _pending(state):
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="b", dispatch_id="d", round_number=2,
        budget_scope="r2:stage1", plan_id="plan-stage1",
        plan_version_text="plan-stage1", review_id="r1",
        review={
            "control_action": "request_changes",
            "requested_change": "redo", "reasoning": "gap",
        },
    )


def test_T_SRC_RES_R1_withdraw_closes_without_dispatch_or_charge():
    from backend.workflow.agent_nodes.text_plan_batch import (
        apply_text_plan_withdrawal,
    )

    state = _state()
    _pending(state)
    continuation = apply_text_plan_withdrawal(
        state, reason="cannot be delivered", continuation="stage2_planning",
    )
    assert continuation.origin == "pi_withdrawal"
    assert state.round_loop.pending_execution_review is None
    assert state.round_loop.additional_execution_dispatches == []
    assert state.round_loop.budget_extensions == []
    assert state.batch_reviews[-1].review_available is False


@pytest.mark.asyncio
async def test_T_SRC_RES_R2_text_planning_prompt_has_no_scope_schema():
    from backend.agents.bioinformatics_agent import BioinformaticsAgent

    prompts = []

    from backend.agents.bioinformatics.planning import PlanningMixin

    class Agent(PlanningMixin):
        _research_context_block = lambda self, state: ""
        _plan_shared_context = lambda self, state, **kwargs: ""
        _method_decision_guidance_block = lambda self, *parts: ""

        async def _call_text_plan_json(self, prompt, **kwargs):
            prompts.append(prompt)
            return {
                "body": "# Plan\n\nRun QC and cluster the cells.",
                "cohort_declaration": {"scope": "full"},
            }

    plan = await BioinformaticsAgent._generate_text_analysis_plan(
        Agent(), _state(), pi_tasks=["QC"], overview="", phase="exploration",
        planning_stage="stage1", previous_results=None, existing_plan=None,
    )
    assert plan.body.startswith("# Plan")
    assert "analysis_scope" not in prompts[0]
    assert "scope_contract_version" not in prompts[0]


def test_T_SRC_RES_R5_text_stagnation_is_exact_normalized_body_only():
    from backend.workflow.planning_parts.shared import (
        plans_materially_equivalent,
    )

    first = AnalysisPlan(id="a", phase="exploration", body="# Plan\n\nQC,   cluster.", steps=[])
    same = AnalysisPlan(id="b", phase="exploration", body="# plan qc, cluster.", steps=[])
    changed = AnalysisPlan(id="c", phase="exploration", body="# Plan\n\nQC, cluster, annotate.", steps=[])
    assert plans_materially_equivalent(first, same) is True
    assert plans_materially_equivalent(first, changed) is False


def test_T_SRC_RES_R17_round_status_decision_applies_only_to_partial():
    assert normalize_round_status_decision(
        "completed", requested="failed", closing=True,
    )["decided"] == "completed"
    partial = normalize_round_status_decision(
        "partial", requested="completed", reason="all planned work done",
        closing=True,
    )
    assert partial["decided"] == "completed"
    assert partial["source"] == "pi"
    assert normalize_round_status_decision(
        "partial", requested=None, closing=True,
    )["decided"] == "partial"


def test_T_SRC_RES_R8_hydration_restores_batch_and_round_context(monkeypatch):
    from backend.services import loop_recovery
    state = _state()
    _pending(state)
    # Hydration follows an applied continuation (0.68.2 B3.4).
    state.round_loop.pending_execution_review.continuation_applied = True
    state.round_results = []
    monkeypatch.setattr(
        loop_recovery, "build_continuation_batch_result",
        lambda state, round_number: {
            "status": "completed", "findings": ["f"], "figures": [],
        },
    )
    workflow_state = {}
    loop_recovery.hydrate_continuation_channels(state, workflow_state)
    assert workflow_state["bioinformatics_result"]["findings"] == ["f"]
    assert workflow_state["plan_revision_needed"] is True
    assert workflow_state["plan_revision_context"]["requested_change"] == "redo"


def test_T_SRC_RES_R6_no_host_end_analysis_without_an_explicit_choice():
    from backend.agents.pi.execution_review_batch import (
        normalize_batch_review_result,
    )

    # A close with no continuation cannot be turned into end_analysis by the
    # host; it is corrected/failed and never auto-ends.
    assert normalize_batch_review_result(
        {"control_action": "close_review", "continuation": ""},
        plan=SimpleNamespace(id="p", stage="stage1"),
        batch={"batch_id": "b", "dispatch_id": "d"},
        plan_stage="stage1",
        projected_round_status="completed",
        additional_cycles_remaining=1,
        inspection_rounds_used=0,
        inspection_ids=[],
        inspection_evidence=[],
        inspected_figure_ids=[],
    ) is None
