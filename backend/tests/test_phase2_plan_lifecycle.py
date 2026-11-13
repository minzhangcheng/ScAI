"""Text plan authoring, host-bound declarations and approval lifecycle."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents.bioinformatics_agent import BioinformaticsAgent
from backend.agents.bioinformatics import planning as planning_module
from backend.models.plan_text import plan_body, structured_payload_as_text
from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    GateDecision,
    ResearchMandate,
    TaskStatus,
)
from backend.services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    gate_context,
)
from backend.services.plan_versions import (
    PlanVersionError,
    bind_cohort_declaration,
    cohort_declaration_for_plan,
)
from backend.services.plan_scope import render_innovation_text_context
from backend.workflow import SingleCellAnalysisWorkflow


def _state(*, autonomy="manual") -> AnalysisState:
    return AnalysisState(
        user_id="owner",
        plan_format="text",
        current_round=2,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        research_mandate=ResearchMandate(objective="x", autonomy=autonomy),
    )


def _plan(stage="full", **overrides) -> AnalysisPlan:
    payload = dict(
        id=f"plan-{stage}",
        phase="exploration",
        stage=stage,
        body="# Approved plan\n\nQC, cluster and annotate.",
        cohort_declaration_draft={"scope": "full"},
        steps=[],
        status="user_reviewing",
        approved_by="user",
    )
    payload.update(overrides)
    return AnalysisPlan(**payload)


class _PlanAgent:
    _research_context_block = lambda self, state: ""
    _call_text_plan_json = AsyncMock()

    async def _notify(self, *args, **kwargs):
        return None


@pytest.mark.asyncio
async def test_text_generation_is_body_canonical_and_requires_declaration():
    agent = _PlanAgent()
    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "# Plan\n\nRun QC and clustering.",
        "cohort_declaration": {"scope": "full"},
    })
    plan = await BioinformaticsAgent._generate_text_analysis_plan(
        agent,
        _state(),
        pi_tasks=["QC"],
        overview="strategy",
        phase="exploration",
        planning_stage="stage1",
        previous_results=None,
        existing_plan=None,
    )
    assert plan_body(plan) == "# Plan\n\nRun QC and clustering."
    assert plan.steps == []
    assert plan.cohort_declaration_draft["scope"] == "full"
    assert plan.overview

    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "",
        "cohort_declaration": {"scope": "full"},
    })
    with pytest.raises(planning_module.PlanGenerationFailure):
        await BioinformaticsAgent._generate_text_analysis_plan(
            agent, _state(), pi_tasks=[], overview="", phase="exploration",
            planning_stage="stage1", previous_results=None, existing_plan=None,
        )


@pytest.mark.asyncio
async def test_missing_declaration_or_revision_explanation_is_technical_failure():
    agent = _PlanAgent()
    agent._call_text_plan_json = AsyncMock(return_value={"body": "# Plan"})
    with pytest.raises(planning_module.PlanGenerationFailure):
        await BioinformaticsAgent._generate_text_analysis_plan(
            agent, _state(), pi_tasks=[], overview="", phase="exploration",
            planning_stage="stage1", previous_results=None, existing_plan=None,
        )

    current = _plan()
    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "# Plan\n\nRevised.",
        "cohort_declaration": {"scope": "full"},
    })
    with pytest.raises(planning_module.PlanGenerationFailure):
        await BioinformaticsAgent._generate_text_analysis_plan(
            agent, _state(), pi_tasks=[], overview="", phase="exploration",
            planning_stage="full", previous_results=None, existing_plan=current,
        )


@pytest.mark.asyncio
async def test_tolerated_json_steps_are_rendered_once_without_step_control():
    agent = _PlanAgent()
    structured = {
        "overview": "A plan",
        "steps": [
            {"id": 1, "title": "QC", "method": "scanpy.pp.filter_cells"},
        ],
    }
    agent._call_text_plan_json = AsyncMock(return_value={
        "steps": structured["steps"],
        "cohort_declaration": {"scope": "full"},
    })
    plan = await BioinformaticsAgent._generate_text_analysis_plan(
        agent, _state(), pi_tasks=[], overview="", phase="exploration",
        planning_stage="stage1", previous_results=None, existing_plan=None,
    )
    assert "QC" in plan.body
    assert plan.steps == []
    assert plan.body == structured_payload_as_text({"steps": structured["steps"]}).strip()


def test_foundation_text_context_is_neutral_and_has_no_scope_schema():
    state = _state()
    state.current_plan = _plan()
    context = render_innovation_text_context(state, plan=state.current_plan)
    assert "analysis_scope" not in context
    assert "scope_contract_version" not in context


class _Workflow:
    session_id = "s"
    _settings_provider = None
    _plan_review_event = asyncio.Event()
    _plan_review_action = None
    _pause_event = asyncio.Event()
    _pause_transition_event = asyncio.Event()
    _send_message = AsyncMock()
    _send_state_sync = AsyncMock()

    def __init__(self):
        self.pi_agent = SimpleNamespace(
            review_bioinfo_plan=AsyncMock(),
            process_user_plan_feedback=AsyncMock(),
        )


@pytest.mark.asyncio
async def test_manual_text_approval_writes_version_declaration_and_intent():
    from backend.workflow import planning

    state = _state()
    plan = _plan()
    state.current_plan = plan
    wf = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._settings_provider = None
    wf._plan_review_event = asyncio.Event()
    wf._plan_review_action = None
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    ensure = begin_gate_context(
        state, "plan_review", round_number=2, stage="full", plan_id=plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    ensure["pending_actor"] = "user"
    ensure["pending_action"] = {"action": "approve"}
    ok = await wf._approve_plan(
        {"plan_approved": False}, plan, state, "approved",
    )
    assert ok is True
    assert plan.status == "approved"
    assert cohort_declaration_for_plan(state, plan) is not None
    assert [version.id for version in state.plan_versions] == [plan.id]
    intent = state.round_loop.pending_text_revision_dispatch
    assert intent is not None and intent.plan_id == plan.id
    assert intent.kind == "initial"
    assert state.gate_decision_records[0].gate == "plan_review"


@pytest.mark.asyncio
async def test_stage2_approval_consumes_stage2_planning_continuation():
    from backend.models.schema_parts.round_loop import ReviewContinuation

    state = _state()
    state.round_loop.execution_review_continuation = ReviewContinuation(
        action="stage2_planning", review_id="review-1",
        dispatch_id="dispatch-1", reason="stage1 closed",
    )
    plan = _plan(stage="stage2")
    plan.status = "approved"
    state.current_plan = plan
    ensure = begin_gate_context(
        state, "plan_review", round_number=2, stage="stage2", plan_id=plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    ensure["pending_actor"] = "user"
    ensure["pending_action"] = {"action": "approve"}
    wf = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._settings_provider = None
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    assert await wf._approve_plan(
        {"plan_approved": False}, plan, state, "approved",
    ) is True
    assert state.round_loop.execution_review_continuation.consumed is True


def test_declaration_rejects_wrong_plan_identity_and_conflict():
    state = _state()
    plan = _plan()
    from backend.models.schema_parts.cohort import CohortDeclarationDraft

    draft = CohortDeclarationDraft.model_validate({"scope": "full"})
    first = bind_cohort_declaration(
        state, plan, draft, actor="user", decision_id="d1",
    )
    with pytest.raises(PlanVersionError):
        bind_cohort_declaration(
            state, plan, {"scope": "subset", "subset_rule": "T cells only"},
            actor="user", decision_id="d2",
        )
    assert plan.cohort_declaration_id == first.id
    assert len(state.cohort_declarations) == 1


@pytest.mark.asyncio
async def test_text_finalizer_commit_goes_through_user_gate(monkeypatch):
    from backend.workflow.planning_parts import dialogue
    from backend.models.schemas import AnalysisPlan

    state = _state()
    state.current_plan = None
    wf = SimpleNamespace(
        session_id="s",
        pi_agent=SimpleNamespace(
            generate_final_plan_from_dialogue=AsyncMock(return_value={
                "decision": "commit",
                "plan": AnalysisPlan(
                    id="final-plan", phase="exploration", stage="full",
                    body="# Final\n\nComplete.", steps=[],
                    status="user_reviewing",
                    cohort_declaration_draft={"scope": "full"},
                ),
            }),
        ),
        _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(),
        _report_direction_coverage_gaps=AsyncMock(),
    )
    workflow_state = {"analysis_state": state, "plan_approved": False}
    await dialogue._finalize_text_plan_from_dialogue(
        wf, state, workflow_state, [], 6, "max_rounds",
    )
    assert state.current_plan.body == "# Final\n\nComplete."
    assert workflow_state["plan_approved"] is False
    assert workflow_state.get("failed_node") is None


@pytest.mark.asyncio
async def test_text_finalizer_withdrawal_closes_without_dispatch_or_charge(
    monkeypatch,
):
    from backend.workflow.planning_parts import dialogue
    from backend.workflow.agent_nodes import text_plan_batch
    from backend.models.schema_parts.round_loop import (
        PendingBatchReview, RoundLoopState,
    )

    state = _state()
    state.current_plan = _plan(stage="stage1")
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="batch-1", dispatch_id="dispatch-1",
        round_number=2, budget_scope="r2:stage1", plan_id="plan-stage1",
        plan_version_text="plan-stage1", review_id="review-1",
        batch={"status": "completed"}, review={
            "control_action": "request_changes",
            "requested_change": "redo clustering",
            "reasoning": "clustering mismatch",
        },
    )
    wf = SimpleNamespace(
        session_id="s",
        pi_agent=SimpleNamespace(
            generate_final_plan_from_dialogue=AsyncMock(return_value={
                "decision": "withdraw",
                "withdraw_reason": "The requested contrast cannot be identified.",
                "withdraw_continuation": "stage2_planning",
            }),
        ),
        _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(),
        _report_direction_coverage_gaps=AsyncMock(),
    )
    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    workflow_state = {"analysis_state": state, "plan_revision_needed": True}
    await dialogue._finalize_text_plan_from_dialogue(
        wf, state, workflow_state, [], 6, "max_rounds",
    )
    continuation = state.round_loop.execution_review_continuation
    assert continuation.origin == "pi_withdrawal"
    assert continuation.action == "stage2_planning"
    assert continuation.review_available is False
    assert state.round_loop.pending_execution_review is None
    assert state.batch_reviews[-1].origin == "pi_withdrawal"
    assert state.round_loop.additional_execution_dispatches == []
    assert state.round_loop.budget_extensions == []
    assert workflow_state["plan_approved"] is False
