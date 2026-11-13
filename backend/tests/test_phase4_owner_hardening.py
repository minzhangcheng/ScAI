"""Focused Phase 4 owner-boundary regressions from the lead code review."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisState, TaskStatus
from backend.models.schema_parts.gate_decisions import EscalationQuestion
from backend.models.schema_parts.review import IndependentReviewRecord
from backend.models.schema_parts.round_loop import MidBatchPark
from backend.models.schema_parts.escalations import EscalationRequest


def _state(**kwargs):
    return AnalysisState(
        id="phase4-owner-hardening", user_id="owner", name="owner hardening",
        initial_instruction="test", plan_format="text", **kwargs,
    )


def _question(action=None):
    return EscalationQuestion(
        text="Choose a bounded next action",
        options=[
            {
                "label": "Continue",
                "action": action or {
                    "action": "continue", "guidance": "Use the bounded method.",
                },
            },
            {
                "label": "Stop",
                "action": {"action": "stop"},
            },
        ],
    )


def _answered_midbatch_state(action):
    state = _state(
        status=TaskStatus.WAITING_INPUT, current_round=1,
    )
    row = EscalationRequest(
        id="mid-row", context="mid_batch", gate=None,
        dispatch_id="dispatch-mid", question=_question(),
        status="answered", answered_by="user", answer=dict(action),
        result_summary={"subcontext": "mid_batch", "phase": "ready"},
    )
    park = MidBatchPark(
        id="park-mid", park_key="key-mid", dispatch_id="dispatch-mid",
        round_number=1, stage="full", question=row.question,
        checkpoint_name="checkpoint-mid", escalation_id=row.id,
        tool_call_id="call-mid", status="answered",
        answer_action=dict(action), answer_digest="answer-digest",
    )
    state.escalations = [row]
    state.round_loop.mid_batch_parks = [park]
    state.round_loop.pending_mid_batch_park_id = park.id
    return state, park


@pytest.mark.asyncio
async def test_review_application_rejects_changed_material_and_owner(monkeypatch):
    from backend.services.independent_review import (
        ReviewerBusy, owner_cursor_digest, validate_review_for_application,
    )
    from backend.services.gate_decisions import (
        begin_gate_context, gate_context,
    )
    from backend.state import sessions

    state = _state(status=TaskStatus.WAITING_ANNOTATION)
    begin_gate_context(
        state, "annotation", round_number=0, stage="annotation",
    )
    context = gate_context(state, "annotation")
    material = {"clusters": [{"cluster_id": "1", "cell_type": "T"}]}
    record = IndependentReviewRecord(
        id="review-material", attempt_id="attempt-material",
        review_key="key-material", kind="annotation", gate="annotation",
        gate_instance_id=context["instance_id"], round_number=0,
        status="settled", outcome="agree",
        owner_cursor_digest=owner_cursor_digest(material),
    )
    state.independent_reviews = [record]
    monkeypatch.setitem(sessions, state.id, state)
    workflow = SimpleNamespace()

    await validate_review_for_application(
        workflow, state, record, owner_cursor=material,
        gate="annotation", gate_instance_id=context["instance_id"],
    )
    with pytest.raises(ReviewerBusy):
        await validate_review_for_application(
            workflow, state, record,
            owner_cursor={"clusters": [{"cluster_id": "1", "cell_type": "B"}]},
            gate="annotation", gate_instance_id=context["instance_id"],
        )
    replacement = state.model_copy(deep=True)
    monkeypatch.setitem(sessions, state.id, replacement)
    with pytest.raises(ReviewerBusy):
        await validate_review_for_application(
            workflow, state, record, owner_cursor=material,
            gate="annotation", gate_instance_id=context["instance_id"],
        )


@pytest.mark.asyncio
async def test_typed_invalid_escalation_does_not_call_legacy_callback():
    from backend.agents.bioinformatics.executor_collaboration import (
        handle_consult_pi,
    )

    legacy = AsyncMock(return_value="legacy answer")
    typed = AsyncMock(return_value={
        "outcome": "escalate",
        "question": {
            "text": "bad",
            "options": [
                {"label": "A", "action": {"arbitrary": "not-a-host-action"}},
                {"label": "B", "action": {"action": "stop"}},
            ],
        },
    })
    state = _state()
    context = SimpleNamespace(
        state=state,
        agent=SimpleNamespace(
            _notify=AsyncMock(), typed_pi_callback=typed,
            pi_callback=legacy,
        ),
        step_count=1,
        agent_reasoning="reason",
        messages=[],
        analysis_log=[],
    )
    result = await handle_consult_pi(
        context, SimpleNamespace(
            id="call-consult", arguments={"question": "Q", "context": "C"},
        ),
    )
    assert result.value == "continue"
    legacy.assert_not_awaited()
    assert context.messages
    assert "could not be used" in context.messages[-1]["content"]


def test_integration_readiness_accepts_visible_inherited_source_and_reassesses():
    from backend.models.schema_parts.outputs import RoundResult
    from backend.models.schema_parts.ledger import ClaimRelation
    from backend.services.conclusion_readiness import (
        assess_conclusion_readiness, current_round_readiness,
    )
    from backend.tests.test_phase4_review_readiness_budget import _claim

    state = _state(current_round=2, restore_branch_id="child")
    direction_result = RoundResult(
        round_number=1, phase="innovation", lineage_id="child",
        inherited_from_lineage_id="main", claim_ids=["direction-main"],
    )
    integration_result = RoundResult(
        round_number=2, phase="integration", lineage_id="child",
        claim_ids=["integration-child"],
    )
    state.round_results = [direction_result, integration_result]
    state.claims = [
        _claim("direction-main", lineage="main", created_round=1),
        _claim(
            "integration-child", scope="integration", lineage="child",
            created_round=2,
        ),
    ]
    state.claim_relations = [ClaimRelation(
        from_claim="integration-child", to_claim="direction-main",
        relation="aggregates",
    )]
    readiness = assess_conclusion_readiness(
        state, integration_result,
        direction_sources=[{"claim_ids": ["direction-main"]}],
    )
    assert readiness.ready is True
    assert "direction-main" in readiness.source_claim_ids
    integration_result.conclusion_readiness = readiness
    state.claim_relations = []
    checked_result, fresh = current_round_readiness(state)
    assert checked_result is integration_result
    assert fresh.ready is False
    assert integration_result.conclusion_readiness.ready is True


@pytest.mark.asyncio
async def test_round_start_checks_wall_budget_before_exploration_work():
    from backend.workflow.core import SingleCellAnalysisWorkflow
    from backend.models.schemas import RunBudget

    state = _state(status=TaskStatus.RUNNING, current_round=1)
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 120

    class Workflow:
        session_id = state.id

        def _set_status(self, analysis_state, status):
            analysis_state.status = status

        async def _send_state_sync(self, *args, **kwargs):
            return None

    result = await SingleCellAnalysisWorkflow._initialize_round(
        Workflow(), {"analysis_state": state},
    )
    assert result["_resume_loop_target"] == "run_budget_gate"
    assert state.escalations
    assert state.escalations[-1].result_summary["subcontext"] == "run_budget"
    assert state.escalations[-1].result_summary["resume_target"] == (
        "initialize_round"
    )


@pytest.mark.asyncio
async def test_integration_start_uses_run_budget_gate_before_model_work():
    from backend.workflow.core import SingleCellAnalysisWorkflow
    from backend.models.schemas import RunBudget

    state = _state(status=TaskStatus.RUNNING, current_round=1)
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 120
    sends = []

    class Workflow:
        session_id = state.id

        def _set_status(self, analysis_state, status):
            analysis_state.status = status

        async def _send_state_sync(self, *args, **kwargs):
            sends.append(args[1])

    result = await SingleCellAnalysisWorkflow._integration_synthesis(
        Workflow(), {"analysis_state": state},
    )
    assert result["_resume_loop_target"] == "run_budget_gate"
    assert state.escalations
    assert state.escalations[-1].result_summary["subcontext"] == "run_budget"
    assert state.escalations[-1].result_summary["resume_target"] == (
        "integration_synthesis"
    )
    assert "run_budget_gate" in sends


@pytest.mark.asyncio
async def test_midbatch_answer_route_requires_exact_park_and_revision(
    monkeypatch,
):
    from fastapi import HTTPException
    from backend.models.schema_parts.session import AnalysisPlan
    from backend.models.schema_parts.round_loop import DispatchRecord
    from backend.routes import interaction
    from backend.state import sessions

    state = _state(status=TaskStatus.WAITING_INPUT, current_round=1)
    plan = AnalysisPlan(id="plan-mid", phase="innovation", stage="full")
    state.current_plan = plan
    dispatch = DispatchRecord(
        dispatch_id="dispatch-mid", round_number=1,
        budget_scope="r1:full", stage="full", plan_id=plan.id,
        plan_version=plan.id, state="parked",
    )
    state.round_loop.additional_execution_dispatches = [dispatch]
    question = _question()
    digest = __import__("hashlib").sha256(
        question.model_dump_json().encode("utf-8")
    ).hexdigest()
    row = EscalationRequest(
        id="mid-route-row", context="mid_batch", gate=None,
        dispatch_id=dispatch.dispatch_id, round_number=1,
        question=question, status="open",
        result_summary={"subcontext": "mid_batch", "phase": "ready"},
    )
    park = MidBatchPark(
        id="mid-route-park", park_key="key", dispatch_id=dispatch.dispatch_id,
        round_number=1, stage="full", question=question,
        question_digest=digest, checkpoint_name="checkpoint-mid",
        plan_id=plan.id, plan_version=plan.id,
        escalation_id=row.id, tool_call_id="call-route",
        status="pending", question_revision=1,
    )
    state.escalations = [row]
    state.round_loop.mid_batch_parks = [park]
    state.round_loop.pending_mid_batch_park_id = park.id
    monkeypatch.setitem(sessions, state.id, state)
    monkeypatch.setattr(
        interaction, "_update_session_cache", AsyncMock(),
    )
    monkeypatch.setattr(
        interaction, "async_save_session", AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        interaction, "_send_gate_state_sync", AsyncMock(),
    )

    await interaction._answer_mid_batch_locked(
        state.id, state, row, option_index=0,
    )
    assert park.status == "answered"
    assert park.answer_action == {
        "action": "continue", "guidance": "Use the bounded method.",
    }
    assert row.answer["action"]["action"] == "continue"

    stale_state = _state(status=TaskStatus.WAITING_INPUT, current_round=1)
    stale_state.current_plan = plan
    stale_state.round_loop.additional_execution_dispatches = [dispatch]
    stale_row = row.model_copy(deep=True)
    stale_row.status = "open"
    stale_row.question_revision = 2
    stale_park = park.model_copy(deep=True)
    stale_park.status = "pending"
    stale_park.answer_digest = ""
    stale_park.question_revision = 1
    stale_state.escalations = [stale_row]
    stale_state.round_loop.mid_batch_parks = [stale_park]
    stale_state.round_loop.pending_mid_batch_park_id = stale_park.id
    monkeypatch.setitem(sessions, stale_state.id, stale_state)
    with pytest.raises(HTTPException) as error:
        await interaction._answer_mid_batch_locked(
            stale_state.id, stale_state, stale_row, option_index=0,
        )
    assert error.value.status_code == 409


@pytest.mark.asyncio
async def test_typed_midbatch_stop_uses_user_stop_owner():
    from backend.workflow.agent_nodes.mid_batch import mid_batch_park_node

    state, _park = _answered_midbatch_state({"action": "stop"})
    sends = []

    class Workflow:
        def _set_status(self, analysis_state, status):
            analysis_state.status = status

        async def _send_state_sync(self, *args, **kwargs):
            sends.append(args[1])

    result = await mid_batch_park_node(Workflow(), {"analysis_state": state})
    assert result["_resume_loop_target"] == "generate_final_report"
    assert state.round_loop.user_summary_requested is True
    assert state.final_report_requested is True
    assert "mid_batch_park_stopped" in sends


@pytest.mark.asyncio
async def test_typed_plan_revision_routes_to_existing_revision_owner():
    from backend.workflow.agent_nodes.mid_batch import mid_batch_park_node

    state, _park = _answered_midbatch_state({
        "action": "request_plan_revision",
        "requested_change": "Replace the failed marker panel.",
    })

    class Workflow:
        def _set_status(self, analysis_state, status):
            analysis_state.status = status

        async def _send_state_sync(self, *args, **kwargs):
            return None

    result = await mid_batch_park_node(Workflow(), {"analysis_state": state})
    assert result["_resume_loop_target"] == "planning_dialogue"
    assert result["plan_revision_needed"] is True
    assert result["plan_revision_context"]["requested_change"].startswith(
        "Replace"
    )
    assert state.round_loop.pending_mid_batch_park_id is None
