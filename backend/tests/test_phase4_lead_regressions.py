"""Lead-review regressions for Phase 4 cross-owner contracts."""
from datetime import datetime, timedelta, timezone

import pytest

from backend.models.schemas import AnalysisState, RunBudget, TaskStatus
from backend.models.schema_parts.outputs import RoundResult
from backend.models.schema_parts.round_loop import MidBatchPark
from backend.services.execution_cycles import DispatchAdmissionError, record_budget_extension
from backend.services.run_budget import check_run_budget, record_direction_admission
from backend.services.run_budget_gate import build_run_budget_row, mark_answered
from backend.tests.test_phase4_review_readiness_budget import _claim, _link


def _state(**kwargs):
    return AnalysisState(
        id="phase4-lead", user_id="owner", name="lead regression",
        initial_instruction="test", plan_format="text", **kwargs,
    )


def test_explicit_grant_kind_cannot_select_a_zero_amount():
    state = _state()
    with pytest.raises(DispatchAdmissionError):
        record_budget_extension(
            state, budget_scope="r1:stage1", extra_direction_rounds=1,
            limit_kind="wall_clock", escalation_id="grant",
        )
    assert not state.round_loop.budget_extensions


def test_direction_grant_survives_unrelated_wall_limit_edit():
    state = _state(current_round=1)
    state.research_mandate.budget = RunBudget(
        max_direction_rounds=1, max_wall_clock_minutes=10,
    )
    record_direction_admission(
        state, origin_lineage_id="main", round_number=1,
        budget_policy_digest="admitted",
    )
    issue = check_run_budget(
        state, mandate=state.research_mandate,
        admission_identity=("main", 2), new_direction=True,
    )[0]
    record_budget_extension(
        state, budget_scope="r2:stage1", extra_direction_rounds=1,
        limit_kind="direction_rounds", captured_base_limit=1,
        budget_policy_digest_value=issue["policy_digest"], escalation_id="grant",
    )
    state.research_mandate.budget.max_wall_clock_minutes = 20
    assert not check_run_budget(
        state, mandate=state.research_mandate,
        admission_identity=("main", 2), new_direction=True,
    )


def test_canonical_midbatch_guidance_takes_precedence_over_raw_answer():
    from backend.models.schema_parts.gate_decisions import EscalationQuestion
    from backend.workflow.agent_nodes.mid_batch import answer_guidance

    park = MidBatchPark(
        id="park", park_key="key", dispatch_id="dispatch", round_number=1,
        question=EscalationQuestion(
            text="Select the bounded method",
            options=[{"label": "Method A", "action": {"guidance": "Use method A."}}],
        ),
        checkpoint_name="park-checkpoint", answer_text="the first one",
        answer_action={"action": "continue", "guidance": "Use method A."},
    )
    assert answer_guidance(park) == "Use method A."


def test_report_projection_does_not_mutate_or_create_wall_clock_snapshot():
    from backend.services.run_budget import report_projection

    state = _state()
    state.budget_usage.active_since = datetime.now(timezone.utc) - timedelta(seconds=60)
    before = state.model_dump(mode="json")
    report_projection(state, state.research_mandate)
    assert state.model_dump(mode="json") == before


def test_historical_report_does_not_borrow_child_budget_limitations():
    from backend.services.run_budget import report_projection

    state = _state(restore_branch_id="child")
    state.sandbox_state = {"run_budget_limitations": ["Child-only unperformed experiment"]}
    projection = report_projection(state, state.research_mandate, lineage_id="main")
    assert "Child-only unperformed experiment" not in projection["limitations"]


def _answered_budget_state():
    state = _state(current_round=1, status=TaskStatus.WAITING_INPUT)
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 120
    issues = check_run_budget(state, mandate=state.research_mandate)
    row = build_run_budget_row(
        state, issues=issues, admission_identity=("main", 2),
        resume_target="initialize_round", budget_scope="r2:stage1", stage="stage1",
    )
    mark_answered(row, {
        "action": "extend_run_budget", "limit_kind": "wall_clock",
        "extra_wall_clock_minutes": 30,
    })
    state.escalations = [row]
    return state, row


@pytest.mark.asyncio
async def test_budget_gate_failed_commit_rolls_back_grant_and_consumed_cursor():
    from backend.workflow.agent_nodes.run_budget_gate import run_budget_gate_node

    state, row = _answered_budget_state()

    saves = []

    class Workflow:
        def _set_status(self, state, status):
            state.status = status

        async def _send_state_sync(self, *args, **kwargs):
            saves.append(args[1])
            raise RuntimeError("forced save refused")

    with pytest.raises(RuntimeError, match="forced save refused"):
        await run_budget_gate_node(Workflow(), {"analysis_state": state})
    assert saves == ["run_budget_gate_consumed"]
    assert not state.round_loop.budget_extensions
    assert state.escalations[0].resolution_phase == "received"
    assert state.status == TaskStatus.WAITING_INPUT


@pytest.mark.asyncio
async def test_budget_gate_withdrawn_stop_never_routes_to_initializer():
    from backend.workflow.agent_nodes.run_budget_gate import run_budget_gate_node

    state, row = _answered_budget_state()
    row.status = "withdrawn"
    state.round_loop.user_summary_requested = True

    class Workflow:
        def _set_status(self, state, status):
            state.status = status

        async def _send_state_sync(self, *args, **kwargs):
            return None

    result = await run_budget_gate_node(Workflow(), {"analysis_state": state})
    assert result["_resume_loop_target"] == "generate_final_report"
    assert not state.round_loop.budget_extensions


def test_visible_inherited_core_contradiction_is_not_ignored():
    from backend.services.ledger_triggers import find_core_claim_contradictions
    from backend.services.claim_ledger import claim_visible_for_state

    state = _state(current_round=2, restore_branch_id="child")
    state.round_results = [RoundResult(
        round_number=1, phase="innovation", lineage_id="child",
        inherited_from_lineage_id="main", claim_ids=["core-main"],
    )]
    claim = _claim("core-main", core=True, created_round=1)
    state.claims = [claim]
    state.evidence_links = [_link("contradiction", claim.id, source_valid=False)]
    assert claim_visible_for_state(claim, state)
    rows = find_core_claim_contradictions(
        state, round_number=2, lineage_id="child", target_claim_ids=[claim.id],
    )
    assert [row.claim_id for row in rows] == [claim.id]
    assert rows[0].stored_source_valid == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.PAUSED])
async def test_nonactive_state_sync_does_not_start_budget_clock(status):
    from unittest.mock import AsyncMock
    from backend.workflow.messaging import MessagingMixin

    state = _state(status=status)
    workflow = MessagingMixin()
    workflow.session_id = state.id
    workflow.state_callback = AsyncMock(return_value=True)
    workflow.message_callback = None
    await workflow._send_state_sync(state, "session_updated", raise_on_save_error=True)
    assert state.budget_usage.active_since is None


@pytest.mark.asyncio
async def test_reviewer_toggle_failed_save_is_not_acknowledged(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from fastapi import HTTPException
    from backend.routes import session_config
    from backend.models.api_requests import IndependentReviewerRequest

    state = _state()
    monkeypatch.setattr(session_config, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(session_config, "update_session_cache", AsyncMock())
    monkeypatch.setattr(session_config, "async_save_session", AsyncMock(return_value=False))
    with pytest.raises(HTTPException) as error:
        await session_config.update_independent_reviewer(
            state.id, SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)),
            IndependentReviewerRequest(enabled=True),
        )
    assert error.value.status_code == 503
    assert state.independent_reviewer_enabled is False


def test_contradiction_assessment_exception_cannot_allow_automatic_acceptance(monkeypatch):
    from backend.services.research_mandate import evaluate_predecision_triggers
    import backend.services.ledger_triggers as triggers

    state = _state(current_round=1)
    state.claims = [_claim("ready")]
    state.round_results = [RoundResult(
        round_number=1, phase="innovation", claim_ids=["ready"],
    )]

    def fail_assessment(*args, **kwargs):
        raise RuntimeError("retained contradiction cannot be resolved")

    monkeypatch.setattr(triggers, "find_core_claim_contradictions", fail_assessment)
    result = evaluate_predecision_triggers(
        state, "round_acceptance", state.research_mandate,
    )
    assert result is not None
    assert "contradiction" in result["detail"].lower()
