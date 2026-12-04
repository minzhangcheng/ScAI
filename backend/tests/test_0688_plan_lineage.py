"""0.68.8 plan lineage: generation invariant, approval resolution, revision install."""
import pytest

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    PendingBatchReview,
    ResearchMandate,
    TaskStatus,
)
from backend.services.plan_approval import (
    PlanHostIntegrityError,
    complete_text_plan_approval,
    prepare_plan_approval,
    resolve_revision_predecessor,
)
from backend.services.plan_versions import (
    committed_plan_version,
    lineage_parent_for,
)


def _state(*, round_number=1) -> AnalysisState:
    return AnalysisState(
        user_id="owner",
        plan_format="text",
        current_round=round_number,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        research_mandate=ResearchMandate(objective="x", autonomy="tiered"),
    )


def _plan(plan_id, *, status="draft", revision_of=None, stage="stage1",
          lineage_contract=1, change_explanation=None) -> AnalysisPlan:
    return AnalysisPlan(
        id=plan_id,
        phase="exploration",
        stage=stage,
        body="# Plan\n\nQC and annotate.",
        cohort_declaration_draft={"scope": "full"},
        steps=[],
        status=status,
        revision_of=revision_of,
        lineage_contract=lineage_contract,
        change_explanation=change_explanation,
    )


def _wedged_state(*, contract=1):
    """Three uncommitted plan rounds: P1 -> P2 -> P3, P3 approved by PI."""
    state = _state()
    p1 = _plan("p1", lineage_contract=contract)
    p2 = _plan("p2", revision_of="p1", lineage_contract=contract)
    p3 = _plan("p3", revision_of="p2", lineage_contract=contract)
    state.current_plan = p3
    state.plan_dialogue_history = [
        {"round": 1, "plan": p1.model_dump(mode="json"), "pi_decision": "revise"},
        {"round": 2, "plan": p2.model_dump(mode="json"), "pi_decision": "revise"},
        {"round": 3, "plan": p3.model_dump(mode="json"), "pi_decision": "approved"},
    ]
    return state, p1, p2, p3


def test_generation_keeps_no_pointer_when_all_rounds_are_drafts():
    state, p1, p2, p3 = _wedged_state()
    assert lineage_parent_for(state, p1) is None
    assert lineage_parent_for(state, p2) is None
    assert lineage_parent_for(state, p3) is None


def test_generation_walks_a_draft_chain_to_its_committed_ancestor():
    state = _state()
    approved = _plan("a", status="approved")
    state.current_plan = approved
    state.plan_versions = [approved]
    first = _plan("b", revision_of="a")
    second = _plan("c", revision_of="b")
    state.plan_dialogue_history = [
        {"round": 1, "plan": first.model_dump(mode="json"), "pi_decision": "revise"},
    ]
    assert lineage_parent_for(state, approved) == "a"
    assert lineage_parent_for(state, first) == "a"
    assert lineage_parent_for(state, second) == "a"
    assert committed_plan_version(state, "b") is None


def test_old_three_round_draft_chain_resolves_as_first_planning():
    state, _, _, p3 = _wedged_state(contract=None)
    resolution = resolve_revision_predecessor(state, p3)
    assert (resolution.kind, resolution.step) == ("root", "legacy_fresh")


def test_new_data_with_the_same_chain_is_a_host_error():
    state, _, _, p3 = _wedged_state(contract=1)
    with pytest.raises(PlanHostIntegrityError):
        resolve_revision_predecessor(state, p3)


def test_pending_request_changes_resolves_the_executed_plan():
    state = _state()
    approved = _plan("a", status="approved")
    state.current_plan = approved
    state.plan_versions = [approved]
    state.round_loop.pending_execution_review = PendingBatchReview(
        review_id="r",
        batch_id="b",
        dispatch_id="d",
        round_number=1,
        budget_scope="round:1",
        plan_id="a",
        plan_version_text="a",
        review={"control_action": "request_changes"},
        mandate_snapshot={},
        mandate_captured=True,
    )
    revision = _plan("c", revision_of="missing")
    resolution = resolve_revision_predecessor(state, revision)
    assert (resolution.kind, resolution.plan_id, resolution.step) == (
        "committed", "a", "execution_review",
    )


def test_stale_pending_review_does_not_hijack_new_lineage():
    state = _state()
    approved = _plan("a", status="approved")
    state.current_plan = approved
    state.plan_versions = [approved]
    state.round_loop.pending_execution_review = PendingBatchReview(
        review_id="r",
        batch_id="b",
        dispatch_id="d",
        round_number=9,
        budget_scope="round:9",
        plan_id="a",
        plan_version_text="a",
        review={"control_action": "request_changes"},
        mandate_snapshot={},
        mandate_captured=True,
    )
    revision = _plan("c", revision_of="missing")
    with pytest.raises(PlanHostIntegrityError):
        resolve_revision_predecessor(state, revision)


def test_old_wedged_snapshot_approves_as_first_planning():
    state, _, _, p3 = _wedged_state(contract=None)
    prepare_plan_approval(state, p3)
    complete_text_plan_approval(
        state,
        p3,
        actor="user",
        decision_id="plan_review:test",
        mandate=None,
        planning_stage="stage1",
    )
    assert state.current_plan is p3
    assert p3.status == "approved"
    assert p3.revision_of is None
    assert [item.id for item in state.plan_versions] == ["p3"]


def test_post_execution_revision_installs_against_the_executed_plan():
    state = _state()
    approved = _plan("a", status="approved")
    state.current_plan = approved
    state.plan_versions = [approved]
    state.round_loop.pending_execution_review = PendingBatchReview(
        review_id="r",
        batch_id="b",
        dispatch_id="d",
        round_number=1,
        budget_scope="round:1",
        plan_id="a",
        plan_version_text="a",
        review={"control_action": "request_changes"},
        mandate_snapshot={},
        mandate_captured=True,
    )
    draft = _plan("b", revision_of="a")
    revision = _plan("c", revision_of="b", change_explanation="expand QC")
    state.current_plan = revision
    state.plan_dialogue_history = [
        {"round": 1, "plan": draft.model_dump(mode="json"), "pi_decision": "revise"},
    ]
    prepare_plan_approval(state, revision)
    complete_text_plan_approval(
        state,
        revision,
        actor="user",
        decision_id="plan_revision:test",
        mandate=None,
        planning_stage="stage1",
    )
    assert revision.revision_of == "a"
    assert state.round_loop.pending_execution_review is None
    assert state.round_loop.phase == "executing"
    assert [item.id for item in state.plan_versions] == ["a", "c"]
    assert any(
        record.gate == "plan_revision"
        for record in state.gate_decision_records
    )


@pytest.mark.asyncio
async def test_host_question_actions_follow_replan_and_pending_state():
    from unittest.mock import AsyncMock

    from backend.constants import LlmFailureAction
    from backend.workflow import SingleCellAnalysisWorkflow
    from backend.workflow.planning_parts.review import (
        _ask_plan_host_integrity,
        _plan_lineage_replan_key,
    )

    analysis_state = _state()
    graph_state = {"analysis_state": analysis_state}
    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.SKIP)

    assert await _ask_plan_host_integrity(
        wf, graph_state, PlanHostIntegrityError("broken", code="plan_lineage_unresolved"),
    ) == "skip"
    info = wf._drive_hitl_gate.await_args.kwargs["info_payload"]
    assert info["allowed_actions"] == ["retry", "skip", "terminate"]

    p1 = _plan("p1", revision_of="p2")
    analysis_state.current_plan = p1
    analysis_state.round_loop.pending_execution_review = PendingBatchReview(
        review_id="r", batch_id="b", dispatch_id="d", round_number=1,
        budget_scope="round:1", plan_id="p1", plan_version_text="p1",
        review={"control_action": "request_changes"},
        mandate_snapshot={}, mandate_captured=True,
    )
    # The budget lives on AnalysisState: an undeclared graph-state key would
    # be dropped between LangGraph nodes and the limit would never apply.
    analysis_state.plan_lineage_replans[_plan_lineage_replan_key(analysis_state)] = 1
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.TERMINATE)
    assert await _ask_plan_host_integrity(
        wf, graph_state, PlanHostIntegrityError("broken", code="plan_lineage_unresolved"),
    ) == "terminate"
    info = wf._drive_hitl_gate.await_args.kwargs["info_payload"]
    assert info["allowed_actions"] == ["terminate"]
    assert info["replan_available"] is True

    # The one-shot PI finalizer offers no re-plan: the same "retry" button
    # keeps the revision instead, so the budget must not hide it.
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.RETRY)
    assert await _ask_plan_host_integrity(
        wf, graph_state,
        PlanHostIntegrityError("broken", code="plan_lineage_unresolved"),
        replan_available=False,
    ) == "retry"
    info = wf._drive_hitl_gate.await_args.kwargs["info_payload"]
    # "skip" stays hidden: this state still has an execution review pending.
    assert info["allowed_actions"] == ["retry", "terminate"]
    assert info["replan_available"] is False


@pytest.mark.asyncio
async def test_declaration_question_grants_are_bounded():
    from unittest.mock import AsyncMock

    from backend.constants import LlmFailureAction
    from backend.workflow import SingleCellAnalysisWorkflow
    from backend.workflow.planning_parts.review import _ask_plan_declaration

    analysis_state = _state()
    graph_state = {"analysis_state": analysis_state}
    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.RETRY)

    assert await _ask_plan_declaration(
        wf, graph_state, "bad declaration", "scope:declaration",
    ) == "retry"
    info = wf._drive_hitl_gate.await_args.kwargs["info_payload"]
    assert info["allowed_actions"] == ["retry", "terminate"]

    analysis_state.plan_declaration_grants["scope:declaration"] = 2
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.TERMINATE)
    assert await _ask_plan_declaration(
        wf, graph_state, "bad declaration", "scope:declaration",
    ) == "terminate"
    info = wf._drive_hitl_gate.await_args.kwargs["info_payload"]
    assert info["allowed_actions"] == ["terminate"]


def test_projection_exposes_plan_lineage_decision_to_web_only():
    from backend.constants import WaitInputReason
    from backend.services.decision_projection import analysis_run_projection

    state = _state()
    state.status = TaskStatus.WAITING_INPUT
    state.wait_input_reason = WaitInputReason.LLM_FAILURE.value
    state.llm_failure_info = {
        "failure_kind": "plan_lineage_unresolved",
        "detail": "lineage broken",
        "allowed_actions": ["retry", "terminate"],
        "question_token": "t",
    }
    projection = analysis_run_projection(state)
    assert projection["run_state"] == "needs_decision"
    blocking = projection["blocking"]
    assert blocking["reason"] == "plan_lineage_unresolved"
    assert blocking["answerable_via"] == "web"
    assert blocking["options"] == ["retry", "terminate"]
    assert blocking["requires_human"] is True
    # A lineage "retry" is a re-plan unless the caller has no plan to go back
    # to; the one-shot PI finalizer path says so on the same payload.
    assert blocking["replan_available"] is True
    state.llm_failure_info = {
        **state.llm_failure_info,
        "replan_available": False,
    }
    assert analysis_run_projection(state)["blocking"]["replan_available"] is False
