"""0.68.1 request_changes archives recover their applied planning hand-off."""
from __future__ import annotations

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    ResearchMandate,
)
from backend.models.schema_parts.round_loop import PendingBatchReview
from backend.services.loop_recovery import hydrate_continuation_channels
from backend.workflow.loop_state import loop_entry_target, resolve_loop_entry


def _plan(
    plan_id="plan-1",
    *,
    status="approved",
    revision_of=None,
) -> AnalysisPlan:
    return AnalysisPlan(
        id=plan_id,
        phase="exploration",
        stage="stage1",
        body="# Plan",
        steps=[],
        status=status,
        revision_of=revision_of,
        approved_by="user" if status == "approved" else None,
    )


def _state(current_plan=None) -> AnalysisState:
    state = AnalysisState(
        user_id="legacy-0681",
        plan_format="text",
        current_round=2,
        research_mandate=ResearchMandate(),
    )
    state.current_plan = current_plan or _plan()
    return state


def _pending(
    state,
    *,
    continuation_applied=False,
    revision_mandate_snapshot=None,
) -> PendingBatchReview:
    pending = PendingBatchReview(
        batch_id="d1",
        dispatch_id="d1",
        round_number=2,
        budget_scope="r2:stage1",
        plan_id="plan-1",
        plan_version_text="plan-1",
        review={
            "control_action": "request_changes",
            "issues": "redo the failed step",
            "reasoning": "the batch failed",
        },
        review_id="r1",
        continuation_applied=continuation_applied,
        revision_mandate_snapshot=revision_mandate_snapshot,
    )
    state.round_loop.pending_execution_review = pending
    return pending


def test_unapplied_legacy_request_changes_reenters_the_review_owner():
    state = _state()
    _pending(state)

    entry = resolve_loop_entry(state)

    assert entry.pending_request_changes is False
    assert entry.pending_review_retry is True
    assert loop_entry_target(entry) == "bioinformatics_analysis"


def test_legacy_request_changes_applied_via_mandate_snapshot_routes_to_planning():
    state = _state()
    _pending(state, revision_mandate_snapshot=ResearchMandate())

    entry = resolve_loop_entry(state)

    assert entry.pending_request_changes is True
    assert entry.pending_review_retry is False
    assert loop_entry_target(entry) == "planning_dialogue"


def test_legacy_request_changes_applied_via_revision_draft_routes_to_planning():
    draft = _plan("plan-2", status="user_reviewing", revision_of="plan-1")
    state = _state(draft)
    _pending(state)

    entry = resolve_loop_entry(state)

    assert entry.pending_request_changes is True
    assert entry.pending_review_retry is False
    assert loop_entry_target(entry) == "planning_dialogue"


def test_explicit_continuation_applied_still_routes_to_planning():
    state = _state()
    _pending(state, continuation_applied=True)

    entry = resolve_loop_entry(state)

    assert entry.pending_request_changes is True
    assert entry.pending_review_retry is False
    assert loop_entry_target(entry) == "planning_dialogue"


def test_legacy_applied_archive_hydrates_the_revision_channels():
    draft = _plan("plan-2", status="user_reviewing", revision_of="plan-1")
    state = _state(draft)
    _pending(state)
    workflow_state = {}

    hydrate_continuation_channels(state, workflow_state)

    assert workflow_state["plan_revision_needed"] is True
    assert workflow_state["plan_approved"] is False
    assert workflow_state["plan_revision_context"]
    assert workflow_state["plan_revision_context"]["origin"] == (
        "pi_execution_review"
    )


def test_unrelated_revision_draft_is_not_treated_as_applied():
    unrelated = _plan("plan-2", status="user_reviewing", revision_of="other-plan")
    state = _state(unrelated)
    _pending(state)

    entry = resolve_loop_entry(state)

    assert entry.pending_request_changes is False
    assert entry.pending_review_retry is False
    assert loop_entry_target(entry) is None
