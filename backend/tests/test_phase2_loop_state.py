"""Loop-entry precedence and preserved-round invariants."""
from __future__ import annotations

from backend.models.schemas import AnalysisPlan, AnalysisState, ResearchMandate
from backend.models.schema_parts.round_loop import (
    DispatchRecord, PendingBatchReview, ReviewContinuation,
    RoundStopRecommendation,
)
from backend.models.schemas import RoundResult
from backend.workflow.loop_state import loop_entry_target, resolve_loop_entry


def _state() -> AnalysisState:
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=2,
        research_mandate=ResearchMandate(),
    )
    state.current_plan = AnalysisPlan(
        id="plan-1", phase="exploration", stage="stage1",
        body="# Plan", status="approved",
    )
    return state


def _dispatch(state, state_name="completed") -> DispatchRecord:
    record = DispatchRecord(
        dispatch_id="d1", round_number=2, budget_scope="r2:stage1",
        stage="stage1", plan_id="plan-1", plan_version="plan-1",
        state=state_name,
    )
    state.round_loop.additional_execution_dispatches.append(record)
    return record


def _pending(
    state, action="close_review", runtime_available=None,
    continuation_applied=False,
):
    pending = PendingBatchReview(
        batch_id="b", dispatch_id="d1", round_number=2,
        budget_scope="r2:stage1", plan_id="plan-1", review_id="r1",
        review={"control_action": action},
        runtime_resume_available=runtime_available,
        continuation_applied=continuation_applied,
    )
    state.round_loop.pending_execution_review = pending
    return pending


def test_summary_wins_over_every_unfinished_owner():
    state = _state()
    _dispatch(state, "executing")
    _pending(state, "request_changes")
    state.round_loop.execution_review_continuation = ReviewContinuation(
        action="continue_workflow",
    )
    state.round_loop.user_summary_requested = True
    entry = resolve_loop_entry(state)
    assert entry.phase == "stopped"
    assert entry.preserve_round is True
    assert loop_entry_target(entry) == "generate_final_report"


def test_stored_request_changes_survives_runtime_loss():
    state = _state()
    _dispatch(state)
    # Only an applied decision may route to planning; the fixture represents
    # the continuation save that recorded the decision as applied.
    _pending(
        state, "request_changes", runtime_available=False,
        continuation_applied=True,
    )
    entry = resolve_loop_entry(state)
    assert entry.pending_request_changes is True
    assert entry.phase == "discussing"
    assert loop_entry_target(entry) == "planning_dialogue"


def test_unapplied_stored_request_changes_reenters_the_batch_review_owner():
    """A saved but unapplied decision must be re-applied, not skipped."""
    state = _state()
    _dispatch(state)
    _pending(state, "request_changes", runtime_available=False)
    entry = resolve_loop_entry(state)
    assert entry.pending_request_changes is False
    assert entry.pending_review_retry is True
    assert entry.phase == "reviewing"
    assert loop_entry_target(entry) == "bioinformatics_analysis"


def test_stored_close_survives_runtime_loss_and_reuses_review_owner():
    state = _state()
    _dispatch(state)
    _pending(state, "close_review", runtime_available=False)
    entry = resolve_loop_entry(state)
    assert entry.pending_review_retry is True
    assert entry.phase == "reviewing"
    assert loop_entry_target(entry) == "bioinformatics_analysis"


def test_round_stop_requires_its_persisted_round_result():
    state = _state()
    state.round_loop.round_stop_recommendation = RoundStopRecommendation(
        action="end_analysis", round_number=2, lineage_id="main",
    )
    assert resolve_loop_entry(state).round_stop_recommendation is None

    state.round_results = [RoundResult(
        round_number=2, lineage_id="main",
        pi_stop_recommendation={"action": "end_analysis"},
    )]
    entry = resolve_loop_entry(state)
    assert entry.round_stop_recommendation is not None
    assert loop_entry_target(entry) == "wait_for_user_input"


def test_active_dispatch_resume_excludes_unavailable_runtime():
    state = _state()
    record = _dispatch(state, "executing")
    record.runtime_resume_available = False
    entry = resolve_loop_entry(state)
    assert entry.active_dispatch_seen is True
    assert entry.active_dispatch_resume is False
    assert entry.runtime_unavailable_reasons
    assert entry.preserve_round is True
    assert loop_entry_target(entry) == "bioinformatics_analysis"
