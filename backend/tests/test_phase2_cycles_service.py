"""Per-stage cycle service invariants beyond the owner-level tests."""
from __future__ import annotations

import pytest

from backend.models.schemas import AnalysisPlan, AnalysisState, ResearchMandate
from backend.models.schema_parts.round_loop import PendingDispatchIntent
from backend.services.execution_cycles import (
    DispatchAdmissionError,
    additional_cycles_limit,
    additional_cycles_remaining,
    additional_cycles_used,
    budget_extension_total,
    dispatch_records,
    record_budget_extension,
    record_dispatch,
    record_user_summary_request,
    update_dispatch,
)


def _state() -> AnalysisState:
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=1,
        research_mandate=ResearchMandate(),
    )
    state.current_plan = AnalysisPlan(
        id="p1", phase="exploration", stage="stage1",
        body="# Plan", status="approved",
    )
    return state


def _intent(dispatch_id, kind="initial", scope="r1:stage1"):
    return PendingDispatchIntent(
        dispatch_id=dispatch_id, plan_id="p1", plan_version="p1",
        stage="stage1", budget_scope=scope, kind=kind,
        mandate_snapshot=ResearchMandate(),
    )


def test_durable_history_is_not_evicted_by_many_records():
    state = _state()
    for index in range(40):
        record_dispatch(
            state,
            intent=_intent(f"d{index}", kind="additional" if index else "initial"),
        )
    assert len(state.round_loop.additional_execution_dispatches) == 40
    assert len(dispatch_records(state, budget_scope="r1:stage1")) == 40
    assert additional_cycles_used(state, budget_scope="r1:stage1") == 39


def test_extensions_are_scoped_and_capped_per_grant():
    state = _state()
    record_budget_extension(state, budget_scope="r1:stage1", extra_cycles=3)
    record_budget_extension(state, budget_scope="r2:stage1", extra_cycles=2)
    assert budget_extension_total(state, "r1:stage1") == 3
    assert budget_extension_total(state, "r2:stage1") == 2
    assert additional_cycles_limit(
        state, budget_scope="r1:stage1", mandate=ResearchMandate(),
    ) == 6
    assert additional_cycles_remaining(
        state, budget_scope="r2:stage1", mandate=ResearchMandate(),
    ) == 5


def test_extension_decision_is_idempotent_and_conflicts_raise():
    state = _state()
    first = record_budget_extension(
        state, budget_scope="r1:stage1", extra_cycles=2,
        escalation_id="esc-1",
    )
    retried = record_budget_extension(
        state, budget_scope="r1:stage1", extra_cycles=2,
        escalation_id="esc-1",
    )
    assert retried is first
    assert budget_extension_total(state, "r1:stage1") == 2
    with pytest.raises(DispatchAdmissionError):
        record_budget_extension(
            state, budget_scope="r1:stage1", extra_cycles=3,
            escalation_id="esc-1",
        )
    assert budget_extension_total(state, "r1:stage1") == 2


def test_dispatch_identity_mismatch_and_full_scope_reset_are_rejected():
    state = _state()
    record_dispatch(state, intent=_intent("d1"))
    with pytest.raises(DispatchAdmissionError):
        record_dispatch(
            state,
            intent=PendingDispatchIntent(
                dispatch_id="d1", plan_id="different-plan",
                plan_version="different-plan", stage="stage1",
                budget_scope="r1:stage1", kind="initial",
                mandate_snapshot=ResearchMandate(),
            ),
        )
    # A later full-stage plan in the same round cannot mint a second free
    # budget beside the stage1 work.
    state.current_plan = AnalysisPlan(
        id="p-full", phase="exploration", stage="full",
        body="# Plan", status="approved",
    )
    full_intent = PendingDispatchIntent(
        dispatch_id="full-initial", plan_id="p-full", plan_version="p-full",
        stage="full", budget_scope="r1:full", kind="initial",
        mandate_snapshot=ResearchMandate(),
    )
    with pytest.raises(DispatchAdmissionError):
        record_dispatch(state, intent=full_intent)


def test_update_dispatch_is_null_safe_and_does_not_create_identity():
    state = _state()
    assert update_dispatch(state, "missing", state="failed") is None
    record = record_dispatch(state, intent=_intent("d1"))
    update_dispatch(state, "d1", state="failed", result_status="error")
    assert record.state == "failed"
    assert record.result_status == "error"


def test_summary_cancels_only_current_round_active_dispatches():
    state = _state()
    current = record_dispatch(state, intent=_intent("current"))
    current.state = "executing"
    state.current_round = 0
    old = record_dispatch(
        state,
        intent=_intent("old", scope="r0:stage1"),
    )
    state.current_round = 1
    old.state = "executing"
    record_user_summary_request(state, reason="stop")
    assert current.state == "cancelled"
    assert old.state == "executing"
    assert state.round_loop.execution_review_continuation.action == "end_analysis"
