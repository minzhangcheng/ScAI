"""Synthetic acceptance for the bounded execution-revision budget.

These tests use the public helper surface only. They deliberately exercise the
two migration cases (attributable / unattributable) and the stable-attempt
replay contract without any model or kernel.
"""
from __future__ import annotations

from backend.models.schemas import AnalysisState
from backend.workflow.helpers import (
    MAX_EXECUTION_REVISION_ATTEMPTS,
    consume_execution_revision_attempt,
    ensure_execution_attempt_id,
    execution_revision_budget,
    execution_revision_budget_key,
)


def _state(**updates) -> AnalysisState:
    state = AnalysisState(user_id="b6-test", current_round=2)
    for name, value in updates.items():
        setattr(state, name, value)
    return state


def test_attributable_legacy_count_is_inherited_exactly():
    state = _state(execution_revision_attempts={"2:stage1": 1})

    budget = execution_revision_budget(state, "stage1")

    assert budget.key == execution_revision_budget_key(state, "stage1")
    assert budget.attempts == 1
    assert budget.inherited is True
    assert budget.source == "inherited_legacy"
    # The legacy key was migrated rather than left to be spent again.
    assert "2:stage1" not in state.execution_revision_attempts
    assert state.execution_revision_attempts[budget.key] == 1


def test_unattributable_legacy_count_uses_conservative_remainder_and_reason():
    state = _state(
        restore_branch_id="branch-b",
        current_round_direction="independent direction",
        execution_revision_attempts={"2:stage1": 1},
    )

    budget = execution_revision_budget(state, "stage1")

    assert budget.attempts == 1
    assert budget.remaining == MAX_EXECUTION_REVISION_ATTEMPTS - 1
    assert budget.source == "conservative_legacy"
    assert "cannot be attributed" in budget.reason
    assert state.execution_revision_notes
    assert state.execution_revision_notes[-1]["reason"] == budget.reason


def test_same_failure_replay_reuses_identity_and_next_attempt_gets_new_one():
    state = _state()
    first_id, first_new = ensure_execution_attempt_id(state, "stage1")
    replay_id, replay_new = ensure_execution_attempt_id(state, "stage1")

    first = consume_execution_revision_attempt(
        state,
        "stage1",
        attempt_id=first_id,
        failure_category="error",
        sources=["stdout:partial"],
        next_action="plan_revision",
    )
    replay = consume_execution_revision_attempt(
        state,
        "stage1",
        attempt_id=replay_id,
        failure_category="error",
        sources=["stdout:partial"],
        next_action="plan_revision",
    )

    assert first_new is True and replay_new is False
    assert first_id == replay_id
    assert first.consumed is True
    assert replay.consumed is False
    assert execution_revision_budget(state, "stage1").attempts == 1

    second_id, second_new = ensure_execution_attempt_id(state, "stage1")
    assert second_new is True
    assert second_id != first_id
    consume_execution_revision_attempt(
        state,
        "stage1",
        attempt_id=second_id,
        failure_category="error",
        next_action="settle_degraded",
    )
    assert execution_revision_budget(state, "stage1").attempts == 2
