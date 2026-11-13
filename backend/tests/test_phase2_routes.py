"""Owned read-only plan-version and historical-batch routes."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.models.schemas import (
    AnalysisPlan, AnalysisState, EscalationOption, EscalationQuestion,
    ResearchMandate, TaskStatus,
)
from backend.models.schema_parts.escalations import EscalationRequest
from backend.models.schema_parts.round_loop import DispatchRecord


def _state() -> AnalysisState:
    state = AnalysisState(
        id="s", user_id="owner", plan_format="text", current_round=2,
        research_mandate=ResearchMandate(),
    )
    previous = AnalysisPlan(
        id="plan-old", phase="exploration", stage="stage1",
        body="# Old plan\n\nQC.", status="approved",
        approved_by="user", change_explanation="Initial.",
        cohort_declaration_id="cohort-1",
    )
    current = AnalysisPlan(
        id="plan-new", phase="innovation", stage="stage2",
        body="# New plan\n\nScore.", status="approved",
        approved_by="co_pi", revision_of="plan-old",
        change_explanation="Added scoring.",
    )
    state.current_plan = current
    state.plan_versions = [previous, current]
    state.round_loop.additional_execution_dispatches = [DispatchRecord(
        dispatch_id="d2", round_number=2, budget_scope="r2:stage2",
        stage="stage2", plan_id="plan-new", plan_version="plan-new",
        kind="initial", state="completed", result_status="completed",
    )]
    return state


def _integration_answer_row(state):
    from backend.services.gate_decisions import (
        begin_gate_context, mark_gate_protocol_ready,
    )

    context = begin_gate_context(
        state, "integration", round_number=2, stage="integration",
    )
    question = EscalationQuestion(
        text="Integrate?",
        options=[
            EscalationOption(
                label="Integrate",
                action={"action": "integrate_available"},
            ),
            EscalationOption(
                label="Stop", action={"action": "stop_integration"},
            ),
        ],
    )
    row = EscalationRequest(
        gate="integration",
        gate_instance_id=context["instance_id"],
        round_number=2,
        stage="integration",
        question=question,
        result_summary={
            "available": ["a"],
            "required": ["a"],
            "input_fingerprint": "fingerprint-1",
        },
    )
    state.escalations.append(row)
    row.status = "open"
    mark_gate_protocol_ready(
        state, "integration", ready=True, escalation_id=row.id,
        instance_id=context["instance_id"],
    )
    context["integration_readiness"] = True
    return row


@pytest.mark.asyncio
async def test_integration_answer_commit_is_idempotent_and_save_safe(monkeypatch):
    from backend.routes import interaction

    state = AnalysisState(
        id="s-int", user_id="owner", current_round=2,
        plan_format="text", status=TaskStatus.WAITING_INPUT,
        research_mandate=ResearchMandate(),
    )
    row = _integration_answer_row(state)
    save = AsyncMock(return_value=False)
    sync = AsyncMock()
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", sync)
    action = {
        "action": "integrate_available",
        "input_fingerprint": "fingerprint-1",
    }
    with pytest.raises(HTTPException) as failure:
        await interaction._answer_integration_readiness_locked(
            "s-int", state, row, action=action,
        )
    assert failure.value.status_code == 503
    assert row.status == "open"
    assert row.answer is None
    assert row.resolution_phase != "received"
    sync.assert_not_awaited()

    save.return_value = True
    result = await interaction._answer_integration_readiness_locked(
        "s-int", state, row, action=action,
    )
    assert result.data["status"] == "answered"
    assert row.result_summary["input_fingerprint"] == "fingerprint-1"
    # Exact retry after the answer is accepted is idempotent even if the
    # consumer has already moved on; a different decision conflicts.
    retry = await interaction._answer_integration_readiness_locked(
        "s-int", state, row, action=action,
    )
    assert retry.success is True
    with pytest.raises(HTTPException) as conflict:
        await interaction._answer_integration_readiness_locked(
            "s-int", state, row, action={"action": "stop_integration"},
        )
    assert conflict.value.status_code == 409


@pytest.mark.asyncio
async def test_batch_answer_retry_survives_consumption_and_conflicts(monkeypatch):
    from backend.models.schemas import PendingBatchReview
    from backend.routes import interaction
    from backend.services.escalations import batch_review_context_key
    from backend.services.gate_decisions import (
        begin_gate_context, mark_gate_protocol_ready,
    )

    state = AnalysisState(
        id="s-batch", user_id="owner", current_round=2,
        plan_format="text", status=TaskStatus.WAITING_INPUT,
        research_mandate=ResearchMandate(),
    )
    state.current_plan = AnalysisPlan(
        id="plan-b", phase="exploration", stage="stage1",
        body="# Plan\n\nQC.", status="approved", approved_by="user",
    )
    pending = PendingBatchReview(
        batch_id="d1", dispatch_id="d1", round_number=2,
        budget_scope="r2:stage1", plan_id="plan-b",
        review_id="review-1", review={}, batch={},
    )
    state.round_loop.pending_execution_review = pending
    context = begin_gate_context(
        state, "integration", round_number=2, stage="stage1",
    )
    question = EscalationQuestion(
        text="Close?",
        options=[EscalationOption(
            label="Close",
            action={
                "control_action": "close_review",
                "continuation": "stage2_planning",
            },
        )],
    )
    row = EscalationRequest(
        context="batch_review",
        gate_instance_id=context["instance_id"],
        round_number=2,
        stage="stage1",
        question=question,
        dispatch_id="d1",
        review_id="review-1",
        result_summary={"trigger": "execution_readiness"},
    )
    state.escalations.append(row)
    row.status = "open"
    context_key = batch_review_context_key("d1", "review-1")
    state.pending_gate_context[context_key] = {
        "instance_id": context["instance_id"],
        "ready": True,
        "terminal_recorded": False,
    }
    mark_gate_protocol_ready(
        state, "integration", ready=True, escalation_id=row.id,
        instance_id=context["instance_id"],
    )
    save = AsyncMock(return_value=True)
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    action = {
        "control_action": "close_review",
        "continuation": "stage2_planning",
    }
    await interaction._answer_batch_review_locked(
        "s-batch", state, row, action=action,
    )
    # The parked owner consumed the decision and cleared the live pending row.
    state.round_loop.pending_execution_review = None
    state.status = TaskStatus.PAUSED
    retry = await interaction._answer_batch_review_locked(
        "s-batch", state, row, action=action,
    )
    assert retry.success is True
    alias_retry = await interaction._answer_batch_review_locked(
        "s-batch", state, row,
        action={"action": "continue", "continuation": "continue_workflow"},
    )
    assert alias_retry.success is True
    with pytest.raises(HTTPException) as conflict:
        await interaction._answer_batch_review_locked(
            "s-batch", state, row,
            action={
                "control_action": "request_changes",
                "requested_change": "different",
            },
        )
    assert conflict.value.status_code == 409


@pytest.mark.asyncio
async def test_historical_plan_route_returns_body_and_404(monkeypatch):
    from backend.routes import sessions

    state = _state()
    monkeypatch.setattr(
        sessions, "require_session_read_ownership",
        AsyncMock(return_value=state),
    )
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    payload = await sessions.load_session_plan_version(
        "s", "plan-old", request,
    )
    assert payload["body"] == "# Old plan\n\nQC."
    assert payload["plan_format"] == "text"
    assert payload["approved_by"] == "user"
    assert payload["change_explanation"] == "Initial."
    with pytest.raises(HTTPException) as caught:
        await sessions.load_session_plan_version("s", "missing", request)
    assert caught.value.status_code == 404


@pytest.mark.asyncio
async def test_historical_batch_route_filters_exact_round(monkeypatch):
    from backend.routes import sessions

    state = _state()
    monkeypatch.setattr(
        sessions, "require_session_read_ownership",
        AsyncMock(return_value=state),
    )
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    payload = await sessions.load_session_batches("s", request, round=2)
    assert payload["round"] == 2
    assert payload["batches"][0]["dispatch_id"] == "d2"
    assert payload["batches"][0]["plan_version"] == "plan-new"
    empty = await sessions.load_session_batches("s", request, round=1)
    assert empty["batches"] == []
