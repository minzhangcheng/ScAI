"""Plan decisions answered through the generic escalation route.

The review panel falls back to ``/escalations/{row}/answer`` whenever a plan
gate has an open durable row.  That route must enforce the same
origin/instance/revision/hard-wait contract as ``/plan-review``; otherwise a
hard-wait approval can be answered without ever confirming the trigger, and a
browser countdown can approve a plan.
"""
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import EscalationAnswerRequest
from backend.models.schemas import TaskStatus
from backend.routes import interaction
from backend.services.gate_decisions import gate_context
from backend.tests.test_phase1_escalation_routes import (
    _patch_answer_route,
    _request,
    _state,
)


def _plan_state(*, gate="plan_review", hard=False):
    state, row = _state(
        gate=gate,
        category="hard" if hard else "judgement",
        status=TaskStatus.WAITING_PLAN_REVIEW,
    )
    if hard:
        context = gate_context(state, gate)
        context["hard_wait"] = True
        context["hard_wait_reason"] = "reserved_decision"
    return state, row


def _answer(row, **overrides):
    action = {"action": "approve"}
    body = {
        "origin": "user",
        "expected_gate_instance_id": row.gate_instance_id,
        "action": action,
    }
    body.update(overrides)
    return EscalationAnswerRequest(**body)


@pytest.mark.asyncio
async def test_plan_answer_requires_origin(monkeypatch):
    state, row = _plan_state()
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)

    with pytest.raises(HTTPException) as caught:
        await interaction.answer_escalation(
            "s", row.id, _request(), _answer(row, origin=None),
        )

    assert caught.value.status_code == 409
    assert caught.value.detail == "missing_presentation_origin"
    assert row.status == "open"
    workflow.signal_continue.assert_not_called()


@pytest.mark.asyncio
async def test_plan_answer_requires_the_displayed_instance(monkeypatch):
    state, row = _plan_state()
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)

    with pytest.raises(HTTPException) as caught:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            _answer(row, expected_gate_instance_id=None),
        )

    assert caught.value.status_code == 409
    assert caught.value.detail == "stale_gate_instance"
    assert row.status == "open"


@pytest.mark.asyncio
async def test_hard_plan_answer_requires_confirmation(monkeypatch):
    state, row = _plan_state(hard=True)
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)

    with pytest.raises(HTTPException) as caught:
        await interaction.answer_escalation(
            "s", row.id, _request(), _answer(row),
        )

    assert caught.value.status_code == 409
    assert caught.value.detail == "hard_wait_confirmation_required"
    assert row.status == "open"
    workflow.signal_continue.assert_not_called()


@pytest.mark.asyncio
async def test_hard_plan_answer_rejects_a_skip(monkeypatch):
    state, row = _plan_state(hard=True)
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)

    with pytest.raises(HTTPException) as caught:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            _answer(row, action={"action": "skip"}, hard_wait_confirmed=True),
        )

    assert caught.value.status_code == 409
    assert caught.value.detail == "hard_wait_skip_not_allowed"
    assert row.status == "open"


@pytest.mark.asyncio
async def test_countdown_cannot_answer_a_plan_escalation(monkeypatch):
    state, row = _plan_state()
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)

    with pytest.raises(HTTPException) as caught:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            _answer(row, origin="client_countdown"),
        )

    assert caught.value.status_code == 409
    assert (
        caught.value.detail == "countdown_not_allowed_for_plan_escalation"
    )
    assert row.status == "open"


@pytest.mark.asyncio
async def test_confirmed_hard_plan_answer_is_recorded_as_the_user(monkeypatch):
    state, row = _plan_state(hard=True)
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)

    result = await interaction.answer_escalation(
        "s", row.id, _request(),
        _answer(row, hard_wait_confirmed=True),
    )

    assert result.success is True
    assert row.status == "answered"
    assert row.answered_by == "user"
    assert row.decision_id
    context = gate_context(state, "plan_review")
    assert context["answer_escalation_id"] == row.id


@pytest.mark.asyncio
async def test_plan_revision_answer_records_the_revision_decision_id(
    monkeypatch,
):
    state, row = _plan_state(gate="plan_revision")
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)

    await interaction.answer_escalation(
        "s", row.id, _request(), _answer(row),
    )

    assert row.status == "answered"
    assert row.decision_id
    context = gate_context(state, "plan_revision")
    assert context["answer_escalation_id"] == row.id
