"""A3: hard waits require an explicit confirmation on the native gate routes.

A hard wait (``hard_wait`` / ``requires_explicit_user`` on the presentation or
a hard/authority escalation row) cannot be answered by a plain user action
without the client acknowledging the displayed trigger.  These route-level
tests cover the direction, integration and round gates; the plan-review route
already had its own confirmation tests.
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import (
    DirectionChoice,
    HumanInputRequest,
    IntegrationFinalizeRequest,
)
from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    TaskStatus,
)
from backend.routes import _helpers
from backend.routes import interaction
from backend.services.gate_decisions import (
    begin_gate_context,
    gate_context,
    publish_gate_presentation,
)


def _request():
    return SimpleNamespace(state=SimpleNamespace(user_id="owner"))


def _patch_route(monkeypatch, state, workflow=None):
    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(
        interaction, "workflows", {"s": workflow or MagicMock()},
    )
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(_helpers, "send_analysis_json", AsyncMock())


def _hard_identity(state, gate):
    publish_gate_presentation(
        state, gate, wait_seconds=-1, hard_wait=True,
        hard_wait_reason="reserved_decision",
        trigger={"code": "reserved_decision", "detail": ""},
    )
    context = gate_context(state, gate)
    assert context.get("hard_wait") is True
    return {
        "gate_instance_id": context.get("instance_id"),
        "presentation_revision": context.get("presentation_revision"),
    }


def _direction_state():
    return AnalysisState(
        plan_format="text",
        user_id="owner", current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
    )


def _integration_state():
    return AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2, integration_cycle=1,
        analysis_phase=AnalysisPhase.INTEGRATION,
        status=TaskStatus.WAITING_INPUT,
    )


def _round_state():
    state = AnalysisState(
        plan_format="text",
        user_id="owner", current_round=2,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
    )
    begin_gate_context(
        state, "round_acceptance", round_number=2, stage="innovation",
    )
    return state


@pytest.mark.asyncio
async def test_direction_hard_wait_requires_confirmation(monkeypatch):
    state = _direction_state()
    identity = _hard_identity(state, "direction")
    _patch_route(monkeypatch, state)

    with pytest.raises(HTTPException) as error:
        await interaction._choose_direction_locked(
            "s", "owner",
            DirectionChoice(
                **identity,
                origin="user",
                directions=[{"direction": "A", "notes": "go"}],
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "hard_wait_confirmation_required"
    assert state.gate_decision_records == []

    await interaction._choose_direction_locked(
        "s", "owner",
        DirectionChoice(
            **identity,
            origin="user",
            hard_wait_confirmed=True,
            directions=[{"direction": "A", "notes": "go"}],
        ),
    )
    record = state.gate_decision_records[0]
    assert record.gate == "direction"
    assert record.actor == "user"


@pytest.mark.asyncio
async def test_integration_finalize_hard_wait_requires_confirmation(monkeypatch):
    state = _integration_state()
    identity = _hard_identity(state, "integration")
    _patch_route(monkeypatch, state)

    with pytest.raises(HTTPException) as error:
        await interaction.finalize_from_integration(
            "s", _request(), IntegrationFinalizeRequest(**identity, origin="user"),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "hard_wait_confirmation_required"
    assert state.gate_decision_records == []

    await interaction.finalize_from_integration(
        "s", _request(),
        IntegrationFinalizeRequest(
            **identity, origin="user", hard_wait_confirmed=True,
        ),
    )
    record = state.gate_decision_records[0]
    assert record.gate == "integration"
    assert record.action == {"action": "finalize"}


@pytest.mark.asyncio
async def test_round_hard_wait_requires_confirmation(monkeypatch):
    state = _round_state()
    identity = _hard_identity(state, "round_acceptance")
    workflow = MagicMock()
    _patch_route(monkeypatch, state, workflow)

    with pytest.raises(HTTPException) as error:
        await interaction.send_human_input(
            "s", _request(),
            HumanInputRequest(message="break out", origin="user", **identity),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "hard_wait_confirmation_required"
    workflow.signal_continue.assert_not_called()

    response = await interaction.send_human_input(
        "s", _request(),
        HumanInputRequest(
            message="break out", origin="user",
            hard_wait_confirmed=True, **identity,
        ),
    )
    assert response.success is True
    workflow.signal_continue.assert_called_once()


def test_resolved_presentation_no_longer_requires_confirmation():
    state = _direction_state()
    _hard_identity(state, "direction")
    context = gate_context(state, "direction")
    assert context["presentation_resolved"] is False

    context["presentation_resolved"] = True
    context["terminal_recorded"] = True

    assert interaction._native_gate_hard_wait_error(
        state, "direction", hard_wait_confirmed=None,
    ) == ""


@pytest.mark.asyncio
async def test_answered_hard_round_gate_does_not_block_recovery(monkeypatch):
    from backend.tests.test_gate_decisions_round import _Harness
    from backend.workflow.synthesis_parts.phases import _consume_pending_round_answer
    from backend.constants import GATE_ROUND_WAIT
    state = _round_state()
    identity = _hard_identity(state, "round_acceptance")
    workflow = MagicMock()
    _patch_route(monkeypatch, state, workflow)

    await interaction.send_human_input(
        "s", _request(),
        HumanInputRequest(
            message="break out", origin="user",
            hard_wait_confirmed=True, **identity,
        ),
    )
    context = gate_context(state, "round_acceptance")
    assert context["pending_answer"] and context["hard_wait"]
    consumer = _Harness()
    consumer.session_id = state.id
    assert await _consume_pending_round_answer(
        consumer, {"analysis_state": state}, state, context=context, decision_gate=GATE_ROUND_WAIT,
    )
    assert context["presentation_resolved"] is True
    assert not context.get("hard_wait")

    # The snapshot/runtime-persistence failure gate reuses the same endpoint
    # for its recovery signal and must not be refused by the answered
    # presentation's leftover hard-wait flags.  A restored run is parked on
    # WAITING_INPUT again, without a new presentation.
    state.status = TaskStatus.WAITING_INPUT
    response = await interaction.send_human_input(
        "s", _request(), HumanInputRequest(message="recover the run"),
    )
    assert response.success is True
    assert workflow.signal_continue.call_count == 2
