"""A3: native four-gate escalation answers must state their origin.

Nonlegacy four-gate questions are published through an escalation row instead
of a plan-style presentation.  Every structured answer therefore has to name
the answering origin and the displayed gate instance, a browser countdown may
only reproduce the gate's own default timeout action after the frozen
deadline (recorded as the timer), and a hard wait needs an explicit user
confirmation.
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import EscalationAnswerRequest
from backend.routes import interaction
from backend.services.gate_decisions import (
    gate_context,
    publish_gate_presentation,
)
from backend.tests.test_phase1_escalation_routes import (
    _identity,
    _patch_answer_route,
    _request,
    _state,
)


def _selected_option(row):
    return dict(row.question.options[0].action)


@pytest.mark.asyncio
async def test_native_answer_requires_origin(monkeypatch):
    state, row = _state()
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                expected_gate_instance_id=row.gate_instance_id,
                action=_selected_option(row),
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "missing_presentation_origin"
    assert row.status == "open"
    workflow.signal_continue.assert_not_called()


@pytest.mark.asyncio
async def test_native_answer_requires_the_displayed_instance(monkeypatch):
    state, row = _state()
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                origin="user",
                action=_selected_option(row),
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "stale_gate_instance"
    assert row.status == "open"

    with pytest.raises(HTTPException) as mismatched:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                origin="user",
                expected_gate_instance_id="another-display",
                action=_selected_option(row),
            ),
        )
    assert mismatched.value.status_code == 409
    assert mismatched.value.detail == "the decision changed before answering"
    assert row.status == "open"


@pytest.mark.asyncio
async def test_countdown_before_the_deadline_is_rejected(monkeypatch):
    state, row = _state()
    state.exploration_report = SimpleNamespace(
        research_direction_candidates=[{"direction": "A"}, {"direction": "B"}],
    )
    row.deadline_at = datetime.now(timezone.utc) + timedelta(seconds=60)
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                origin="client_countdown",
                expected_gate_instance_id=row.gate_instance_id,
                action=_selected_option(row),
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "countdown_before_deadline"
    assert row.status == "open"
    workflow.signal_continue.assert_not_called()


@pytest.mark.asyncio
async def test_countdown_after_the_deadline_is_recorded_as_timer(monkeypatch):
    state, row = _state()
    state.exploration_report = SimpleNamespace(
        research_direction_candidates=[{"direction": "A"}, {"direction": "B"}],
    )
    row.deadline_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    response = await interaction.answer_escalation(
        "s", row.id, _request(),
        EscalationAnswerRequest(
            origin="client_countdown",
            expected_gate_instance_id=row.gate_instance_id,
            action=_selected_option(row),
        ),
    )
    assert response.success is True
    assert row.status == "answered"
    assert row.answered_by == "timer"
    record = state.gate_decision_records[-1]
    assert record.actor == "timer"
    assert record.delegated_by is None
    assert row.decision_id == record.id


@pytest.mark.asyncio
async def test_countdown_cannot_shape_the_answer(monkeypatch):
    state, row = _state()
    state.exploration_report = SimpleNamespace(
        research_direction_candidates=[{"direction": "A"}, {"direction": "B"}],
    )
    row.deadline_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                origin="client_countdown",
                expected_gate_instance_id=row.gate_instance_id,
                action={
                    "action": "select",
                    "selections": [{"direction": "B", "notes": "pick B"}],
                },
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "countdown_only_allows_timeout_action"
    assert row.status == "open"


@pytest.mark.asyncio
async def test_hard_wait_requires_an_explicit_confirmation(monkeypatch):
    state, row = _state(category="hard")
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    identity = _identity(row)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                **identity, action=_selected_option(row),
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "hard_wait_confirmation_required"
    assert row.status == "open"

    response = await interaction.answer_escalation(
        "s", row.id, _request(),
        EscalationAnswerRequest(
            **identity,
            hard_wait_confirmed=True,
            action=_selected_option(row),
        ),
    )
    assert response.success is True
    assert row.answered_by == "user"
    assert state.gate_decision_records[-1].actor == "user"


@pytest.mark.asyncio
async def test_free_text_native_answer_requires_origin(monkeypatch):
    state, row = _state()
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(text="choose A"),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "missing_presentation_origin"
    assert row.status == "open"


@pytest.mark.asyncio
async def test_free_text_native_answer_requires_the_displayed_instance(
    monkeypatch,
):
    state, row = _state()
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(text="choose A", origin="user"),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "stale_gate_instance"
    assert row.status == "open"


@pytest.mark.asyncio
async def test_free_text_countdown_is_rejected(monkeypatch):
    state, row = _state()
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                text="choose A",
                origin="client_countdown",
                expected_gate_instance_id=row.gate_instance_id,
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "countdown_not_in_progress"
    assert row.status == "open"


@pytest.mark.asyncio
async def test_free_text_with_identity_reaches_interpretation(monkeypatch):
    state, row = _state()
    workflow = MagicMock()
    workflow.pi_agent.interpret_escalation_answer = AsyncMock(
        return_value={"option_index": 0},
    )
    _patch_answer_route(monkeypatch, state, workflow)
    response = await interaction.answer_escalation(
        "s", row.id, _request(),
        EscalationAnswerRequest(
            text="choose A",
            origin="user",
            expected_gate_instance_id=row.gate_instance_id,
        ),
    )
    assert row.status == "answered"
    assert getattr(response, "success", False) is True


@pytest.mark.asyncio
async def test_subcontext_answer_requires_gate_identity(monkeypatch):
    state, row = _state(gate="integration")
    row.result_summary = {"subcontext": "integration_readiness"}
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    dispatched = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(
        interaction, "_answer_integration_readiness_locked", dispatched,
    )
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                expected_gate_instance_id=row.gate_instance_id,
                action={"action": "retry_integration_readiness"},
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail == "missing_presentation_origin"
    dispatched.assert_not_awaited()

    await interaction.answer_escalation(
        "s", row.id, _request(),
        EscalationAnswerRequest(
            origin="user",
            expected_gate_instance_id=row.gate_instance_id,
            action={"action": "retry_integration_readiness"},
        ),
    )
    dispatched.assert_awaited_once()


@pytest.mark.asyncio
async def test_native_answer_requires_the_presented_revision(monkeypatch):
    state, row = _state()
    publish_gate_presentation(state, "direction", wait_seconds=-1)
    context = gate_context(state, "direction")
    revision = int(context["presentation_revision"])
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)

    for stale_revision in (None, revision - 1):
        body = EscalationAnswerRequest(
            **_identity(row),
            action=_selected_option(row),
        )
        if stale_revision is not None:
            body.presentation_revision = stale_revision
        with pytest.raises(HTTPException) as error:
            await interaction.answer_escalation("s", row.id, _request(), body)
        assert error.value.status_code == 409
        assert error.value.detail == "stale_presentation"
        assert row.status == "open"

    response = await interaction.answer_escalation(
        "s", row.id, _request(),
        EscalationAnswerRequest(
            **_identity(row),
            presentation_revision=revision,
            action=_selected_option(row),
        ),
    )
    assert getattr(response, "success", False) is True
    assert row.status == "answered"
