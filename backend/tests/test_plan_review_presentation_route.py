"""The plan-review route answers only the presentation the user actually saw."""
from unittest.mock import AsyncMock, MagicMock

import pytest

import backend.routes.interaction as interaction
from backend.models.api_requests import PlanReviewRequest
from backend.models.schemas import AnalysisState, TaskStatus
from backend.services.gate_decisions import (
    begin_gate_context,
    publish_gate_presentation,
)


def _request():
    request = MagicMock()
    request.state.user_id = "user-1"
    return request


def _state() -> AnalysisState:
    state = AnalysisState(
        user_id="user-1",
        status=TaskStatus.WAITING_PLAN_REVIEW,
        plan_format="text",
    )
    begin_gate_context(state, "plan_review", round_number=0, stage="stage1")
    return state


async def _submit(monkeypatch, state, body):
    async def fake_owner(session_id, user_id):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", fake_owner)
    monkeypatch.setattr(interaction, "workflows", {})
    return await interaction.submit_plan_review("session-1", _request(), body)


@pytest.mark.asyncio
async def test_stale_revision_is_rejected_without_mutation(monkeypatch):
    state = _state()
    context = publish_gate_presentation(state, "plan_review", wait_seconds=30)
    before = state.model_dump(mode="json")

    with pytest.raises(Exception) as stale:
        await _submit(
            monkeypatch, state,
            PlanReviewRequest(
                action="approve", origin="user",
                gate_instance_id=context["instance_id"],
                presentation_revision=99,
            ),
        )
    assert stale.value.status_code == 409
    assert stale.value.detail == "stale_presentation_revision"
    assert state.status == TaskStatus.WAITING_PLAN_REVIEW
    assert state.model_dump(mode="json") == before


@pytest.mark.asyncio
async def test_countdown_before_deadline_is_rejected(monkeypatch):
    state = _state()
    context = publish_gate_presentation(state, "plan_review", wait_seconds=60)

    with pytest.raises(Exception) as caught:
        await _submit(
            monkeypatch, state,
            PlanReviewRequest(
                action="skip", origin="client_countdown",
                gate_instance_id=context["instance_id"],
                presentation_revision=context["presentation_revision"],
            ),
        )
    assert caught.value.status_code == 409
    assert caught.value.detail == "countdown_before_deadline"
    assert state.status == TaskStatus.WAITING_PLAN_REVIEW


@pytest.mark.asyncio
async def test_countdown_cannot_modify_or_approve(monkeypatch):
    state = _state()
    context = publish_gate_presentation(state, "plan_review", wait_seconds=0)

    for action in ("approve", "modify"):
        with pytest.raises(Exception) as caught:
            await _submit(
                monkeypatch, state,
                PlanReviewRequest(
                    action=action,
                    user_input="change it" if action == "modify" else "",
                    origin="client_countdown",
                    gate_instance_id=context["instance_id"],
                    presentation_revision=context["presentation_revision"],
                ),
            )
        assert caught.value.status_code == 409
        assert caught.value.detail == "countdown_only_allows_skip"


@pytest.mark.asyncio
async def test_countdown_cannot_answer_a_hard_wait(monkeypatch):
    state = _state()
    context = publish_gate_presentation(
        state, "plan_review", wait_seconds=0, hard_wait=True,
        hard_wait_reason="cohort",
    )

    with pytest.raises(Exception) as caught:
        await _submit(
            monkeypatch, state,
            PlanReviewRequest(
                action="skip", origin="client_countdown",
                gate_instance_id=context["instance_id"],
                presentation_revision=context["presentation_revision"],
            ),
        )
    assert caught.value.status_code == 409
    assert caught.value.detail == "countdown_not_allowed_for_hard_wait"


@pytest.mark.asyncio
async def test_countdown_at_deadline_reaches_the_workflow(monkeypatch):
    state = _state()
    context = publish_gate_presentation(state, "plan_review", wait_seconds=0)
    workflow = MagicMock()
    workflow.signal_plan_review.return_value = True
    received = AsyncMock()

    async def fake_owner(session_id, user_id):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", fake_owner)
    monkeypatch.setattr(interaction, "workflows", {"session-1": workflow})
    monkeypatch.setattr(interaction, "send_gate_action_received", received)

    response = await interaction.submit_plan_review(
        "session-1",
        _request(),
        PlanReviewRequest(
            action="skip", origin="client_countdown",
            gate_instance_id=context["instance_id"],
            presentation_revision=context["presentation_revision"],
        ),
    )

    assert response.success is True
    workflow.signal_plan_review.assert_called_once_with("skip", "")
    received.assert_awaited_once_with("session-1", state, "plan_review_received")


@pytest.mark.asyncio
async def test_missing_origin_is_rejected(monkeypatch):
    state = _state()
    publish_gate_presentation(state, "plan_review", wait_seconds=30)

    with pytest.raises(Exception) as caught:
        await _submit(
            monkeypatch, state, PlanReviewRequest(action="skip"),
        )
    assert caught.value.status_code == 409
    assert caught.value.detail == "missing_presentation_origin"
