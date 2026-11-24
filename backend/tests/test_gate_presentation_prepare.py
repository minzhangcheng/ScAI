"""Cold gate presentations are republished idempotently by one explicit route."""
from unittest.mock import AsyncMock, MagicMock

import pytest

import backend.routes.interaction as interaction
from backend.models.schemas import AnalysisPlan, AnalysisState, TaskStatus
from backend.services.gate_decisions import begin_gate_context, gate_context


def _state(plan_format: str = "text") -> AnalysisState:
    state = AnalysisState(
        user_id="owner",
        plan_format=plan_format,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        current_round=0,
        round_wait_seconds=30,
        current_plan=AnalysisPlan(
            id="plan-1",
            phase="exploration",
            body="Do the thing.",
            cohort_declaration_draft={"scope": "full"},
        ),
    )
    begin_gate_context(
        state, "plan_review", round_number=0, stage="stage1",
        plan_id="plan-1",
    )
    return state


def _request():
    request = MagicMock()
    request.state.user_id = "owner"
    return request


async def _call(monkeypatch, state):
    async def owner(*args, **kwargs):
        return state

    save = AsyncMock()
    cache = AsyncMock()
    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", cache)
    response = await interaction.prepare_gate_presentation_route(
        "s", _request(),
    )
    return response, save, cache


@pytest.mark.asyncio
async def test_prepare_creates_one_identity_and_saves_it(monkeypatch):
    state = _state()
    monkeypatch.setattr(interaction, "workflows", {})

    response, save, cache = await _call(monkeypatch, state)

    assert response.success is True
    assert response.data["prepared"] is True
    assert response.data["created"] is True
    assert response.data["gate"] == "plan_review"
    assert response.data["presentation_revision"] == 1
    assert response.data["wait_seconds"] == 30
    assert response.data["deadline_at"]
    context = gate_context(state, "plan_review")
    assert context["presentation_prepared"] is True
    save.assert_awaited_once()
    cache.assert_awaited_once()


@pytest.mark.asyncio
async def test_prepare_is_idempotent_within_the_same_clock(monkeypatch):
    state = _state()
    monkeypatch.setattr(interaction, "workflows", {})

    first, save, _ = await _call(monkeypatch, state)
    second, save_again, _ = await _call(monkeypatch, state)

    assert first.data["created"] is True
    assert second.data["created"] is False
    assert second.data["presentation_revision"] == first.data["presentation_revision"]
    assert second.data["deadline_at"] == first.data["deadline_at"]
    assert save.await_count == 1
    assert save_again.await_count == 0


@pytest.mark.asyncio
async def test_readonly_session_is_rejected_without_writing(monkeypatch):
    state = _state(plan_format="structured")
    monkeypatch.setattr(interaction, "workflows", {})
    save = AsyncMock()

    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "async_save_session", save)

    with pytest.raises(Exception) as caught:
        await interaction.prepare_gate_presentation_route("s", _request())

    assert caught.value.status_code == 409
    save.assert_not_awaited()
    assert "presentation_revision" not in gate_context(state, "plan_review")


@pytest.mark.asyncio
async def test_live_workflow_returns_its_identity_without_publishing(monkeypatch):
    from backend.services.gate_decisions import publish_gate_presentation

    state = _state()
    publish_gate_presentation(state, "plan_review", wait_seconds=30)
    monkeypatch.setattr(interaction, "workflows", {"s": MagicMock()})
    save = AsyncMock()

    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "async_save_session", save)

    response = await interaction.prepare_gate_presentation_route(
        "s", _request(),
    )

    assert response.data["live"] is True
    assert response.data["prepared"] is True
    assert response.data["presentation_revision"] == 1
    save.assert_not_awaited()


@pytest.mark.asyncio
async def test_cold_answer_requires_the_prepared_identity(monkeypatch):
    from backend.models.api_requests import PlanReviewRequest

    state = _state()
    monkeypatch.setattr(interaction, "workflows", {})
    from backend.services.gate_decisions import publish_gate_presentation

    presentation = publish_gate_presentation(
        state, "plan_review", wait_seconds=30,
    )
    body = PlanReviewRequest(
        action="approve",
        origin="user",
        gate_instance_id=presentation["instance_id"],
        presentation_revision=presentation["presentation_revision"],
    )
    assert interaction._plan_presentation_error(
        state, "plan_review", body, live=False,
    ) == "presentation_not_prepared"

    response, _, _ = await _call(monkeypatch, state)
    body = PlanReviewRequest(
        action="approve",
        origin="user",
        gate_instance_id=response.data["instance_id"],
        presentation_revision=response.data["presentation_revision"],
    )
    assert interaction._plan_presentation_error(
        state, "plan_review", body, live=False,
    ) == ""


@pytest.mark.asyncio
async def test_read_only_load_projects_unprepared_until_prepare(monkeypatch):
    state = _state()
    monkeypatch.setattr(interaction, "workflows", {})
    before = state.to_api_dict(include_messages=False)
    assert before["gate_protocol"]["presentation_ready"] is False

    await _call(monkeypatch, state)

    after = state.to_api_dict(include_messages=False)
    assert after["gate_protocol"]["presentation_ready"] is True


@pytest.mark.asyncio
async def test_concurrent_prepare_calls_share_one_identity(monkeypatch):
    import asyncio

    state = _state()
    monkeypatch.setattr(interaction, "workflows", {})
    save = AsyncMock()
    cache = AsyncMock()

    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", cache)

    first, second = await asyncio.gather(
        interaction.prepare_gate_presentation_route("s", _request()),
        interaction.prepare_gate_presentation_route("s", _request()),
    )

    assert {first.data["created"], second.data["created"]} == {True, False}
    assert first.data["presentation_revision"] == second.data["presentation_revision"]
    assert first.data["deadline_at"] == second.data["deadline_at"]
    assert save.await_count == 1


@pytest.mark.asyncio
async def test_failed_save_rolls_back_the_new_identity(monkeypatch):
    state = _state()
    monkeypatch.setattr(interaction, "workflows", {})
    cache = AsyncMock()

    async def owner(*args, **kwargs):
        return state

    async def broken_save(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "async_save_session", broken_save)
    monkeypatch.setattr(interaction, "_update_session_cache", cache)

    with pytest.raises(Exception) as caught:
        await interaction.prepare_gate_presentation_route("s", _request())

    assert caught.value.status_code == 500
    cache.assert_not_awaited()
    assert "presentation_revision" not in gate_context(state, "plan_review")
    assert "presentation_prepared" not in gate_context(state, "plan_review")
