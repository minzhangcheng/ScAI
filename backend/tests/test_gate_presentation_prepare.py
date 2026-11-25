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

    save = AsyncMock(return_value=True)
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
    save = AsyncMock(return_value=True)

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
    save = AsyncMock(return_value=True)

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
    from datetime import datetime, timedelta, timezone

    from backend.models.api_requests import PlanReviewRequest

    state = _state()
    monkeypatch.setattr(interaction, "workflows", {})
    # A display published before this code existed has an identity but no
    # "prepared" marker: it must be explicitly republished before answering.
    legacy = gate_context(state, "plan_review")
    legacy.update({
        "presentation_revision": 3,
        "instance_id": "legacy-instance",
        "deadline_at": (
            datetime.now(timezone.utc) + timedelta(seconds=30)
        ).isoformat(),
        "wait_seconds": 30,
    })
    body = PlanReviewRequest(
        action="approve",
        origin="user",
        gate_instance_id="legacy-instance",
        presentation_revision=3,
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
    save = AsyncMock(return_value=True)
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


@pytest.mark.asyncio
async def test_restart_keeps_the_live_published_deadline(monkeypatch):
    from backend.models.api_requests import PlanReviewRequest
    from backend.services.gate_decisions import publish_gate_presentation

    state = _state()
    monkeypatch.setattr(interaction, "workflows", {})
    presentation = publish_gate_presentation(
        state, "plan_review", wait_seconds=30, plan_id="plan-1",
    )
    deadline = presentation["deadline_at"]
    revision = presentation["presentation_revision"]

    # Simulate a restart: only the persisted state survives.
    restored = AnalysisState.model_validate(state.model_dump(mode="json"))
    response, save, _ = await _call(monkeypatch, restored)

    assert response.data["created"] is False
    assert response.data["presentation_revision"] == revision
    assert response.data["deadline_at"] == deadline
    save.assert_not_awaited()
    body = PlanReviewRequest(
        action="approve",
        origin="user",
        gate_instance_id=response.data["instance_id"],
        presentation_revision=response.data["presentation_revision"],
    )
    assert interaction._plan_presentation_error(
        restored, "plan_review", body, live=False,
    ) == ""


@pytest.mark.asyncio
async def test_cold_prepare_keeps_a_running_clock_despite_config_change(monkeypatch):
    """A running presentation keeps its frozen window (plan §6.2).

    Cold prepare must not derive a new deadline from the current wait setting;
    only an untrustworthy or offline-expired clock is rebuilt, and then as a
    manual wait.
    """
    from backend.services.gate_decisions import publish_gate_presentation

    state = _state()
    monkeypatch.setattr(interaction, "workflows", {})
    presentation = publish_gate_presentation(
        state, "plan_review", wait_seconds=30, plan_id="plan-1",
    )
    revision = presentation["presentation_revision"]
    deadline = presentation["deadline_at"]

    restored = AnalysisState.model_validate(state.model_dump(mode="json"))
    restored.round_wait_seconds = 45
    response, save, _ = await _call(monkeypatch, restored)

    assert response.data["created"] is False
    assert response.data["presentation_revision"] == revision
    assert response.data["deadline_at"] == deadline
    save.assert_not_awaited()


@pytest.mark.asyncio
async def test_hard_wait_republish_stays_idempotent_without_a_deadline():
    from backend.services.gate_decisions import (
        prepare_gate_presentation,
        publish_gate_presentation,
    )

    state = _state()
    trigger = {"code": "reserved_decision", "detail": "explicit"}
    published = publish_gate_presentation(
        state,
        "plan_review",
        wait_seconds=-1,
        plan_id="plan-1",
        hard_wait=True,
        hard_wait_reason="reserved_decision",
        trigger=trigger,
    )
    assert published["deadline_at"] is None
    revision = published["presentation_revision"]

    context, created = prepare_gate_presentation(
        state,
        "plan_review",
        wait_seconds=-1,
        plan_id="plan-1",
        hard_wait=True,
        hard_wait_reason="reserved_decision",
        trigger=trigger,
    )

    assert created is False
    assert context["presentation_revision"] == revision
    assert context["deadline_at"] is None


@pytest.mark.asyncio
async def test_gate_question_publication_matches_the_cold_plan_spec(monkeypatch):
    """The live publication must rebuild the same prepared key after a restart.

    ``publish_gate_question`` is the live owner of a nonlegacy plan gate; the
    cold route rebuilds its wait facts from ``plan_gate_presentation_spec``.  If
    the live call omits the trigger material or question revision, a stopped
    session republishes a new identity and restarts the frozen clock.
    """
    from types import SimpleNamespace

    from backend.models.schemas import (
        EscalationOption,
        EscalationQuestion,
        EscalationRequest,
        ResearchMandate,
    )
    from backend.services.escalations import enqueue_escalation
    from backend.services.gate_decisions import (
        gate_context,
        mark_gate_protocol_ready,
    )
    from backend.services.gate_presentation import prepare_stopped_plan_gate
    from backend.workflow.gate_protocol import publish_gate_question

    state = _state()
    state.research_mandate = ResearchMandate(objective="x", autonomy="manual")
    context = gate_context(state, "plan_review")
    row = EscalationRequest(
        gate="plan_review",
        gate_instance_id=context["instance_id"],
        round_number=0,
        stage="stage1",
        plan_id="plan-1",
        question=EscalationQuestion(
            text="Approve the plan?",
            options=[
                EscalationOption(label="Approve", action={"action": "approve"}),
            ],
            recommended=0,
        ),
        category="hard",
        hard_trigger="reserved_decision",
        mode="manual",
        mandate_version=state.research_mandate.version,
        mandate_snapshot=state.research_mandate.model_copy(deep=True),
    )
    enqueue_escalation(state, row)
    mark_gate_protocol_ready(
        state, "plan_review", ready=True, escalation_id=row.id,
        question_revision=row.question_revision,
        instance_id=row.gate_instance_id,
    )
    workflow = SimpleNamespace(_send_state_sync=AsyncMock())

    await publish_gate_question(workflow, state, "plan_review", row)

    published_revision = context["presentation_revision"]
    published_deadline = context["deadline_at"]
    assert published_revision == 1
    assert published_deadline is None

    stopped, created = prepare_stopped_plan_gate(state, "plan_review")

    assert created is False
    assert stopped["presentation_revision"] == published_revision
    assert stopped["deadline_at"] == published_deadline


@pytest.mark.asyncio
async def test_cold_prepare_restores_the_durable_ready_bit(monkeypatch):
    from backend.services.gate_decisions import publish_gate_presentation

    state = _state()
    monkeypatch.setattr(interaction, "workflows", {})
    publish_gate_presentation(state, "plan_review", wait_seconds=30, plan_id="plan-1")
    context = gate_context(state, "plan_review")
    context["escalation_id"] = "esc-1"
    # The publish persisted ready=False, then flipped it in memory only; a
    # crash in between leaves the durable row answering "not durably
    # published" although its presentation exists.
    context["protocol_ready"] = False

    response, save, _ = await _call(monkeypatch, state)

    assert response.data["created"] is False
    assert response.data["prepared"] is True
    assert save.await_count == 1
    assert gate_context(state, "plan_review")["protocol_ready"] is True
    assert gate_context(state, "plan_review")["escalation_id"] == "esc-1"
