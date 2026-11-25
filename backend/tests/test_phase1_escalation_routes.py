"""Phase 1 mandate and escalation HTTP boundaries."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import (
    DirectionChoice,
    EscalationAnswerRequest,
    MandateUpdateRequest,
    PlanReviewRequest,
)
from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    ClusterAnnotation,
    AnnotationConfirmationState,
    EscalationOption,
    EscalationQuestion,
    EscalationRequest,
    GateDecisionRecord,
    ResearchMandate,
    RunBudgetUsage,
    TaskStatus,
)
from backend.services.escalations import enqueue_escalation
from backend.services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    gate_context,
    mark_gate_protocol_ready,
)
from backend.routes import interaction, session_config


def _request(user_id="owner"):
    return SimpleNamespace(state=SimpleNamespace(user_id=user_id))


def _state(
    *, gate="direction", category="judgement", status=None, mandate=None,
):
    state = AnalysisState(
        user_id="owner", plan_format="text",
        current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=status or TaskStatus.WAITING_INPUT,
    )
    # The gate freezes this exact mandate below; a caller that needs a budget
    # must supply it here so the frozen policy is the one that governs.
    state.research_mandate = mandate or ResearchMandate(
        objective="find target", autonomy="manual",
    )
    begin_gate_context(state, gate, round_number=1, stage="exploration")
    bind_gate_mandate(state, gate)
    question = EscalationQuestion(
        text="What should happen next?",
        options=[
            EscalationOption(
                label="A",
                action={
                    "action": "select",
                    "selections": [{"direction": "A", "notes": ""}],
                    "decision_outcome": "selected",
                },
            ),
            EscalationOption(
                label="Wait",
                action={"action": "let_pi_decide"},
            ),
        ],
        recommended=0,
    )
    row = EscalationRequest(
        gate=gate,
        gate_instance_id=gate_context(state, gate)["instance_id"],
        round_number=1,
        stage="exploration",
        question=question,
        category=category,
        mode="manual",
        mandate_version=state.research_mandate.version,
        mandate_snapshot=state.research_mandate.model_copy(deep=True),
    )
    enqueue_escalation(state, row)
    mark_gate_protocol_ready(
        state, gate, ready=True, escalation_id=row.id,
        question_revision=row.question_revision,
        instance_id=row.gate_instance_id,
    )
    return state, row


def _patch_answer_route(monkeypatch, state, workflow, save=None):
    async def owner(*args, **kwargs):
        return state

    async def fake_save(session_id, saved_state, **kwargs):
        if save is not None:
            return await save(session_id, saved_state, **kwargs)
        return True

    async def received(saved_state):
        saved_state.status = TaskStatus.RUNNING
        await saved_state.increment_version()

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {"s": workflow})
    monkeypatch.setattr(interaction, "async_save_session", fake_save)
    monkeypatch.setattr(interaction, "mark_gate_action_received", received)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())


def _identity(row):
    """Native four-gate answers must name their origin and displayed instance."""
    return {
        "origin": "user",
        "expected_gate_instance_id": row.gate_instance_id,
    }


@pytest.mark.asyncio
async def test_mandate_route_versions_and_preserves_objective_id(monkeypatch):
    state = AnalysisState(
        user_id="owner", plan_format="text", initial_instruction="initial",
    )
    state.research_mandate.objective_id = "stable-objective"

    async def reader(*args, **kwargs):
        return state

    async def owner(*args, **kwargs):
        return state

    saves = []

    async def save(session_id, saved_state, **kwargs):
        saves.append(saved_state.research_mandate.version)
        return True

    monkeypatch.setattr(session_config, "require_session_read_ownership", reader)
    monkeypatch.setattr(session_config, "require_session_ownership", owner)
    monkeypatch.setattr(session_config, "async_save_session", save)
    monkeypatch.setattr(session_config, "update_session_cache", AsyncMock())

    body = MandateUpdateRequest(
        objective="new objective",
        constraints=["stay bounded"],
        red_lines=[{"id": "r1", "text": "do not merge batches"}],
        reserved_decisions=["direction"],
        autonomy="tiered",
        soft_escalation_timeout_seconds=5,
    )
    first = await session_config.update_research_mandate("s", _request(), body)
    second = await session_config.update_research_mandate("s", _request(), body)
    assert first.success and second.success
    mandate = state.research_mandate
    assert mandate.version == 3
    assert mandate.objective_id == "stable-objective"
    assert mandate.objective == "new objective"
    assert mandate.autonomy == "tiered"
    assert mandate.red_lines[0].id == "r1"
    assert saves == [2, 3]

    with pytest.raises(HTTPException) as duplicate:
        await session_config.update_research_mandate(
            "s", _request(),
            MandateUpdateRequest(
                objective="x",
                red_lines=[
                    {"id": "r1", "text": "one"},
                    {"id": "r1", "text": "two"},
                ],
            ),
        )
    assert duplicate.value.status_code == 400
    assert state.research_mandate.version == 3


@pytest.mark.asyncio
async def test_mandate_route_rejects_unimplemented_reserved_gate(monkeypatch):
    state = AnalysisState(user_id="owner", plan_format="text", initial_instruction="x")

    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(session_config, "require_session_ownership", owner)
    monkeypatch.setattr(session_config, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(session_config, "update_session_cache", AsyncMock())
    # The guard still rejects a gate outside the implemented set.  Phase 2
    # implements plan_revision, so remove it from this test's allowlist.
    monkeypatch.setattr(
        session_config, "_MANDATE_GATES",
        ("plan_review", "annotation", "direction", "round_acceptance",
         "integration"),
    )
    with pytest.raises(HTTPException) as error:
        await session_config.update_research_mandate(
            "s", _request(),
            MandateUpdateRequest(
                objective="x", reserved_decisions=["plan_revision"],
            ),
        )
    assert error.value.status_code == 400
    assert state.research_mandate.autonomy == "legacy"


@pytest.mark.asyncio
async def test_structured_answer_applies_once_and_rejects_conflict(monkeypatch):
    state, row = _state()
    workflow = MagicMock()
    saves = []

    async def save(session_id, saved_state, **kwargs):
        saves.append(saved_state.gate_decision_records[-1].id)
        return True

    _patch_answer_route(monkeypatch, state, workflow, save)
    body = EscalationAnswerRequest(
        **_identity(row),
        action={
            "action": "select",
            "selections": [{"direction": "A", "notes": ""}],
            "decision_outcome": "selected",
        },
    )
    first = await interaction.answer_escalation("s", row.id, _request(), body)
    assert first.success is True
    assert row.status == "answered"
    assert row.resolution_phase == "applied"
    assert row.answer_digest
    assert row.decision_id
    assert state.gate_decision_records[0].actor == "user"
    assert state.gate_decision_records[0].escalation_id == row.id
    workflow.signal_continue.assert_called_once()
    assert len(saves) == 1

    second = await interaction.answer_escalation("s", row.id, _request(), body)
    assert second.success is True
    assert len(state.gate_decision_records) == 1
    assert len(saves) == 1
    workflow.signal_continue.assert_called_once()

    with pytest.raises(HTTPException) as conflict:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                **_identity(row),
                action={
                    "action": "select",
                    "selections": [{"direction": "B", "notes": ""}],
                },
            ),
        )
    assert conflict.value.status_code == 409
    assert len(state.gate_decision_records) == 1
    assert len(saves) == 1


@pytest.mark.asyncio
async def test_authority_question_rejects_delegation(monkeypatch):
    state, row = _state(category="authority")
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                **_identity(row),
                action={"action": "let_pi_decide"},
            ),
        )
    assert error.value.status_code == 409
    assert row.status == "open"
    assert state.gate_decision_records == []
    workflow.signal_continue.assert_not_called()


@pytest.mark.asyncio
async def test_save_failure_rolls_back_every_answer_mutation(monkeypatch):
    state, row = _state()
    workflow = MagicMock()
    original_version = state.state_version

    async def fail(*args, **kwargs):
        raise OSError("disk full")

    _patch_answer_route(monkeypatch, state, workflow, fail)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                **_identity(row),
                action={
                    "action": "select",
                    "selections": [{"direction": "A", "notes": ""}],
                },
            ),
        )
    assert error.value.status_code == 503
    assert state.status == TaskStatus.WAITING_INPUT
    assert state.state_version == original_version
    assert state.gate_decision_records == []
    assert state.escalations[0].status == "open"
    assert state.escalations[0].answer is None
    assert state.escalations[0].resolution_phase is None
    assert state.directions_queue == []
    workflow.signal_continue.assert_not_called()


@pytest.mark.asyncio
async def test_post_save_failure_keeps_the_durable_answer(monkeypatch):
    """A later await must not roll back an answer that is already on disk."""
    state, row = _state()
    workflow = MagicMock()
    saves = []

    async def save(session_id, saved_state, **kwargs):
        saves.append(saved_state.state_version)
        return True

    def fail_after_save(*args, **kwargs):
        raise RuntimeError("post-save signal failed")

    _patch_answer_route(monkeypatch, state, workflow, save)
    monkeypatch.setattr(interaction, "_signal_gate_answer", fail_after_save)
    with pytest.raises(RuntimeError):
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                **_identity(row),
                action={
                    "action": "select",
                    "selections": [{"direction": "A", "notes": ""}],
                },
            ),
        )
    assert len(saves) == 1
    assert row.status == "answered"
    assert row.resolution_phase == "applied"
    assert state.gate_decision_records[0].actor == "user"
    assert state.escalations[0].status == "answered"
    workflow.signal_continue.assert_not_called()


@pytest.mark.asyncio
async def test_free_text_answer_uses_model_then_applies_once(monkeypatch):
    state, row = _state()
    workflow = MagicMock()
    workflow.pi_agent = SimpleNamespace(
        interpret_escalation_answer=AsyncMock(return_value={"option_index": 0}),
    )
    _patch_answer_route(monkeypatch, state, workflow)

    response = await interaction.answer_escalation(
        "s", row.id, _request(), EscalationAnswerRequest(**_identity(row), text="choose A"),
    )
    assert response.success is True
    workflow.pi_agent.interpret_escalation_answer.assert_awaited_once()
    assert row.status == "answered"
    assert row.answer["text"] == "choose A"
    assert row.answer["interpreted_by"] == "co_pi"
    assert row.last_free_text_digest
    assert state.gate_decision_records[0].action["selections"][0]["direction"] == "A"


@pytest.mark.asyncio
async def test_free_text_followup_is_returned_without_applying(monkeypatch):
    state, row = _state()
    workflow = MagicMock()
    workflow.pi_agent = SimpleNamespace(
        interpret_escalation_answer=AsyncMock(
            return_value={"followup_question": "Which direction?"},
        ),
    )
    _patch_answer_route(monkeypatch, state, workflow)

    response = await interaction.answer_escalation(
        "s", row.id, _request(), EscalationAnswerRequest(**_identity(row), text="that one"),
    )
    assert response["data"]["status"] == "needs_followup"
    assert response["data"]["followup_question"] == "Which direction?"
    assert row.status == "open"
    assert row.free_text_followup_count == 1
    assert row.followup_question == "Which direction?"
    assert state.gate_decision_records == []
    workflow.signal_continue.assert_not_called()

    workflow.pi_agent.interpret_escalation_answer.return_value = {"option_index": 1}
    applied = await interaction.answer_escalation(
        "s", row.id, _request(), EscalationAnswerRequest(**_identity(row), text="the recommended one"),
    )
    assert applied.success is True
    assert row.status == "answered"


@pytest.mark.asyncio
async def test_free_text_followup_save_failure_restores_before_mutation(monkeypatch):
    state, row = _state()
    workflow = MagicMock()
    workflow.pi_agent = SimpleNamespace(
        interpret_escalation_answer=AsyncMock(
            return_value={"followup_question": "Which direction?"},
        ),
    )

    async def fail(*args, **kwargs):
        raise OSError("disk full")

    _patch_answer_route(monkeypatch, state, workflow, fail)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(**_identity(row), text="that one"),
        )
    assert error.value.status_code == 503
    assert row.free_text_followup_count == 0
    assert row.followup_question is None
    assert row.last_free_text_digest is None
    assert row.status == "open"
    restored = state.escalations[0]
    assert restored is row
    assert restored.free_text_followup_count == 0


@pytest.mark.asyncio
async def test_late_free_text_interpretation_cannot_overwrite_followup(monkeypatch):
    state, row = _state()

    async def interpret(*args, **kwargs):
        row.question_revision += 1
        row.last_free_text_digest = "concurrent"
        return {"option_index": 0}

    workflow = MagicMock()
    workflow.pi_agent = SimpleNamespace(
        interpret_escalation_answer=AsyncMock(side_effect=interpret),
    )
    _patch_answer_route(monkeypatch, state, workflow)
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(**_identity(row), text="choose A"),
        )
    assert error.value.status_code == 409
    assert row.status == "open"
    assert state.gate_decision_records == []


@pytest.mark.asyncio
async def test_human_input_digest_covers_text_and_survives_gate_advance(monkeypatch):
    state, row = _state(gate="round_acceptance")
    workflow = MagicMock()
    saves = []

    async def save(session_id, saved_state, **kwargs):
        saves.append(saved_state.state_version)
        return True

    _patch_answer_route(monkeypatch, state, workflow, save)
    fields = {
        "pending_human_input": "do more",
        "pending_uploaded_files": [],
        "human_input_requested": False,
    }
    first = await interaction._answer_escalation_locked(
        "s", state, row,
        action={"action": "continue", "has_input": True},
        pending_input_fields=dict(fields),
    )
    assert first.success is True
    assert len(saves) == 1

    retry = await interaction._answer_escalation_locked(
        "s", state, row,
        action={"action": "continue", "has_input": True},
        pending_input_fields=dict(fields),
    )
    assert retry.success is True
    assert len(saves) == 1
    with pytest.raises(HTTPException) as conflict:
        await interaction._answer_escalation_locked(
            "s", state, row,
            action={"action": "continue", "has_input": True},
            pending_input_fields={
                **fields, "pending_human_input": "different input",
            },
        )
    assert conflict.value.status_code == 409
    assert len(saves) == 1

    begin_gate_context(
        state, "round_acceptance", round_number=2, stage="innovation",
    )
    state.status = TaskStatus.WAITING_INPUT
    old = await interaction._answer_escalation_locked(
        "s", state, row,
        action={"action": "continue", "has_input": True},
        pending_input_fields=dict(fields),
    )
    assert old.success is True
    workflow.signal_continue.assert_called_once()
    assert len(saves) == 1


@pytest.mark.asyncio
async def test_mandate_save_failure_rolls_back_version_and_cache(monkeypatch):
    state = AnalysisState(user_id="owner", plan_format="text", initial_instruction="initial")
    original = state.research_mandate

    async def owner(*args, **kwargs):
        return state

    async def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(session_config, "require_session_ownership", owner)
    monkeypatch.setattr(session_config, "async_save_session", fail)
    cache = AsyncMock()
    monkeypatch.setattr(session_config, "update_session_cache", cache)
    with pytest.raises(HTTPException) as error:
        await session_config.update_research_mandate(
            "s", _request(),
            MandateUpdateRequest(
                objective="new", autonomy="tiered",
                reserved_decisions=["direction"],
            ),
        )
    assert error.value.status_code == 503
    assert state.research_mandate is original
    assert state.research_mandate.version == 1
    assert state.research_mandate.objective == "initial"
    assert state.research_mandate.autonomy == "legacy"
    assert cache.await_count >= 2


@pytest.mark.asyncio
async def test_invalid_or_conflicting_interpretation_gets_one_followup(monkeypatch):
    state, row = _state()
    workflow = MagicMock()
    workflow.pi_agent = SimpleNamespace(
        interpret_escalation_answer=AsyncMock(side_effect=[
            {"action": {"action": "bogus"}},
            {"option_index": 99},
        ]),
    )
    _patch_answer_route(monkeypatch, state, workflow)
    first = await interaction.answer_escalation(
        "s", row.id, _request(), EscalationAnswerRequest(**_identity(row), text="bad"),
    )
    assert first["data"]["status"] == "needs_followup"
    assert row.status == "open"
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(), EscalationAnswerRequest(**_identity(row), text="still bad"),
        )
    assert error.value.status_code == 422
    assert row.status == "open"
    assert state.gate_decision_records == []

    state, row = _state()
    workflow.pi_agent.interpret_escalation_answer = AsyncMock(
        return_value={
            "option_index": 0,
            "followup_question": "both?",
        },
    )
    _patch_answer_route(monkeypatch, state, workflow)
    conflict = await interaction.answer_escalation(
        "s", row.id, _request(), EscalationAnswerRequest(**_identity(row), text="both"),
    )
    assert conflict["data"]["status"] == "needs_followup"
    assert row.status == "open"


@pytest.mark.asyncio
async def test_cold_free_text_closes_owned_client(monkeypatch):
    state, row = _state()
    client = SimpleNamespace(close=AsyncMock())
    agent = SimpleNamespace(
        interpret_escalation_answer=AsyncMock(return_value={"option_index": 0}),
    )

    async def owner(*args, **kwargs):
        return state

    async def cold(*args, **kwargs):
        return agent, client

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "_cold_pi_agent", cold)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", AsyncMock())
    response = await interaction.answer_escalation(
        "s", row.id, _request(), EscalationAnswerRequest(**_identity(row), text="choose A"),
    )
    assert response.success is True
    client.close.assert_awaited_once()
    assert row.status == "answered"


@pytest.mark.asyncio
async def test_nonlegacy_direct_gate_routes_are_409_before_publication(
    monkeypatch,
):
    direction_state, _ = _state(gate="direction")
    direction_state.escalations = []

    async def owner(*args, **kwargs):
        return direction_state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    before = direction_state.model_dump(mode="json")
    with pytest.raises(HTTPException) as error:
        await interaction._choose_direction_locked(
            "s", "owner",
            DirectionChoice(directions=[{"direction": "A", "notes": ""}]),
        )
    assert error.value.status_code == 409
    assert direction_state.model_dump(mode="json") == before

    plan_state = AnalysisState(
        user_id="owner", plan_format="text",
        status=TaskStatus.WAITING_PLAN_REVIEW,
        research_mandate=ResearchMandate(objective="x", autonomy="tiered"),
    )
    begin_gate_context(plan_state, "plan_review", round_number=0)
    bind_gate_mandate(plan_state, "plan_review")

    async def plan_owner(*args, **kwargs):
        return plan_state

    monkeypatch.setattr(interaction, "require_session_ownership", plan_owner)
    plan_before = plan_state.model_dump(mode="json")
    with pytest.raises(HTTPException) as plan_error:
        await interaction.submit_plan_review(
            "s", _request(), PlanReviewRequest(action="approve"),
        )
    assert plan_error.value.status_code == 409
    assert plan_state.model_dump(mode="json") == plan_before


@pytest.mark.asyncio
async def test_human_input_nonlegacy_requires_matching_open_round_row(
    monkeypatch,
):
    state = AnalysisState(
        user_id="owner", plan_format="text", current_round=1,
        status=TaskStatus.WAITING_INPUT,
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    begin_gate_context(
        state, "round_acceptance", round_number=1, stage="round",
    )
    bind_gate_mandate(state, "round_acceptance")

    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    body = SimpleNamespace(
        message="do more", uploaded_files=[], target_agent="bioinformatics",
        clear_queue=False,
    )
    with pytest.raises(HTTPException) as error:
        await interaction.send_human_input("s", _request(), body)
    assert error.value.status_code == 409
    assert state.gate_decision_records == []


@pytest.mark.asyncio
async def test_wall_clock_exhausted_supplementary_answer_returns_409(monkeypatch):
    # The one-minute policy must exist before the gate freezes it; editing the
    # live mandate afterwards could not (and must not) change that decision.
    state, row = _state(mandate=ResearchMandate(
        objective="find target",
        autonomy="manual",
        budget={"max_wall_clock_minutes": 1},
    ))
    row.question.options.append(
        EscalationOption(
            label="More",
            action={"action": "supplementary", "request_text": "profile X"},
        )
    )
    workflow = MagicMock()
    _patch_answer_route(monkeypatch, state, workflow)
    state.budget_usage = RunBudgetUsage(
        accumulated_active_seconds=120,
        active_since=datetime.now(timezone.utc),
    )
    with pytest.raises(HTTPException) as error:
        await interaction.answer_escalation(
            "s", row.id, _request(),
            EscalationAnswerRequest(
                **_identity(row),
                action={"action": "supplementary", "request_text": "profile X"},
            ),
        )
    assert error.value.status_code == 409
    assert error.value.detail["code"] == "wall_clock_budget_exhausted"
    assert error.value.detail["return_to_gate"] is True
    assert state.round_loop.supplementary_charges == []
    assert row.status == "open"
