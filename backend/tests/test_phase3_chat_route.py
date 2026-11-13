"""Phase 3 chat answers through the real authorized escalation route."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.models.schemas import (
    AnalysisPhase, AnalysisState, EscalationOption, EscalationQuestion,
    EscalationRequest, ResearchMandate, TaskStatus,
)
from backend.routes import interaction
from backend.routes.chat_parts import endpoint_flow, endpoints
from backend.services.escalations import enqueue_escalation
from backend.services.gate_decisions import (
    begin_gate_context, bind_gate_mandate, gate_context,
    mark_gate_protocol_ready,
)


def _request(user_id="owner"):
    return SimpleNamespace(state=SimpleNamespace(user_id=user_id))


def _state_and_row():
    state = AnalysisState(
        user_id="owner", plan_format="text", current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
        research_mandate=ResearchMandate(
            objective="find target", autonomy="manual",
        ),
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    row = EscalationRequest(
        gate="direction",
        gate_instance_id=gate_context(state, "direction")["instance_id"],
        round_number=1, stage="exploration",
        question=EscalationQuestion(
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
                    label="Wait", action={"action": "let_pi_decide"},
                ),
            ],
            recommended=0,
        ),
        category="judgement", mode="manual",
        mandate_version=state.research_mandate.version,
        mandate_snapshot=state.research_mandate.model_copy(deep=True),
    )
    enqueue_escalation(state, row)
    mark_gate_protocol_ready(
        state, "direction", ready=True, escalation_id=row.id,
        question_revision=row.question_revision,
        instance_id=row.gate_instance_id,
    )
    return state, row


def _patch_real_route(monkeypatch, state, workflow):
    async def owner(*args, **kwargs):
        return state

    async def save(session_id, saved_state, **kwargs):
        return True

    async def received(saved_state):
        saved_state.status = TaskStatus.RUNNING
        await saved_state.increment_version()

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {"s": workflow})
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "mark_gate_action_received", received)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr("backend.utils.auth.require_session_ownership", owner)
    monkeypatch.setattr(
        "backend.services.session_store.async_save_session", save,
    )
    monkeypatch.setattr(endpoints, "require_session_ownership", owner)
    monkeypatch.setattr(endpoints, "async_save_session", save)


@pytest.mark.asyncio
async def test_chat_pure_text_uses_real_answer_route_and_idempotent_echo(monkeypatch):
    state, row = _state_and_row()
    workflow = MagicMock()
    workflow.pi_agent.interpret_escalation_answer = AsyncMock(return_value={
        "action": {
            "action": "select",
            "selections": [{"direction": "A", "notes": ""}],
            "decision_outcome": "selected",
        },
    })
    _patch_real_route(monkeypatch, state, workflow)
    request = _request()
    first = await endpoint_flow._preflight_chat_escalation(
        request=request, session_id="s", user_id="owner",
        message="Choose A", user_message_id="m1",
        target_agents="[]", files_present=False, followup_id="",
    )
    assert first["answer_status"] in {"applied", "answered"}
    assert row.status == "answered"
    assert row.answer_digest
    assert state.gate_decision_records
    user = next(item for item in state.chat_messages if item["id"] == "m1")
    assert user["escalation_id"] == row.id
    assert first["id"] == "escalation-answer-m1"

    calls_after_first = workflow.pi_agent.interpret_escalation_answer.await_count
    second = await endpoint_flow._preflight_chat_escalation(
        request=request, session_id="s", user_id="owner",
        message="Choose A", user_message_id="m1",
        target_agents="[]", files_present=False, followup_id="",
    )
    assert second["id"] == first["id"]
    assert workflow.pi_agent.interpret_escalation_answer.await_count == calls_after_first
    assert len([
        item for item in state.chat_messages
        if item["id"] == "m1"
    ]) == 1

    # A revised question cannot be answered by the old captured target.
    row.question_revision += 1
    row.status = "answered"
    with pytest.raises(HTTPException) as changed:
        await endpoint_flow._preflight_chat_escalation(
            request=request, session_id="s", user_id="owner",
            message="Choose A", user_message_id="m1",
            target_agents="[]", files_present=False, followup_id="",
        )
    assert changed.value.status_code == 409


@pytest.mark.asyncio
async def test_chat_target_intent_is_notice_only_and_idempotent(monkeypatch):
    state, row = _state_and_row()
    workflow = MagicMock()
    workflow.pi_agent.interpret_escalation_answer = AsyncMock()
    _patch_real_route(monkeypatch, state, workflow)

    async def config_for_user(user_id):
        return SimpleNamespace()

    monkeypatch.setattr(endpoints, "resolve_config_for_user", config_for_user)
    request = _request()
    first = await endpoints.chat_with_pi(
        request, "s", message="", target_agents='["bioinformatics"]',
        message_id="11111111-1111-4111-8111-111111111111", files=[],
    )
    assert first["answer_status"] == "notice_only"
    assert first["content"].startswith("The pending decision is still open")
    assert workflow.pi_agent.interpret_escalation_answer.await_count == 0
    internal_id = first["reply_to"]
    users = [
        item for item in state.chat_messages
        if item.get("id") == internal_id
    ]
    assert len(users) == 1
    assert users[0]["escalation_id"] == row.id
    assert users[0]["files"] == []

    second = await endpoints.chat_with_pi(
        request, "s", message="", target_agents='["bioinformatics"]',
        message_id="11111111-1111-4111-8111-111111111111", files=[],
    )
    assert second["id"] == first["id"]
    assert len([
        item for item in state.chat_messages
        if item.get("id") == internal_id
    ]) == 1


@pytest.mark.asyncio
async def test_attachment_notice_preserves_real_upload_without_interpretation(monkeypatch, tmp_path):
    from backend.tests.test_chat_upload_delegation_transactions import ChunkUpload

    state, row = _state_and_row()
    workflow = MagicMock()
    workflow.pi_agent.interpret_escalation_answer = AsyncMock()
    _patch_real_route(monkeypatch, state, workflow)
    monkeypatch.setattr(endpoints, "resolve_config_for_user", AsyncMock(return_value=SimpleNamespace()))
    monkeypatch.setattr(endpoints, "get_session_uploads", lambda _: tmp_path / "uploads")
    monkeypatch.setattr(endpoints, "assert_generation_writable", lambda *args: None)
    monkeypatch.setattr(endpoints, "_async_save_session_under_lifecycle", AsyncMock(return_value=True))
    result = await endpoints.chat_with_pi(
        _request(), "s", message="", target_agents="[]",
        message_id="22222222-2222-4222-8222-222222222222",
        files=[ChunkUpload("notes.txt", [b"retained attachment"])],
    )
    assert result["answer_status"] == "notice_only"
    assert row.status == "open"
    workflow.pi_agent.interpret_escalation_answer.assert_not_awaited()
    user = next(item for item in state.chat_messages if item["id"] == result["reply_to"])
    assert len(user["files"]) == 1
    from pathlib import Path
    assert Path(user["files"][0]["path"]).read_bytes() == b"retained attachment"
    # Untargeted text attachments remain chat files, not analysis datasets.
    assert state.data_files == []


@pytest.mark.asyncio
async def test_real_chat_answer_retry_after_lost_echo_and_reload(monkeypatch):
    state, row = _state_and_row()
    workflow = MagicMock()
    workflow.pi_agent.interpret_escalation_answer = AsyncMock(return_value={
        "action": {"action": "select", "selections": [{"direction": "A", "notes": ""}],
                   "decision_outcome": "selected"},
    })
    _patch_real_route(monkeypatch, state, workflow)
    monkeypatch.setattr(endpoints, "resolve_config_for_user", AsyncMock(return_value=SimpleNamespace()))
    kwargs = dict(message="Choose A", target_agents="[]",
                  message_id="33333333-3333-4333-8333-333333333333", files=[])
    first = await endpoints.chat_with_pi(_request(), "s", **kwargs)
    assert row.status == "answered"
    # Model a crash after the durable decision but before the assistant echo.
    state.chat_messages = [item for item in state.chat_messages if item["id"] != first["id"]]
    restored = AnalysisState.model_validate_json(state.model_dump_json())
    _patch_real_route(monkeypatch, restored, workflow)
    second = await endpoints.chat_with_pi(_request(), "s", **kwargs)
    assert second["id"] == first["id"]
    assert workflow.pi_agent.interpret_escalation_answer.await_count == 1
    assert len([item for item in restored.chat_messages if item["id"] == first["reply_to"]]) == 1


@pytest.mark.asyncio
async def test_stop_replacing_session_during_real_chat_interpretation_wins(monkeypatch):
    state, row = _state_and_row()
    workflow = MagicMock()
    replacement = None

    async def interpret(*args, **kwargs):
        nonlocal replacement
        replacement = AnalysisState.model_validate_json(state.model_dump_json())
        replacement.status = TaskStatus.STOPPED
        replacement.escalations[0].status = "withdrawn"
        _patch_real_route(monkeypatch, replacement, workflow)
        return {"action": {"action": "select", "selections": [{"direction": "A", "notes": ""}],
                           "decision_outcome": "selected"}}

    workflow.pi_agent.interpret_escalation_answer = AsyncMock(side_effect=interpret)
    _patch_real_route(monkeypatch, state, workflow)
    monkeypatch.setattr(endpoints, "resolve_config_for_user", AsyncMock(return_value=SimpleNamespace()))
    with pytest.raises(HTTPException) as stopped:
        await endpoints.chat_with_pi(
            _request(), "s", message="Choose A", target_agents="[]", files=[],
            message_id="44444444-4444-4444-8444-444444444444",
        )
    assert stopped.value.status_code == 409
    assert replacement.status == TaskStatus.STOPPED
    assert replacement.escalations[0].status == "withdrawn"
    assert replacement.gate_decision_records == []
    assert not any(item.get("role") == "assistant" for item in replacement.chat_messages)
