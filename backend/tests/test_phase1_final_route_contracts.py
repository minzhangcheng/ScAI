"""Final Phase 1 route contracts: atomic human input, policy, cleanup, stop."""
import asyncio
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import HumanInputRequest
from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    EscalationOption,
    EscalationQuestion,
    EscalationRequest,
    ResearchMandate,
    TaskStatus,
)
from backend.routes import interaction
from backend.services.escalations import (
    build_safe_escalation,
    enqueue_escalation,
    open_escalation,
    withdraw_escalations,
)
from backend.services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    gate_context,
    mark_gate_protocol_ready,
    publish_gate_presentation,
)


def _round_state(*, autonomy="manual"):
    state = AnalysisState(
        user_id="owner", plan_format="text", current_round=2, max_rounds=3,
        status=TaskStatus.WAITING_INPUT,
        analysis_phase=AnalysisPhase.INNOVATION,
        research_mandate=ResearchMandate(
            objective="x", autonomy=autonomy,
        ),
    )
    begin_gate_context(
        state, "round_acceptance", round_number=2, stage="innovation",
    )
    bind_gate_mandate(state, "round_acceptance")
    row = build_safe_escalation(
        state, "round_acceptance", reason="round",
        mandate=state.research_mandate,
        context=gate_context(state, "round_acceptance"),
    )
    enqueue_escalation(state, row)
    mark_gate_protocol_ready(
        state, "round_acceptance", ready=True, escalation_id=row.id,
        question_revision=row.question_revision,
        instance_id=row.gate_instance_id,
    )
    state.directions_queue = [{"direction": "keep", "notes": ""}]
    return state, row


def _patch_route(monkeypatch, state, workflow, save):
    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {"s": workflow})
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())


@pytest.mark.asyncio
async def test_human_input_route_commits_history_with_answer_or_rolls_back(monkeypatch):
    state, row = _round_state()
    context = publish_gate_presentation(state, "round_acceptance", wait_seconds=-1)
    mark_gate_protocol_ready(state, "round_acceptance", ready=True, escalation_id=row.id,
                             question_revision=row.question_revision, instance_id=row.gate_instance_id)
    body = HumanInputRequest(message="hello", clear_queue=True, origin="user",
                             gate_instance_id=row.gate_instance_id,
                             presentation_revision=context["presentation_revision"],
                             hard_wait_confirmed=True, client_request_id="atomic-user-input")
    workflow = MagicMock()
    saved_states = []

    async def fail(*args, **kwargs):
        raise OSError("disk full")

    _patch_route(monkeypatch, state, workflow, fail)
    with pytest.raises(HTTPException) as error:
        await interaction.send_human_input(
            "s", SimpleNamespace(state=SimpleNamespace(user_id="owner")),
            body,
        )
    assert error.value.status_code == 503
    assert state.human_messages == []
    assert state.pending_human_input is None
    assert state.directions_queue == [{"direction": "keep", "notes": ""}]
    assert row.status == "open"
    assert state.gate_decision_records == []
    workflow.signal_continue.assert_not_called()

    async def save(session_id, saved_state, **kwargs):
        saved_states.append(saved_state.model_copy(deep=True))
        return True

    _patch_route(monkeypatch, state, workflow, save)
    response = await interaction.send_human_input(
        "s", SimpleNamespace(state=SimpleNamespace(user_id="owner")),
        body,
    )
    assert response.success is True
    assert len(state.human_messages) == 1
    assert state.pending_human_input == "hello"
    assert state.directions_queue == []
    assert row.status == "answered"
    assert len(saved_states) == 1
    assert saved_states[0].human_messages[0]["message"] == "hello"
    workflow.signal_continue.assert_called_once()
    notifications = [
        call.args[1] for call in interaction.send_analysis_json.await_args_list
        if call.args[1].get("type") == "human_input_received"
    ]
    assert len(notifications) == 1
    assert notifications[0]["content"]["message"] == "hello"

    retry = await interaction.send_human_input(
        "s", SimpleNamespace(state=SimpleNamespace(user_id="owner")),
        body,
    )
    assert retry.success is True
    assert len(state.human_messages) == 1
    assert len(saved_states) == 1
    workflow.signal_continue.assert_called_once()
    assert len([
        call for call in interaction.send_analysis_json.await_args_list
        if call.args[1].get("type") == "human_input_received"
    ]) == 1


@pytest.mark.asyncio
async def test_rejected_gate_probe_does_not_capture_or_change_policy(monkeypatch):
    state = AnalysisState(
        user_id="owner", plan_format="text", current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    before = dict(gate_context(state, "direction"))

    async def owner(*args, **kwargs):
        return state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    with pytest.raises(HTTPException) as error:
        await interaction._choose_direction_locked(
            "s", "owner",
            SimpleNamespace(
                directions=[{"direction": "A", "notes": ""}],
                direction="", let_pi_decide=False,
            ),
        )
    assert error.value.status_code == 409
    assert gate_context(state, "direction") == before
    assert "mandate_snapshot" not in gate_context(state, "direction")


@pytest.mark.asyncio
async def test_missing_captured_policy_disables_delegation(monkeypatch):
    state = AnalysisState(
        user_id="owner", plan_format="text", current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT,
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    row = build_safe_escalation(
        state, "direction", reason="missing policy",
        mandate=ResearchMandate(objective="x", autonomy="manual"),
        context=gate_context(state, "direction"),
    )
    state.escalations.append(row)
    mark_gate_protocol_ready(
        state, "direction", ready=True, escalation_id=row.id,
        question_revision=row.question_revision,
        instance_id=row.gate_instance_id,
    )
    workflow = MagicMock()
    _patch_route(monkeypatch, state, workflow, AsyncMock(return_value=True))
    with pytest.raises(HTTPException) as error:
        await interaction._answer_escalation_locked(
            "s", state, row,
            action={"action": "let_pi_decide"},
        )
    assert error.value.status_code == 409
    assert row.status == "open"
    assert state.gate_decision_records == []
    assert state.human_messages == []


@pytest.mark.asyncio
async def test_cold_interpret_route_cleans_provider_and_client(monkeypatch):
    from backend.models.api_requests import EscalationAnswerRequest
    state, row = _round_state()
    client = SimpleNamespace(close=AsyncMock())
    provider = SimpleNamespace(cleanup=AsyncMock())
    agent = SimpleNamespace(
        _provider=provider,
        interpret_escalation_answer=AsyncMock(return_value={"option_index": 0}),
    )

    async def cold(*args, **kwargs):
        return agent, client

    _patch_route(monkeypatch, state, MagicMock(), AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "_cold_pi_agent", cold)
    monkeypatch.setattr(
        interaction, "close_analysis_websocket", AsyncMock(),
    )
    response = await interaction.answer_escalation(
        "s", row.id,
        SimpleNamespace(state=SimpleNamespace(user_id="owner")),
        EscalationAnswerRequest(
            text="continue",
            origin="user",
            expected_gate_instance_id=row.gate_instance_id,
        ),
    )
    assert response.success is True
    provider.cleanup.assert_awaited_once()
    client.close.assert_awaited_once()
    assert row.status == "answered"


@pytest.mark.asyncio
async def test_cold_factory_cleans_owned_provider_and_client(monkeypatch):
    import backend.agents.pi_agent as pi_module
    import backend.utils.agent_llm as agent_llm
    import backend.utils.config_resolver as config_resolver
    import backend.utils.settings_provider as settings_module

    client = SimpleNamespace(close=AsyncMock())
    provider = SimpleNamespace(cleanup=AsyncMock())
    agent = SimpleNamespace(
        _provider=provider,
        set_session=MagicMock(),
    )

    monkeypatch.setattr(
        config_resolver, "resolve_config_for_user",
        AsyncMock(return_value=SimpleNamespace()),
    )
    monkeypatch.setattr(
        agent_llm, "get_agent_llm_client", MagicMock(return_value=client),
    )
    monkeypatch.setattr(
        settings_module, "AgentSettingsProvider",
        MagicMock(return_value=provider),
    )
    monkeypatch.setattr(pi_module, "PIAgent", MagicMock(return_value=agent))
    got_agent, got_client = await interaction._cold_pi_agent(
        SimpleNamespace(), "s", "owner",
    )
    assert got_agent is agent and got_client is client
    assert not provider.cleanup.await_count
    await provider.cleanup()
    await client.close()
    provider.cleanup.assert_awaited_once()
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_cold_factory_cleans_client_when_provider_construction_fails(
    monkeypatch,
):
    import backend.utils.agent_llm as agent_llm
    import backend.utils.config_resolver as config_resolver
    import backend.utils.settings_provider as settings_module

    client = SimpleNamespace(close=AsyncMock())

    monkeypatch.setattr(
        config_resolver, "resolve_config_for_user",
        AsyncMock(return_value=SimpleNamespace()),
    )
    monkeypatch.setattr(
        agent_llm, "get_agent_llm_client", MagicMock(return_value=client),
    )

    def fail_provider(*args, **kwargs):
        raise RuntimeError("provider failed")

    monkeypatch.setattr(
        settings_module, "AgentSettingsProvider", fail_provider,
    )
    with pytest.raises(RuntimeError):
        await interaction._cold_pi_agent(
            SimpleNamespace(), "s", "owner",
        )
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_cold_factory_cleans_provider_if_agent_construction_fails(
    monkeypatch,
):
    import backend.agents.pi_agent as pi_module
    import backend.utils.agent_llm as agent_llm
    import backend.utils.config_resolver as config_resolver
    import backend.utils.settings_provider as settings_module

    client = SimpleNamespace(close=AsyncMock())
    provider = SimpleNamespace(cleanup=AsyncMock())
    monkeypatch.setattr(
        config_resolver, "resolve_config_for_user",
        AsyncMock(return_value=SimpleNamespace()),
    )
    monkeypatch.setattr(
        agent_llm, "get_agent_llm_client", MagicMock(return_value=client),
    )
    monkeypatch.setattr(
        settings_module, "AgentSettingsProvider",
        MagicMock(return_value=provider),
    )
    monkeypatch.setattr(
        pi_module, "PIAgent",
        MagicMock(side_effect=RuntimeError("agent failed")),
    )
    with pytest.raises(RuntimeError):
        await interaction._cold_pi_agent(SimpleNamespace(), "s", "owner")
    provider.cleanup.assert_awaited_once()
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_stop_then_rebuild_does_not_restore_cancelled_supplement(
    monkeypatch,
):
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume
    from backend.workflow import SingleCellAnalysisWorkflow
    from backend.workflow.core_parts import initialization

    run_resume.bind_facade(lifecycle)
    state, row = _round_state()
    state.status = TaskStatus.PAUSED
    state.sandbox_state = {
        "supplementary_requests_v1": {
            "supp-cancel": {
                "request_id": "supp-cancel",
                "status": "queued",
                "target": "round",
                "round_number": 2,
                "request_text": "pending",
                "created_at": "2026-11-12T00:00:00Z",
            },
        },
    }
    bindings = SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state),
        workflows={},
        _update_session_cache=AsyncMock(),
        async_save_session=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(run_resume, "bindings", bindings)
    response = await run_resume._stop_analysis_locked(
        "s", "owner", SimpleNamespace(action="immediate"),
    )
    assert response.success is True
    assert state.sandbox_state[
        "supplementary_requests_v1"
    ]["supp-cancel"]["status"] == "failed"
    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._state = state
    wf._supplementary_queue = deque()
    await initialization._rebuild_supplementary_queue(wf)
    assert wf._supplementary_queue == deque()
