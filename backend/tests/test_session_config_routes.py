from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from backend.config import SystemConfig
from backend.models.api_requests import (
    AgentServerConfigRequest,
    AgentSettingsUpdateRequest,
    LiteratureConfigRequest,
)
from backend.models.schemas import AnalysisState
from backend.routes import session_config
from backend.state import sessions, workflows
from backend.utils.settings_provider import MASKED_SECRET_VALUE
from backend.utils.secret_redaction import mask_api_key


class _Request:
    class State:
        user_id = "user-1"
    state = State()


def _state(session_id="route-config-test"):
    return AnalysisState(id=session_id, name="Route Config Test", user_id="user-1", initial_instruction="test")


@pytest.mark.asyncio
async def test_literature_config_route_preserves_masked_key_updates_cache_and_invalidates(monkeypatch):
    session_id = "route-config-test"
    state = _state(session_id)
    state.literature_config = {"deep_research_llm_base_url": "https://sg.uiuiapi.com/v1", "deep_research_api_key": "old-key", "google_api_key": "old-google"}
    sessions[session_id] = state
    provider = MagicMock()
    workflow = MagicMock()
    workflow._settings_provider = provider
    workflow.literature_agent = MagicMock()
    workflow.literature_agent.refresh_runtime_config_if_needed = MagicMock()
    workflows[session_id] = workflow

    monkeypatch.setattr(session_config, "require_session_ownership", AsyncMock(return_value=state))
    save_mock = AsyncMock()
    cache_mock = AsyncMock()
    monkeypatch.setattr(session_config, "async_save_session", save_mock)
    monkeypatch.setattr(session_config, "update_session_cache", cache_mock)

    body = LiteratureConfigRequest(
        mode="deep_research",
        deep_research_model="o4-mini-deep-research",
        deep_research_llm_base_url="https://sg.uiuiapi.com/v1",
        deep_research_api_key=MASKED_SECRET_VALUE,
        google_api_key="",
        pubmed_email="user@example.com",
        max_search_rounds=6,
    )

    try:
        response = await session_config.update_literature_config(session_id, _Request(), body)
    finally:
        workflows.pop(session_id, None)
        sessions.pop(session_id, None)

    assert response.success is True
    assert state.literature_config["deep_research_api_key"] == "old-key"
    assert state.literature_config["google_api_key"] == ""
    cache_mock.assert_awaited_once_with(session_id, state)
    save_mock.assert_awaited_once_with(session_id, state)
    provider.clear_agent_client_cache.assert_called_once_with("literature")
    workflow.literature_agent.refresh_runtime_config_if_needed.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("submitted", "expected_key"), [
    (mask_api_key("sk-123456789"), ""),
    ("fixed-new-key", "fixed-new-key"),
])
async def test_agent_settings_route_updates_once_and_invalidates_before_next_call(monkeypatch, submitted, expected_key):
    session_id = "route-agent-settings-test"
    state = _state(session_id)
    state.agent_server_configs["pi"] = {
        "llm_base_url": "https://old.example/v1",
        "api_key": "sk-123456789",
    }
    sessions[session_id] = state
    provider = MagicMock()
    workflow = MagicMock()
    workflow._settings_provider = provider
    workflow.pi_agent = MagicMock()
    workflow.pi_agent.refresh_runtime_config_if_needed = MagicMock()
    workflows[session_id] = workflow
    events = []
    workflow.pi_agent.refresh_runtime_config_if_needed.side_effect = lambda: events.append("invalidate")

    monkeypatch.setattr(session_config, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(
        session_config, "resolve_config_for_user", AsyncMock(return_value=SystemConfig())
    )
    save_mock = AsyncMock(side_effect=lambda *_args, **_kwargs: events.append("save"))
    cache_mock = AsyncMock(side_effect=lambda *_args, **_kwargs: events.append("cache"))
    monkeypatch.setattr(session_config, "async_save_session", save_mock)
    monkeypatch.setattr(session_config, "update_session_cache", cache_mock)
    database = object()
    monkeypatch.setattr(session_config, "get_db", AsyncMock(return_value=database))
    monkeypatch.setattr(
        session_config,
        "load_agent_default_secrets",
        AsyncMock(return_value={"agent_api_keys": {}, "literature": {}}),
    )
    save_defaults_mock = AsyncMock()
    monkeypatch.setattr(
        session_config, "save_agent_default_secrets", save_defaults_mock
    )

    body = AgentSettingsUpdateRequest(
        agent="pi",
        prompt="Updated PI prompt",
        model="mimo-v2.5",
        temperature=0.3,
        llm_base_url="https://new.example/v1",
        api_key=submitted,
        vision_enabled=False,
        save_as_user_default=True,
    )
    try:
        response = await session_config.update_agent_settings(session_id, _Request(), body)
    finally:
        workflows.pop(session_id, None)
        sessions.pop(session_id, None)

    assert state.custom_prompts["pi"] == "Updated PI prompt"
    assert state.custom_models["pi"] == "mimo-v2.5"
    assert state.custom_temperatures["pi"] == 0.3
    assert state.agent_server_configs["pi"] == {
        "llm_base_url": "https://new.example/v1",
        "api_key": expected_key,
    }
    assert state.agent_vision_settings["pi"] is False
    assert response["models"]["pi"] == "mimo-v2.5"
    assert response["default_settings_saved"] is True
    assert response["agent_server_configs"]["pi"]["api_key"] == mask_api_key(expected_key)
    cache_mock.assert_awaited_once_with(session_id, state)
    save_mock.assert_awaited_once_with(session_id, state)
    provider.clear_agent_client_cache.assert_called_once_with("pi")
    workflow.pi_agent.refresh_runtime_config_if_needed.assert_called_once()
    assert events == ["cache", "invalidate", "save"]
    save_defaults_mock.assert_awaited_once_with(
        database,
        "user-1",
        {"agent_api_keys": {"pi": expected_key} if expected_key else {}, "literature": {}},
    )

@pytest.mark.asyncio
@pytest.mark.parametrize("server_only", [False, True], ids=["settings", "server"])
@pytest.mark.parametrize(("old_key", "changes", "saved_key", "switched"), [
    ("", {}, "", False),
    ("", {"api_key": "own-key"}, "own-key", True),
    ("own-key", {"api_key": ""}, "", True),
    ("own-key", {"llm_base_url": ""}, "", True),
    ("own-key", {"api_key": "replacement"}, "replacement", False),
    ("own-key", {"llm_base_url": "https://new.test/v1", "api_key": mask_api_key("own-key")}, "", True),
    ("", {"llm_base_url": "https://new.test/v1"}, "", False),
])
async def test_save_tracks_effective_gateway(monkeypatch, server_only, old_key, changes, saved_key, switched):
    state = _state()
    state.custom_models["pi"] = "model-x"
    template = "https://template.test/v1"
    gateway = "https://custom.test/v1"
    state.config_snapshot = {"api_config": {"default_llm": {"llm_base_url": template, "api_key": "template-key"}}}
    adaptive = {"adaptive_context_window": 32000, "adaptive_context_model": "model-x",
                "adaptive_context_endpoint": gateway if old_key else template}
    state.agent_server_configs["pi"] = {
        "base_url": gateway, "api_key": old_key, "context_window": 64000, "default_context_window": 96000, **adaptive,
    }
    monkeypatch.setattr(session_config, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(session_config, "resolve_config_for_user", AsyncMock(return_value=SystemConfig()))
    monkeypatch.setattr(session_config, "async_save_session", AsyncMock())
    monkeypatch.setattr(session_config, "update_session_cache", AsyncMock())
    if server_only:
        body = AgentServerConfigRequest(agent="pi", **changes)
        await session_config.update_agent_server_config(state.id, _Request(), body)
    else:
        body = AgentSettingsUpdateRequest(
            agent="pi", prompt="Updated", model="model-x", temperature=0.3, vision_enabled=True, **changes,
        )
        await session_config.update_agent_settings(state.id, _Request(), body)
    entry = state.agent_server_configs["pi"]
    assert entry["llm_base_url"] == changes.get("llm_base_url", gateway)
    assert entry["api_key"] == saved_key
    if switched:
        assert adaptive.keys().isdisjoint(entry)
    else:
        assert {key: entry[key] for key in adaptive} == adaptive
        assert entry["default_context_window"] == 96000
    assert entry.get("context_window") == (64000 if server_only or not switched else None)


@pytest.mark.asyncio
async def test_integration_direction_cap_post_route_updates_and_reads(monkeypatch):
    session_id = "route-integration-cap-test"
    state = _state(session_id)
    sessions[session_id] = state
    monkeypatch.setattr(
        session_config,
        "require_session_ownership",
        AsyncMock(return_value=state),
    )
    save_mock = AsyncMock()
    cache_mock = AsyncMock()
    monkeypatch.setattr(session_config, "async_save_session", save_mock)
    monkeypatch.setattr(session_config, "update_session_cache", cache_mock)

    try:
        response = await session_config.update_max_directions_per_integration(
            session_id,
            _Request(),
            session_config.MaxDirectionsPerIntegrationRequest(
                max_directions_per_integration=0
            ),
        )
        current = await session_config.get_max_directions_per_integration(
            session_id, _Request()
        )
    finally:
        sessions.pop(session_id, None)

    assert state.max_directions_per_integration == 0
    assert response.success is True
    assert response.message == "Integration direction cap removed"
    cache_mock.assert_awaited_once_with(session_id, state)
    save_mock.assert_awaited_once_with(session_id, state)
    assert current == {"max_directions_per_integration": 0}


@pytest.mark.parametrize("value", [-1, 11])
def test_integration_direction_cap_request_is_limited_to_ten(value):
    with pytest.raises(ValidationError):
        session_config.MaxDirectionsPerIntegrationRequest(
            max_directions_per_integration=value
        )


def test_integration_direction_cap_uses_session_config_post_get_routes():
    from backend.main import app

    paths = app.openapi()["paths"]
    legacy = "/api/session/{session_id}/config/max-directions-per-integration"
    standard = "/api/session/{session_id}/max-directions-per-integration"
    assert legacy not in paths
    assert set(paths[standard]) == {"get", "post"}
    assert "put" not in paths[standard]


@pytest.mark.parametrize(
    "getter_name",
    ["get_max_directions_per_gate", "get_max_directions_per_integration"],
)
@pytest.mark.asyncio
async def test_direction_cap_getters_validate_session_id(monkeypatch, getter_name):
    ownership = AsyncMock()
    monkeypatch.setattr(session_config, "require_session_ownership", ownership)
    with pytest.raises(HTTPException) as exc_info:
        await getattr(session_config, getter_name)("../bad", _Request())
    assert exc_info.value.status_code == 400
    ownership.assert_not_awaited()
