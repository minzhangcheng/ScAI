"""Tests for config I/O roundtrip (apply_config_to_session / export_session_to_config)."""

import pytest

from backend.models.config_schema import ConfigV1
from backend.models.schemas import AnalysisState
from backend.services.config_io import apply_config_to_session, export_session_to_config


def _config_dict(**overrides) -> dict:
    """Return a minimal valid ConfigV1 dict."""
    base = {
        "schema_version": "1.0",
        "analysis": {"name": "Roundtrip Test", "initial_instruction": "Analyze cells", "round_wait_seconds": 60},
        "api_config": {
            "default_llm": {"llm_base_url": "https://api.test.com", "api_key": "sk-test", "model": "gpt-4o"},
            "literature": {"mode": "disabled"},
        },
        "data": {
            "groups": [
                {"key": "ctrl", "name": "Control", "sample_count": 3},
                {"key": "treat", "name": "Treatment", "sample_count": 3},
            ],
            "files": [
                {"local_path": "ctrl.h5ad", "section": "sequencing", "data_type": "h5ad", "group": "ctrl"},
                {"local_path": "treat.h5ad", "section": "sequencing", "data_type": "h5ad", "group": "treat"},
            ],
        },
        "agents": {
            "pi": {"model": "gpt-4o", "custom_prompt": "Focus on T cells", "vision": True},
        },
    }
    base.update(overrides)
    return base


class TestConfigRoundtrip:
    def test_indicator_origins_survive_config_roundtrip(self):
        data = _config_dict()
        data["data"]["indicators"] = [
            {"indicator": "Manual", "value": 1, "unit": "g"},
            {"indicator": "Extracted", "value": 2, "unit": "g", "origin": "extracted"},
            {"indicator": "Legacy", "value": 3, "unit": "g", "origin": "unknown"},
        ]
        state = apply_config_to_session(ConfigV1.model_validate(data), user_id="u1")
        assert [r.origin for r in state.biochemistry_indicators] == ["manual", "extracted", "unknown"]
        restored = apply_config_to_session(
            ConfigV1.model_validate(export_session_to_config(state)), user_id="u1",
        )
        assert [r.origin for r in restored.biochemistry_indicators] == ["manual", "extracted", "unknown"]

    def test_disabled_agent_stays_disabled_across_roundtrip(self):
        data = _config_dict()
        data["agents"]["pi"]["model"] = ""
        config = ConfigV1.model_validate(data)

        state = apply_config_to_session(config, user_id="u1")
        assert "pi" in state.custom_models
        assert state.custom_models["pi"] == ""
        assert state.agent_server_configs["pi"]["model"] == ""

        exported = export_session_to_config(state)
        assert exported["agents"]["pi"]["model"] == ""

        restored = apply_config_to_session(
            ConfigV1.model_validate(exported), user_id="u1"
        )
        assert restored.custom_models["pi"] == ""
        assert restored.agent_server_configs["pi"]["model"] == ""

    def test_eight_runtime_clients_receive_the_resolved_configuration(self, monkeypatch):
        """Exercise the real consumers for all eight Agents, not source text."""
        from backend.config import SystemConfig
        from backend.utils import agent_llm, settings_provider

        created = []

        class FakeClient:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.base_url = kwargs["base_url"]
                self.api_key = kwargs["api_key"]
                self.proxy_url = kwargs.get("proxy_url")
                created.append(self)

        monkeypatch.setattr(settings_provider, "OpenAICompatibleClient", FakeClient)
        monkeypatch.setattr(agent_llm, "OpenAICompatibleClient", FakeClient)

        data = _config_dict()
        data["api_config"]["default_llm"] = {
            "llm_base_url": "https://template.example/v1",
            "api_key": "sk-fixed-template",
            "model": "template-model",
            "proxy_url": "http://proxy.example:8080",
        }
        data["agents"] = {
            "painter": {
                "llm_base_url": "https://painter.example/v1",
                "api_key": "sk-fixed-painter",
                "model": "painter-model",
            },
        }
        state = apply_config_to_session(
            ConfigV1.model_validate(data), user_id="u1"
        )
        config = SystemConfig()
        config.api.llm_base_url = "https://installation.example/v1"
        config.api.api_key = "sk-fixed-installation"
        config.api.proxy_url = "http://installation-proxy:8080"
        for agent in (
            "pi", "pathology", "bioinformatics", "biochemistry",
            "literature", "painter", "supervisor", "technique",
        ):
            setattr(config.models, f"{agent}_model", f"install-{agent}")

        provider = settings_provider.AgentSettingsProvider(
            state, config, global_client=None, session_id="session-1",
        )
        for agent in (
            "pi", "pathology", "bioinformatics", "biochemistry",
            "literature", "painter", "supervisor", "technique",
        ):
            provider.get_llm_client(agent)
            agent_llm.get_agent_llm_client(state, config, agent, "session-1")

        assert len(created) == 16
        by_agent = {}
        for client in created:
            by_agent.setdefault(client.kwargs["agent_name"], []).append(client)
        assert set(by_agent) == {
            "pi", "pathology", "bioinformatics", "biochemistry",
            "literature", "painter", "supervisor", "technique",
        }
        for agent, clients in by_agent.items():
            expected_model = (
                "painter-model" if agent == "painter" else "template-model"
            )
            expected_url = (
                "https://painter.example/v1"
                if agent == "painter"
                else "https://template.example/v1"
            )
            expected_key = (
                "sk-fixed-painter"
                if agent == "painter"
                else "sk-fixed-template"
            )
            assert provider.get_model(agent) == expected_model
            assert len(clients) == 2
            for client in clients:
                assert client.base_url == expected_url
                assert client.api_key == expected_key
                assert client.proxy_url == "http://proxy.example:8080"

class TestExportedSecrets:
    def test_required_key_is_empty_and_optional_secrets_never_export(self):
        data = _config_dict()
        data["api_config"]["default_llm"]["api_key"] = "sk-fixed-default"
        data["api_config"]["literature"] = {
            "mode": "deep_research",
            "deep_research_api_key": "sk-fixed-deep",
            "google_api_key": "sk-fixed-google",
        }
        data["agents"]["pi"]["api_key"] = "sk-fixed-agent"
        state = apply_config_to_session(
            ConfigV1.model_validate(data), user_id="u1"
        )

        exported = export_session_to_config(state)

        assert exported["api_config"]["default_llm"]["api_key"] == ""
        assert "api_key" not in exported["agents"].get("pi", {})
        literature = exported["api_config"]["literature"]
        assert "deep_research_api_key" not in literature
        assert "google_api_key" not in literature
        assert "sk-fixed" not in str(exported)

    def test_authentication_bearing_endpoint_is_cleared(self):
        data = _config_dict()
        data["api_config"]["default_llm"]["llm_base_url"] = (
            "https://fake-user:%s@gateway.example/v1" % "gateway-token-99"
        )
        data["agents"]["pi"]["llm_base_url"] = (
            "https://fake-user:%s@agent.example/v1" % "agent-token-42"
        )
        state = apply_config_to_session(
            ConfigV1.model_validate(data), user_id="u1"
        )

        exported = export_session_to_config(state)

        assert exported["api_config"]["default_llm"]["llm_base_url"] == ""
        assert "llm_base_url" not in exported["agents"].get("pi", {})
        assert "gateway.example" not in str(exported)
        assert "agent.example" not in str(exported)


class TestLegacyNoSnapshot:
    def test_matching_saved_values_do_not_set_an_unknown_global_default(self):
        state = AnalysisState(id="legacy-no-snapshot", user_id="u1")
        state.custom_models = {"pi": "per-agent", "painter": "per-agent"}
        state.agent_server_configs = {
            name: {"llm_base_url": "https://agents.example/v1"}
            for name in ("pi", "painter")
        }
        exported = export_session_to_config(state)
        assert exported["api_config"]["default_llm"]["model"] == ""
        assert exported["api_config"]["default_llm"]["llm_base_url"] == ""
        for name in ("pi", "painter"):
            assert exported["agents"][name]["model"] == "per-agent"
            assert exported["agents"][name]["llm_base_url"] == "https://agents.example/v1"

    def test_empty_server_model_inherits_installation_instead_of_disabling(self):
        from backend.config import SystemConfig
        from backend.utils.agent_config_resolution import resolve_agent_model

        state = AnalysisState(id="legacy-no-snapshot", user_id="u1")
        state.agent_server_configs = {
            "pi": {"llm_base_url": "", "api_key": "", "model": ""},
        }
        config = SystemConfig()
        config.models.pi_model = "installation-pi"

        assert resolve_agent_model(state, config, "pi") == "installation-pi"

        exported = export_session_to_config(state)
        assert exported.get("agents", {}).get("pi", {}).get("model") is None


class TestExportedLocalPath:
    def test_bound_files_export_real_distinct_relative_paths(self, tmp_path, monkeypatch):
        from backend.services import config_io
        from backend.models.schemas import AnalysisState, DataFile, TreatmentGroup

        session_root = tmp_path / "session"
        monkeypatch.setattr(
            config_io,
            "get_session_dir",
            lambda _session_id: session_root,
            raising=False,
        )
        group_a = "group-a"
        group_b = "group-b"
        state = AnalysisState(
            id="export-paths",
            user_id="u1",
            name="Export paths",
            treatment_groups=[
                TreatmentGroup(id=group_a, name="Control", sample_count=1, order=0),
                TreatmentGroup(id=group_b, name="Treatment", sample_count=1, order=1),
            ],
            data_files=[
                DataFile(
                    id="file-a",
                    filename="same.h5ad",
                    file_path=str(
                        session_root / "uploads/sequencing/group-a/_unsorted/same.h5ad"
                    ),
                    section="sequencing",
                    data_type="h5ad",
                    group_id=group_a,
                ),
                DataFile(
                    id="file-b",
                    filename="same.h5ad",
                    file_path=str(
                        session_root / "uploads/sequencing/group-b/2/same.h5ad"
                    ),
                    section="sequencing",
                    data_type="h5ad",
                    group_id=group_b,
                    sample_number=2,
                ),
            ],
        )

        exported = config_io.export_session_to_config(state)
        assert [entry["local_path"] for entry in exported["data"]["files"]] == [
            "uploads/sequencing/group-a/_unsorted/same.h5ad",
            "uploads/sequencing/group-b/2/same.h5ad",
        ]


def test_config_grants_bind_only_to_new_group_ids_and_preserve_reserved_decisions():
    from backend.services.cohort_design import mandate_authorization
    from types import SimpleNamespace

    data = _config_dict(research_mandate={
        "objective_id": "objective-2", "reserved_decisions": ["direction"],
        "autonomy": "manual", "cohort_authorization": {"allowed_excluded_groups": ["ctrl"]},
    })
    original = apply_config_to_session(ConfigV1.model_validate(data), user_id="u")
    exported = export_session_to_config(original)
    copied = apply_config_to_session(ConfigV1.model_validate(exported), user_id="u")
    assert copied.treatment_groups[0].id != original.treatment_groups[0].id
    assert copied.research_mandate.reserved_decisions == ["direction"]
    assert copied.research_mandate.objective_id == "objective-2"
    assert copied.research_mandate.cohort_authorization.allowed_excluded_groups == [copied.treatment_groups[0].id]
    for group, expected in zip(copied.treatment_groups, (True, False)):
        declaration = SimpleNamespace(excluded_groups=[group.id], excluded_samples=[], regrouping=None)
        assert mandate_authorization(copied.research_mandate, declaration, state=copied) is expected


@pytest.mark.asyncio
async def test_v1_create_uses_user_defaults_only_when_config_omits_mandate(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from backend.routes import v1
    from backend.services import session_lifecycle, session_store

    defaults = AsyncMock(return_value=SimpleNamespace(
        default_autonomy_mode="tiered", default_soft_escalation_timeout_seconds=19,
    ))
    monkeypatch.setattr(v1, "resolve_config_for_user", defaults)
    monkeypatch.setattr(v1, "ensure_session_dirs", lambda sid: None)
    monkeypatch.setattr(session_lifecycle, "register_new_session_generation", AsyncMock())
    monkeypatch.setattr(session_store, "update_session_cache", AsyncMock())
    monkeypatch.setattr(session_store, "async_save_session", AsyncMock(return_value=True))
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"), json=AsyncMock(return_value=_config_dict()))
    old = await v1._create_pending_session(request)
    assert old.research_mandate.autonomy == "tiered" and old.research_mandate.soft_escalation_timeout_seconds == 19
    data = export_session_to_config(old)
    data["research_mandate"]["autonomy"] = "manual"
    request.json.return_value = data
    explicit = await v1._create_pending_session(request)
    assert explicit.research_mandate.autonomy == "manual"
    defaults.assert_awaited_once()
