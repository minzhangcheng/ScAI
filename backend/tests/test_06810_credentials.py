"""0.68.10: a ScAI platform key must never be accepted as a model-provider key."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.models.api_requests import (
    AgentServerConfigRequest,
    AgentSettingsUpdateRequest,
    ConfigRequest,
    LiteratureConfigRequest,
    ValidateKeyRequest,
)
from backend.models.config_schema import (
    AgentOverride,
    AnalysisSection,
    ApiConfigSection,
    ConfigV1,
    DefaultLlm,
    LiteratureConfig,
)
from backend.utils.llm_client import OpenAICompatibleClient
from backend.utils.llm_client_parts.google import GoogleDeepResearchClient
from backend.utils.llm_credentials import SCAI_API_KEY_MISUSE, reject_scai_api_key


def _config(**overrides):
    values = dict(
        schema_version="1.0",
        analysis=AnalysisSection(
            name="s", initial_instruction="i", round_wait_seconds=0,
        ),
        api_config=ApiConfigSection(
            default_llm=DefaultLlm(
                llm_base_url="https://llm.example/v1", api_key="sk-model",
            ),
            literature=LiteratureConfig(mode="disabled"),
        ),
    )
    values.update(overrides)
    return ConfigV1(**values)


@pytest.mark.parametrize("key", ["scai_abc", "scai_" + "x" * 40])
def test_config_v1_rejects_scai_key_on_every_entry(key):
    with pytest.raises(ValidationError, match="ScAI API key"):
        _config(api_config=ApiConfigSection(
            default_llm=DefaultLlm(llm_base_url="https://x", api_key=key),
            literature=LiteratureConfig(mode="disabled"),
        ))
    with pytest.raises(ValidationError, match="ScAI API key"):
        _config(agents={"pi": AgentOverride(api_key=key)})
    with pytest.raises(ValidationError, match="ScAI API key"):
        _config(api_config=ApiConfigSection(
            default_llm=DefaultLlm(llm_base_url="https://x", api_key="sk-model"),
            literature=LiteratureConfig(mode="deep_research", deep_research_api_key=key),
        ))
    with pytest.raises(ValidationError, match="ScAI API key"):
        _config(api_config=ApiConfigSection(
            default_llm=DefaultLlm(llm_base_url="https://x", api_key="sk-model"),
            literature=LiteratureConfig(mode="gemini_deep_research", google_api_key=key),
        ))


def test_request_bodies_reject_scai_key():
    with pytest.raises(ValidationError, match="ScAI API key"):
        ConfigRequest(api_key="scai_abc")
    with pytest.raises(ValidationError, match="ScAI API key"):
        ValidateKeyRequest(api_key="scai_abc")
    with pytest.raises(ValidationError, match="ScAI API key"):
        AgentServerConfigRequest(agent="pi", api_key="scai_abc")
    with pytest.raises(ValidationError, match="ScAI API key"):
        AgentSettingsUpdateRequest(
            agent="pi", prompt="p", model="m", temperature=0.1,
            vision_enabled=False, api_key="scai_abc",
        )
    with pytest.raises(ValidationError, match="ScAI API key"):
        LiteratureConfigRequest(deep_research_api_key="scai_abc")
    with pytest.raises(ValidationError, match="ScAI API key"):
        LiteratureConfigRequest(google_api_key="scai_abc")


def test_use_time_guard_covers_saved_configs():
    with pytest.raises(ValueError, match="ScAI API key"):
        OpenAICompatibleClient(api_key="scai_abc")
    with pytest.raises(ValueError, match="ScAI API key"):
        GoogleDeepResearchClient(api_key="scai_abc")
    assert reject_scai_api_key("sk-model") == "sk-model"
    assert reject_scai_api_key("") == ""
    assert SCAI_API_KEY_MISUSE.startswith("这是 ScAI API key")
