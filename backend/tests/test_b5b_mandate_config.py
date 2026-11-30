import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.models.config_schema import ConfigV1
from backend.services.config_io import apply_config_to_session, export_session_to_config
from backend.tests.test_config_io import _config_dict


@pytest.mark.parametrize("seconds", [None, 0, 120])
def test_sdk_config_roundtrip_keeps_hard_wait(seconds, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "clients/python"))
    from scai_client.config import load_config

    data = _config_dict(research_mandate={"unattended_hard_wait_seconds": seconds})
    state = apply_config_to_session(ConfigV1.model_validate(data), user_id="u")
    exported = export_session_to_config(state)
    assert exported["research_mandate"].get("unattended_hard_wait_seconds") == seconds
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(exported))
    loaded, _ = load_config(path)
    restored = apply_config_to_session(ConfigV1.model_validate(loaded), user_id="u")
    assert restored.research_mandate.unattended_hard_wait_seconds == seconds


@pytest.mark.parametrize("invalid", [-1, 0.5, True, "0", 2**31])
def test_invalid_hard_wait_cannot_be_enabled_by_config(invalid):
    with pytest.raises(ValidationError):
        ConfigV1.model_validate(_config_dict(research_mandate={"unattended_hard_wait_seconds": invalid}))


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds", [None, 0, 120])
async def test_v1_creation_preserves_explicit_setting_and_defaults_off(monkeypatch, seconds):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from backend.routes import v1
    from backend.services import session_lifecycle, session_store

    monkeypatch.setattr(v1, "resolve_config_for_user", AsyncMock(return_value=SimpleNamespace(
        default_autonomy_mode="tiered", default_soft_escalation_timeout_seconds=0,
    )))
    monkeypatch.setattr(v1, "ensure_session_dirs", lambda sid: None)
    monkeypatch.setattr(session_lifecycle, "register_new_session_generation", AsyncMock())
    monkeypatch.setattr(session_store, "update_session_cache", AsyncMock())
    monkeypatch.setattr(session_store, "async_save_session", AsyncMock(return_value=True))
    data = _config_dict()
    if seconds is not None:
        data["research_mandate"] = {"unattended_hard_wait_seconds": seconds}
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"), json=AsyncMock(return_value=data))
    state = await v1._create_pending_session(request)
    assert state.research_mandate.unattended_hard_wait_seconds == seconds
