"""Per-user LLM configuration routes."""
import logging
from typing import Literal, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from backend.models.schemas import APIResponse
from backend.utils.auth import get_db, require_auth, require_active_user, optional_require_auth
from backend.utils.config_resolver import invalidate_cache
from backend.utils.llm_probe import validate_llm_credentials
from backend.utils.db import AppDB
from cryptography.fernet import InvalidToken
from backend.utils import crypto
from backend.utils.llm_credentials import reject_scai_api_key
from backend.utils.secret_redaction import mask_api_key
from backend.utils.settings_provider import MASKED_SECRET_VALUE
from backend.utils.url_validation import validated_http_url, validated_proxy_url
from backend.services.agent_default_secrets import (
    agent_default_secrets_lock,
    load_agent_default_secrets,
    masked_agent_default_secrets,
    save_agent_default_secrets,
)
from backend.state import system_config

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/user", tags=["user_config"])
MASKED_PROXY_URL = "•••••"


# ── Request models ───────────────────────────────────────────────────────────

class UserConfigRequest(BaseModel):
    api_key: str = ""
    llm_base_url: str = ""
    proxy_url: Optional[str] = None


class ValidateUserConfigRequest(BaseModel):
    api_key: str
    llm_base_url: str = "https://openrouter.ai/api/v1"
    proxy_url: Optional[str] = None


class AgentDefaultSecretsRequest(BaseModel):
    agent: Literal[
        "pi", "pathology", "bioinformatics", "biochemistry",
        "literature", "painter", "supervisor", "technique",
    ]
    api_key: Optional[str] = None
    deep_research_api_key: Optional[str] = None
    google_api_key: Optional[str] = None


# ── Helpers ──────────────────────────────────────────────────────────────────

def _mask_api_key(key: str) -> str:
    return mask_api_key(key)


def _validate_url(url: str, field_name: str) -> None:
    if not url:
        return
    try:
        validated_http_url(url, field_name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _validate_proxy(url: str, field_name: str = "proxy_url") -> None:
    if not url:
        return
    try:
        # Ordinary users share the admin contract: http(s) and socks5 are
        # supported; socks5h (remote DNS) is deliberately not accepted.
        validated_proxy_url(url, field_name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _decrypt_masked(row: dict, field_name: str) -> tuple[bool, str]:
    """Decrypt an encrypted field and return (has_value, masked_value)."""
    encrypted = row.get(field_name)
    if not encrypted:
        return False, ""
    try:
        plaintext = crypto.decrypt_value(encrypted)
    except (crypto.ConfigEncryptionUnavailable, InvalidToken):
        return False, ""
    return bool(plaintext), _mask_api_key(plaintext) if plaintext else ""


def _has_decryptable_value(row: dict, field_name: str) -> bool:
    """Return True if the encrypted field decrypts to a non-empty string."""
    has, _ = _decrypt_masked(row, field_name)
    return has


def _public_validation_result(result: dict) -> dict:
    """Expose only the typed validation outcome to the authenticated user.

    Probe internals (request URL/headers/body, raw provider text) are never
    part of this contract: a provider error body can echo the submitted key, a
    URL query string or a proxy address.  The probe already strips those, and
    this allow-list keeps the route safe even if a caller passes a richer
    mapping.
    """
    public = {
        "valid": bool(result.get("valid")),
        "uncertain": bool(result.get("uncertain")),
        "reason": str(result.get("reason") or ""),
    }
    message = result.get("message")
    if message:
        public["message"] = str(message)
    status_code = result.get("status_code")
    if isinstance(status_code, int):
        public["status_code"] = status_code
    return public

@router.get("/config")
async def get_user_config(
    user_id: Optional[str] = Depends(optional_require_auth),
    db: AppDB = Depends(get_db),
):
    """Return the per-user LLM config (masked api_key). Returns {"configured": False} when unauthenticated."""
    if user_id is None:
        return {"configured": False}

    row = await db.get_user_llm_config(user_id)
    if row is None:
        return {"configured": False, "has_api_key": False, "llm_base_url": "", "has_proxy_url": False}

    if system_config.get("current") is None and not row.get("encrypted_api_key"):
        return {"configured": False, "has_api_key": False, "llm_base_url": "", "has_proxy_url": False}

    has_api_key, masked_key = _decrypt_masked(row, "encrypted_api_key")
    has_proxy_url = _has_decryptable_value(row, "encrypted_proxy_url")

    return {
        "configured": True,
        "has_api_key": has_api_key,
        "llm_base_url": row.get("llm_base_url", ""),
        "masked_api_key": masked_key,
        "has_proxy_url": has_proxy_url,
    }


@router.get("/agent-default-secrets")
async def get_agent_default_secrets(
    user_id: str = Depends(require_auth),
    db: AppDB = Depends(get_db),
):
    """Return masked credentials used for newly created analyses."""
    try:
        payload = await load_agent_default_secrets(db, user_id)
    except (crypto.ConfigEncryptionUnavailable, InvalidToken) as exc:
        raise HTTPException(503, "Encryption service unavailable; cannot load Agent defaults") from exc
    return masked_agent_default_secrets(payload)


@router.post("/agent-default-secrets")
async def update_agent_default_secrets(
    body: AgentDefaultSecretsRequest,
    user_id: str = Depends(require_active_user),
    db: AppDB = Depends(get_db),
):
    """Persist one Agent's new-analysis credentials under the installation key."""
    try:
        async with agent_default_secrets_lock(user_id):
            payload = await load_agent_default_secrets(db, user_id)
            agent_api_keys = payload.setdefault("agent_api_keys", {})
            if body.api_key is not None:
                existing_key = agent_api_keys.get(body.agent, "")
                if body.api_key and body.api_key == mask_api_key(existing_key):
                    incoming_key = existing_key
                else:
                    incoming_key = body.api_key
                if incoming_key:
                    agent_api_keys[body.agent] = incoming_key
                else:
                    agent_api_keys.pop(body.agent, None)

            if body.agent == "literature":
                literature = payload.setdefault("literature", {})
                for field in ("deep_research_api_key", "google_api_key"):
                    incoming = getattr(body, field)
                    if incoming is None:
                        continue
                    if incoming == MASKED_SECRET_VALUE:
                        incoming = literature.get(field, "")
                    literature[field] = incoming

            await save_agent_default_secrets(db, user_id, payload)
    except (crypto.ConfigEncryptionUnavailable, InvalidToken) as exc:
        raise HTTPException(503, "Encryption service unavailable; cannot save Agent defaults") from exc
    return masked_agent_default_secrets(payload)


@router.get("/config/status")
async def get_user_config_status(
    user_id: Optional[str] = Depends(optional_require_auth),
    db: AppDB = Depends(get_db),
):
    """Lightweight status check — no decryption. Returns {configured, has_api_key}."""
    if user_id is None:
        return {"configured": False}
    row = await db.get_user_llm_config(user_id)
    if row is None:
        return {"configured": False, "has_api_key": False}
    if system_config.get("current") is None and not row.get("encrypted_api_key"):
        return {"configured": False, "has_api_key": False}
    return {"configured": True, "has_api_key": bool(row.get("encrypted_api_key"))}


@router.post("/config")
async def set_user_config(
    body: UserConfigRequest,
    user_id: str = Depends(require_active_user),
    db: AppDB = Depends(get_db),
):
    """Save per-user LLM config. Requires active user (pending/readonly users are rejected)."""
    if body.api_key:
        reject_scai_api_key(body.api_key)
    if body.llm_base_url:
        _validate_url(body.llm_base_url, "llm_base_url")
    if body.proxy_url and body.proxy_url != MASKED_PROXY_URL:
        _validate_proxy(body.proxy_url, "proxy_url")

    existing = await db.get_user_llm_config(user_id)
    existing_plaintext = ""
    existing_proxy_plaintext = ""
    if existing and existing.get("encrypted_api_key"):
        try:
            existing_plaintext = crypto.decrypt_value(existing["encrypted_api_key"])
        except (crypto.ConfigEncryptionUnavailable, InvalidToken):
            existing_plaintext = ""
    if existing and existing.get("encrypted_proxy_url"):
        try:
            existing_proxy_plaintext = crypto.decrypt_value(
                existing["encrypted_proxy_url"]
            )
        except (crypto.ConfigEncryptionUnavailable, InvalidToken):
            existing_proxy_plaintext = ""

    try:
        if existing_plaintext and body.api_key == mask_api_key(existing_plaintext):
            encrypted_api_key = existing["encrypted_api_key"]
        else:
            encrypted_api_key = crypto.encrypt_value(body.api_key) if body.api_key else ""
        if existing_proxy_plaintext and body.proxy_url == MASKED_PROXY_URL:
            encrypted_proxy_url = existing["encrypted_proxy_url"]
        else:
            encrypted_proxy_url = crypto.encrypt_value(body.proxy_url or "") if body.proxy_url else ""
    except crypto.ConfigEncryptionUnavailable as e:
        logger.error("Encryption unavailable when saving user config: %s", e)
        raise HTTPException(status_code=503, detail="Encryption service unavailable; cannot save config")

    await db.set_user_llm_config(
        user_id,
        encrypted_api_key,
        body.llm_base_url,
        encrypted_proxy_url,
    )

    invalidate_cache(user_id)
    from backend.utils.settings_provider import refresh_active_providers
    await refresh_active_providers(user_id=user_id)

    return APIResponse(success=True, message="Config saved")


@router.delete("/config")
async def delete_user_config(
    user_id: str = Depends(require_active_user),
    db: AppDB = Depends(get_db),
):
    """Delete per-user LLM config. Requires active user."""
    await db.delete_user_llm_config(user_id)

    invalidate_cache(user_id)
    from backend.utils.settings_provider import refresh_active_providers
    await refresh_active_providers(user_id=user_id)

    return APIResponse(success=True, message="Config deleted")


@router.post("/config/validate")
async def validate_user_config(
    body: ValidateUserConfigRequest,
    user_id: str = Depends(require_active_user),
):
    """Validate the given api_key against the LLM provider's /models endpoint. Requires active user."""
    _validate_url(body.llm_base_url, "llm_base_url")
    if body.proxy_url:
        _validate_proxy(body.proxy_url, "proxy_url")

    result = await validate_llm_credentials(body.api_key, body.llm_base_url, body.proxy_url)
    return _public_validation_result(result)


@router.post("/config/validate-saved")
async def validate_saved_user_config(
    user_id: str = Depends(require_active_user),
    db: AppDB = Depends(get_db),
):
    """Validate the per-user LLM credentials already saved in the database."""
    from backend.utils.config_resolver import resolve_config_for_user

    cfg = await resolve_config_for_user(user_id)
    if cfg is None or not cfg.api.api_key:
        return {"valid": False, "uncertain": False, "message": "No API key configured"}

    result = await validate_llm_credentials(
        cfg.api.api_key, cfg.api.llm_base_url, cfg.api.proxy_url
    )
    return _public_validation_result(result)
