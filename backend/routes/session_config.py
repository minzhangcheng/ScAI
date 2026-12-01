"""Session configuration routes (prompts, models, temperatures, vision, rounds, literature, agent-server)."""
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from backend.routes._helpers import reject_pause_landing
from backend.services.session_save_receipt import require_session_write
from backend.config import (
    AgentTemperatures,
    PI_AGENT_NAME,
    SystemConfig,
    resolve_agent_context_window_default,
)
from backend.models.api_requests import (
    PromptUpdateRequest, ModelUpdateRequest, TemperatureUpdateRequest,
    VisionSettingUpdateRequest, LiteratureConfigRequest, AgentServerConfigRequest,
    AgentSettingsUpdateRequest, MandateUpdateRequest, IndependentReviewerRequest,
)
from backend.models.schemas import (
    AnalysisState,
    APIResponse,
    DEFAULT_MAX_DIRECTIONS_PER_GATE,
    DEFAULT_ROUND_WAIT_SECONDS,
)
from backend.services.agent_default_secrets import (
    agent_default_secrets_lock,
    load_agent_default_secrets,
    save_agent_default_secrets,
)
from backend.services.session_store import async_save_session, ensure_session_loaded, update_session_cache
from backend.services.state_transaction import StateTransaction
from backend.state import get_receipt_lock, get_session_lock, workflows
from backend.utils.auth import (
    get_db,
    require_auth,
    require_session_ownership,
    require_session_read_ownership,
)
from backend.utils.agent_config_resolution import (
    resolve_agent_model,
    resolve_agent_transport,
    snapshot_agent_pair,
)
from backend.utils.config_resolver import resolve_config_for_user
from backend.utils.files import validate_session_id
from backend.utils.secret_redaction import mask_api_key, sanitize_url_credentials
from backend.utils.settings_provider import AgentSettingsProvider, resolve_context_window
from backend.utils.url_validation import validated_http_url

router = APIRouter(prefix="/api", tags=["session-config"])
logger = logging.getLogger(__name__)

_AGENT_NAMES = (
    "pi", "pathology", "bioinformatics", "biochemistry",
    "literature", "painter", "supervisor", "technique",
)

_ADAPTIVE_CONTEXT_KEYS = (
    "adaptive_context_window",
    "adaptive_context_model",
    "adaptive_context_endpoint",
)
_CONTEXT_SIDECAR_KEYS = ("default_context_window", *_ADAPTIVE_CONTEXT_KEYS)


def _clear_adaptive_context(entry: dict) -> None:
    for key in _ADAPTIVE_CONTEXT_KEYS:
        entry.pop(key, None)


def _copy_context_sidecar(source: dict, target: dict) -> None:
    for key in _CONTEXT_SIDECAR_KEYS:
        if key in source:
            target[key] = source[key]


def _copy_agent_proxy(source: dict, target: dict) -> None:
    """Keep an explicitly configured proxy when replacing server fields.

    The Agent settings request has no proxy field, so every save used to drop
    one that had been configured for the Agent and silently fall back to the
    installation proxy.
    """
    if source.get("proxy_url"):
        target["proxy_url"] = source["proxy_url"]


def _has_context_state(entry: dict) -> bool:
    return bool(set(entry).intersection(("context_window", *_CONTEXT_SIDECAR_KEYS)))


def _effective_agent_model(state: AnalysisState, config: SystemConfig, agent: str) -> str:
    return resolve_agent_model(state, config, agent)


def _effective_agent_endpoint(
    state: AnalysisState, config: SystemConfig, agent: str
) -> str:
    return resolve_agent_transport(state, config, agent).llm_base_url


def _validated_optional_url(value: str, field_name: str) -> str:
    try:
        return validated_http_url(value, field_name, allow_empty=True)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _inherit_url(
    url: str,
    key: str,
    state: AnalysisState,
    config: SystemConfig,
    agent: str,
) -> str:
    """Map an endpoint that is exactly the inherited group back to ``""``.

    An endpoint carrying an agent-specific key is not the inherited group even
    when the address matches; keeping the address makes the resolver pair the
    key with the host it was entered for.
    """
    if not url:
        return ""
    template_url, template_key = snapshot_agent_pair(state, agent)
    if url == config.api.llm_base_url and (not key or key == config.api.api_key):
        return ""
    if template_url and url == template_url and (
        not key or key == template_key
    ):
        return ""
    return url


def _inherit_key(
    url: str, key: str, state: AnalysisState, config: SystemConfig, agent: str
) -> str:
    """Drop a key that is identical to the inherited one."""
    if not key:
        return ""
    template_url, template_key = snapshot_agent_pair(state, agent)
    if not url and key == config.api.api_key:
        return ""
    if not url and template_url and key == template_key:
        return ""
    return key


def _update_server_values(
    state: AnalysisState,
    config: SystemConfig,
    agent: str,
    existing: dict,
    body_url: str,
    body_key: str,
    fields_set: set[str],
) -> tuple[str, str, bool]:
    """Resolve one Agent settings update without crossing key groups.

    An omitted field keeps the stored value.  An explicitly empty field is an
    active clear.  When the stored endpoint moves and no new key is supplied,
    the old key is not carried to the new host; the runtime then falls back to
    the next complete group (template, then installation).
    """
    existing_url = existing.get("llm_base_url") or existing.get("base_url") or ""
    existing_key = existing.get("api_key", "")
    url_explicit = "llm_base_url" in fields_set
    key_explicit = "api_key" in fields_set and not (
        body_key and existing_key and body_key == mask_api_key(existing_key)
    )

    url = body_url if url_explicit else existing_url
    if key_explicit:
        key = body_key
    else:
        key = existing_key

    # An unbound key belongs to the inherited template or installation endpoint.
    template_url, _ = snapshot_agent_pair(state, agent)
    old_stored_url = existing_url or template_url or config.api.llm_base_url
    new_stored_url = url or template_url or config.api.llm_base_url
    if new_stored_url != old_stored_url and not key_explicit:
        # Do not move a key to a host it was not configured for.
        key = ""

    url = _inherit_url(url, key, state, config, agent)
    key = _inherit_key(url, key, state, config, agent)

    # A keyless override can fall back, so compare resolved endpoints for the window.
    if url == existing_url and key == existing_key:
        return url, key, False

    prospective_entry = dict(existing)
    prospective_entry.pop("base_url", None)
    prospective_entry["llm_base_url"] = url
    prospective_entry["api_key"] = key
    prospective_configs = dict(state.agent_server_configs or {})
    prospective_configs[agent] = prospective_entry
    prospective_state = state.model_copy(
        update={"agent_server_configs": prospective_configs}
    )
    endpoint_changed = (
        _effective_agent_endpoint(state, config, agent)
        != _effective_agent_endpoint(prospective_state, config, agent)
    )
    return url, key, endpoint_changed


def _invalidate_active_agent_config(session_id: str, agent_name: str) -> None:
    """Notify the active workflow (if any) that an agent's config changed.

    Clears the provider's per-agent client cache and triggers the agent's
    runtime refresh hook so the next use picks up the new configuration.
    """
    workflow = workflows.get(session_id)
    if workflow is None:
        return

    provider = getattr(workflow, "_settings_provider", None)
    if provider is not None and hasattr(provider, "clear_agent_client_cache"):
        provider.clear_agent_client_cache(agent_name)

    agent_attr = f"{agent_name}_agent"
    agent = getattr(workflow, agent_attr, None)
    if agent is not None and hasattr(agent, "refresh_runtime_config_if_needed"):
        agent.refresh_runtime_config_if_needed()


def _masked_agent_server_configs(state, config: SystemConfig | None = None) -> dict:
    masked = {}
    for agent, server_config in (state.agent_server_configs or {}).items():
        value = dict(server_config) if server_config else {}
        for key in _CONTEXT_SIDECAR_KEYS:
            value.pop(key, None)
        # Credentials and proxy authentication are operational secrets; the
        # browser only receives a display preview.  Endpoints remain visible
        # so an Agent form can show inheritance without being able to use it.
        for key in ("api_key", "proxy_url"):
            if value.get(key):
                value[key] = mask_api_key(value[key])
        raw_window = value.get("context_window")
        value["context_window"] = (
            raw_window
            if isinstance(raw_window, int)
            and not isinstance(raw_window, bool)
            and raw_window >= 8_192
            else None
        )
        if config is not None:
            transport = resolve_agent_transport(state, config, agent)
            if transport.used_pair_fallback:
                value["fallback_base_url"] = sanitize_url_credentials(transport.llm_base_url)[0]
            value["effective_context_window"] = resolve_context_window(
                state.agent_server_configs,
                config,
                agent,
                model=_effective_agent_model(state, config, agent),
            )
        masked[agent] = value
    return masked


def _agent_settings_payload(state, config: SystemConfig) -> dict:
    server_configs = _masked_agent_server_configs(state, config)
    return {
        "prompts": {
            agent: state.custom_prompts.get(
                agent, getattr(config.prompts, f"{agent}_prompt", "")
            )
            for agent in _AGENT_NAMES
        },
        "models": {
            agent: resolve_agent_model(state, config, agent)
            for agent in _AGENT_NAMES
        },
        "temperatures": {
            agent: state.custom_temperatures.get(
                agent, getattr(config.temperatures, agent, 0.5)
            )
            for agent in _AGENT_NAMES
        },
        "agent_server_configs": {
            agent: server_configs.get(agent, {
                "llm_base_url": "",
                "api_key": "",
                "context_window": None,
                "effective_context_window": resolve_agent_context_window_default(
                    config, agent
                ),
            })
            for agent in _AGENT_NAMES
        },
        "vision_settings": {
            agent: state.agent_vision_settings.get(agent, True)
            for agent in _AGENT_NAMES
        },
        "literature_config": AgentSettingsProvider.mask_literature_config(
            state.literature_config
        ),
    }


@router.get("/user/agent-default-settings")
async def get_user_agent_default_settings(user_id: str = Depends(require_auth)):
    """Return effective non-secret defaults when no prior browser snapshot exists."""
    config = await resolve_config_for_user(user_id) or SystemConfig()
    empty_state = AnalysisState(
        id="agent-default-settings",
        name="Agent Defaults",
        user_id=user_id,
        initial_instruction="",
    )
    return _agent_settings_payload(empty_state, config)


class MaxRoundsRequest(BaseModel):
    max_rounds: int = Field(ge=1, le=50, default=3)


class RoundWaitRequest(BaseModel):
    round_wait_seconds: int = Field(ge=-1, le=3600, default=DEFAULT_ROUND_WAIT_SECONDS)


class MaxDirectionsPerGateRequest(BaseModel):
    max_directions_per_gate: int = Field(
        ge=0, le=20, default=DEFAULT_MAX_DIRECTIONS_PER_GATE
    )


@router.post("/session/{session_id}/prompts")
async def update_prompts(session_id: str, request: Request, body: PromptUpdateRequest):
    """Update agent prompts"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        state.custom_prompts[body.agent] = body.prompt
        await update_session_cache(session_id, state)
        await async_save_session(session_id, state)
    _invalidate_active_agent_config(session_id, body.agent)

    return APIResponse(success=True, message=f"Prompt updated for {body.agent}")


@router.get("/session/{session_id}/prompts")
async def get_prompts(session_id: str, request: Request):
    """Get current prompts"""
    user_id = getattr(request.state, "user_id", "")
    cfg = await resolve_config_for_user(user_id)
    state = await require_session_read_ownership(session_id=session_id, user_id=user_id)

    prompts = {
        PI_AGENT_NAME: state.custom_prompts.get(PI_AGENT_NAME, cfg.prompts.pi_prompt if cfg else ""),
        "pathology": state.custom_prompts.get("pathology", cfg.prompts.pathology_prompt if cfg else ""),
        "bioinformatics": state.custom_prompts.get("bioinformatics", cfg.prompts.bioinformatics_prompt if cfg else ""),
        "biochemistry": state.custom_prompts.get("biochemistry", cfg.prompts.biochemistry_prompt if cfg else ""),
        "literature": state.custom_prompts.get("literature", cfg.prompts.literature_prompt if cfg else ""),
        "painter": state.custom_prompts.get("painter", cfg.prompts.painter_prompt if cfg else ""),
        "supervisor": state.custom_prompts.get("supervisor", cfg.prompts.supervisor_prompt if cfg else ""),
        "technique": state.custom_prompts.get("technique", ""),
    }
    return prompts


@router.post("/session/{session_id}/models")
async def update_models(session_id: str, request: Request, body: ModelUpdateRequest):
    """Update agent models"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        config = await resolve_config_for_user(user_id) or SystemConfig()
        model_changed = _effective_agent_model(state, config, body.agent) != (
            body.model or ""
        ).strip()
        state.custom_models[body.agent] = body.model
        if model_changed:
            existing = (state.agent_server_configs or {}).get(body.agent, {}) or {}
            if _has_context_state(existing):
                new_server = dict(existing)
                new_server.pop("context_window", None)
                _clear_adaptive_context(new_server)
                new_server["default_context_window"] = resolve_agent_context_window_default(
                    config, body.agent
                )
                state.agent_server_configs[body.agent] = new_server
        await update_session_cache(session_id, state)
        await async_save_session(session_id, state)
    _invalidate_active_agent_config(session_id, body.agent)

    return APIResponse(success=True, message=f"Model updated for {body.agent}")


@router.get("/session/{session_id}/models")
async def get_models(session_id: str, request: Request):
    """Get current models"""
    user_id = getattr(request.state, "user_id", "")
    cfg = await resolve_config_for_user(user_id)
    state = await require_session_ownership(session_id=session_id, user_id=user_id)

    resolved_config = cfg or SystemConfig()
    return {
        agent: resolve_agent_model(state, resolved_config, agent)
        for agent in _AGENT_NAMES
    }


@router.post("/session/{session_id}/temperatures")
async def update_temperatures(session_id: str, request: Request, body: TemperatureUpdateRequest):
    """Update agent temperature"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        state.custom_temperatures[body.agent] = body.temperature
        await update_session_cache(session_id, state)
        await async_save_session(session_id, state)
    _invalidate_active_agent_config(session_id, body.agent)

    return APIResponse(success=True, message=f"Temperature updated for {body.agent}: {body.temperature}")


@router.get("/session/{session_id}/temperatures")
async def get_temperatures(session_id: str, request: Request):
    """Get current temperatures - uses centralized config with custom overrides"""
    user_id = getattr(request.state, "user_id", "")
    cfg = await resolve_config_for_user(user_id)
    state = await require_session_ownership(session_id=session_id, user_id=user_id)

    base_temps = cfg.temperatures if cfg else AgentTemperatures()
    merged = base_temps.merge_custom(state.custom_temperatures)
    return merged.model_dump()


@router.post("/session/{session_id}/vision-settings")
async def update_vision_settings(session_id: str, request: Request, body: VisionSettingUpdateRequest):
    """Update agent vision capability setting"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        state.agent_vision_settings[body.agent] = body.vision_enabled
        await update_session_cache(session_id, state)
        await async_save_session(session_id, state)
    _invalidate_active_agent_config(session_id, body.agent)

    return APIResponse(success=True, message=f"Vision setting updated for {body.agent}: {body.vision_enabled}")


@router.get("/session/{session_id}/vision-settings")
async def get_vision_settings(session_id: str, request: Request):
    """Get agent vision capability settings"""
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)

    return {"vision_settings": state.agent_vision_settings}


@router.post("/session/{session_id}/max-rounds")
async def update_max_rounds(session_id: str, request: Request, body: MaxRoundsRequest):
    """Update maximum analysis rounds"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        reject_pause_landing(workflows.get(session_id))
        state.max_rounds = body.max_rounds
        await update_session_cache(session_id, state)
        await async_save_session(session_id, state)

    return APIResponse(success=True, message=f"Max rounds updated to {body.max_rounds}")


@router.get("/session/{session_id}/max-rounds")
async def get_max_rounds(session_id: str, request: Request):
    """Get current max rounds setting"""
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)
    return {"max_rounds": state.max_rounds}


@router.post("/session/{session_id}/max-directions-per-gate")
async def update_max_directions_per_gate(
    session_id: str, request: Request, body: MaxDirectionsPerGateRequest
):
    """Cap how many directions one PI-decide gate may commit to (0 = no cap)."""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        reject_pause_landing(workflows.get(session_id))
        state.max_directions_per_gate = body.max_directions_per_gate
        await update_session_cache(session_id, state)
        await async_save_session(session_id, state)

    limit = body.max_directions_per_gate
    return APIResponse(
        success=True,
        message=(
            "Per-gate direction cap removed" if limit == 0
            else f"Per-gate direction cap updated to {limit}"
        ),
    )


@router.get("/session/{session_id}/max-directions-per-gate")
async def get_max_directions_per_gate(session_id: str, request: Request):
    """Get the current per-gate direction cap (0 = no cap)."""
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)
    return {"max_directions_per_gate": state.max_directions_per_gate}


@router.post("/session/{session_id}/independent-reviewer")
async def update_independent_reviewer(
    session_id: str, request: Request, body: IndependentReviewerRequest,
):
    """Enable prospective independent Supervisor review for this session."""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        reject_pause_landing(workflows.get(session_id))
        transaction = StateTransaction(state)
        try:
            state.independent_reviewer_enabled = bool(body.enabled)
            await state.increment_version()
            await update_session_cache(session_id, state)
            saved = await async_save_session(session_id, state, force=True)
            if saved is not True:
                raise RuntimeError("session save refused")
        except BaseException as exc:
            transaction.rollback(exc)
            await update_session_cache(session_id, state)
            raise HTTPException(
                503, "The reviewer setting could not be saved",
            ) from exc
    return APIResponse(
        success=True,
        message=(
            "Independent reviewer enabled"
            if body.enabled else "Independent reviewer disabled"
        ),
        data={"independent_reviewer_enabled": body.enabled},
    )


@router.get("/session/{session_id}/independent-reviewer")
async def get_independent_reviewer(session_id: str, request: Request):
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_read_ownership(
        session_id=session_id, user_id=user_id,
    )
    return {
        "independent_reviewer_enabled": bool(
            state.independent_reviewer_enabled
        )
    }


@router.post("/session/{session_id}/round-wait")
async def update_round_wait(session_id: str, request: Request, body: RoundWaitRequest):
    """Update round wait countdown seconds (-1=manual, 0=no wait, positive=countdown)"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        reject_pause_landing(workflows.get(session_id))
        state.round_wait_seconds = body.round_wait_seconds
        await update_session_cache(session_id, state)
        await async_save_session(session_id, state)

    return APIResponse(success=True, message=f"Round wait updated to {body.round_wait_seconds}s")


_MANDATE_GATES = (
    "plan_review", "plan_revision", "annotation", "direction",
    "round_acceptance", "integration",
)


@router.get("/session/{session_id}/mandate")
async def get_research_mandate(session_id: str, request: Request):
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_read_ownership(
        session_id=session_id, user_id=user_id,
    )
    return {"research_mandate": state.research_mandate.model_dump(mode="json")}


@router.post("/session/{session_id}/mandate")
async def update_research_mandate(
    session_id: str, request: Request, body: MandateUpdateRequest,
):
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    ids = [line.id for line in body.red_lines]
    if len(set(ids)) != len(ids):
        raise HTTPException(400, "red line ids must be unique")
    reserved = []
    for gate in body.reserved_decisions:
        if gate not in _MANDATE_GATES:
            raise HTTPException(400, f"{gate!r} is not a Phase 1 gate")
        if gate not in reserved:
            reserved.append(gate)
    async with get_receipt_lock(session_id), get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        reject_pause_landing(workflows.get(session_id))
        transaction = StateTransaction(state)
        updated = state.research_mandate.model_copy(deep=True)
        updated.version = int(updated.version) + 1
        updated.objective = body.objective
        updated.constraints = list(body.constraints)
        updated.red_lines = [line.model_copy(deep=True) for line in body.red_lines]
        updated.reserved_decisions = reserved
        updated.autonomy = body.autonomy
        updated.soft_escalation_timeout_seconds = (
            body.soft_escalation_timeout_seconds
        )
        if "unattended_hard_wait_seconds" in body.model_fields_set:
            updated.unattended_hard_wait_seconds = (
                body.unattended_hard_wait_seconds
            )
        updated.cohort_authorization = (
            body.cohort_authorization.model_copy(deep=True)
            if body.cohort_authorization is not None else None
        )
        if "budget" in body.model_fields_set:
            from backend.models.schemas import RunBudget

            if body.budget is None:
                current = updated.budget or RunBudget()
                updated.budget = RunBudget(
                    max_additional_cycles=current.max_additional_cycles,
                    max_direction_rounds=None,
                    max_wall_clock_minutes=None,
                )
            else:
                current = updated.budget or RunBudget()
                supplied = body.budget.model_fields_set
                updated.budget = RunBudget(
                    max_additional_cycles=(
                        body.budget.max_additional_cycles
                        if "max_additional_cycles" in supplied
                        else current.max_additional_cycles
                    ),
                    max_direction_rounds=(
                        body.budget.max_direction_rounds
                        if "max_direction_rounds" in supplied
                        else current.max_direction_rounds
                    ),
                    max_wall_clock_minutes=(
                        body.budget.max_wall_clock_minutes
                        if "max_wall_clock_minutes" in supplied
                        else current.max_wall_clock_minutes
                    ),
                )
        updated.updated_at = datetime.now(timezone.utc)
        if ("unattended_hard_wait_seconds" in body.model_fields_set
                and updated.unattended_hard_wait_seconds is None):
            from backend.services.unattended_policy import revoke_unattended_timers
            revoke_unattended_timers(state)
        state.research_mandate = updated
        await state.increment_version()
        try:
            await update_session_cache(session_id, state)
            await require_session_write(async_save_session(session_id, state, force=True))
        except BaseException as exc:
            transaction.rollback(exc)
            await update_session_cache(session_id, state)
            raise HTTPException(503, "Could not persist the research mandate")
    return APIResponse(
        success=True,
        message="Research mandate updated; changes apply at the next gate",
        data={"research_mandate": updated.model_dump(mode="json")},
    )


@router.post("/session/{session_id}/literature-config")
async def update_literature_config(session_id: str, request: Request, body: LiteratureConfigRequest):
    """Update literature agent configuration"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        incoming = {
            "mode": body.mode,
            "deep_research_model": body.deep_research_model,
            "deep_research_llm_base_url": _validated_optional_url(
                body.deep_research_llm_base_url, "deep_research_llm_base_url"
            ),
            "deep_research_api_key": body.deep_research_api_key,
            "google_api_key": body.google_api_key,
            "pubmed_email": body.pubmed_email,
            "max_search_rounds": body.max_search_rounds,
        }
        state.literature_config = AgentSettingsProvider.resolve_literature_config_update(
            state.literature_config or {},
            incoming,
        )
        await update_session_cache(session_id, state)
        await async_save_session(session_id, state)
    _invalidate_active_agent_config(session_id, "literature")

    return APIResponse(success=True, message=f"Literature config updated: mode={body.mode}")


@router.get("/session/{session_id}/literature-config")
async def get_literature_config(session_id: str, request: Request):
    """Get current literature agent configuration (API keys masked)"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)
    return AgentSettingsProvider.mask_literature_config(state.literature_config)


@router.post("/session/{session_id}/agent-server-config")
async def update_agent_server_config(session_id: str, request: Request, body: AgentServerConfigRequest):
    """Update per-agent LLM server configuration"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        config = await resolve_config_for_user(user_id) or SystemConfig()
        existing = (state.agent_server_configs or {}).get(body.agent, {}) or {}
        fields_set = body.model_fields_set
        body_url = (
            _validated_optional_url(body.llm_base_url, "llm_base_url")
            if "llm_base_url" in fields_set
            else (existing.get("llm_base_url") or existing.get("base_url") or "")
        )
        new_url, incoming_key, endpoint_changed = _update_server_values(
            state,
            config,
            body.agent,
            existing,
            body_url,
            body.api_key,
            fields_set,
        )
        new_config = {
            "llm_base_url": new_url,
            "api_key": incoming_key,
        }
        _copy_agent_proxy(existing, new_config)
        _copy_context_sidecar(existing, new_config)
        if "context_window" not in body.model_fields_set:
            if "context_window" in existing:
                new_config["context_window"] = existing["context_window"]
        elif body.context_window is not None:
            new_config["context_window"] = body.context_window
        if endpoint_changed or "context_window" in body.model_fields_set:
            _clear_adaptive_context(new_config)
        if "context_window" in body.model_fields_set and body.context_window is None:
            config = await resolve_config_for_user(user_id) or SystemConfig()
            new_config["default_context_window"] = resolve_agent_context_window_default(
                config, body.agent
            )
        state.agent_server_configs[body.agent] = new_config
        await update_session_cache(session_id, state)
        await async_save_session(session_id, state)
    _invalidate_active_agent_config(session_id, body.agent)

    return APIResponse(success=True, message=f"Server config for {body.agent} updated")


@router.get("/session/{session_id}/agent-server-config")
async def get_agent_server_configs(session_id: str, request: Request):
    """Get per-agent LLM server configurations (API keys masked)"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)
    config = await resolve_config_for_user(user_id) or SystemConfig()
    return _masked_agent_server_configs(state, config)


@router.get("/session/{session_id}/agent-settings")
async def get_agent_settings(session_id: str, request: Request):
    """Return the authoritative settings displayed by the Agents page."""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    config = await resolve_config_for_user(user_id) or SystemConfig()
    state = await require_session_read_ownership(session_id=session_id, user_id=user_id)
    return _agent_settings_payload(state, config)


@router.post("/session/{session_id}/agent-settings")
async def update_agent_settings(
    session_id: str,
    request: Request,
    body: AgentSettingsUpdateRequest,
):
    """Atomically persist every editable setting for one agent."""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        config = await resolve_config_for_user(user_id) or SystemConfig()
        existing_server = (state.agent_server_configs or {}).get(body.agent, {}) or {}
        fields_set = body.model_fields_set
        body_url = (
            _validated_optional_url(body.llm_base_url, "llm_base_url")
            if "llm_base_url" in fields_set
            else (existing_server.get("llm_base_url") or existing_server.get("base_url") or "")
        )
        model_changed = _effective_agent_model(state, config, body.agent) != (
            body.model or ""
        ).strip()
        validated_url, incoming_key, endpoint_changed = _update_server_values(
            state,
            config,
            body.agent,
            existing_server,
            body_url,
            body.api_key,
            fields_set,
        )
        context_window_explicit = "context_window" in fields_set

        state.custom_prompts[body.agent] = body.prompt
        state.custom_models[body.agent] = body.model
        state.custom_temperatures[body.agent] = body.temperature
        new_server = {
            "llm_base_url": validated_url,
            "api_key": incoming_key,
        }
        _copy_agent_proxy(existing_server, new_server)
        if not model_changed and not endpoint_changed:
            _copy_context_sidecar(existing_server, new_server)
        elif _has_context_state(existing_server):
            new_server["default_context_window"] = resolve_agent_context_window_default(
                config, body.agent
            )

        if not context_window_explicit and not model_changed and not endpoint_changed:
            if "context_window" in existing_server:
                new_server["context_window"] = existing_server["context_window"]
        elif context_window_explicit and body.context_window is not None:
            new_server["context_window"] = body.context_window
        if model_changed or endpoint_changed or context_window_explicit:
            _clear_adaptive_context(new_server)
        if context_window_explicit and body.context_window is None:
            new_server["default_context_window"] = resolve_agent_context_window_default(
                config, body.agent
            )
        state.agent_server_configs[body.agent] = new_server
        state.agent_vision_settings[body.agent] = body.vision_enabled

        if body.agent == "literature" and body.literature_config is not None:
            literature = body.literature_config
            incoming_literature = literature.model_dump()
            incoming_literature["deep_research_llm_base_url"] = _validated_optional_url(
                literature.deep_research_llm_base_url,
                "deep_research_llm_base_url",
            )
            state.literature_config = AgentSettingsProvider.resolve_literature_config_update(
                state.literature_config or {},
                incoming_literature,
            )

        await update_session_cache(session_id, state)
        _invalidate_active_agent_config(session_id, body.agent)
        await async_save_session(session_id, state)

        default_settings_saved = True
        if body.save_as_user_default:
            try:
                db = await get_db()
                async with agent_default_secrets_lock(user_id):
                    defaults = await load_agent_default_secrets(db, user_id)
                    agent_api_keys = defaults.setdefault("agent_api_keys", {})
                    if incoming_key:
                        agent_api_keys[body.agent] = incoming_key
                    else:
                        agent_api_keys.pop(body.agent, None)
                    if body.agent == "literature":
                        saved_literature = defaults.setdefault("literature", {})
                        current_literature = state.literature_config or {}
                        saved_literature["deep_research_api_key"] = current_literature.get(
                            "deep_research_api_key", ""
                        )
                        saved_literature["google_api_key"] = current_literature.get(
                            "google_api_key", ""
                        )
                    await save_agent_default_secrets(db, user_id, defaults)
            except Exception:
                default_settings_saved = False
                logger.exception("Failed to persist Agent defaults for user %s", user_id)

    config = await resolve_config_for_user(user_id) or SystemConfig()
    response = _agent_settings_payload(state, config)
    response["default_settings_saved"] = default_settings_saved
    return response
