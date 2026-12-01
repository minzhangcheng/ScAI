"""Configuration import/export core functions.

apply_config_to_session: Create a new AnalysisState from a ConfigV1 object.
export_session_to_config: Export an existing AnalysisState to ConfigV1 JSON.
"""
import logging
import re
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from backend.models.config_schema import ConfigV1, AgentOverride, FileEntry, GroupEntry, IndicatorEntry, AGENT_NAMES
from backend.models.schema_parts.mandate import ResearchMandate
from backend.models.schemas import AnalysisState, TaskStatus, TreatmentGroup, DataFile, BiochemistryIndicator
from backend.config import get_session_dir
from backend.utils.secret_redaction import (
    open_secret,
    sanitize_url_credentials,
)

logger = logging.getLogger(__name__)


def _config_pair(
    override: AgentOverride,
    default_llm,
) -> Tuple[str, str]:
    """Resolve one agent's (endpoint, key) group from a ConfigV1 template.

    Endpoint and key are never mixed across groups.  A per-agent custom endpoint
    without its own key falls back to the template's complete default pair; an
    explicitly supplied key with no endpoint belongs to the template gateway
    (or, when the template has none, to the installation gateway the runtime
    inherits).
    """
    default_url = str(default_llm.llm_base_url or "").strip()
    default_key = str(default_llm.api_key or "").strip()
    agent_url = str(override.llm_base_url or "").strip()
    agent_key = str(override.api_key or "").strip()

    if agent_url:
        if agent_key:
            # Both values are explicit in the submitted template.  Accept the
            # user's own key even if it happens to equal the default; this is
            # a submission, not an automatic pairing decision.
            return agent_url, agent_key
        if agent_url == default_url and default_key:
            return agent_url, default_key
        # Endpoint without a key of its own: use the whole default group
        # rather than inventing a cross-gateway pairing.
        return default_url, default_key
    if agent_key:
        return default_url, agent_key
    return default_url, default_key


def _config_agent_model(override: AgentOverride, default_llm) -> Optional[str]:
    """Template model for one agent, or ``None`` when it inherits.

    An explicit per-agent ``""`` disables the agent.  An empty *global* model
    is not a disable: it means the template left the model to the destination
    installation.
    """
    if override.model is not None:
        return str(override.model).strip()
    default_model = str(default_llm.model or "").strip()
    return default_model or None


class CohortGrantExportError(ValueError):
    """An excluded-group grant reference cannot be exported as one group key.

    The mandate editor accepts a group id or a group name.  Export must turn
    that reference into exactly one portable config key; a reference that is
    empty, unknown or ambiguous is user-actionable and is reported as a scoped
    error instead of silently dropping the grant.
    """

    def __init__(self, reference: str, reason: str = "unresolved"):
        self.reference = str(reference)
        self.reason = reason
        super().__init__(
            f"Cannot export cohort grant reference {self.reference!r}: {reason}"
        )


def build_agent_server_configs(config: ConfigV1) -> Dict[str, Dict[str, Any]]:
    """Build per-agent LLM server config dict (llm_base_url, api_key, model).

    The endpoint key must be ``llm_base_url``: every consumer reads that name
    (``AgentSettingsProvider.get_llm_client``, ``agent_llm.get_agent_llm_client``),
    so writing ``base_url`` here silently dropped the endpoint while keeping the
    key that goes with it — an imported configuration then sent the user's
    per-agent key to whatever global endpoint the destination happened to have
    configured.
    """
    default_llm = config.api_config.default_llm
    result: Dict[str, Dict[str, Any]] = {}
    for name in AGENT_NAMES:
        ov = (config.agents or {}).get(name) or AgentOverride()
        llm_base_url, api_key = _config_pair(ov, default_llm)
        entry: Dict[str, Any] = {
            "llm_base_url": llm_base_url,
            "api_key": api_key,
        }
        model = _config_agent_model(ov, default_llm)
        if model is not None:
            entry["model"] = model
        entry["temperature"] = float(
            ov.temperature if ov.temperature is not None else 0.7
        )
        if ov.context_window is not None:
            entry["context_window"] = int(ov.context_window)
        result[name] = entry
    return result


def apply_resolved_mandate_defaults(state: AnalysisState, config: Any) -> None:
    """Apply the resolved user config's default mandate policy to a new session.

    Pure config-to-state conversion must not read a global or another user's
    settings; callers resolve the configuration first and pass it in.
    """
    from backend.models.schemas import ResearchMandate

    current = getattr(state, "research_mandate", None) or ResearchMandate()
    state.research_mandate = ResearchMandate(
        version=current.version,
        objective_id=current.objective_id,
        objective=current.objective or str(state.initial_instruction or ""),
        autonomy=getattr(config, "default_autonomy_mode", current.autonomy),
        soft_escalation_timeout_seconds=int(
            getattr(
                config,
                "default_soft_escalation_timeout_seconds",
                current.soft_escalation_timeout_seconds,
            )
        ),
    )


def apply_config_to_session(config: ConfigV1, user_id: str = "") -> AnalysisState:
    """Create a new pending AnalysisState from a ConfigV1 configuration.

    Returns a session with all config fields populated but no files uploaded.
    Treatment groups get new UUIDs; files get placeholder entries.
    """
    # Map group keys -> UUIDs
    group_key_to_uuid: Dict[str, str] = {}
    treatment_groups: List[TreatmentGroup] = []
    for g in config.data.groups:
        gid = str(uuid.uuid4())
        group_key_to_uuid[g.key] = gid
        treatment_groups.append(TreatmentGroup(
            id=gid,
            name=g.name,
            description=g.description,
            sample_count=g.sample_count,
            order=g.order,
        ))

    # Create placeholder data files (user must upload actual data later)
    data_files: List[DataFile] = []
    for f in config.data.files:
        group_uuid = group_key_to_uuid.get(f.group) if f.group else None
        data_files.append(DataFile(
            id=str(uuid.uuid4()),
            filename=f.filename or Path(f.local_path).name,
            file_path="",  # Placeholder — user must upload
            section=f.section,
            data_type=f.data_type,
            group_id=group_uuid,
            sample_number=f.sample_number,
            description=f.description,
        ))

    # Create biochemistry indicators
    indicators: List[BiochemistryIndicator] = []
    for ind in config.data.indicators:
        group_uuid = group_key_to_uuid.get(ind.group) if ind.group else None
        indicators.append(BiochemistryIndicator(
            id=str(uuid.uuid4()),
            indicator=ind.indicator,
            value=ind.value,
            unit=ind.unit,
            origin=ind.origin,
            reference_range=ind.reference_range,
            interpretation=ind.interpretation,
            group_id=group_uuid,
            sample_number=ind.sample_number,
        ))

    # Build literature config in the state
    lit = config.api_config.literature
    literature_config: Dict[str, Any] = {
        "mode": lit.mode,
        "deep_research_model": lit.deep_research_model or "o4-mini-deep-research",
        "deep_research_llm_base_url": lit.deep_research_llm_base_url or "",
        "deep_research_api_key": lit.deep_research_api_key or "",
        "google_api_key": lit.google_api_key or "",
        "pubmed_email": lit.pubmed_email or "",
        "max_search_rounds": lit.max_search_rounds or 20,
    }

    # Apply fallback server_config for ALL agents
    agent_server_configs = build_agent_server_configs(config)
    custom_models: Dict[str, str] = {}
    custom_prompts: Dict[str, str] = {}
    custom_temperatures: Dict[str, float] = {}
    agent_vision_settings: Dict[str, bool] = {}

    for name in AGENT_NAMES:
        ov = (config.agents or {}).get(name) or AgentOverride()
        if ov.model is not None:
            custom_models[name] = ov.model
        if ov.custom_prompt is not None:
            # An explicit empty prompt is a clear, not an omission.
            custom_prompts[name] = ov.custom_prompt
        if ov.temperature is not None:
            custom_temperatures[name] = ov.temperature
        if ov.vision is not None:
            agent_vision_settings[name] = ov.vision

    from backend.services.session_factory import new_session_state
    state = new_session_state(
        id=str(uuid.uuid4()),
        user_id=user_id,
        name=config.analysis.name,
        initial_instruction=config.analysis.initial_instruction,
        round_wait_seconds=config.analysis.round_wait_seconds,
        max_rounds=(
            config.analysis.max_rounds
            if config.analysis.max_rounds is not None
            else AnalysisState.model_fields["max_rounds"].default
        ),
        status=TaskStatus.PENDING,
        treatment_groups=treatment_groups,
        data_files=data_files,
        biochemistry_indicators=indicators,
        custom_prompts=custom_prompts,
        custom_models=custom_models,
        custom_temperatures=custom_temperatures,
        agent_server_configs=agent_server_configs,
        literature_config=literature_config,
        agent_vision_settings=agent_vision_settings,
        artifact_registry_version=1,
    )

    if config.research_mandate is not None:
        state.research_mandate = _remap_mandate_groups(config.research_mandate, group_key_to_uuid)

    # Write config_snapshot after creation
    state.config_snapshot = config.model_dump(mode="json", exclude_none=False)

    return state


def _remap_mandate_groups(mandate: ResearchMandate, mapping: dict[str, str]) -> ResearchMandate:
    copied = mandate.model_copy(deep=True)
    grants = copied.cohort_authorization
    if grants:
        grants.allowed_excluded_groups = [mapping[key] for key in grants.allowed_excluded_groups]
    return copied


def _portable_grant_group_key(
    state: AnalysisState, reference: Any, uuid_to_key: Dict[str, str],
) -> str:
    """Match the cohort gate's exact-ID precedence and require unique names."""
    from backend.services.cohort_design import normalize_regrouping

    text = " ".join(str(reference or "").split())
    group_id = text
    if text not in uuid_to_key:
        name = normalize_regrouping(text)
        matches = {group.id for group in state.treatment_groups
                   if name and normalize_regrouping(group.name) == name}
        if len(matches) != 1:
            raise CohortGrantExportError(reference, "ambiguous" if matches else "unresolved")
        group_id = matches.pop()
    key = uuid_to_key.get(group_id)
    if not key:
        raise CohortGrantExportError(reference, "unresolved")
    return key


def _portable_local_path(session_id: str, data_file: DataFile) -> str:
    """Return a bound file path relative to its session root."""
    if data_file.file_path:
        try:
            return str(
                Path(data_file.file_path).resolve().relative_to(
                    get_session_dir(session_id).resolve()
                )
            )
        except (OSError, ValueError):
            pass
    return ""


_EXPORTED_AGENT_FIELDS = (
    "model",
    "llm_base_url",
    "custom_prompt",
    "temperature",
    "vision",
    "context_window",
)


def _safe_export_url(value: Any, label: str) -> Optional[str]:
    """Return an exportable URL, dropping one that embeds authentication data."""
    text, dropped = sanitize_url_credentials(value)
    if dropped:
        logger.warning(
            "Config export: dropped %s because the URL embeds authentication data",
            label,
        )
        return None
    return text or None


def _snapshot_sections(state: AnalysisState) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    snapshot = state.config_snapshot if isinstance(state.config_snapshot, dict) else {}
    api_config = snapshot.get("api_config") if isinstance(snapshot.get("api_config"), dict) else {}
    default_llm = (
        api_config.get("default_llm")
        if isinstance(api_config.get("default_llm"), dict)
        else {}
    )
    agents = snapshot.get("agents") if isinstance(snapshot.get("agents"), dict) else {}
    return snapshot, default_llm, agents


def _export_group_key(name: str, index: int, used: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")[:50]
    if not base:
        base = f"group_{index + 1}"
    key = base
    counter = 1
    while key in used:
        key = f"{base}_{counter}"
        counter += 1
    used.add(key)
    return key


def export_session_to_config(state: AnalysisState) -> Dict[str, Any]:
    """Export an AnalysisState to a ConfigV1-compatible dict.

    The payload is assembled from an explicit whitelist and then validated by
    :class:`ConfigV1`.  Credentials never leave the installation:

    * the schema-required template key is written as an empty string;
    * optional secrets are omitted entirely;
    * a URL that embeds authentication data is cleared and logged, because its
      userinfo cannot be separated from the route.

    A session with a ConfigV1 snapshot exports the snapshot as its template and
    overlays the settings saved afterwards, so edits win over the original
    template.  A legacy session without a snapshot exports only values that are
    provably session overrides; inherited installation values are left for the
    destination to inherit.
    """
    snapshot, default_llm_snap, agents_snap = _snapshot_sections(state)
    has_snapshot = bool(snapshot)

    used_group_keys: set[str] = set()
    uuid_to_key: Dict[str, str] = {}
    groups: List[Dict[str, Any]] = []
    for index, g in enumerate(state.treatment_groups):
        key = _export_group_key(g.name, index, used_group_keys)
        uuid_to_key[g.id] = key
        groups.append({
            "key": key,
            "name": g.name,
            "description": g.description,
            "sample_count": g.sample_count,
            "order": g.order,
        })

    files: List[Dict[str, Any]] = []
    for f in state.data_files:
        entry: Dict[str, Any] = {
            "local_path": _portable_local_path(state.id, f),
            "section": f.section,
            "data_type": f.data_type,
            "description": f.description or "",
        }
        if f.group_id and f.group_id in uuid_to_key:
            entry["group"] = uuid_to_key[f.group_id]
        if f.sample_number:
            entry["sample_number"] = f.sample_number
        if f.filename:
            entry["filename"] = f.filename
        files.append(entry)

    indicators: List[Dict[str, Any]] = []
    for ind in state.biochemistry_indicators:
        entry: Dict[str, Any] = {
            "indicator": ind.indicator,
            "value": ind.value,
            "unit": ind.unit,
            "origin": ind.origin,
        }
        if ind.reference_range:
            entry["reference_range"] = ind.reference_range
        if ind.interpretation:
            entry["interpretation"] = ind.interpretation
        if ind.group_id and ind.group_id in uuid_to_key:
            entry["group"] = uuid_to_key[ind.group_id]
        if ind.sample_number:
            entry["sample_number"] = ind.sample_number
        indicators.append(entry)

    agents: Dict[str, Dict[str, Any]] = {}
    for agent_name in AGENT_NAMES:
        override: Dict[str, Any] = {}
        snapshot_override = (
            agents_snap.get(agent_name)
            if isinstance(agents_snap.get(agent_name), dict)
            else {}
        )
        if has_snapshot:
            for field in _EXPORTED_AGENT_FIELDS:
                value = snapshot_override.get(field)
                if value is None:
                    continue
                if field == "context_window" and (
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value < 8_192
                ):
                    continue
                override[field] = value

        # Saved edits take priority over the original template.
        if agent_name in state.custom_models:
            override["model"] = state.custom_models[agent_name]
        if agent_name in state.custom_prompts:
            override["custom_prompt"] = state.custom_prompts[agent_name]
        if agent_name in state.custom_temperatures:
            override["temperature"] = state.custom_temperatures[agent_name]
        if agent_name in state.agent_vision_settings:
            override["vision"] = state.agent_vision_settings[agent_name]

        server = (state.agent_server_configs or {}).get(agent_name)
        if isinstance(server, dict):
            server_url = str(
                server.get("llm_base_url") or server.get("base_url") or ""
            ).strip()
            if server_url:
                override["llm_base_url"] = server_url
            else:
                # An explicitly empty endpoint means "inherit the template".
                override.pop("llm_base_url", None)
            context_window = server.get("context_window")
            if (
                isinstance(context_window, int)
                and not isinstance(context_window, bool)
                and context_window >= 8_192
            ):
                override["context_window"] = int(context_window)
            else:
                # Legacy sessions may carry a value below ConfigV1's minimum.
                # Omitting it preserves exportability; the destination then
                # uses its own default rather than receiving an invalid value.
                override.pop("context_window", None)
            if not has_snapshot and agent_name not in state.custom_models:
                # A legacy session without a snapshot may carry the old
                # builder's empty global model on every agent.  That value
                # means "inherit", not "disable": explicit per-agent disables
                # are recorded in ``custom_models`` above.
                server_model = str(server.get("model") or "").strip()
                if server_model:
                    override["model"] = server_model
                else:
                    override.pop("model", None)
        elif not has_snapshot:
            override.pop("llm_base_url", None)

        # Baked per-agent copies of the global default are inherited. An
        # explicitly declared override remains agent-specific, even if it
        # happens to have the same value as another agent or the default.
        if has_snapshot:
            if (agent_name not in state.custom_models and not snapshot_override.get("model")
                    and override.get("model") and override.get("model") == default_llm_snap.get("model")):
                override.pop("model", None)
            if not snapshot_override.get("llm_base_url") and override.get("llm_base_url") == default_llm_snap.get("llm_base_url"):
                override.pop("llm_base_url", None)

        cleaned_url = override.get("llm_base_url")
        if cleaned_url is not None:
            exported_url = _safe_export_url(
                cleaned_url, f"agents.{agent_name}.llm_base_url"
            )
            if exported_url:
                override["llm_base_url"] = exported_url
            else:
                override.pop("llm_base_url", None)

        # Credentials are never exported, at agent or template level.
        override.pop("api_key", None)
        if override:
            agents[agent_name] = override

    if has_snapshot:
        default_url = _safe_export_url(
            default_llm_snap.get("llm_base_url"),
            "api_config.default_llm.llm_base_url",
        )
        default_model = str(default_llm_snap.get("model") or "").strip()
        default_proxy = _safe_export_url(
            open_secret(str(default_llm_snap.get("proxy_url") or "")),
            "api_config.default_llm.proxy_url",
        )
    else:
        default_url = None
        default_model = ""
        default_proxy = None
    default_llm_export: Dict[str, Any] = {
        "llm_base_url": default_url or "",
        "api_key": "",
        "model": default_model,
    }
    if default_proxy:
        default_llm_export["proxy_url"] = default_proxy

    lit = state.literature_config or {}
    lit_snapshot = (
        (snapshot.get("api_config") or {}).get("literature")
        if isinstance(snapshot.get("api_config"), dict)
        else None
    )
    lit_snapshot = lit_snapshot if isinstance(lit_snapshot, dict) else {}
    mode = str(lit.get("mode") or lit_snapshot.get("mode") or "disabled")
    if mode not in {"pubmed_llm", "deep_research", "gemini_deep_research", "disabled"}:
        mode = "disabled"
    literature_export: Dict[str, Any] = {
        "mode": mode,
        "deep_research_model": (
            str(lit.get("deep_research_model") or "").strip() or None
        ),
        "deep_research_llm_base_url": _safe_export_url(
            lit.get("deep_research_llm_base_url"),
            "api_config.literature.deep_research_llm_base_url",
        ),
        # Optional secrets are omitted, not written as placeholders.
        "pubmed_email": str(lit.get("pubmed_email") or "").strip() or None,
        "max_search_rounds": int(lit.get("max_search_rounds") or 20),
    }

    analysis_export: Dict[str, Any] = {
        "name": state.name or "Untitled Analysis",
        "initial_instruction": state.initial_instruction or "",
        "round_wait_seconds": state.round_wait_seconds,
    }
    installed_max_rounds = AnalysisState.model_fields["max_rounds"].default
    if state.max_rounds != installed_max_rounds:
        analysis_export["max_rounds"] = state.max_rounds

    config = {
        "schema_version": "1.0",
        "analysis": analysis_export,
        "api_config": {
            "default_llm": default_llm_export,
            "literature": literature_export,
        },
        "data": {
            "groups": groups,
            "files": files,
            "indicators": indicators,
        },
        "agents": agents,
    }
    # The mandate editor accepts both UUIDs and group names. Resolve them with
    # the same rules as the cohort gate before converting to portable keys.
    mandate = state.research_mandate
    grants = mandate.cohort_authorization
    grant_keys = dict(uuid_to_key)
    if grants:
        for ref in grants.allowed_excluded_groups or []:
            grant_keys[ref] = _portable_grant_group_key(state, ref, uuid_to_key)
    config["research_mandate"] = _remap_mandate_groups(mandate, grant_keys).model_dump(mode="json")

    # Validate against the schema and return its whitelisted JSON shape.  This
    # also omits optional values (including unused proxy/template secrets).
    validated = ConfigV1.model_validate(config)
    return validated.model_dump(mode="json", exclude_none=True)
