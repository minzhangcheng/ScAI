"""Shared per-agent LLM configuration resolution.

All readers of the session configuration use the same precedence:

1. an explicit value recorded on the session for that agent,
2. the effective default carried by the session's ConfigV1 snapshot (the
   template the analysis was created from),
3. the installation configuration.

The two important safety rules live here as well:

* an endpoint and its key are one group.  A custom endpoint without a key of
  its own falls back to the next group as a *pair*; the installation key is
  never paired with a host the operator did not configure.
* a proxy is either explicitly selected for the endpoint or inherited from the
  installation, and inherited proxies are only used where they are applicable.
"""
from __future__ import annotations

import ipaddress
import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_UNROUTABLE_HOST_SUFFIXES = (".local", ".localhost", ".internal")


def endpoint_bypasses_global_proxy(url: str) -> bool:
    """Return whether a per-agent endpoint must remain directly reachable."""
    try:
        parsed = urlparse(url if "://" in url else f"//{url}")
        host = (parsed.hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost" or host.endswith(_UNROUTABLE_HOST_SUFFIXES):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "." not in host
    return bool(
        address.is_loopback
        or address.is_private
        or address.is_link_local
        or address.is_unspecified
    )


def agent_endpoint_lacks_credential(
    agent_url: str,
    agent_key: str,
    global_url: str,
    global_key: str,
) -> bool:
    """Report a custom endpoint whose key is absent or installation-owned."""
    return bool(agent_url) and agent_url != global_url and (
        not agent_key or agent_key == global_key
    )


@dataclass(frozen=True)
class AgentTransport:
    """Effective transport values for one agent."""

    model: str
    llm_base_url: str
    api_key: str = field(repr=False)
    proxy_url: Optional[str] = field(repr=False)
    endpoint_origin: str
    used_pair_fallback: bool = False


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _snapshot(state: Any) -> Mapping[str, Any]:
    return _mapping(getattr(state, "config_snapshot", None))


def _snapshot_default_llm(state: Any) -> Mapping[str, Any]:
    return _mapping(_mapping(_snapshot(state).get("api_config")).get("default_llm"))


def _snapshot_agent(state: Any, agent: str) -> Mapping[str, Any]:
    return _mapping(_mapping(_snapshot(state).get("agents")).get(agent))


def _server_config(state: Any, agent: str) -> Mapping[str, Any]:
    return _mapping(_mapping(getattr(state, "agent_server_configs", None)).get(agent))


def _clean(value: Any) -> str:
    return str(value or "").strip()


def resolve_agent_model(state: Any, config: Any, agent: str) -> str:
    """Resolve the model using session > template > installation precedence."""
    custom_models = _mapping(getattr(state, "custom_models", None))
    if agent in custom_models:
        return _clean(custom_models.get(agent))

    snapshot_agent = _snapshot_agent(state, agent)
    if snapshot_agent.get("model") is not None:
        # Explicit per-agent template value, including an empty disable.
        return _clean(snapshot_agent.get("model"))

    server = _server_config(state, agent)
    server_model_present = "model" in server and server.get("model") is not None
    server_model = _clean(server.get("model")) if server_model_present else ""

    default_model = _clean(_snapshot_default_llm(state).get("model"))
    if server_model:
        return server_model
    if default_model:
        # A present-but-empty per-agent model next to a non-empty global model
        # is an explicit disable: the old builder only baked "" here for that
        # case, never for a non-empty global default.
        return "" if server_model_present else default_model
    # An old builder baked the (empty) global model into every agent.  That
    # value means inherit, not disable; explicit per-agent disables are
    # recorded in custom_models or the template snapshot above.  This also
    # covers a missing per-agent entry.
    return _clean(getattr(getattr(config, "models", None), f"{agent}_model", ""))


def _snapshot_secret(value: Any) -> str:
    """Decode a sealed snapshot value; plaintext legacy values pass through."""
    text = _clean(value)
    if not text:
        return ""
    from backend.utils.secret_redaction import open_secret

    return _clean(open_secret(text))


def snapshot_agent_pair(state: Any, agent: str) -> Tuple[str, str]:
    """Return the template's effective (endpoint, key) pair."""
    default_llm = _snapshot_default_llm(state)
    default_url = _clean(default_llm.get("llm_base_url"))
    default_key = _snapshot_secret(default_llm.get("api_key"))
    agent_override = _snapshot_agent(state, agent)
    agent_url = _clean(agent_override.get("llm_base_url"))
    agent_key = _snapshot_secret(agent_override.get("api_key"))

    if agent_url:
        if agent_key:
            return agent_url, agent_key
        if agent_url == default_url and default_key:
            return agent_url, default_key
        return agent_url, ""
    if agent_key:
        return default_url or "", agent_key
    return default_url, default_key


def _instance_pair(config: Any) -> Tuple[str, str]:
    api = getattr(config, "api", None)
    return _clean(getattr(api, "llm_base_url", "")), _clean(getattr(api, "api_key", ""))


def resolve_agent_transport(state: Any, config: Any, agent: str) -> AgentTransport:
    """Pick the first usable endpoint/key group, retaining its proxy policy."""
    instance_url, instance_key = _instance_pair(config)
    template_url, template_key = snapshot_agent_pair(state, agent)
    server = _server_config(state, agent)
    session_url = _clean(server.get("llm_base_url") or server.get("base_url"))
    session_key = _clean(server.get("api_key"))
    candidates = []
    if session_url or session_key:
        url = session_url or template_url or instance_url
        key = session_key or (template_key if url == template_url else "")
        candidates.append(("session", url, key))
    if template_url or template_key:
        candidates.append(("template", template_url or instance_url, template_key))
    candidates.append(("installation", instance_url, instance_key))
    fallback = False
    for origin, url, key in candidates:
        if origin != "installation" and agent_endpoint_lacks_credential(
            url, key, instance_url, instance_key
        ):
            fallback = True
            continue
        if url == instance_url and not key:
            key = instance_key
        break
    if fallback:
        logger.warning("[%s] agent %s uses the %s transport after an incomplete endpoint/key pair",
                       getattr(state, "id", ""), agent, origin)
    return AgentTransport(
        model=resolve_agent_model(state, config, agent),
        llm_base_url=url, api_key=key, proxy_url=_resolve_proxy(state, config, agent, url, origin),
        endpoint_origin=origin, used_pair_fallback=fallback,
    )


def _snapshot_proxy(state: Any) -> str:
    return _snapshot_secret(_snapshot_default_llm(state).get("proxy_url"))


def _resolve_proxy(
    state: Any,
    config: Any,
    agent: str,
    effective_url: str,
    origin: str,
) -> Optional[str]:
    """Choose an explicit, template, or inherited proxy and judge its use."""
    server_proxy = _snapshot_secret(
        _server_config(state, agent).get("proxy_url")
    )
    if server_proxy:
        return server_proxy

    # A loopback/private/unroutable endpoint must remain directly reachable
    # even when the installation (or template) configures a proxy.
    bypass = endpoint_bypasses_global_proxy(effective_url)

    template_proxy = _snapshot_proxy(state)
    if template_proxy and origin != "installation":
        # The template's proxy is the session's explicit choice for the
        # template/session group.  It is still not applied to an endpoint that
        # must remain directly reachable.  A fallback to the installation
        # group inherits the installation's proxy instead.
        return None if bypass else template_proxy

    install_proxy = _clean(getattr(getattr(config, "api", None), "proxy_url", ""))
    if not install_proxy:
        return None
    return None if bypass else install_proxy
