"""Resolve a configured agent name to its model and endpoint."""
from __future__ import annotations

from typing import Any


def resolve_agent_model_identity(
    agent_name: str, *, provider: Any = None, agent: Any = None,
) -> tuple[str, str]:
    """Best-effort configured model and endpoint for an agent name.

    Resolution is a diagnostic for failure messages: provider lookups and
    attribute access must never mask the original error.
    """
    model = ""
    client = None
    if provider is not None:
        try:
            model = str(provider.get_model(agent_name) or "").strip()
        except Exception:
            model = ""
        try:
            client = provider.get_llm_client(agent_name)
        except Exception:
            client = None
    if not model and agent is not None:
        try:
            model = str(getattr(agent, "model", "") or "").strip()
        except Exception:
            model = ""
        if model:
            try:
                client = getattr(agent, "llm_client", None)
            except Exception:
                client = None
    if not model:
        return "", ""
    if client is None and agent is not None:
        try:
            client = getattr(agent, "llm_client", None)
        except Exception:
            client = None
    try:
        llm_server = str(getattr(client, "base_url", "") or "")
    except Exception:
        llm_server = ""
    return model, llm_server
