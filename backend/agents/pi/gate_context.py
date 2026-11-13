"""Shared nonlegacy gate prompt context."""
from __future__ import annotations

from typing import Any, Dict

from backend.models.schemas import AnalysisState, ResearchMandate
from backend.services.research_mandate import prompt_mandate_lines


def snapshots_available() -> bool:
    try:
        from backend.config import snapshots_enabled

        return bool(snapshots_enabled())
    except Exception:
        return False


def render_gate_context(
    state: AnalysisState,
    gate: str,
    *,
    mandate: ResearchMandate | None = None,
    gate_context: Dict[str, Any] | None = None,
) -> str:
    mandate = mandate or getattr(state, "research_mandate", ResearchMandate())
    context = gate_context or {}
    round_number = context.get("round_number", getattr(state, "current_round", 0))
    stage = context.get("stage", "")
    availability = (
        "Decision snapshots are unavailable; escalate more readily at upstream gates."
        if not snapshots_available()
        else "Decision snapshots are available."
    )
    if gate in {"plan_review", "plan_revision"}:
        availability = (
            "Decision snapshots are not captured before plan review; "
            "a plan decision cannot be restored from a snapshot."
        )
    return "\n".join([
        prompt_mandate_lines(mandate),
        f"Gate: {gate}",
        f"Round: {round_number}",
        f"Stage: {stage}",
        availability,
    ])
