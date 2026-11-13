"""Single construction point for new executable sessions."""
from __future__ import annotations

from typing import Any


def mark_new_session_state(state: Any) -> Any:
    """Stamp the canonical plan format on a newly created session."""
    state.plan_format = "text"
    return state


def new_session_state(**kwargs: Any) -> Any:
    """Create a new session whose plan format is explicit, not defaulted.

    ``AnalysisState.plan_format`` intentionally defaults to the legacy/read-only
    value so missing markers in persisted sessions stay structured.  Every new
    session factory must call this helper (or ``mark_new_session_state`` for an
    already-constructed object) so text sessions never rely on that default.
    """
    from backend.models.schemas import AnalysisState

    kwargs["plan_format"] = "text"
    return mark_new_session_state(AnalysisState(**kwargs))
