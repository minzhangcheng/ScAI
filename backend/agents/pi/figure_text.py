"""Pure text helpers for the PI figure prompts.

Kept out of figures.py, which is at its size limit. Neither touches the agent.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


# The only textual booleans accepted at the review boundary. ``bool("false")``
# is True, which had silently turned explicit rejections into approvals.
_STRICT_BOOLEAN_TEXT = {"true": True, "false": False}


def _strict_boolean(value: Any) -> Optional[bool]:
    """Return a JSON boolean or an exact true/false string, else ``None``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _STRICT_BOOLEAN_TEXT:
            return _STRICT_BOOLEAN_TEXT[normalized]
    return None


def parse_figure_review_response(
    data: Any,
    *,
    default_quality_score: int = 5,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Normalize one publication-figure review verdict at the input boundary.

    Returns ``(review, None)`` or ``(None, unavailable_reason)``. The caller
    must treat the second form as the existing review-unavailable path.

    ``approved`` is required and must be an unambiguous boolean. A missing or
    ambiguous value is not a rejection: no visual verdict exists.
    ``requires_reanalysis`` is optional and defaults to ``False``; an explicit
    value that is not a boolean (or an exact true/false string) makes the whole
    review unparseable rather than silently selecting a default. Only these two
    fields are relaxed. Ambiguous values of every other field keep their prior
    handling.
    """
    if not isinstance(data, dict) or not data:
        return None, "Figure review response could not be parsed"

    if "approved" not in data:
        return None, (
            "Figure review response could not be parsed: the approval verdict "
            "was missing"
        )
    approved = _strict_boolean(data.get("approved"))
    if approved is None:
        return None, (
            "Figure review response could not be parsed: the approval verdict "
            "was ambiguous"
        )

    if "requires_reanalysis" in data:
        requires_reanalysis = _strict_boolean(data.get("requires_reanalysis"))
        if requires_reanalysis is None:
            return None, (
                "Figure review response could not be parsed: the "
                "requires_reanalysis verdict was ambiguous"
            )
    else:
        requires_reanalysis = False

    try:
        quality_score = int(data.get("quality_score", default_quality_score))
    except (TypeError, ValueError, OverflowError):
        return None, "Figure review response could not be parsed"

    return {
        "approved": approved,
        "quality_score": quality_score,
        "feedback": data.get("feedback", ""),
        "strengths": data.get("strengths", []),
        "issues": data.get("issues", []),
        "suggestions": data.get("suggestions", []),
        "must_fix": data.get("must_fix", []),
        "requires_reanalysis": requires_reanalysis,
    }, None


def build_ga_revision_history_text(revision_history: List[Dict[str, Any]]) -> str:
    """Summarise graphic-abstract revision feedback for a prompt."""
    if not revision_history:
        return ""
    lines = []
    for entry in revision_history:
        round_num = entry.get("round", "?")
        hist_feedback = entry.get("feedback", "")
        lines.append(f"  Round {round_num}: {hist_feedback}")
    return "- Previous revision feedback:\n" + "\n".join(lines)


def describe_candidate(figure: Dict[str, Any]) -> str:
    """One prompt line per candidate, using whatever the caller supplied.

    Every field beyond name and type is optional: this is also called with bare
    ``{name, type, is_publication}`` dicts, so nothing may be required.
    """
    parts = [f"- {figure['name']} (type: {figure['type']}"]
    if figure.get("round"):
        parts.append(f", round: {figure['round']}")
    if figure.get("diagnostic"):
        parts.append(", diagnostic")
    parts.append(")")
    description = (figure.get("description") or "").strip()
    if description:
        parts.append(f" \u2014 {description}")
    return "".join(parts)
