"""Typed normalization helpers for PI text-plan decisions.

Every helper takes the raw JSON-shaped PI answer and returns the exact dict the
workflow consumes. The helpers are pure: they never call the LLM and never
touch workflow state, so the boundary rules (allowed decisions, empty edits,
revision cap) are testable in isolation.
"""
import re
from typing import Any, Dict

from ...utils.formatting import coerce_json_text
from .planning_response import normalize_adata_source_selection

#: Leading list marker or numbering a PI step string may carry (``- [ ] QC``,
#: ``* GSEA``, ``2) Trajectory``); the host renumbers every list entry itself.
_STEP_LIST_MARKER = re.compile(
    r"^\s*(?:[-*+]\s*(?:\[[ xX]\]\s*)?|\d+[.)]\s*)"
)

#: PI review decisions for a Markdown plan.
_REVIEW_DECISIONS = frozenset({"approve", "edit", "return"})

#: PI decisions for an in-flight plan change proposal.
_CHANGE_DECISIONS = frozenset({"accept", "edit", "reject", "escalate"})

_RETURN_BLOCKED_PREFIX = "[return not allowed; approved] "

_REVISION_LIMIT_GUIDANCE = (
    "Revision limit reached. Continue the current pending steps, mark steps "
    "that cannot run as failed with update_plan, then call report_findings."
)


def _as_mapping(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _steps_text(value: Any) -> str:
    """Render a PI step field as a numbered Markdown list.

    The PI may answer either with a Markdown string or with a JSON list of step
    strings; a list is numbered ``1. a``/``2. b`` (blank entries skipped) so it
    normalizes to checklist steps instead of being read as prose. Every other
    value takes the generic text coercion.
    """
    if isinstance(value, (list, tuple)) and all(
        isinstance(item, str) for item in value
    ):
        steps = []
        for item in value:
            step = _STEP_LIST_MARKER.sub("", item).strip()
            if step:
                steps.append(step)
        return "\n".join(f"{index}. {step}" for index, step in enumerate(steps, 1))
    return coerce_json_text(value)


def normalize_text_plan_review(
    value: Any, *, allow_return: bool
) -> Dict[str, Any]:
    """Normalize one PI review of a Markdown plan.

    Unknown decisions fall back to ``return``, an ``edit`` without Markdown
    falls back to ``approve``, and when returns are no longer allowed a
    ``return`` becomes an ``approve`` with the original comment kept and
    prefixed. A PI-supplied ``adata_source`` is parsed only when the key was
    present, so omission stays distinguishable from an explicit ``null``.
    """
    data = _as_mapping(value)
    decision = coerce_json_text(data.get("decision")).casefold()
    if decision not in _REVIEW_DECISIONS:
        decision = "return"
    markdown = coerce_json_text(data.get("markdown"))
    comments = coerce_json_text(data.get("comments"))

    if decision == "edit" and not markdown.strip():
        decision = "approve"
    if decision == "return" and not allow_return:
        decision = "approve"
        comments = f"{_RETURN_BLOCKED_PREFIX}{comments}".rstrip()

    result: Dict[str, Any] = {
        "decision": decision,
        "markdown": markdown,
        "comments": comments,
    }
    if "adata_source" in data:
        result["adata_source"] = normalize_adata_source_selection(
            data.get("adata_source")
        )
    return result


def normalize_plan_change_decision(
    value: Any, *, allow_change: bool
) -> Dict[str, Any]:
    """Normalize one PI decision on a proposed change to pending steps.

    Unknown decisions fall back to ``reject``. An ``edit`` without new pending
    steps falls back to ``accept``. Once the revision cap is reached, ``accept``
    and ``edit`` become ``reject`` and the guidance tells the executor how to
    finish the current pending steps without changing the plan.
    """
    data = _as_mapping(value)
    decision = coerce_json_text(data.get("decision")).casefold()
    if decision not in _CHANGE_DECISIONS:
        decision = "reject"
    pending_markdown = _steps_text(data.get("pending_markdown"))
    guidance = coerce_json_text(data.get("guidance"))

    if decision == "edit" and not pending_markdown.strip():
        decision = "accept"
    if not allow_change and decision in ("accept", "edit"):
        decision = "reject"
        guidance = f"{_REVISION_LIMIT_GUIDANCE} {guidance}".rstrip()

    return {
        "decision": decision,
        "pending_markdown": pending_markdown,
        "guidance": guidance,
    }


def normalize_end_check(value: Any) -> Dict[str, Any]:
    """Normalize the PI end-of-run check, which only ever continues explicitly.

    Every decision other than ``continue`` ends the plan, so an unreadable or
    missing decision can never make the executor run again by accident.
    """
    data = _as_mapping(value)
    decision = (
        "continue"
        if coerce_json_text(data.get("decision")).casefold() == "continue"
        else "accept"
    )
    return {
        "decision": decision,
        "new_steps": _steps_text(data.get("new_steps")),
        "note": coerce_json_text(data.get("note")),
    }
