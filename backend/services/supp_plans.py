"""Supplementary-analysis side plans (``supp-NNN``).

A supplementary request runs outside the workflow's planning loop: its
checklist is an ordinary plan document tagged ``stage="supp"`` that the run
opens right before the executor and finishes when the run ends. It is created
approved but never activated, so the workflow's ``active_plan_key`` keeps
pointing at the workflow plan.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from backend.models.schemas import AnalysisState, PlanDoc
from backend.services import plan_book


def supp_plan_markdown(tasks: Sequence[Any], *, request: str) -> str:
    """Return the checklist body for one supplementary request.

    Non-empty task strings become one ``- item`` line each; a request with no
    usable task yields an empty string so the caller creates no document.
    """
    lines = [
        f"- {str(task).strip()}"
        for task in tasks
        if str(task or "").strip()
    ]
    if not lines:
        return ""
    request_line = plan_book.one_line_summary(
        request, plan_book.MAX_SUMMARY_CHARS
    )
    return (
        f"# Supplementary analysis\n\nRequest: {request_line}\n\n"
        + "\n".join(lines)
        + "\n"
    )


def open_supp_plan(
    state: AnalysisState,
    markdown: str,
    *,
    at: datetime | None = None,
) -> PlanDoc:
    """Create the approved-but-inactive checklist for one supplement."""
    return plan_book.open_side_plan(state, markdown, stage="supp", at=at)


def finish_supp_plan(
    state: AnalysisState, plan_key: str | None
) -> PlanDoc | None:
    """Finish the supplementary document ``plan_key`` names, if it is one.

    Returns the document only when this call finished it; a missing key, a
    workflow plan, and a document that is not running (draft, finished,
    superseded) all return ``None``.
    """
    if not plan_key:
        return None
    doc = plan_book.get_plan_doc(state, str(plan_key))
    if doc is None or doc.stage != "supp":
        return None
    if doc.status not in ("approved", "executing"):
        return None
    plan_book.finish(doc)
    return doc
