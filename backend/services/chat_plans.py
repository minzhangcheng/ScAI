"""Chat delegation plans: a checklist document owned by one Chat request.

Chat analyses run outside the workflow's planning loop. Their checklist is an
ordinary plan document tagged ``stage="chat"``, created already approved but
never activated: the workflow's ``active_plan_key`` keeps pointing at the plan
the workflow is executing. Only the Chat executor writes the Chat document,
through an explicit plan key.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import Any

from backend.models.schemas import AnalysisState, PlanDoc, PlanRevision
from backend.services import plan_book

#: Step used when the delegation carries no usable checklist.
DEFAULT_CHAT_STEP_PREFIX = "Answer the Chat request: "


def chat_plan_steps(plan: Any) -> str:
    """Return the delegation ``plan`` rendered as a Markdown checklist body.

    A string is used as written (it may already be a markdown plan), a list is
    rendered one ``- item`` per non-empty entry, and any other shape yields an
    empty body so the caller falls back to the request itself.
    """
    if isinstance(plan, str):
        return plan.strip()
    if isinstance(plan, (list, tuple)):
        items = [str(item).strip() for item in plan]
        return "\n".join(f"- {item}" for item in items if item)
    return ""


def chat_plan_markdown(plan: Any, *, request: str) -> str:
    """Return a Chat plan document body for the delegation ``plan`` field.

    Unusable plans (missing, prose-only, empty) fall back to one step that
    names the request, so every Chat document still executes as a checklist.
    """
    steps = chat_plan_steps(plan)
    if not plan_book.markdown_has_steps(steps):
        summary = plan_book.one_line_summary(steps, plan_book.MAX_SUMMARY_CHARS)
        if not summary:
            budget = plan_book.MAX_SUMMARY_CHARS - len(DEFAULT_CHAT_STEP_PREFIX)
            summary = DEFAULT_CHAT_STEP_PREFIX + plan_book.one_line_summary(request, budget)
        steps = f"- {summary}"
    request_line = plan_book.one_line_summary(request, plan_book.MAX_SUMMARY_CHARS)
    return f"# Chat analysis\n\nRequest: {request_line}\n\n{steps}\n"


def open_chat_plan(
    state: AnalysisState,
    markdown: str,
    *,
    at: datetime | None = None,
) -> PlanDoc:
    """Create the approved-but-inactive checklist for one Chat request."""
    if not plan_book.markdown_has_steps(markdown):
        raise plan_book.PlanBookError(
            "A Chat plan needs at least one checklist step."
        )
    doc = plan_book.create_plan_doc(
        state,
        round_number=state.current_round,
        stage="chat",
        markdown=markdown,
        at=at,
        activate=False,
    )
    plan_book.approve(doc, by=["pi"], at=at)
    return doc


def add_correction_step(
    doc: PlanDoc,
    revision_instruction: str,
    *,
    drop_steps: Iterable[Any] = (),
    at: datetime | None = None,
) -> PlanRevision:
    """Append the PI's correction as a pending step and drop unnecessary ones.

    ``drop_steps`` may hold step numbers (or lookalikes such as strings and
    booleans from an LLM): only integer pending step numbers are honoured.
    Checked steps are never touched. The revision reason records the PI
    correction and which pending steps were dropped, so the document explains
    why they disappeared.
    """
    steps = plan_book.parse_steps(doc.markdown)
    pending = [view for view in steps if not view.checked]
    pending_numbers = {view.number for view in pending}
    dropped = {
        step
        for step in drop_steps
        if isinstance(step, int) and not isinstance(step, bool) and step in pending_numbers
    }
    kept = [view for view in pending if view.number not in dropped]
    title = plan_book.one_line_summary(
        revision_instruction, plan_book.MAX_SUMMARY_CHARS
    )
    blocks = ["\n".join(view.lines) for view in kept]
    blocks.append(f"- PI correction: {title}")
    reason = "PI correction"
    dropped_steps = [(view.number, view.title) for view in pending if view.number in dropped]
    if dropped_steps:
        reason += "; dropped steps: " + ", ".join(
            f"{number}. {title}" for number, title in dropped_steps
        )
    return plan_book.replace_pending(
        doc,
        "\n".join(blocks),
        reason=reason,
        proposed_by="pi",
        decided_by="pi",
        at=at,
    )
