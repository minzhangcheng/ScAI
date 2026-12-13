"""Shared constructors for tests that need an executing text plan (0.69.14).

The execution plan is a ``PlanDoc`` named by ``AnalysisState.execution_plan_key``;
tests that used to build the removed plan carrier use ``bind_test_plan``
so the state and the document always agree.
"""
from __future__ import annotations

from typing import Any, Optional

from backend.services import plan_book, plan_runtime

#: Canonical checklist text; ``plan_book.parse_steps`` reads these lines.
DEFAULT_PLAN_MARKDOWN = (
    "# Test plan\n\nGoal: exercise the plan machinery.\n\n"
    "## Steps\n1. First step\n2. Second step\n"
)


def bind_test_plan(
    state: Any,
    *,
    key: Optional[str] = None,
    stage: str = "full",
    direction: str = "",
    markdown: str = DEFAULT_PLAN_MARKDOWN,
    round_number: Optional[int] = None,
    status: str = "approved",
    **fields: Any,
):
    """Create, approve and bind a plan document on ``state``; return the doc."""
    doc = plan_book.create_plan_doc(
        state,
        round_number=round_number or state.current_round or 1,
        stage=stage,
        markdown=markdown,
        direction=direction,
    )
    if key is not None:
        allocated = doc.key
        doc.key = key
        if state.active_plan_key == allocated:
            state.active_plan_key = key
    if status == "approved":
        plan_book.approve(doc, by=["pi"])
    elif status != "draft":
        doc.status = status
    for name, value in fields.items():
        setattr(doc, name, value)
    plan_runtime.bind_execution_plan(state, doc)
    return doc
