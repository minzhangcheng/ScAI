"""0.68.7: plan-gate and batch-collection resilience found by a live run.

Each case pins a defect that stopped a real end-to-end analysis: a plan envelope
the Host threw away over two caps the planner was never told, a plan review gate
that could not be published for a revised plan, an approval that refused a
revision whose predecessor was never committed, and a finished batch that ended
itself as a user stop.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.models.schemas import AnalysisState, TaskStatus
from backend.models.schema_parts.session import (
    MAX_PLAN_DELIVERABLES,
    PLAN_DELIVERABLE_TEXT_LIMIT,
    normalize_plan_deliverables,
)
from backend.models.schema_parts.mandate import ResearchMandate
from backend.services import escalations
from backend.services.gate_decisions import gate_context
from backend.workflow.agent_nodes.bioinformatics_node import _collect_agent_suggestions
from backend.workflow.agent_nodes import text_plan_batch as batch
from backend.workflow.helpers import WorkflowSupersededError, WorkflowTerminatedError


def _state(*, autonomy: str = "manual", phase: str = "reviewing", **loop_flags):
    state = AnalysisState(
        user_id="owner",
        plan_format="text",
        current_round=1,
        status=TaskStatus.RUNNING,
        research_mandate=ResearchMandate(objective="x", autonomy=autonomy),
    )
    state.round_loop.phase = phase
    for name, value in loop_flags.items():
        setattr(state.round_loop, name, value)
    return state


# ── the plan envelope ───────────────────────────────────────────────


def test_over_long_deliverable_text_is_clamped():
    """A paragraph in a display-only checklist line must not void the plan."""
    paragraph = "Bulk QC and design: " + "sample-level inventory; " * 60
    items = normalize_plan_deliverables([
        {"id": "tab-input", "kind": "table", "text": paragraph},
    ])
    assert len(items) == 1
    assert len(items[0].text) <= PLAN_DELIVERABLE_TEXT_LIMIT
    assert items[0].text.endswith("\u2026")
    assert items[0].id == "tab-input"


def test_deliverable_list_is_clamped_to_the_limit():
    """A 21st checklist line must not void the plan; the first 20 are kept."""
    raw = [
        {"id": f"d{index}", "kind": "figure", "text": f"Figure {index}"}
        for index in range(MAX_PLAN_DELIVERABLES + 5)
    ]
    items = normalize_plan_deliverables(raw)
    assert len(items) == MAX_PLAN_DELIVERABLES
    assert [item.id for item in items] == [f"d{i}" for i in range(MAX_PLAN_DELIVERABLES)]


def test_structural_plan_errors_are_still_rejected():
    """Only the two display caps are tolerated; identity stays strict."""
    with pytest.raises(ValueError, match="duplicate deliverable id"):
        normalize_plan_deliverables([
            {"id": "same", "kind": "figure", "text": "a"},
            {"id": "same", "kind": "table", "text": "b"},
        ])
    with pytest.raises(ValueError):
        normalize_plan_deliverables("not a list")
    with pytest.raises(ValueError):
        normalize_plan_deliverables([{"id": "x", "kind": "nonsense", "text": "a"}])


# ── the review gate ─────────────────────────────────────────────────


def test_plan_revision_gate_publishes_approve_and_skip():
    """A revised plan's gate must be publishable, not a ValueError."""
    state = _state()
    row = escalations.build_safe_escalation(
        state,
        "plan_revision",
        reason="plan review",
        context=gate_context(state, "plan_revision"),
        mandate=state.research_mandate,
        recommendation={"action": "approve"},
    )
    actions = [option.action.get("action") for option in row.question.options]
    assert actions == ["approve", "skip"]


# ── batch collection and review ownership ───────────────────────────


def test_agent_suggestions_are_bounded_strings():
    suggestions = _collect_agent_suggestions({
        "agent_suggestions": [
            "  keep   this  ",
            {"nested": 1},
            "x" * 900,
        ] + [f"extra-{i}" for i in range(30)],
    })
    assert len(suggestions) == 20
    assert suggestions[0] == "keep this"
    assert len(suggestions[2]) == 500
    assert _collect_agent_suggestions({"suggestions": "single"}) == ["single"]
    assert _collect_agent_suggestions(None) == []


@pytest.mark.asyncio
async def test_computed_stopped_phase_does_not_end_the_batch_review():
    """``phase == "stopped"`` with no stop intent is a neutral state."""
    state = _state(phase="stopped")
    pending = SimpleNamespace(dispatch_id="dispatch-x", plan_id="plan-x",
                              round_number=1, budget_scope="r1:full")
    with pytest.raises(WorkflowSupersededError, match="owner changed"):
        await batch._check_review_owner(SimpleNamespace(_pause_event=None), state, pending)


@pytest.mark.asyncio
async def test_recorded_stop_still_ends_the_batch_review():
    state = _state(phase="stopped", user_summary_requested=True)
    pending = SimpleNamespace(dispatch_id="dispatch-x", plan_id="plan-x",
                              round_number=1, budget_scope="r1:full")
    with pytest.raises(WorkflowTerminatedError, match="User stopped the batch review"):
        await batch._check_review_owner(SimpleNamespace(_pause_event=None), state, pending)
