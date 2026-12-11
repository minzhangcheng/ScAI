"""approve_text_plan: WAITING_PLAN_REVIEW -> RUNNING and the approval contract."""
import pytest
from unittest.mock import AsyncMock

from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    TaskStatus,
)
from backend.services import plan_book
from backend.workflow.planning import PlanningMixin
from backend.workflow.planning_parts.text_review import approve_text_plan

PLAN = "# Plan\n\n## Steps\n1. Load the data\n2. Run QC\n"


class _ApproveStub(PlanningMixin):
    def __init__(self):
        self.session_id = "test-session"
        self._call_order = []
        self._published = []
        self._messages = []

    async def _send_message(self, msg_type, content, agent=None):
        self._call_order.append("_send_message")
        self._messages.append({"type": msg_type, "content": content})

    async def _send_state_sync(self, analysis_state, change_type, **kwargs):
        self._call_order.append("_send_state_sync")

    async def _publish_plan_update(self, analysis_state, doc, change):
        self._published.append(change)

    def _set_status(self, analysis_state, status):
        analysis_state.status = status


def _make_state():
    analysis_state = AnalysisState(
        user_id="u", current_round=1, analysis_phase=AnalysisPhase.EXPLORATION
    )
    analysis_state.plan_review_wait_seconds = -1
    analysis_state.auto_approve_plans = False
    analysis_state.status = TaskStatus.WAITING_PLAN_REVIEW
    doc = plan_book.create_plan_doc(
        analysis_state, round_number=1, stage="stage1", markdown=PLAN
    )
    state = {
        "analysis_state": analysis_state,
        "planning_stage": "stage1",
        "plan_approved": False,
    }
    return state, analysis_state, doc


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action,expected_by",
    [("approve", ["pi", "user"]), ("skip", ["pi"])],
)
async def test_approve_text_plan_transitions_to_running(action, expected_by):
    state, analysis_state, doc = _make_state()
    stub = _ApproveStub()

    await approve_text_plan(stub, state, analysis_state, doc, action=action)

    assert analysis_state.status == TaskStatus.RUNNING
    assert state["plan_approved"] is True
    assert doc.status == "approved"
    assert doc.approved_by == expected_by
    assert analysis_state.current_plan is not None
    assert analysis_state.current_plan.id == doc.key
    assert stub._published == ["approved"]
    assert any(m["type"] == "plan_approved" for m in stub._messages)


@pytest.mark.asyncio
async def test_plan_approved_state_sync_before_message():
    """The persisted carrier must be current before the dialog closes."""
    state, analysis_state, doc = _make_state()
    stub = _ApproveStub()

    await approve_text_plan(stub, state, analysis_state, doc, action="approve")

    assert stub._call_order == ["_send_state_sync", "_send_message"]


@pytest.mark.asyncio
async def test_approve_text_plan_applies_pending_revision():
    state, analysis_state, doc = _make_state()
    plan_book.approve(doc, by=["pi"])
    doc.pending_proposal = "1. Add the follow-up comparison\n"
    doc.pending_proposal_reason = "User asked for an extra comparison"
    state["plan_revision_needed"] = True
    stub = _ApproveStub()

    await approve_text_plan(stub, state, analysis_state, doc, action="approve")

    assert len(doc.revisions) == 1
    assert doc.revisions[0].decided_by == "user"
    assert doc.pending_proposal == ""
    assert doc.pending_proposal_reason == ""
    assert state["plan_revision_resume"] is True
    assert state["plan_revision_needed"] is False
    assert stub._published == ["revised"]
    assert analysis_state.current_plan.id == doc.key
