"""Text-plan review gate: stale actions and failed feedback interpretation.

The gate must never consume an action left over from a previous display, and a
failed ``interpret_user_plan_feedback`` call must not silently approve the plan:
RETRY re-runs the interpretation, SKIP re-shows the review, TERMINATE aborts.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.constants import LlmFailureAction
from backend.models.schemas import AnalysisPhase, AnalysisState, TaskStatus
from backend.services import plan_book
from backend.utils.llm_client import UpstreamExhaustedError
from backend.workflow.helpers import WorkflowTerminatedError
from backend.workflow.planning import PlanningMixin

PLAN = "# Plan\n\n## Steps\n1. Load the data\n2. Run QC\n"


def _make_state(*, feedback: str = "please change the plan"):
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
        "user_plan_feedback": feedback,
        "plan_approved": False,
    }
    return state, analysis_state, doc


class _GateStub(PlanningMixin):
    def __init__(self):
        self.session_id = "test-session"
        self._plan_review_event = asyncio.Event()
        self._plan_review_action = None
        self._sent = []
        self._syncs = []
        self._published = []
        self.bioinformatics_agent = SimpleNamespace(reset_history=MagicMock())
        self.pi_agent = SimpleNamespace(interpret_user_plan_feedback=AsyncMock())
        self._wait_for_llm_intervention = AsyncMock()

    async def _send_message(self, msg_type, content, agent=None):
        self._sent.append({"type": msg_type, "content": content})

    async def _send_state_sync(self, analysis_state, change_type, **kwargs):
        self._syncs.append(change_type)

    async def _publish_plan_update(self, analysis_state, doc, change):
        self._published.append(change)

    async def _require_core_agent(self, state, agent_name, node_name):
        return None

    def _set_status(self, analysis_state, status):
        analysis_state.status = status

    def signal_plan_review(self, action, user_input=""):
        self._plan_review_action = {"action": action, "user_input": user_input}
        self._plan_review_event.set()


def _approved_messages(stub):
    return [m for m in stub._sent if m["type"] == "plan_approved"]


@pytest.mark.asyncio
async def test_stale_action_is_not_consumed_by_the_next_gate():
    """An action left over from a previous display must be discarded."""
    state, _analysis_state, doc = _make_state()
    stub = _GateStub()
    stub._plan_review_action = {"action": "approve", "user_input": ""}

    task = asyncio.create_task(stub._user_review_gate(state))
    await asyncio.sleep(0.05)

    assert not task.done(), "gate consumed a stale approve action instead of waiting"
    assert doc.status == "draft"
    assert _approved_messages(stub) == []

    stub.signal_plan_review("skip")
    result = await asyncio.wait_for(task, 2)

    assert result is state
    assert doc.status == "approved"
    assert doc.approved_by == ["pi"]


@pytest.mark.asyncio
async def test_interpret_retry_preserves_user_feedback_and_does_not_approve():
    state, _analysis_state, doc = _make_state()
    stub = _GateStub()
    stub.pi_agent.interpret_user_plan_feedback = AsyncMock(
        side_effect=[
            UpstreamExhaustedError("boom", agent_name="pi", model="m"),
            {
                "action": "revise_with_bioinfo",
                "guidance_for_bioinfo": "focus on the follow-up comparison",
            },
        ]
    )
    stub._wait_for_llm_intervention = AsyncMock(return_value=LlmFailureAction.RETRY)

    task = asyncio.create_task(stub._user_review_gate(state))
    await asyncio.sleep(0.05)
    stub.signal_plan_review("modify", "please change the plan")
    result = await asyncio.wait_for(task, 2)

    assert result is state
    assert stub.pi_agent.interpret_user_plan_feedback.await_count == 2
    assert state["user_plan_feedback"] == "focus on the follow-up comparison"
    assert state["plan_approved"] is False
    assert doc.status == "draft"
    assert _approved_messages(stub) == []


@pytest.mark.asyncio
async def test_interpret_skip_reshows_review_until_user_approves():
    state, _analysis_state, doc = _make_state()
    stub = _GateStub()
    stub.pi_agent.interpret_user_plan_feedback = AsyncMock(
        side_effect=UpstreamExhaustedError("boom", agent_name="pi", model="m")
    )
    stub._wait_for_llm_intervention = AsyncMock(return_value=LlmFailureAction.SKIP)

    task = asyncio.create_task(stub._user_review_gate(state))
    await asyncio.sleep(0.05)
    stub.signal_plan_review("modify", "please change the plan")
    await asyncio.sleep(0.05)

    assert not task.done(), "SKIP must re-show the review dialog, not finish"
    assert doc.status == "draft"
    # SKIP discards the failed feedback attempt, so its text must not survive
    # into a later draft.
    assert state["user_plan_feedback"] is None
    assert _approved_messages(stub) == []

    stub.signal_plan_review("approve")
    result = await asyncio.wait_for(task, 2)

    assert result is state
    assert doc.status == "approved"
    assert doc.approved_by == ["pi", "user"]
    assert stub.pi_agent.interpret_user_plan_feedback.await_count == 1


@pytest.mark.asyncio
async def test_interpret_terminate_raises_workflow_terminated():
    state, _analysis_state, doc = _make_state()
    stub = _GateStub()
    stub.pi_agent.interpret_user_plan_feedback = AsyncMock(
        side_effect=UpstreamExhaustedError("boom", agent_name="pi", model="m")
    )
    stub._wait_for_llm_intervention = AsyncMock(return_value=LlmFailureAction.TERMINATE)

    task = asyncio.create_task(stub._user_review_gate(state))
    await asyncio.sleep(0.05)
    stub.signal_plan_review("modify", "please change the plan")

    with pytest.raises(WorkflowTerminatedError):
        await asyncio.wait_for(task, 2)

    assert doc.status == "draft"
    assert _approved_messages(stub) == []
