"""User plan feedback is consumed only by a successful text-plan redraft.

The text planning dialogue re-drafts the active draft plan when
``state["user_plan_feedback"]`` is set. A failed draft must leave both the
feedback and the existing plan untouched so the next turn can retry.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.constants import LlmFailureAction
from backend.models.schemas import AnalysisPhase, AnalysisState, TaskStatus
from backend.services import plan_book
from backend.utils.llm_client import UpstreamExhaustedError
from backend.workflow.planning import PlanningMixin

PLAN_ORIGINAL = "# Plan\n\n## Steps\n1. Load the data\n2. Run QC\n"
PLAN_REDRAFTED = "# Plan\n\n## Steps\n1. Load the data\n2. Add the follow-up comparison\n"


def _make_state(feedback: str = "please add a follow-up comparison"):
    analysis_state = AnalysisState(
        user_id="u", current_round=1, analysis_phase=AnalysisPhase.EXPLORATION
    )
    analysis_state.plan_review_wait_seconds = -1
    analysis_state.auto_approve_plans = False
    doc = plan_book.create_plan_doc(
        analysis_state, round_number=1, stage="stage1", markdown=PLAN_ORIGINAL
    )
    state = {
        "analysis_state": analysis_state,
        "pi_instructions": {"bioinformatics_tasks": [], "overview": "test"},
        "planning_stage": "stage1",
        "user_plan_feedback": feedback,
        "plan_approved": False,
    }
    return state, analysis_state, doc


class _DialogueStub(PlanningMixin):
    def __init__(self, draft_result):
        self.session_id = "test-session"
        self._sent = []
        self._syncs = []
        self._published = []
        self._wait_for_llm_intervention = AsyncMock(return_value=LlmFailureAction.SKIP)
        self.bioinformatics_agent = SimpleNamespace(
            reset_history=MagicMock(),
        )
        if isinstance(draft_result, BaseException):
            draft_mock = AsyncMock(side_effect=draft_result)
        else:
            draft_mock = AsyncMock(return_value=draft_result)
        self.bioinformatics_agent.draft_text_plan = draft_mock
        self.pi_agent = SimpleNamespace(
            review_text_plan=AsyncMock(return_value={"decision": "approve"}),
        )

    async def _send_message(self, msg_type, content, agent=None):
        self._sent.append({"type": msg_type, "content": content})

    async def _send_state_sync(self, analysis_state, change_type, **kwargs):
        self._syncs.append(change_type)

    async def _publish_plan_update(self, analysis_state, doc, change):
        self._published.append(change)

    async def _require_core_agent(self, state, agent_name, node_name):
        return None

    def _build_planning_context(self, state):
        return None

    def _set_status(self, analysis_state, status):
        analysis_state.status = status


@pytest.mark.asyncio
async def test_successful_redraft_clears_user_feedback():
    state, _analysis_state, doc = _make_state()
    stub = _DialogueStub(PLAN_REDRAFTED)

    result = await stub._planning_dialogue(state)

    assert result is state
    assert state["user_plan_feedback"] in (None, "")
    assert "follow-up comparison" in doc.markdown
    assert "draft_revised" in stub._published
    assert stub.bioinformatics_agent.draft_text_plan.await_count == 1
    kwargs = stub.bioinformatics_agent.draft_text_plan.await_args.kwargs
    assert kwargs["feedback"] == "please add a follow-up comparison"
    assert kwargs["current_markdown"] == plan_book.normalize_plan_markdown(PLAN_ORIGINAL)


@pytest.mark.asyncio
async def test_failed_redraft_preserves_feedback_and_existing_plan():
    state, analysis_state, doc = _make_state()
    stub = _DialogueStub(UpstreamExhaustedError("boom", agent_name="bioinformatics"))

    result = await stub._planning_dialogue(state)

    assert result is state
    assert state["user_plan_feedback"] == "please add a follow-up comparison"
    assert doc.markdown == plan_book.normalize_plan_markdown(PLAN_ORIGINAL)
    assert doc.status == "draft"
    assert state["failed_node"] == "planning_dialogue"
    assert state["planning_result"]["status"] == "failed"
    assert state["should_continue"] is False
    assert analysis_state.status == TaskStatus.FAILED
    assert "planning_aborted" in stub._syncs
    assert stub.bioinformatics_agent.draft_text_plan.await_count == 1
