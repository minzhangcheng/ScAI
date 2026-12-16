"""Plan-review re-display on resume (D10, ver 0.69.22).

A session parked at ``WAITING_PLAN_REVIEW`` has to show its *current* plan
again after a restart.  These tests pin what the backend does when the two
resume routes continue such a session: the normal checkpoint resume, and the
restored snapshot's semantic gate ``GATE_PLAN_REVISION`` which continues into
``planning_dialogue``.  Both must end with a ``plan_review`` message whose
plan key is the session's active plan key.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.constants import GATE_PLAN_REVISION
from backend.models.schemas import AnalysisPhase, AnalysisState, TaskStatus
from backend.services import plan_book
from backend.workflow import core
from backend.workflow.core_parts import execution, initialization
from backend.workflow.planning import PlanningMixin

PLAN = "# Plan\n\n## Steps\n1. Load the data\n2. Run QC\n"


class _ResumeStub(PlanningMixin):
    """Minimal host exposing the methods resume() and the nodes call."""

    def __init__(self, analysis_state: AnalysisState):
        self.session_id = f"test-plan-review-{analysis_state.id}"
        self._state = analysis_state
        self._current_analysis_state = analysis_state
        self._current_graph_state = None
        self._plan_review_event = asyncio.Event()
        self._plan_review_action = None
        self._sent = []
        self._syncs = []
        self._published = []
        self._statuses = []
        self.bioinformatics_agent = SimpleNamespace(
            draft_text_plan=AsyncMock(return_value=PLAN),
            reset_history=MagicMock(),
        )
        self.pi_agent = SimpleNamespace(
            review_text_plan=AsyncMock(
                return_value={"decision": "approve", "markdown": "", "comments": ""}
            ),
            interpret_user_plan_feedback=AsyncMock(),
        )

    async def _send_message(self, msg_type, content, agent=None):
        self._sent.append((msg_type, content))
        if msg_type == "plan_review":
            self.signal_plan_review("approve")

    async def _send_state_sync(self, analysis_state, change_type, **kwargs):
        self._syncs.append((analysis_state.status, change_type))

    async def _publish_plan_update(self, analysis_state, doc, change):
        self._published.append((doc.key, change))

    def _set_status(self, analysis_state, status):
        analysis_state.status = status
        self._statuses.append(status)

    async def _require_core_agent(self, state, agent_name, node_name):
        return None

    def _build_planning_context(self, state):
        return None

    async def _wait_for_llm_intervention(self, *args, **kwargs):
        raise AssertionError("no LLM failure expected in this test")

    def signal_plan_review(self, action, user_input=None):
        self._plan_review_action = {"action": action, "user_input": user_input}
        self._plan_review_event.set()

    def _make_initial_workflow_state(self, analysis_state, current_round=0):
        return {
            "analysis_state": analysis_state,
            "planning_stage": "stage1",
            "pi_instructions": {},
        }

    async def _invoke_restore_entry(self, analysis_state, thread_id):
        return await execution._invoke_restore_entry(self, analysis_state, thread_id)

    async def resume_restored_wait_state(self, analysis_state):
        initialization.bind_facade(core)
        return await initialization.resume_restored_wait_state(self, analysis_state)


class _CheckpointGraph:
    """LangGraph stand-in: checkpoint parks on ``user_review_gate``."""

    def __init__(self, stub: _ResumeStub, analysis_state: AnalysisState):
        self.stub = stub
        self.values = {
            "analysis_state": analysis_state,
            "planning_stage": "stage1",
        }

    async def aget_state(self, config):
        return SimpleNamespace(values=dict(self.values), next=("user_review_gate",))

    async def aupdate_state(self, config, values, as_node=None):
        self.values.update(values)

    async def ainvoke(self, value, config, durability=None):
        assert value is None, "checkpoint resume replays from the saved state"
        result = await self.stub._user_review_gate(dict(self.values))
        self.values.update(result)
        return result


class _RestoredGraph:
    """LangGraph stand-in for the restored semantic-gate continuation."""

    def __init__(self, stub: _ResumeStub):
        self.stub = stub
        # What _invoke_restore_entry seeds for the converted graph-node target.
        self.resume_entry_state = None

    async def aget_state(self, config):
        return None

    async def aupdate_state(self, config, values, as_node=None):
        return None

    async def ainvoke(self, value, config, durability=None):
        state = await self.stub._planning_dialogue(dict(value))
        return await self.stub._user_review_gate(dict(state))


def _state(*, round_number: int = 1) -> AnalysisState:
    analysis_state = AnalysisState(
        user_id="user-1",
        current_round=round_number,
        max_rounds=round_number,
        analysis_phase=AnalysisPhase.EXPLORATION,
    )
    analysis_state.plan_review_wait_seconds = -1
    analysis_state.round_wait_seconds = -1
    analysis_state.auto_approve_plans = False
    return analysis_state


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["checkpoint", "restored_semantic_gate"])
async def test_waiting_plan_review_resume_emits_current_plan_review(path):
    analysis_state = _state()
    stub = _ResumeStub(analysis_state)
    if path == "checkpoint":
        analysis_state.status = TaskStatus.WAITING_PLAN_REVIEW
        doc = plan_book.create_plan_doc(
            analysis_state,
            round_number=analysis_state.current_round,
            stage="stage1",
            markdown=PLAN,
        )
        analysis_state.active_plan_key = doc.key
        stub.compiled_graph = _CheckpointGraph(stub, analysis_state)
    else:
        analysis_state.status = TaskStatus.RUNNING
        analysis_state.restore_resume_kind = "semantic_gate"
        analysis_state.restore_resume_gate = GATE_PLAN_REVISION
        stub.compiled_graph = _RestoredGraph(stub)

    execution.bind_facade(core)
    result = await execution.resume(stub, "thread-plan-review", analysis_state)

    reviews = [content for msg_type, content in stub._sent if msg_type == "plan_review"]
    assert len(reviews) == 1
    assert reviews[0]["plan"]["key"] == result.active_plan_key
    assert reviews[0]["plan"]["key"] == analysis_state.active_plan_key
