"""LLM failure handling for the text planning dialogue and PI text review.

When ``draft_text_plan`` / ``review_text_plan`` raises UpstreamExhaustedError the
dialogue must route the failure through ``_wait_for_llm_intervention``:
RETRY re-runs the call, SKIP aborts the planning node terminally, TERMINATE
raises WorkflowTerminatedError.
"""
import asyncio  # noqa: F401  (kept for parity with other workflow tests)
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.constants import LlmFailureAction
from backend.models.schemas import AnalysisPhase, AnalysisState, TaskStatus
from backend.services import plan_book
from backend.utils.llm_client import UpstreamExhaustedError
from backend.workflow.helpers import WorkflowTerminatedError
from backend.workflow.planning import PlanningMixin

PLAN_A = "# Plan\n\n## Steps\n1. Load the data\n2. Run QC\n"
PLAN_B = "# Plan\n\n## Steps\n1. Load the data\n2. Run QC and clustering\n"


def _make_state():
    analysis_state = AnalysisState(
        user_id="u", current_round=1, analysis_phase=AnalysisPhase.EXPLORATION
    )
    analysis_state.plan_review_wait_seconds = -1
    analysis_state.auto_approve_plans = False
    state = {
        "analysis_state": analysis_state,
        "pi_instructions": {"bioinformatics_tasks": [], "overview": "test"},
        "planning_stage": "stage1",
        "plan_approved": False,
    }
    return state, analysis_state


class _DialogueStub(PlanningMixin):
    def __init__(self, *, draft_result=None, review_result=None, intervention=None):
        self.session_id = "test-session"
        self._sent = []
        self._syncs = []
        self._published = []
        self._statuses = []
        self._wait_for_llm_intervention = AsyncMock(
            return_value=intervention or LlmFailureAction.SKIP
        )
        self.bioinformatics_agent = SimpleNamespace(reset_history=MagicMock())
        if draft_result is None:
            self.bioinformatics_agent.draft_text_plan = AsyncMock(
                return_value=PLAN_A
            )
        elif isinstance(draft_result, BaseException):
            self.bioinformatics_agent.draft_text_plan = AsyncMock(
                side_effect=draft_result
            )
        else:
            self.bioinformatics_agent.draft_text_plan = AsyncMock(
                side_effect=draft_result
            )
        if review_result is None:
            review_mock = AsyncMock(return_value={"decision": "approve"})
        elif isinstance(review_result, BaseException):
            review_mock = AsyncMock(side_effect=review_result)
        else:
            review_mock = AsyncMock(side_effect=review_result)
        self.pi_agent = SimpleNamespace(review_text_plan=review_mock)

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
        self._statuses.append(status)


@pytest.mark.asyncio
@pytest.mark.parametrize("resolution", [LlmFailureAction.RETRY, LlmFailureAction.SKIP])
async def test_draft_failure_uses_intervention(resolution):
    state, analysis_state = _make_state()
    error = UpstreamExhaustedError("draft timeout", agent_name="bioinformatics")
    stub = _DialogueStub(draft_result=[error, PLAN_A], intervention=resolution)

    result = await stub._planning_dialogue(state)

    assert result is state
    stub._wait_for_llm_intervention.assert_awaited_once()
    assert stub._wait_for_llm_intervention.await_args.args[1] == "planning_dialogue"
    doc = plan_book.active_plan_doc(analysis_state)
    if resolution == LlmFailureAction.RETRY:
        assert doc is not None
        assert doc.status == "draft"
        assert "Run QC" in doc.markdown
        assert stub.bioinformatics_agent.draft_text_plan.await_count == 2
        assert state.get("failed_node") is None
    else:
        assert doc is None
        assert state["failed_node"] == "planning_dialogue"
        assert state["planning_result"]["status"] == "failed"
        assert state["should_continue"] is False
        assert analysis_state.status == TaskStatus.FAILED
        assert stub._syncs[-1] == "planning_aborted"
        assert stub.pi_agent.review_text_plan.await_count == 0


@pytest.mark.asyncio
async def test_draft_failure_terminate_raises():
    state, analysis_state = _make_state()
    error = UpstreamExhaustedError("draft timeout", agent_name="bioinformatics")
    stub = _DialogueStub(
        draft_result=error, intervention=LlmFailureAction.TERMINATE
    )

    with pytest.raises(WorkflowTerminatedError):
        await stub._planning_dialogue(state)

    assert plan_book.active_plan_doc(analysis_state) is None
    assert analysis_state.status != TaskStatus.FAILED
    assert state.get("failed_node") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolution,status",
    [
        (LlmFailureAction.RETRY, "draft"),
        (LlmFailureAction.SKIP, "failed"),
    ],
)
async def test_pi_review_failure_uses_intervention(resolution, status):
    state, analysis_state = _make_state()
    error = UpstreamExhaustedError("review timeout", agent_name="pi")
    stub = _DialogueStub(
        review_result=[error, {"decision": "approve"}], intervention=resolution
    )

    result = await stub._planning_dialogue(state)

    assert result is state
    doc = plan_book.active_plan_doc(analysis_state)
    assert doc is not None
    if resolution == LlmFailureAction.RETRY:
        assert doc.status == "draft"
        assert stub.pi_agent.review_text_plan.await_count == 2
        assert state.get("failed_node") is None
    else:
        assert state["failed_node"] == "planning_dialogue"
        assert state["planning_result"]["status"] == "failed"
        assert analysis_state.status == TaskStatus.FAILED
        assert doc.status == "draft"
        assert doc.approved_by == []
        assert stub._syncs[-1] == "planning_aborted"


@pytest.mark.asyncio
async def test_pi_review_failure_terminate_raises():
    state, _analysis_state = _make_state()
    error = UpstreamExhaustedError("review timeout", agent_name="pi")
    stub = _DialogueStub(
        review_result=error, intervention=LlmFailureAction.TERMINATE
    )

    with pytest.raises(WorkflowTerminatedError):
        await stub._planning_dialogue(state)


@pytest.mark.asyncio
async def test_client_stream_interruption_reaches_the_llm_failure_gate():
    """Composition test: the failure comes from the real client, not a mock."""
    from backend.utils.llm_client import OpenAICompatibleClient

    class _TruncatedStream:
        def __init__(self):
            self.index = 0
            self.close = AsyncMock()

        def __aiter__(self):
            return self

        async def __anext__(self):
            self.index += 1
            if self.index == 1:
                return SimpleNamespace(
                    type="response.output_text.delta", delta="partial"
                )
            raise StopAsyncIteration

    client = OpenAICompatibleClient(
        api_key="k", base_url="https://gate.example/v1", agent_name="bioinformatics"
    )
    client.client.responses.create = AsyncMock(return_value=_TruncatedStream())

    async def draft_via_real_client(*args, **kwargs):
        return await client.chat(
            model="gpt-x",
            messages=[{"role": "user", "content": "plan"}],
            prefer_stream=True,
        )

    state, analysis_state = _make_state()
    stub = _DialogueStub()
    stub.bioinformatics_agent.draft_text_plan = AsyncMock(
        side_effect=draft_via_real_client
    )

    try:
        result = await stub._planning_dialogue(state)
    finally:
        await client.close()

    stub._wait_for_llm_intervention.assert_awaited_once()
    assert stub.pi_agent.review_text_plan.await_count == 0
    assert result["planning_result"]["status"] == "failed"
    # The upstream diagnosis survives classification and reaches the user.
    assert "after the first event" in result["planning_result"]["error"]
    assert analysis_state.status == TaskStatus.FAILED
