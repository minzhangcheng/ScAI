"""PI plan-change callback: checklist validation before writing plan steps.

``_plan_change_callback`` is the write path for an executor-proposed change to
the pending steps. It must never hand a step-less proposal to the plan book: a
prose proposal is rejected host-side without calling the PI, and a PI edit that
carries no parseable steps falls back to the original proposal. These tests use
a real ``PlanDoc`` and a fake PI, so they assert the resulting steps, revision
rows and published plan updates.
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisState
from backend.services import plan_book, plan_runtime
from backend.workflow.callbacks import CallbacksMixin


class _Stub(CallbacksMixin):
    """Minimal host for ``_plan_change_callback``: one working plan doc."""

    def __init__(self, *, decision=None):
        self.session_id = "plan-change-callback-test"
        self.config = SimpleNamespace(plan_max_revisions=5)
        self.pi_agent = SimpleNamespace(
            decide_plan_change=AsyncMock(return_value=decision or {})
        )
        state = AnalysisState(
            id="plan-change-callback-test", user_id="plan-change-callback-test"
        )
        doc = plan_book.create_plan_doc(
            state,
            round_number=state.current_round,
            stage="stage2",
            markdown="# Plan\n\n## Steps\n\n1. Done\n2. Pending\n",
        )
        plan_book.approve(doc, by=["pi", "user"])
        plan_book.tick(doc, 1, "done", "ok")
        self._current_analysis_state = state
        self.doc = doc
        self._publish_plan_update = AsyncMock()

    async def _wait_for_llm_intervention(self, *args, **kwargs):
        raise AssertionError("no LLM intervention expected")


async def _run(decision, *, proposal="1. New step"):
    stub = _Stub(decision=decision)
    result = await stub._plan_change_callback("Need a follow-up", proposal)
    return stub, result


def _steps(doc):
    return [
        (view.number, view.checked, view.title)
        for view in plan_book.parse_steps(doc.markdown)
    ]


@pytest.mark.asyncio
async def test_accept_replaces_pending_and_publishes_revised():
    stub, result = await _run(
        {"decision": "accept", "pending_markdown": "1. New step", "guidance": ""}
    )

    assert result["decision"] == "accept"
    assert _steps(stub.doc) == [(1, True, "Done"), (2, False, "New step")]
    revision = stub.doc.revisions[-1]
    assert revision.decision == "accepted"
    assert revision.decided_by == "pi"
    stub._publish_plan_update.assert_awaited_once()
    assert stub._publish_plan_update.await_args.args[2] == "revised"


@pytest.mark.asyncio
async def test_edit_uses_pi_pending_markdown():
    stub, result = await _run(
        {"decision": "edit", "pending_markdown": "1. PI step", "guidance": ""}
    )

    assert result["decision"] == "edit"
    assert _steps(stub.doc) == [(1, True, "Done"), (2, False, "PI step")]
    assert stub.doc.revisions[-1].decision == "edited"
    assert stub._publish_plan_update.await_args.args[2] == "revised"


@pytest.mark.asyncio
async def test_edit_without_steps_falls_back_to_proposal():
    stub, result = await _run(
        {"decision": "edit", "pending_markdown": "use pseudobulk", "guidance": ""}
    )

    assert result["decision"] == "edit"
    assert _steps(stub.doc) == [(1, True, "Done"), (2, False, "New step")]
    assert stub.doc.revisions[-1].decision == "accepted"
    assert stub._publish_plan_update.await_args.args[2] == "revised"


@pytest.mark.asyncio
async def test_reject_records_and_keeps_steps():
    stub, result = await _run({"decision": "reject", "guidance": "not now"})

    assert result["decision"] == "reject"
    assert _steps(stub.doc) == [(1, True, "Done"), (2, False, "Pending")]
    assert stub.doc.revisions[-1].decision == "rejected"
    assert stub._publish_plan_update.await_args.args[2] == "change_rejected"


@pytest.mark.asyncio
async def test_escalate_holds_proposal_for_user():
    stub, result = await _run({"decision": "escalate", "guidance": ""})

    assert result["decision"] == "escalate"
    assert stub.doc.pending_proposal == "1. New step"
    assert stub.doc.revisions[-1].decision == "escalated"
    assert stub._publish_plan_update.await_args.args[2] == "change_escalated"


@pytest.mark.asyncio
async def test_escalation_alone_does_not_spend_revision_budget():
    stub, result = await _run({"decision": "escalate", "guidance": ""})

    assert result["decision"] == "escalate"
    assert plan_runtime.change_revision_count(stub.doc) == 0


@pytest.mark.asyncio
async def test_prose_proposal_is_rejected_without_pi_call():
    stub, result = await _run(
        {"decision": "accept"}, proposal="please change things"
    )

    assert result["decision"] == "reject"
    stub.pi_agent.decide_plan_change.assert_not_awaited()
    assert stub.doc.revisions == []
    assert "no checklist steps" in result["message"]
    stub._publish_plan_update.assert_not_awaited()
