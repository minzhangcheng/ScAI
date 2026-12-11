"""Text-plan planning dialogue and user review gate (Task B4).

These tests exercise the Markdown-plan workflow added in ver 0.69.x:

* ``planning_mode`` selects new / user-feedback / revision drafting.
* ``run_text_planning_dialogue`` drafts a checklist, has the PI review it, and
  records the plan as a ``PlanDoc`` without touching the legacy ``plan_scope``
  approval machinery.
* ``run_text_review_gate`` shows the plan, applies approve/skip/modify, and
  applies an in-flight revision proposal exactly once.

A minimal stub mixes in ``PlanningMixin`` and supplies the collaborators the
real workflow provides (message/state-sync/publish projections, core-agent
guard, planning context). No LLM or session persistence is involved.
"""
import asyncio
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.models.api_requests import PlanReviewRequest
from backend.models.schemas import AnalysisPhase, AnalysisState, TaskStatus
from backend.services import plan_book

PLAN_A = (
    "# Plan A\n\nGoal: QC the data.\n\n## Steps\n"
    "1. Load the data\n   - Method: sc.read_h5ad\n"
    "2. Run QC\n   - Method: calculate_qc_metrics\n"
)
PLAN_B = "# Plan B\n\nGoal: QC.\n\n## Steps\n1. Revised step\n"
PLAN_REVISION = "1. Add a follow-up comparison\n"


class _PoisonPlanScope(ModuleType):
    """Fail loudly if any workflow path imports legacy ``plan_scope``."""

    def __getattr__(self, name):
        raise AssertionError(
            "backend.services.plan_scope must not be used by the text-plan flow "
            f"(requested {name!r})"
        )


def _planning_stub():
    from backend.workflow.planning import PlanningMixin

    class _TextPlanningStub(PlanningMixin):
        def __init__(self):
            self.session_id = "test-session"
            self._plan_review_event = asyncio.Event()
            self._plan_review_action = None
            self._sent = []
            self._syncs = []
            self._published = []
            self._statuses = []
            self.bioinformatics_agent = SimpleNamespace(
                draft_text_plan=AsyncMock(return_value=PLAN_A),
                reset_history=MagicMock(),
            )
            self.pi_agent = SimpleNamespace(
                review_text_plan=AsyncMock(
                    return_value={
                        "decision": "approve",
                        "markdown": "",
                        "comments": "",
                    }
                ),
                interpret_user_plan_feedback=AsyncMock(
                    return_value={
                        "intent": "modify",
                        "action": "revise_with_bioinfo",
                        "guidance_for_bioinfo": "Add a comparison",
                        "clarification_question": "",
                    }
                ),
            )

        async def _send_message(self, msg_type, content, agent=None):
            self._sent.append((msg_type, content))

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

    return _TextPlanningStub()


def _make_state(*, markdown="", status="draft", stage="stage1", round_number=1, **extra):
    analysis_state = AnalysisState(
        user_id="user-1",
        current_round=round_number,
        analysis_phase=AnalysisPhase.EXPLORATION,
    )
    analysis_state.plan_review_wait_seconds = -1
    analysis_state.round_wait_seconds = -1
    analysis_state.auto_approve_plans = False
    if markdown:
        plan_book.create_plan_doc(
            analysis_state,
            round_number=round_number,
            stage=stage,
            markdown=markdown,
        )
        if status != "draft":
            plan_book.approve(analysis_state.plan_docs[-1], by=["pi"])
            analysis_state.plan_docs[-1].status = status
    state = {
        "analysis_state": analysis_state,
        "planning_stage": stage,
        "pi_instructions": {
            "overview": "QC and summarize the dataset",
            "bioinformatics_tasks": ["Load the data", "Run QC"],
        },
    }
    state.update(extra)
    return state, analysis_state


@pytest.fixture
def no_plan_scope(monkeypatch):
    poison = _PoisonPlanScope("backend.services.plan_scope")
    monkeypatch.setitem(sys.modules, "backend.services.plan_scope", poison)
    return poison


# ---------------------------------------------------------------------------
# planning_mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["new", "user_feedback", "revision", "stale_round", "stale_stage"])
def test_planning_mode_selection(case):
    from backend.workflow.planning_parts.text_dialogue import planning_mode

    if case == "new":
        state, analysis_state = _make_state()
        assert planning_mode(state, analysis_state) == "new"
    elif case == "user_feedback":
        state, analysis_state = _make_state(markdown=PLAN_A)
        state["user_plan_feedback"] = "add a comparison"
        assert planning_mode(state, analysis_state) == "user_feedback"
    elif case == "revision":
        state, analysis_state = _make_state(markdown=PLAN_A, status="executing")
        state["plan_revision_needed"] = True
        assert planning_mode(state, analysis_state) == "revision"
    elif case == "stale_round":
        state, analysis_state = _make_state(markdown=PLAN_A, round_number=2)
        analysis_state.current_round = 1
        state["user_plan_feedback"] = "add a comparison"
        assert planning_mode(state, analysis_state) == "new"
    else:  # stale_stage
        state, analysis_state = _make_state(markdown=PLAN_A, stage="stage2")
        state["planning_stage"] = "stage1"
        state["user_plan_feedback"] = "add a comparison"
        assert planning_mode(state, analysis_state) == "new"


# ---------------------------------------------------------------------------
# run_text_planning_dialogue
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_new_plan_is_drafted_reviewed_and_left_as_draft(no_plan_scope):
    stub = _planning_stub()
    state, analysis_state = _make_state()

    result = await stub._planning_dialogue(state)

    assert result is state
    doc = plan_book.active_plan_doc(analysis_state)
    assert doc is not None
    assert doc.status == "draft"
    assert len(plan_book.parse_steps(doc.markdown)) == 2
    assert [(note["actor"], note["decision"]) for note in doc.planning_notes] == [
        ("bioinformatics", "draft"),
        ("pi", "approve"),
    ]
    assert stub._published == [(doc.key, "created")]
    assert analysis_state.status == TaskStatus.RUNNING
    # The PI reviewed, not the user; the user gate is a separate node.
    assert stub.pi_agent.review_text_plan.await_count == 1
    review_kwargs = stub.pi_agent.review_text_plan.await_args.kwargs
    assert review_kwargs["allow_return"] is True
    assert "## Steps" in review_kwargs["plan_markdown"]


@pytest.mark.asyncio
async def test_pi_return_is_limited_to_two_rounds(no_plan_scope):
    stub = _planning_stub()

    async def review(state, *, plan_markdown, stage, allow_return, **kwargs):
        if allow_return:
            return {"decision": "return", "markdown": "", "comments": "sharpen step 2"}
        return {"decision": "approve", "markdown": "", "comments": ""}

    stub.pi_agent.review_text_plan.side_effect = review
    state, analysis_state = _make_state()

    await stub._planning_dialogue(state)

    assert stub.bioinformatics_agent.draft_text_plan.await_count == 3
    assert stub.pi_agent.review_text_plan.await_count == 3
    allow_return_flags = [
        call.kwargs["allow_return"]
        for call in stub.pi_agent.review_text_plan.await_args_list
    ]
    assert allow_return_flags == [True, True, False]
    doc = plan_book.active_plan_doc(analysis_state)
    assert doc.status == "draft"
    assert len(plan_book.parse_steps(doc.markdown)) == 2


@pytest.mark.asyncio
async def test_new_plan_retires_previous_active_plan(no_plan_scope):
    stub = _planning_stub()
    state, analysis_state = _make_state(markdown=PLAN_B, status="approved")
    old_doc = plan_book.active_plan_doc(analysis_state)

    await stub._planning_dialogue(state)

    new_doc = plan_book.active_plan_doc(analysis_state)
    assert new_doc is not None and new_doc.key != old_doc.key
    assert old_doc.status == "superseded"


# ---------------------------------------------------------------------------
# run_text_review_gate
# ---------------------------------------------------------------------------


async def _open_gate(stub, state, action, user_input=None):
    task = asyncio.create_task(stub._user_review_gate(state))
    await asyncio.sleep(0.05)
    assert not task.done(), "gate must wait for the user's review action"
    stub.signal_plan_review(action, user_input)
    return await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_review_gate_approve_sets_carrier_and_route_flags(no_plan_scope):
    stub = _planning_stub()
    state, analysis_state = _make_state(markdown=PLAN_A)

    await _open_gate(stub, state, "approve")

    doc = plan_book.active_plan_doc(analysis_state)
    assert doc.status == "approved"
    assert doc.approved_by == ["pi", "user"]
    assert analysis_state.current_plan is not None
    assert analysis_state.current_plan.id == doc.key
    assert analysis_state.current_plan.status == "approved"
    assert state["plan_approved"] is True
    assert analysis_state.status == TaskStatus.RUNNING
    review_payload = next(
        content for kind, content in stub._sent if kind == "plan_review"
    )
    assert review_payload["plan"]["key"] == doc.key
    assert review_payload["plan"]["is_revision"] is False
    assert "dialogue_html" in review_payload
    approved_payload = next(
        content for kind, content in stub._sent if kind == "plan_approved"
    )
    assert approved_payload == {"plan_key": doc.key, "action": "approve"}
    assert ("plan_approved") in [change for _, change in stub._syncs]
    assert (doc.key, "approved") in stub._published


@pytest.mark.asyncio
async def test_review_gate_skip_records_pi_only_approval(no_plan_scope):
    stub = _planning_stub()
    state, analysis_state = _make_state(markdown=PLAN_A)

    await _open_gate(stub, state, "skip")

    doc = plan_book.active_plan_doc(analysis_state)
    assert doc.status == "approved"
    assert doc.approved_by == ["pi"]
    assert state["plan_approved"] is True
    approved_payload = next(
        content for kind, content in stub._sent if kind == "plan_approved"
    )
    assert approved_payload["action"] == "skip"


@pytest.mark.asyncio
async def test_review_gate_modify_routes_back_with_guidance(no_plan_scope):
    stub = _planning_stub()
    stub.pi_agent.interpret_user_plan_feedback.return_value = {
        "intent": "modify",
        "action": "revise_with_bioinfo",
        "guidance_for_bioinfo": "Add a comparison against the control",
        "clarification_question": "",
    }
    state, analysis_state = _make_state(markdown=PLAN_A)

    result = await _open_gate(stub, state, "modify", "compare with control")

    doc = plan_book.active_plan_doc(analysis_state)
    assert result["user_plan_feedback"] == "Add a comparison against the control"
    assert result["plan_approved"] is False
    assert doc.status == "draft"
    assert not any(kind == "plan_approved" for kind, _ in stub._sent)
    call_kwargs = stub.pi_agent.interpret_user_plan_feedback.await_args.kwargs
    assert call_kwargs["user_input"] == "compare with control"
    assert call_kwargs["plan_markdown"] == doc.markdown


@pytest.mark.asyncio
async def test_review_gate_applies_revision_proposal_once(no_plan_scope):
    stub = _planning_stub()
    state, analysis_state = _make_state(
        markdown="# Round 2 plan\n\n## Steps\n1. Done step\n2. Pending step\n",
        status="approved",
    )
    doc = plan_book.active_plan_doc(analysis_state)
    plan_book.tick(doc, 1, "done", "finished step 1")
    doc.pending_proposal = PLAN_REVISION
    doc.pending_proposal_reason = "new comparison requested"
    state["plan_revision_needed"] = True

    await _open_gate(stub, state, "approve")

    steps = plan_book.parse_steps(doc.markdown)
    assert [(view.number, view.checked) for view in steps] == [(1, True), (2, False)]
    assert len(doc.revisions) == 1
    assert doc.revisions[0].decided_by == "user"
    assert doc.revisions[0].decision == "accepted"
    assert doc.pending_proposal == ""
    assert doc.pending_proposal_reason == ""
    assert state["plan_revision_resume"] is True
    assert state["plan_revision_needed"] is False
    assert (doc.key, "revised") in stub._published

    # Re-entering the gate after an applied revision is a fast pass: the
    # proposal must never be applied twice.
    plan_review_sends = sum(kind == "plan_review" for kind, _ in stub._sent)
    result = await stub._user_review_gate(state)
    assert result is state
    assert len(doc.revisions) == 1
    assert sum(kind == "plan_review" for kind, _ in stub._sent) == plan_review_sends
    assert state["plan_approved"] is True


@pytest.mark.asyncio
async def test_review_gate_fails_without_draftable_plan(no_plan_scope):
    stub = _planning_stub()
    state, analysis_state = _make_state()

    result = await stub._user_review_gate(state)

    assert result is state
    assert state["failed_node"] == "planning_dialogue"
    assert state["should_continue"] is False
    assert analysis_state.status == TaskStatus.FAILED
    assert ("planning_aborted") in [change for _, change in stub._syncs]
    assert any(kind == "error" for kind, _ in stub._sent)


# ---------------------------------------------------------------------------
# Offline /plan-review route
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_offline_plan_review_approves_active_draft(monkeypatch):
    import backend.routes.interaction as interaction

    state, analysis_state = _make_state(markdown=PLAN_A)
    doc = plan_book.active_plan_doc(analysis_state)
    analysis_state.status = TaskStatus.WAITING_PLAN_REVIEW

    async def fake_owner(session_id, user_id):
        return analysis_state

    saved = []

    async def fake_save(session_id, saved_state):
        saved.append(saved_state)

    async def fake_pause(session_id, saved_state):
        saved.append(("paused", saved_state))

    monkeypatch.setattr(interaction, "require_session_ownership", fake_owner)
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "async_save_session", fake_save)
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", fake_pause)

    request = MagicMock()
    request.state.user_id = "user-1"
    response = await interaction.submit_plan_review(
        "offline-session", request, PlanReviewRequest(action="approve")
    )

    assert response.success is True
    assert doc.status == "approved"
    assert doc.approved_by == ["user"]
    assert len(saved) == 2 and saved[1][0] == "paused"


@pytest.mark.asyncio
async def test_offline_plan_review_applies_pending_proposal(monkeypatch):
    import backend.routes.interaction as interaction

    state, analysis_state = _make_state(markdown=PLAN_A, status="approved")
    doc = plan_book.active_plan_doc(analysis_state)
    doc.pending_proposal = PLAN_REVISION
    doc.pending_proposal_reason = "new comparison"
    analysis_state.status = TaskStatus.WAITING_PLAN_REVIEW

    async def fake_owner(session_id, user_id):
        return analysis_state

    async def fake_save(session_id, saved_state):
        return None

    async def fake_pause(session_id, saved_state):
        return None

    monkeypatch.setattr(interaction, "require_session_ownership", fake_owner)
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "async_save_session", fake_save)
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", fake_pause)

    request = MagicMock()
    request.state.user_id = "user-1"
    await interaction.submit_plan_review(
        "offline-session", request, PlanReviewRequest(action="skip")
    )

    assert doc.pending_proposal == ""
    assert doc.pending_proposal_reason == ""
    assert len(doc.revisions) == 1
    assert doc.revisions[0].decided_by == "user"
    assert doc.status == "approved"
