"""Live text-plan tools: update_plan, propose_plan_change and plan callbacks."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents import bioinformatics_agent as bio_mod
from backend.agents.bioinformatics import (
    executor_collaboration,
    executor_controller,
    executor_plan,
    executor_report,
)
from backend.agents.bioinformatics.executor_dispatch import ToolAction, ToolRuntime
from backend.agents.bioinformatics.executor_loop import _plan_change_revision
from backend.agents.bioinformatics.shared import (
    build_plan_doc_context,
    inject_plan_doc_revision,
)
from backend.agents.bioinformatics_agent import _resume_budget_after_plan_revision
from backend.constants import LlmFailureAction
from backend.models.schemas import AnalysisState
from backend.services import chat_plans, plan_book
from backend.services.plan_runtime import change_revision_count
from backend.workflow.callbacks import CallbacksMixin
from backend.workflow.helpers import WorkflowSupersededError, WorkflowTerminatedError


def _call(name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(id=f"call-{name}", name=name, arguments=arguments)


def _state_with_plan(markdown: str | None = None) -> tuple[AnalysisState, object]:
    state = AnalysisState(id="plan-tools-session", user_id="user")
    doc = plan_book.create_plan_doc(
        state,
        round_number=state.current_round,
        stage="stage2",
        markdown=markdown or (
            "# Plan\n\n## Steps\n\n"
            "- [ ] 1. Load the matrix\n"
            "- [ ] 2. Cluster the cells\n"
            "- [ ] 3. Summarize the clusters\n"
        ),
    )
    plan_book.approve(doc, by=["pi", "user"])
    return state, doc


def _agent(**overrides) -> SimpleNamespace:
    agent = SimpleNamespace(
        _plan_cells_since_tick=[],
        _plan_pending_reminded=False,
        plan_change_callback=AsyncMock(return_value={
            "decision": "reject",
            "message": "Not now.",
            "pending": "",
        }),
        plan_published_callback=AsyncMock(),
        _notify=AsyncMock(),
    )
    agent.__dict__.update(overrides)
    return agent


def _runtime(state, agent, *, run_kind: str = "ordinary", plan_doc_key=None) -> ToolRuntime:
    return ToolRuntime(
        agent=agent,
        state=state,
        messages=[],
        analysis_log=[],
        step_count=1,
        agent_reasoning=None,
        planning_stage="full",
        review_callback=None,
        step_figures=[],
        all_figures=[],
        all_findings=[],
        mechanism_programs=[],
        annotation_completed=True,
        annotation_retry_required=False,
        annotation_retry_attempts=0,
        consecutive_errors=0,
        total_errors=0,
        figures_rendered=0,
        evidence_gate_degraded=False,
        evidence_gate_findings=[],
        reported_evidence_ids=[],
        accepted_finding_records=[],
        mechanism_programs_registered=False,
        completed=False,
        plan_revision_needed=False,
        plan_revision_context={},
        executor_run_kind=run_kind,
        plan_doc_key=plan_doc_key,
    )


@pytest.mark.asyncio
async def test_update_plan_ticks_with_cells_and_returns_pending():
    state, doc = _state_with_plan()
    agent = _agent()
    for count in (12, 13, 0):
        executor_plan.note_plan_cell(agent, count)
    context = _runtime(state, agent)

    action = await executor_plan.handle_update_plan(
        context,
        _call("update_plan", {
            "step": 1, "outcome": "done", "summary": "Loaded the matrix",
        }),
    )

    assert action is ToolAction.CONTINUE
    assert agent._plan_cells_since_tick == []
    assert "cells 12–13" in doc.markdown
    assert "- [x] 1. Load the matrix" in doc.markdown
    assert "Step 1 recorded." in context.messages[-1]["content"]
    assert "Remaining steps:" in context.messages[-1]["content"]
    assert "- [ ] 2. Cluster the cells" in context.messages[-1]["content"]
    agent.plan_published_callback.assert_awaited_once_with("tick", plan_key=doc.key)


@pytest.mark.asyncio
async def test_update_plan_unknown_step_returns_mechanical_error():
    state, doc = _state_with_plan()
    agent = _agent()
    context = _runtime(state, agent)
    before = doc.markdown

    action = await executor_plan.handle_update_plan(
        context,
        _call("update_plan", {
            "step": 9, "outcome": "done", "summary": "Nope",
        }),
    )

    assert action is ToolAction.CONTINUE
    assert "does not exist" in context.messages[-1]["content"]
    assert "Pending steps" in context.messages[-1]["content"]
    assert doc.markdown == before
    agent.plan_published_callback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("run_kind", ["chat", "supplementary"])
async def test_plan_tools_ignored_outside_ordinary_run(run_kind):
    state, doc = _state_with_plan()
    agent = _agent()
    context = _runtime(state, agent, run_kind=run_kind)
    before = doc.markdown

    update_action = await executor_plan.handle_update_plan(
        context,
        _call("update_plan", {
            "step": 1, "outcome": "done", "summary": "Loaded",
        }),
    )
    propose_action = await executor_plan.handle_propose_plan_change(
        context,
        _call("propose_plan_change", {
            "reason": "faster path",
            "new_pending_steps": "- [ ] 2. Faster cluster",
        }),
    )

    assert update_action is ToolAction.CONTINUE
    assert propose_action is ToolAction.CONTINUE
    assert doc.markdown == before
    assert "No plan is active" in context.messages[0]["content"]
    assert "No plan is active" in context.messages[1]["content"]
    agent.plan_change_callback.assert_not_awaited()
    agent.plan_published_callback.assert_not_awaited()


@pytest.mark.asyncio
async def test_propose_change_escalate_breaks_loop():
    state, doc = _state_with_plan()
    plan_book.tick(doc, 1, "done", "Loaded the matrix")
    agent = _agent()
    agent.plan_change_callback = AsyncMock(return_value={
        "decision": "escalate",
        "message": "Needs user approval.",
        "pending": "- [ ] 2. Cluster the cells",
    })
    context = _runtime(state, agent)

    action = await executor_plan.handle_propose_plan_change(
        context,
        _call("propose_plan_change", {
            "reason": "Needs a new input",
            "new_pending_steps": "- [ ] 2. Reload the matrix\n- [ ] 3. Cluster",
        }),
    )

    assert action is ToolAction.BREAK
    assert context.plan_revision_needed is True
    assert context.plan_revision_context == {
        "reason": "Needs a new input",
        "proposal": "- [ ] 2. Reload the matrix\n- [ ] 3. Cluster",
        "source": "propose_plan_change",
    }
    assert context.messages[-1]["content"] == executor_plan.PLAN_CHANGE_ESCALATED_REPLY


@pytest.mark.asyncio
async def test_propose_change_accept_continues():
    state, doc = _state_with_plan()
    plan_book.tick(doc, 1, "done", "Loaded the matrix")
    agent = _agent()
    agent.plan_change_callback = AsyncMock(return_value={
        "decision": "accept",
        "message": "Use the faster cluster path.",
        "pending": "- [ ] 2. Cluster with the faster path",
    })
    context = _runtime(state, agent)

    action = await executor_plan.handle_propose_plan_change(
        context,
        _call("propose_plan_change", {
            "reason": "The old method is too slow",
            "new_pending_steps": "- [ ] 2. Cluster with the faster path",
        }),
    )

    assert action is ToolAction.CONTINUE
    assert context.plan_revision_needed is False
    assert "Use the faster cluster path." in context.messages[-1]["content"]
    assert "Remaining steps:" in context.messages[-1]["content"]
    assert "- [ ] 2. Cluster the cells" in context.messages[-1]["content"]
    agent.plan_change_callback.assert_awaited_once_with(
        "The old method is too slow", "- [ ] 2. Cluster with the faster path",
    )


@pytest.mark.asyncio
async def test_report_findings_reminds_once_about_pending_steps(monkeypatch):
    executor_report.bind_facade(bio_mod)
    state, doc = _state_with_plan()
    plan_book.tick(doc, 1, "done", "Loaded the matrix")
    agent = _agent()
    context = _runtime(state, agent)
    prepared = []
    attempt = SimpleNamespace(
        finding_records=[{"text": "Clusters separate by condition"}],
        escaped_notes=[],
        gate_degraded=False,
        gate_findings=[],
        requested_evidence_ids=set(),
    )

    async def fake_prepare(ctx, tool_call):
        prepared.append(tool_call.id)
        return attempt

    monkeypatch.setattr(executor_report, "prepare_report_attempt", fake_prepare)
    monkeypatch.setattr(
        executor_report, "attach_report_observations", AsyncMock(),
    )
    monkeypatch.setattr(
        executor_report, "record_report_evidence_candidates", AsyncMock(),
    )
    monkeypatch.setattr(
        executor_report, "attach_evidence_sources", lambda *args, **kwargs: None,
    )

    first = await executor_report.handle_report_findings(
        context, _call("report_findings", {"summary": "s", "findings": []}),
    )

    assert first is ToolAction.CONTINUE
    assert context.completed is False
    assert prepared == []
    assert "not ticked" in context.messages[-1]["content"]
    assert "2" in context.messages[-1]["content"]

    second = await executor_report.handle_report_findings(
        context, _call("report_findings", {"summary": "s", "findings": []}),
    )

    assert second is ToolAction.BREAK
    assert context.completed is True
    assert prepared == ["call-report_findings"]


def test_inject_plan_doc_revision_only_when_revision_count_changes():
    state, doc = _state_with_plan()
    messages: list = []

    assert inject_plan_doc_revision(messages, doc, len(doc.revisions)) is False
    assert messages == []

    assert inject_plan_doc_revision(messages, doc, None) is True
    assert messages[-1]["role"] == "user"
    assert "[Approved Analysis Plan]" in messages[-1]["content"]

    plan_book.tick(doc, 1, "done", "Loaded the matrix")
    plan_book.replace_pending(
        doc,
        "- [ ] 2. Cluster with the faster path",
        reason="The old method is too slow",
        proposed_by="bioinformatics",
        decided_by="pi",
    )
    previous = len(doc.revisions) - 1
    assert inject_plan_doc_revision(messages, doc, previous) is True
    assert "faster path" in messages[-1]["content"]

    assert inject_plan_doc_revision(messages, doc, len(doc.revisions)) is False


def test_inject_plan_doc_revision_ignores_rejected_change():
    _state, doc = _state_with_plan()
    baseline = change_revision_count(doc)
    plan_book.record_change_decision(
        doc,
        reason="no",
        proposed_by="bioinformatics",
        decided_by="pi",
        decision="rejected",
        proposal="- [ ] 2. X",
    )

    assert len(doc.revisions) == baseline + 1
    assert change_revision_count(doc) == baseline
    assert inject_plan_doc_revision([], doc, baseline) is False


def test_plan_change_revision_ignores_rejected_rows():
    _state, doc = _state_with_plan()
    baseline = change_revision_count(doc)
    plan_book.record_change_decision(
        doc,
        reason="no",
        proposed_by="bioinformatics",
        decided_by="pi",
        decision="rejected",
        proposal="- [ ] 2. X",
    )

    assert len(doc.revisions) == baseline + 1
    assert _plan_change_revision(doc) == baseline
    assert _plan_change_revision(None) is None


@pytest.mark.asyncio
async def test_plan_change_callback_respects_revision_cap():
    state, doc = _state_with_plan()
    plan_book.tick(doc, 1, "done", "Loaded the matrix")
    plan_book.replace_pending(
        doc,
        "- [ ] 2. Cluster the cells",
        reason="First accepted change",
        proposed_by="bioinformatics",
        decided_by="pi",
        decision="accepted",
    )
    host = SimpleNamespace(
        session_id="plan-change-test",
        _current_analysis_state=state,
        config=SimpleNamespace(plan_max_revisions=1),
        _wait_for_llm_intervention=AsyncMock(return_value=LlmFailureAction.SKIP),
        _publish_plan_update=AsyncMock(),
        pi_agent=SimpleNamespace(
            decide_plan_change=AsyncMock(return_value={
                "decision": "accept",
                "pending_markdown": "- [ ] 2. A different cluster path",
                "guidance": "fine",
            }),
        ),
    )

    result = await CallbacksMixin._plan_change_callback(
        host, "Try another path", "- [ ] 2. A different cluster path",
    )

    assert result["decision"] == "reject"
    assert "- [ ] 2. Cluster the cells" in doc.markdown
    assert "A different cluster path" not in doc.markdown
    assert "rejected by PI" in doc.markdown
    kwargs = host.pi_agent.decide_plan_change.await_args.kwargs
    assert kwargs["allow_change"] is False


@pytest.mark.asyncio
async def test_consult_pi_no_longer_triggers_revision():
    executor_collaboration.bind_facade(bio_mod)
    state, doc = _state_with_plan()
    agent = _agent(
        pi_callback=AsyncMock(
            return_value="Use the approved method. [__PLAN_REVISION_NEEDED__]"
        ),
    )
    context = _runtime(state, agent)

    action = await executor_collaboration.handle_consult_pi(
        context,
        _call("consult_pi", {
            "question": "Which method?", "context": "The first one failed.",
        }),
    )

    assert action is ToolAction.CONTINUE
    assert context.plan_revision_needed is False
    assert context.plan_revision_context == {}
    assert "PI Response" in context.messages[-1]["content"]
    assert context.analysis_log[-1].step_type == "consult_pi"


def _resume_budget(checkpoint, revision):
    return _resume_budget_after_plan_revision(
        checkpoint,
        checkpoint_valid=True,
        step_count=45,
        current_max_steps=50,
        per_attempt_max_steps=50,
        active_plan_id="r01-full",
        active_plan_revision=revision,
    )


def test_resume_budget_resets_after_user_approved_revision():
    cp = {"active_plan_id": "r01-full", "plan_doc_revision": 1, "attempt_start_step": 0}
    assert _resume_budget(cp, 2) == (95, 45, True)


def test_resume_budget_kept_when_revision_unchanged():
    cp = {"active_plan_id": "r01-full", "plan_doc_revision": 2, "attempt_start_step": 0}
    assert _resume_budget(cp, 2) == (50, 0, False)


def test_resume_budget_kept_for_checkpoint_without_revision():
    cp = {"active_plan_id": "r01-full", "attempt_start_step": 0}
    assert _resume_budget(cp, 2) == (50, 0, False)


def test_resume_budget_does_not_reset_after_rejected_change():
    _state, doc = _state_with_plan()
    baseline = change_revision_count(doc)
    plan_book.record_change_decision(
        doc,
        reason="no",
        proposed_by="bioinformatics",
        decided_by="pi",
        decision="rejected",
        proposal="- [ ] 2. X",
    )
    cp = {
        "active_plan_id": "r01-full",
        "plan_doc_revision": baseline,
        "attempt_start_step": 0,
    }
    assert _resume_budget(cp, change_revision_count(doc)) == (50, 0, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("run_kind,stage,reply", [
    ("chat", "chat", executor_plan.CHAT_PLAN_CHANGE_REPLY),
    ("supplementary", "supp", executor_plan.SUPP_PLAN_CHANGE_REPLY),
])
async def test_side_run_ticks_only_its_own_plan(run_kind, stage, reply):
    state, workflow = _state_with_plan()
    side = plan_book.open_side_plan(state, "# Side\n\n- A\n- B\n", stage=stage)
    before = workflow.markdown
    agent = _agent()
    context = _runtime(state, agent, run_kind=run_kind, plan_doc_key=side.key)
    await executor_plan.handle_update_plan(
        context, _call("update_plan", {"step": 1, "outcome": "done", "summary": "A ok"}))
    assert "- [x] 1. A" in side.markdown and side.status == "executing"
    assert workflow.markdown == before and state.active_plan_key == workflow.key
    agent.plan_published_callback.assert_awaited_once_with("tick", plan_key=side.key)

    action = await executor_plan.handle_propose_plan_change(
        context, _call("propose_plan_change", {"reason": "r", "new_pending_steps": "- C"}))
    assert action is ToolAction.CONTINUE
    assert context.messages[-1]["content"] == reply
    assert side.revisions == []
    agent.plan_change_callback.assert_not_awaited()

    reminder = executor_plan.pending_steps_reminder(context)
    assert "2" in reminder and "propose_plan_change" not in reminder


def test_run_plan_doc_never_resolves_a_workflow_plan_for_chat():
    state, workflow = _state_with_plan()
    assert executor_plan.run_plan_doc(state, run_kind="chat", plan_doc_key=workflow.key) is None
    assert executor_plan.run_plan_doc(state, run_kind="chat", plan_doc_key=None) is None
    assert executor_plan.run_plan_doc(state, run_kind="supplementary", plan_doc_key=workflow.key) is None
    chat = plan_book.open_side_plan(state, "# Chat\n\n- A\n", stage="chat")
    assert executor_plan.run_plan_doc(
        state, run_kind="supplementary", plan_doc_key=chat.key) is None
    assert executor_plan.run_plan_doc(state, run_kind="ordinary", plan_doc_key=None) is workflow


def test_chat_plan_context_forbids_plan_changes():
    state, doc = _state_with_plan()
    text = build_plan_doc_context(doc, allow_changes=False)
    assert "update_plan" in text and "propose_plan_change" not in text
    assert "propose_plan_change" in build_plan_doc_context(doc)


@pytest.mark.asyncio
async def test_plan_doc_key_rejected_for_ordinary_runs():
    with pytest.raises(ValueError, match="only valid for Chat"):
        await executor_controller.run_autonomous_analysis(
            SimpleNamespace(), AnalysisState(id="s", user_id="u"), "x",
            run_kind="ordinary", plan_doc_key="chat-001", bindings=SimpleNamespace(facade=bio_mod))


@pytest.mark.asyncio
async def test_supplementary_run_accepts_a_plan_key(monkeypatch):
    reached = RuntimeError("reached loop context preparation")

    async def _stop(*_args, **_kwargs):
        raise reached

    monkeypatch.setattr(executor_controller.executor_loop, "prepare_loop_context", _stop)
    with pytest.raises(RuntimeError) as excinfo:
        await executor_controller.run_autonomous_analysis(
            SimpleNamespace(), AnalysisState(id="s", user_id="u"), "x",
            run_kind="supplementary", plan_doc_key="supp-001",
            bindings=SimpleNamespace(facade=bio_mod))
    assert excinfo.value is reached
