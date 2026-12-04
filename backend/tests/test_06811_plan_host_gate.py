"""0.68.11: the plan Host-integrity dialog at gate level.

These tests drive ``_user_review_gate`` (the wrapper that asks the user when
approval discovers Host lineage damage) with a durable pending receipt, so the
whole path is exercised: approval raises before any terminal write, the wrapper
asks outside the receipt lock, and the chosen action either approves the plan as
brand-new, re-plans, or stops with a report.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.constants import LlmFailureAction
from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    CohortDeclaration,
    PendingBatchReview,
    ResearchMandate,
    TaskStatus,
)
from backend.services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    gate_context,
    mark_gate_context,
    publish_gate_presentation,
)
from backend.services.gate_receipts import (
    answer_digest,
    pending_answer,
    record_pending_answer,
)
from backend.services.plan_approval import (
    PlanHostIntegrityError,
    complete_text_plan_approval,
    prepare_plan_approval,
)
from backend.services.plan_versions import committed_plan_version
from backend.workflow import SingleCellAnalysisWorkflow
from backend.workflow.planning_parts import review as review_module
from backend.workflow.planning_parts.review import (
    _plan_lineage_replan_key,
    _user_review_gate_once,
)
from backend.workflow.state import make_initial_workflow_state


def _plan(plan_id, *, status="draft", revision_of=None, stage="stage1",
          lineage_contract=1, body="# Plan\n\nQC and annotate.") -> AnalysisPlan:
    return AnalysisPlan(
        id=plan_id,
        phase="exploration",
        stage=stage,
        body=body,
        cohort_declaration_draft={"scope": "full"},
        steps=[],
        status=status,
        revision_of=revision_of,
        lineage_contract=lineage_contract,
        change_explanation="expand the QC step" if revision_of else None,
    )


def _state(*, round_number=1, autonomy="manual") -> AnalysisState:
    return AnalysisState(
        user_id="owner",
        plan_format="text",
        current_round=round_number,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        research_mandate=ResearchMandate(objective="x", autonomy=autonomy),
    )


def _workflow(session_id="s") -> SingleCellAnalysisWorkflow:
    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = session_id
    wf._settings_provider = None
    wf._plan_review_event = asyncio.Event()
    wf._plan_review_action = None
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf._wait_for_llm_intervention = AsyncMock()
    wf._build_plan_dialogue_html = lambda history: ""
    return wf


def _open_gate(state, plan, *, stage="stage1", wait_seconds=-1,
               gate="plan_review"):
    begin_gate_context(
        state, gate, round_number=state.current_round,
        stage=stage, plan_id=plan.id,
    )
    bind_gate_mandate(state, gate)
    mark_gate_context(state, gate, pending_actor="user",
                      pending_action={"action": "approve"})
    ctx = publish_gate_presentation(
        state, gate, wait_seconds=wait_seconds, plan_id=plan.id,
    )
    return ctx


def _pending_approval(state, ctx, gate="plan_review"):
    return record_pending_answer(
        state, gate,
        instance_id=ctx["instance_id"],
        presentation_revision=ctx["presentation_revision"],
        digest=answer_digest(action={"action": "approve"}),
        client_request_id="click-approve",
        action={"action": "approve"},
        actor="user",
        extra={"origin": "user", "hard_wait_confirmed": True},
    )


def _graph(state, *, stage="stage1"):
    return {"analysis_state": state, "planning_stage": stage,
            "plan_approved": False}


@pytest.fixture(autouse=True)
def _isolated_sessions():
    from backend.state import sessions

    saved = dict(sessions)
    yield
    sessions.clear()
    sessions.update(saved)


@pytest.mark.asyncio
async def test_skip_approves_the_plan_as_brand_new():
    """The 0.68.10 defect: recording a terminal row first made skip a no-op."""
    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)

    wf = _workflow()
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.SKIP)

    result = await wf._user_review_gate(_graph(state))

    assert wf._drive_hitl_gate.await_count == 1
    info = wf._drive_hitl_gate.await_args.kwargs["info_payload"]
    assert info["allowed_actions"] == ["retry", "skip", "terminate"]
    assert result["plan_approved"] is True
    assert plan.status == "approved"
    assert plan.revision_of is None
    assert state.current_plan is plan
    assert pending_answer(state, "plan_review") is None
    records = [
        row for row in state.gate_decision_records
        if row.gate == "plan_review"
    ]
    assert [row.action.get("action") for row in records] == ["approve"]
    assert records[0].action.get("lineage_override") == "fresh"


@pytest.mark.asyncio
async def test_fresh_approval_consumes_a_modify_receipt_that_proceeded():
    """m04053 issue 1: a "modify" receipt the PI interpreted as "proceed" is the
    one that sends the approval into Host damage, so "approve as brand-new" must
    consume it instead of leaving it pending on a closed gate."""
    from backend.services.gate_receipts import answer_receipts
    from backend.workflow.planning_parts.review import _approve_fresh_plan_as_user

    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    mark_gate_context(
        state, "plan_review",
        pending_actor="user", pending_action={"action": "modify"},
    )
    record_pending_answer(
        state, "plan_review",
        instance_id=ctx["instance_id"],
        presentation_revision=ctx["presentation_revision"],
        digest=answer_digest(action={"action": "modify", "outcome": "proceed"}),
        client_request_id="click-modify",
        action={"action": "modify", "outcome": "proceed"},
        actor="user",
        extra={"origin": "user", "hard_wait_confirmed": True},
    )

    wf = _workflow()
    result = await _approve_fresh_plan_as_user(wf, _graph(state))

    assert result["plan_approved"] is True
    assert plan.status == "approved"
    assert plan.revision_of is None
    assert pending_answer(state, "plan_review") is None
    applied = [
        row for row in answer_receipts(state, "plan_review")
        if row.get("state") == "answer_applied"
    ]
    assert applied[-1]["action"]["action"] == "modify"
    assert applied[-1]["result"] == {"action": "modify", "outcome": "proceed"}


@pytest.mark.asyncio
async def test_question_is_asked_without_holding_the_receipt_lock():
    from backend.state import get_receipt_lock

    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)
    seen_lock = []

    wf = _workflow()

    async def ask(*args, **kwargs):
        seen_lock.append(get_receipt_lock(wf.session_id).locked())
        return LlmFailureAction.TERMINATE

    wf._drive_hitl_gate = ask
    await wf._user_review_gate(_graph(state))

    assert seen_lock == [False]
    # The failed approval kept the user's answer on disk for a fixed build.
    assert pending_answer(state, "plan_review") is not None


@pytest.mark.asyncio
async def test_retry_withdraws_the_answer_and_counts_one_replan():
    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)

    wf = _workflow()
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.RETRY)

    result = await wf._user_review_gate(_graph(state))

    key = _plan_lineage_replan_key(state)
    assert state.plan_lineage_replans[key] == 1
    assert pending_answer(state, "plan_review") is None
    assert result["plan_approved"] is False
    assert result["should_continue"] is True
    assert state.current_plan is plan and plan.status == "draft"
    outcomes = [
        row.action for row in state.gate_decision_records
        if row.gate == "plan_review"
    ]
    assert outcomes[0]["action"] == "replan"
    assert outcomes[0]["reason"] == "plan_lineage_unresolved"


@pytest.mark.asyncio
async def test_spent_replan_is_no_longer_offered():
    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)
    state.plan_lineage_replans[_plan_lineage_replan_key(state)] = 1

    wf = _workflow()
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.TERMINATE)

    await wf._user_review_gate(_graph(state))

    info = wf._drive_hitl_gate.await_args.kwargs["info_payload"]
    # One replan is already spent, so only skip/terminate remain; skip stays
    # offered because no execution review is pending.
    assert info["allowed_actions"] == ["skip", "terminate"]
    assert state.round_loop.user_summary_requested is True


@pytest.mark.asyncio
async def test_terminate_stops_with_a_report():
    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)

    wf = _workflow()
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.TERMINATE)

    result = await wf._user_review_gate(_graph(state))

    assert result["plan_approved"] is False
    assert result["should_continue"] is False
    assert result["human_stop_requested"] is True
    assert state.round_loop.user_summary_requested is True
    outcomes = [
        row.action for row in state.gate_decision_records
        if row.gate == "plan_review"
    ]
    assert outcomes[0]["action"] == "terminate"


@pytest.mark.asyncio
async def test_wedged_session_replay_clears_the_legacy_feedback():
    """A5: terminal context with a pi_reviewing plan re-enters planning."""
    state = _state()
    draft = _plan("d1")
    current = _plan("p3", revision_of="d1", status="pi_reviewing")
    state.current_plan = current
    state.plan_dialogue_history = [
        {"round": 1, "plan": draft.model_dump(mode="json"),
         "pi_decision": "revise"},
    ]
    begin_gate_context(
        state, "plan_review", round_number=1, stage="stage1",
        plan_id=current.id,
    )
    bind_gate_mandate(state, "plan_review")
    mark_gate_context(state, "plan_review", terminal_recorded=True)

    seed = make_initial_workflow_state(state)
    seed["user_plan_feedback"] = (
        "The plan's cohort declaration is invalid: the revision predecessor "
        "is not an approved plan version"
    )
    wf = _workflow()
    wf._drive_hitl_gate = AsyncMock()

    result = await _user_review_gate_once(wf, seed)

    assert seed["planning_stage"] == "stage1"
    assert result["plan_approved"] is False
    assert result["user_plan_feedback"] is None
    assert wf._drive_hitl_gate.await_count == 0
    assert result["should_continue"] is True


@pytest.mark.asyncio
async def test_failed_install_rolls_back_the_revision_rewrite():
    """The resolver rewrites ``revision_of``; a later failure must undo it."""
    state = _state()
    ancestor = _plan("a", status="approved")
    state.plan_versions = [ancestor]
    plan = _plan("c", revision_of="b")
    # ``install_revision`` refuses an empty explanation, which happens after
    # the pointer was rewritten from "b" to the committed ancestor "a".
    plan.change_explanation = ""
    draft = _plan("b", revision_of="a")
    state.current_plan = plan
    state.plan_dialogue_history = [
        {"round": 1, "plan": draft.model_dump(mode="json"),
         "pi_decision": "revise"},
    ]
    _open_gate(state, plan)

    wf = _workflow()
    with pytest.raises(PlanHostIntegrityError):
        await wf._approve_plan(_graph(state), plan, state, "approved")

    # The rewrite to "a" never survives a rejected approval.
    assert plan.revision_of == "b"
    assert state.current_plan is plan
    assert plan.status == "draft"


def test_duplicate_declarations_are_a_host_error_before_any_write():
    state = _state()
    plan = _plan("p1", status="user_reviewing")
    state.current_plan = plan
    for _ in range(2):
        state.cohort_declarations.append(
            CohortDeclaration(
                plan_id="p1", plan_version="p1", scope="full",
            )
        )

    with pytest.raises(PlanHostIntegrityError) as prepare_error:
        prepare_plan_approval(state, plan)
    assert prepare_error.value.code in {"plan_host_integrity",
                                        "plan_lineage_unresolved"}
    with pytest.raises(PlanHostIntegrityError):
        complete_text_plan_approval(
            state, plan, actor="user", decision_id="decision-1",
            mandate=None, planning_stage="stage1",
        )
    assert plan.status == "user_reviewing"
    assert committed_plan_version(state, "p1") is None


@pytest.mark.asyncio
async def test_current_plan_off_the_lineage_is_a_host_error():
    state = _state()
    ancestor = _plan("a", status="approved")
    state.plan_versions = [ancestor]
    draft = _plan("b", revision_of="a")
    plan = _plan("c", revision_of="b")
    unrelated = _plan("u", revision_of="somewhere-else")
    state.current_plan = unrelated
    state.plan_dialogue_history = [
        {"round": 1, "plan": draft.model_dump(mode="json"),
         "pi_decision": "revise"},
    ]
    _open_gate(state, plan)

    wf = _workflow()
    with pytest.raises(PlanHostIntegrityError):
        await wf._approve_plan(_graph(state), plan, state, "approved")
    assert state.current_plan is unrelated
    assert plan.status == "draft"


@pytest.mark.asyncio
async def test_skip_is_not_offered_while_an_execution_review_is_pending():
    state = _state(round_number=1)
    executed = _plan("a", status="approved", stage="stage1")
    state.plan_versions = [executed]
    # The execution review points at a plan that never committed, so the
    # lineage stays unresolved even though a review is pending.
    state.round_loop.pending_execution_review = PendingBatchReview(
        review_id="r", batch_id="b", dispatch_id="d", round_number=2,
        budget_scope="r2:stage2", plan_id="gone", plan_version_text="gone",
        review={"control_action": "request_changes"},
        mandate_snapshot={}, mandate_captured=True,
    )
    revision = _plan("c", revision_of="ghost", stage="stage1")
    state.current_plan = revision
    # An execution-requested revision is presented through ``plan_revision``.
    ctx = _open_gate(state, revision, stage="stage1", gate="plan_revision")
    _pending_approval(state, ctx, gate="plan_revision")

    wf = _workflow()
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.TERMINATE)

    await wf._user_review_gate(_graph(state))

    info = wf._drive_hitl_gate.await_args.kwargs["info_payload"]
    assert "skip" not in info["allowed_actions"]
    assert info["allowed_actions"] == ["retry", "terminate"]
    # Stop cancels the runnable review, so only assert the answer survived.
    assert pending_answer(state, "plan_revision") is not None


@pytest.mark.asyncio
async def test_cold_gate_wrapper_binds_the_live_session_owner():
    """m02960 issue 2: the wrapper must bind the recovered owner, not the copy.

    Only ``_user_review_gate_once`` rebound the checkpoint copy before 0.68.13,
    so a question, the replan counter, or a receipt written by the wrapper
    landed on the deserialized copy and was lost.
    """
    from backend.state import sessions
    from backend.workflow.gate_recovery import capture_cold_gate_owner

    owner = _state()
    plan = _plan("p1", revision_of="ghost")
    owner.current_plan = plan
    ctx = _open_gate(owner, plan)
    _pending_approval(owner, ctx)

    # The graph was reloaded from a checkpoint: the node receives a copy, while
    # the live session object stays in the registry.
    copy = owner.model_copy(deep=True)
    sessions[str(owner.id)] = owner

    wf = _workflow(owner.id)
    wf._drive_hitl_gate = AsyncMock(return_value=LlmFailureAction.RETRY)
    capture_cold_gate_owner(wf, owner, "user_review_gate")

    result = await wf._user_review_gate(_graph(copy))

    assert result["analysis_state"] is owner
    key = _plan_lineage_replan_key(owner)
    # The counter and the withdrawal landed on the live owner, not the copy.
    assert owner.plan_lineage_replans[key] == 1
    assert copy.plan_lineage_replans == {}
    assert pending_answer(owner, "plan_review") is None
    assert pending_answer(copy, "plan_review") is not None
    assert wf._cold_gate_owner_binding is None


@pytest.mark.asyncio
async def test_skip_approval_still_asks_after_the_declaration_budget():
    """m02960 issue 3a: a fresh approval must still reach the declaration check.

    ``_approve_fresh_plan_as_user`` used to return immediately, so when "approve
    as brand-new" coincided with the third rejected declaration the user was
    never asked and the next planning round got no feedback.
    """
    from backend.workflow.planning_parts import review as review_module

    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)
    asked = []

    async def host_question(w, graph_state, exc):
        asked.append("host")
        return "skip"

    async def declaration_question(w, graph_state, detail, key):
        asked.append("declaration")
        return "retry"

    async def raise_host(w, graph_state):
        raise PlanHostIntegrityError(
            "the plan revision lineage cannot be resolved",
            code="plan_lineage_unresolved",
        )

    async def fresh_hits_the_budget(w, graph_state):
        # Emulate a fresh approval that is rejected on its declaration for the
        # third time: ``_approve_plan`` leaves this signal for the wrapper.
        graph_state["plan_declaration_exhausted"] = {
            "key": "scope:declaration",
            "detail": "a subset declaration must name exclusions",
            "count": 3,
        }
        graph_state["plan_approved"] = False
        return graph_state

    wf = _workflow()
    originals = (
        review_module._user_review_gate_once,
        review_module._approve_fresh_plan_as_user,
        review_module._ask_plan_host_integrity,
        review_module._ask_plan_declaration,
    )
    review_module._user_review_gate_once = raise_host
    review_module._approve_fresh_plan_as_user = fresh_hits_the_budget
    review_module._ask_plan_host_integrity = host_question
    review_module._ask_plan_declaration = declaration_question
    try:
        result = await wf._user_review_gate(_graph(state))
    finally:
        (
            review_module._user_review_gate_once,
            review_module._approve_fresh_plan_as_user,
            review_module._ask_plan_host_integrity,
            review_module._ask_plan_declaration,
        ) = originals

    # Skip applied the fresh approval and then still asked about the declaration.
    assert asked == ["host", "declaration"]
    assert state.plan_declaration_grants["scope:declaration"] == 1
    assert result["plan_approved"] is False
    assert result["should_continue"] is True
    assert "cohort declaration is still invalid" in result["user_plan_feedback"]

def test_fresh_approval_parks_until_the_decision_can_be_saved(monkeypatch):
    """A refused save keeps the gate parked for a retry, not the node failing.

    "Approve as brand-new" runs outside the durable-receipt consumer, so it
    must reproduce that consumer's behaviour on its own: the approval rolls
    back, the receipt stays pending, and the user is told how to retry.
    """
    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)
    wf = _workflow()

    real_save = review_module._save_plan_answer
    saves: list[str] = []
    observed: dict = {}

    async def flaky_save(workflow, analysis_state, change):
        saves.append(change)
        if len(saves) == 1:
            raise review_module._PlanAnswerSaveError(
                "Could not save the plan decision"
            )
        return await real_save(workflow, analysis_state, change)

    async def record_retry_wait(workflow, analysis_state, gate):
        observed["plan_status"] = plan.status
        observed["status"] = analysis_state.status
        observed["receipt_pending"] = (
            pending_answer(analysis_state, gate) is not None
        )
        return None

    monkeypatch.setattr(review_module, "_save_plan_answer", flaky_save)
    monkeypatch.setattr(
        review_module, "_wait_for_plan_receipt_retry", record_retry_wait,
    )

    result = asyncio.run(
        review_module._approve_fresh_plan_as_user(wf, _graph(state))
    )

    assert saves == ["plan_approved", "plan_approved"]
    # The refused save rolled the approval back and kept the receipt.  The
    # session parks at the plan gate, not as a running task, so Resume can
    # wake it and an SDK does not read it as active work.
    assert observed == {
        "plan_status": "draft",
        "status": TaskStatus.WAITING_PLAN_REVIEW,
        "receipt_pending": True,
    }
    messages = [str(call.args[1]) for call in wf._send_message.await_args_list]
    assert any("could not be applied" in text for text in messages)
    assert result["plan_approved"] is True
    assert plan.status == "approved"
    assert pending_answer(state, "plan_review") is None


def test_fresh_approval_returns_to_the_gate_when_the_answer_is_withdrawn(monkeypatch):
    """A withdrawal while parked must not approve the plan without an answer."""
    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)
    wf = _workflow()

    async def failing_save(workflow, analysis_state, change):
        raise review_module._PlanAnswerSaveError(
            "Could not save the plan decision"
        )

    async def withdraw_then_wake(workflow, analysis_state, gate):
        review_module._withdraw_plan_receipt(analysis_state, gate)
        return None

    monkeypatch.setattr(review_module, "_save_plan_answer", failing_save)
    monkeypatch.setattr(
        review_module, "_wait_for_plan_receipt_retry", withdraw_then_wake,
    )

    graph = _graph(state)
    with pytest.raises(review_module._PlanAnswerWithdrawn):
        asyncio.run(
            review_module._approve_fresh_plan_as_user(wf, graph)
        )

    assert plan.status == "draft"
    assert plan.revision_of == "ghost"
    assert graph["plan_approved"] is False
    assert pending_answer(state, "plan_review") is None


def test_fresh_approval_withdrawal_before_the_wait_returns_to_the_gate(
    monkeypatch,
):
    """Withdrawing just before the park must not fall through to planning."""
    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)
    wf = _workflow()
    waited: list[int] = []

    async def failing_save(workflow, analysis_state, change):
        raise review_module._PlanAnswerSaveError(
            "Could not save the plan decision"
        )

    async def notify_then_withdraw(workflow, gate, exc):
        review_module._withdraw_plan_receipt(state, gate)

    async def record_wait(workflow, analysis_state, gate):
        waited.append(1)
        return None

    monkeypatch.setattr(review_module, "_save_plan_answer", failing_save)
    monkeypatch.setattr(
        review_module, "_notify_plan_receipt_retry", notify_then_withdraw,
    )
    monkeypatch.setattr(
        review_module, "_wait_for_plan_receipt_retry", record_wait,
    )

    graph = _graph(state)
    with pytest.raises(review_module._PlanAnswerWithdrawn):
        asyncio.run(
            review_module._approve_fresh_plan_as_user(wf, graph)
        )

    assert waited == []
    assert plan.status == "draft"
    assert graph["plan_approved"] is False


def test_withdrawn_fresh_approval_reenters_the_gate():
    """The wrapper waits for a new decision instead of approving or replanning."""
    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    _open_gate(state, plan)
    wf = _workflow()
    calls: list[str] = []

    async def gate_again(w, graph_state):
        calls.append("gate")
        if len(calls) == 1:
            raise PlanHostIntegrityError(
                "the plan revision lineage cannot be resolved",
                code="plan_lineage_unresolved",
            )
        graph_state["plan_approved"] = True
        return graph_state

    async def host_question(w, graph_state, exc, **kwargs):
        return "skip"

    async def withdrawn(w, graph_state):
        raise review_module._PlanAnswerWithdrawn()

    originals = (
        review_module._user_review_gate_once,
        review_module._approve_fresh_plan_as_user,
        review_module._ask_plan_host_integrity,
    )
    review_module._user_review_gate_once = gate_again
    review_module._approve_fresh_plan_as_user = withdrawn
    review_module._ask_plan_host_integrity = host_question
    try:
        result = asyncio.run(wf._user_review_gate(_graph(state)))
    finally:
        (
            review_module._user_review_gate_once,
            review_module._approve_fresh_plan_as_user,
            review_module._ask_plan_host_integrity,
        ) = originals

    assert calls == ["gate", "gate"]
    assert result["plan_approved"] is True


def test_fresh_approval_pushes_the_parked_status(monkeypatch):
    """The parked status reaches the open page without a durable write."""
    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)
    wf = _workflow()
    seen: list[tuple[str, object]] = []

    real_save = review_module._save_plan_answer
    attempts: list[str] = []

    async def failing_once(workflow, analysis_state, change):
        attempts.append(change)
        if len(attempts) == 1:
            raise review_module._PlanAnswerSaveError(
                "Could not save the plan decision"
            )
        return await real_save(workflow, analysis_state, change)

    async def record_sync(workflow, analysis_state, gate):
        seen.extend(
            (call.args[1], call.kwargs.get("persist"))
            for call in workflow._send_state_sync.await_args_list
        )
        return None

    monkeypatch.setattr(review_module, "_save_plan_answer", failing_once)
    monkeypatch.setattr(
        review_module, "_wait_for_plan_receipt_retry", record_sync,
    )

    asyncio.run(
        review_module._approve_fresh_plan_as_user(wf, _graph(state))
    )

    # The answer-received bar, withdraw and Resume all hang off this sync.
    assert ("plan_review", False) in seen


def test_fresh_approval_does_not_apply_a_replaced_answer(monkeypatch):
    """A 'modify' submitted while parked is interpreted by the gate, not here."""
    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)
    wf = _workflow()

    real_save = review_module._save_plan_answer
    attempts: list[str] = []

    async def failing_once(workflow, analysis_state, change):
        attempts.append(change)
        if len(attempts) == 1:
            raise review_module._PlanAnswerSaveError(
                "Could not save the plan decision"
            )
        return await real_save(workflow, analysis_state, change)

    async def replace_the_answer(workflow, analysis_state, gate):
        review_module._withdraw_plan_receipt(analysis_state, gate)
        record_pending_answer(
            state, gate,
            instance_id=ctx["instance_id"],
            presentation_revision=ctx["presentation_revision"],
            digest=answer_digest(
                action={"action": "modify", "outcome": "proceed"}
            ),
            client_request_id="click-modify-2",
            action={"action": "modify", "outcome": "proceed"},
            actor="user",
            extra={"origin": "user", "hard_wait_confirmed": True},
        )
        return None

    monkeypatch.setattr(review_module, "_save_plan_answer", failing_once)
    monkeypatch.setattr(
        review_module, "_wait_for_plan_receipt_retry", replace_the_answer,
    )

    graph = _graph(state)
    with pytest.raises(review_module._PlanAnswerWithdrawn):
        asyncio.run(
            review_module._approve_fresh_plan_as_user(wf, graph)
        )

    # The new answer is left for the gate's own interpretation: a modify must
    # not be consumed as "proceed" just because the save of the first answer
    # was refused.
    assert plan.status == "draft"
    assert graph["plan_approved"] is False
    pending = pending_answer(state, "plan_review")
    assert pending is not None
    assert pending["client_request_id"] == "click-modify-2"


def test_fresh_approval_stop_during_a_refused_save_ends_the_run(monkeypatch):
    """Stop while the decision cannot be saved is honoured, not ignored."""
    state = _state()
    plan = _plan("p1", revision_of="ghost")
    state.current_plan = plan
    ctx = _open_gate(state, plan)
    _pending_approval(state, ctx)
    wf = _workflow()

    async def refuse_save(workflow, analysis_state, change):
        raise review_module._PlanAnswerSaveError(
            "Could not save the plan decision"
        )

    async def stop_wait(workflow, analysis_state, gate):
        mark_gate_context(analysis_state, gate, stop_recorded=True)
        return None

    monkeypatch.setattr(review_module, "_save_plan_answer", refuse_save)
    monkeypatch.setattr(review_module, "_wait_for_plan_receipt_retry", stop_wait)

    result = asyncio.run(
        review_module._approve_fresh_plan_as_user(wf, _graph(state))
    )

    assert result["plan_approved"] is False
    assert result["should_continue"] is False
    assert result["human_stop_requested"] is True
    assert plan.status == "draft"
