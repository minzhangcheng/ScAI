"""Reviewer-driven Phase 1 consumer regressions."""
import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.constants import GATE_DIRECTION_SELECTION, LlmFailureAction
from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    EscalationOption,
    EscalationQuestion,
    EscalationRequest,
    ResearchMandate,
    TaskStatus,
)
from backend.routes import interaction
from backend.services.escalations import (
    build_safe_escalation,
    enqueue_escalation,
    open_escalation,
    promote_next_queued_escalation,
)
from backend.services.gate_actions import apply_gate_action
from backend.services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    gate_context,
    gate_decision_id,
)
from backend.utils.llm_client import UpstreamExhaustedError
from backend.workflow import SingleCellAnalysisWorkflow
from backend.workflow.gate_protocol import call_gate_model
from backend.workflow.synthesis_parts import phases


def _direction_state(*, autonomy="manual"):
    state = AnalysisState(
        user_id="owner",
        current_round=1,
        status=TaskStatus.WAITING_INPUT,
        analysis_phase=AnalysisPhase.INNOVATION,
        research_mandate=ResearchMandate(
            objective="x", autonomy=autonomy,
        ),
    )
    state.exploration_report = SimpleNamespace(
        research_direction_candidates=[{"direction": "A", "notes": ""}],
        direction_literature_evidence=[],
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    return state


def _gate_workflow(**attrs):
    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._continue_event = asyncio.Event()
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf._run_supplementary_analysis = AsyncMock()
    wf._set_status = lambda state, status: setattr(state, "status", status)
    for key, value in attrs.items():
        setattr(wf, key, value)
    return wf


@pytest.mark.asyncio
async def test_gate_transport_failure_uses_existing_intervention_and_retries():
    state = _direction_state(autonomy="tiered")
    decision = SimpleNamespace(gate="direction", outcome="decide")
    pi = SimpleNamespace(
        select_best_directions=AsyncMock(side_effect=[
            UpstreamExhaustedError("provider down"),
            decision,
        ]),
    )
    wf = _gate_workflow(
        pi_agent=pi,
        _wait_for_llm_intervention=AsyncMock(
            return_value=LlmFailureAction.RETRY,
        ),
    )
    context = {"round_number": 1, "stage": "exploration"}
    assert await call_gate_model(wf, state, "direction", context) is decision
    wf._wait_for_llm_intervention.assert_awaited_once()
    assert wf._wait_for_llm_intervention.await_args.args[1] == "gate_direction"


@pytest.mark.asyncio
async def test_gate_parse_error_becomes_missing_decision_not_intervention():
    state = _direction_state(autonomy="tiered")
    pi = SimpleNamespace(
        select_best_directions=AsyncMock(
            side_effect=UpstreamExhaustedError(
                "bad json", failure_kind="parse_error",
            ),
        ),
    )
    wf = _gate_workflow(
        pi_agent=pi,
        _wait_for_llm_intervention=AsyncMock(),
    )
    assert await call_gate_model(
        wf, state, "direction", {"round_number": 1},
    ) is None
    wf._wait_for_llm_intervention.assert_not_called()


def test_annotation_supplementary_signals_durable_producer():
    row = SimpleNamespace(
        result_summary={"supplementary_request_id": "supp_123"},
    )
    workflow = MagicMock()
    interaction._signal_gate_answer(
        "s", None, "annotation",
        {"action": "supplementary", "request_text": "more"},
        workflow, row,
    )
    workflow.signal_supplementary_analysis.assert_called_once_with(
        "supp_123", "annotation", request_id="supp_123",
    )
    workflow.signal_annotation_confirmed.assert_not_called()


@pytest.mark.asyncio
async def test_wait_gate_expiry_without_recommendation_clears_deadline_once():
    state = _direction_state()
    row = build_safe_escalation(
        state, "direction", reason="direction_policy",
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
    )
    row.deadline_at = datetime.now() - timedelta(seconds=1)
    node = row.model_copy(deep=True)
    node.deadline_at = row.deadline_at
    enqueue_escalation(state, node)
    state.escalations[-1].question.recommended = None
    wf = _gate_workflow()
    task = asyncio.create_task(wf._nonlegacy_wait_gate(
        {"analysis_state": state}, state, GATE_DIRECTION_SELECTION,
        "direction", context=gate_context(state, "direction"),
        active_resolved=False,
    ))
    for _ in range(50):
        await asyncio.sleep(0)
        if state.escalations[-1].deadline_at is None:
            break
    assert state.escalations[-1].deadline_at is None
    syncs = wf._send_state_sync.await_count
    for _ in range(10):
        await asyncio.sleep(0)
    assert wf._send_state_sync.await_count == syncs
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_human_input_rejection_restores_pending_and_queue(monkeypatch):
    state = _direction_state()
    row = build_safe_escalation(
        state, "direction", reason="direction_policy",
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
    )
    enqueue_escalation(state, row)
    state.status = TaskStatus.PAUSED
    state.pending_human_input = "before"
    state.directions_queue = [{"direction": "keep", "notes": ""}]
    state.max_rounds = 7
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    before_input = state.pending_human_input
    before_queue = list(state.directions_queue)
    before_max = state.max_rounds
    with pytest.raises(Exception):
        await interaction._answer_escalation_locked(
            "s", state, row,
            action={"action": "continue"},
            pending_input_fields={"pending_human_input": "after"},
            clear_queue=True,
        )
    assert state.pending_human_input == before_input
    assert state.directions_queue == before_queue
    assert state.max_rounds == before_max
    assert state.gate_decision_records == []
    assert state.escalations[0].status == "open"


def test_user_empty_direction_finalizes_instead_of_extending_rounds():
    state = _direction_state()
    result = apply_gate_action(
        state, "direction",
        {"action": "select", "selections": [], "decision_outcome": "none_selected"},
        actor="user", decision_id=gate_decision_id(state, "direction", "terminal"),
    )
    assert result.record.action["selections"] == []
    assert state.final_report_requested is True
    assert state.user_chosen_directions == []
    assert state.directions_queue == []
    assert state.active_direction_batch == []
    assert state.pending_human_input is None
    assert state.max_rounds == state.current_round


@pytest.mark.asyncio
async def test_timed_out_wait_resolution_recovers_without_duplicate_question(
    monkeypatch,
):
    state = _direction_state(autonomy="tiered")
    row = build_safe_escalation(
        state, "direction", reason="direction_policy",
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
    )
    enqueue_escalation(state, row)
    row.status = "timed_out"
    row.answered_by = "timer"
    row.answer = {
        "action": "select",
        "selections": [{"direction": "A", "notes": ""}],
        "decision_outcome": "selected",
    }
    row.resolution_phase = "applied"
    wf = _gate_workflow()
    result = await wf._nonlegacy_wait_gate(
        {"analysis_state": state}, state, GATE_DIRECTION_SELECTION,
        "direction", context=gate_context(state, "direction"),
        active_resolved=False,
    )
    assert len(state.gate_decision_records) == 1
    assert state.gate_decision_records[0].actor == "timer"
    assert state.gate_decision_records[0].escalation_id == row.id
    assert row.resolution_phase == "consumed"
    assert len(state.escalations) == 1
    assert result["analysis_state"].status == TaskStatus.RUNNING


@pytest.mark.asyncio
async def test_tooling_failure_model_output_never_auto_applies(monkeypatch):
    state = _direction_state(autonomy="tiered")
    decision = SimpleNamespace(
        gate="direction",
        outcome="decide",
        action={
            "action": "select",
            "selections": [{"direction": "A", "notes": ""}],
            "decision_outcome": "tooling_failure",
        },
        rationale="unreadable",
        question=None,
        proposed_category=None,
    )
    wf = _gate_workflow(
        pi_agent=SimpleNamespace(
            select_best_directions=AsyncMock(return_value=decision),
        ),
    )
    monkeypatch.setattr(
        phases, "capture_decision_snapshot", AsyncMock(return_value="snap"),
    )
    task = asyncio.create_task(wf._nonlegacy_wait_gate(
        {"analysis_state": state}, state, GATE_DIRECTION_SELECTION,
        "direction", context=gate_context(state, "direction"),
        active_resolved=False,
    ))
    for _ in range(100):
        await asyncio.sleep(0)
        if state.escalations:
            break
    assert state.escalations
    assert state.gate_decision_records == []
    assert state.escalations[-1].status == "open"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_round_timer_recovery_uses_phase0_terminal_slot():
    from backend.constants import GATE_ROUND_WAIT
    from backend.services.escalations import build_safe_escalation

    state = AnalysisState(
        user_id="owner", current_round=2, max_rounds=3,
        status=TaskStatus.WAITING_INPUT,
        analysis_phase=AnalysisPhase.INNOVATION,
        research_mandate=ResearchMandate(objective="x", autonomy="tiered"),
    )
    begin_gate_context(
        state, "round_acceptance", round_number=2, stage="innovation",
    )
    bind_gate_mandate(state, "round_acceptance")
    row = build_safe_escalation(
        state, "round_acceptance", reason="round_policy",
        mandate=state.research_mandate,
        context=gate_context(state, "round_acceptance"),
    )
    enqueue_escalation(state, row)
    row.status = "timed_out"
    row.answer = {"action": "continue"}
    row.resolution_phase = "applied"
    wf = _gate_workflow()
    await wf._nonlegacy_wait_gate(
        {"analysis_state": state}, state, GATE_ROUND_WAIT,
        "round_acceptance", context=gate_context(state, "round_acceptance"),
        active_resolved=False,
    )
    record = state.gate_decision_records[0]
    assert record.actor == "timer"
    assert record.id == gate_context(
        state, "round_acceptance",
    )["decision_ids"]["terminal"]
    assert gate_context(state, "round_acceptance")["decision_ids"].get(
        "timer",
    ) is None


@pytest.mark.asyncio
async def test_strict_state_sync_requires_true_acknowledgement():
    from backend.workflow.messaging import MessagingMixin

    state = _direction_state()
    wf = MessagingMixin()
    wf.session_id = "s"
    wf.state_callback = AsyncMock(return_value=False)
    wf.message_callback = AsyncMock()
    with pytest.raises(RuntimeError):
        await wf._send_state_sync(
            state, "gate_protocol_ready", raise_on_save_error=True,
        )
    wf.message_callback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["raise", "false"])
async def test_plan_auto_apply_rolls_back_before_any_notice(failure):
    from backend.models.schemas import AnalysisPlan, PlanStep
    from backend.workflow import SingleCellAnalysisWorkflow

    state = AnalysisState(
        user_id="owner", current_round=1,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="tiered"),
    )
    plan = AnalysisPlan(
        phase="exploration", stage="stage1", overview="p",
        body="# Test plan\n\nQC the cells.",
        cohort_declaration_draft={"scope": "full"},
        steps=[],
        status="user_reviewing",
    )
    state.current_plan = plan
    decision = SimpleNamespace(
        gate="plan_review", outcome="decide",
        action={"action": "approve"}, rationale="ok",
        question=None, proposed_category=None,
    )
    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._settings_provider = None
    wf._plan_review_event = asyncio.Event()
    wf._plan_review_action = None
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._send_message = AsyncMock()
    wf.pi_agent = SimpleNamespace(
        review_bioinfo_plan=AsyncMock(return_value=decision),
    )

    fail_save = True

    async def save(saved_state, **kwargs):
        assert kwargs.get("force") is True
        if fail_save:
            if failure == "raise":
                raise RuntimeError("save failed")
            return False
        return True

    # Exercise MessagingMixin's real acknowledgement check, not a fake sync.
    wf.state_callback = save
    wf.message_callback = None
    context = begin_gate_context(
        state, "plan_review", round_number=1, stage="stage1",
        plan_id=plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    with pytest.raises(RuntimeError):
        await wf._user_review_gate({
            "analysis_state": state, "planning_stage": "stage1",
        })
    assert state.current_plan is plan
    assert plan.status == "user_reviewing"
    assert state.gate_decision_records == []
    assert gate_context(state, "plan_review") is context
    assert context.get("pending_actor") is None
    wf._send_message.assert_not_awaited()
    assert state.state_version == 0
    fail_save = False
    await wf._user_review_gate({"analysis_state": state, "planning_stage": "stage1"})
    assert len(state.gate_decision_records) == 1
    approved_at = plan.approved_at
    await wf._user_review_gate({"analysis_state": state, "planning_stage": "stage1"})
    assert len(state.gate_decision_records) == 1
    assert plan.approved_at == approved_at
    assert sum(call.args[0] == "plan_approved" for call in wf._send_message.await_args_list) == 1



@pytest.mark.asyncio
async def test_first_question_save_blocks_projection_and_direct_answer():
    from backend.services.escalations import build_safe_escalation
    from backend.services.gate_decisions import mark_gate_protocol_ready
    from backend.workflow.gate_protocol import publish_gate_question

    state = _direction_state()
    row = build_safe_escalation(
        state, "direction", reason="publish",
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
    )
    enqueue_escalation(state, row)
    state.status = TaskStatus.WAITING_INPUT
    mark_gate_protocol_ready(state, "direction", ready=False)
    started = asyncio.Event()
    release = asyncio.Event()

    async def sync(saved_state, change_type, **kwargs):
        if change_type == "gate_preparing_committed":
            started.set()
            await release.wait()
        return None

    wf = SimpleNamespace(
        _send_state_sync=AsyncMock(side_effect=sync),
    )
    publish = asyncio.create_task(
        publish_gate_question(wf, state, "direction", row)
    )
    await asyncio.wait_for(started.wait(), 2)
    assert state.public_gate_protocol()["ready"] is False
    before = state.model_dump(mode="json")
    with pytest.raises(interaction.HTTPException) as error:
        await interaction._apply_structured_answer(
            "s", state, row,
            {"action": "select", "selections": [
                {"direction": "A", "notes": ""},
            ]},
            coordinator={"workflow": None},
        )
    assert error.value.status_code == 409
    assert state.model_dump(mode="json") == before
    release.set()
    await publish
    assert state.public_gate_protocol()["ready"] is True


@pytest.mark.asyncio
async def test_stop_cancels_queued_and_answered_continuations(monkeypatch):
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume
    from backend.services.escalations import build_safe_escalation

    run_resume.bind_facade(lifecycle)

    state = _direction_state()
    state.status = TaskStatus.PAUSED
    first = build_safe_escalation(
        state, "direction", reason="first",
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
    )
    enqueue_escalation(state, first)
    first.status = "answered"
    first.resolution_phase = "applied"
    second = build_safe_escalation(
        state, "direction", reason="second",
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
    )
    state.escalations.append(second)
    second.status = "queued"
    state.sandbox_state = {
        "supplementary_requests_v1": {
            "supp-1": {
                "request_id": "supp-1", "status": "queued",
                "target": "direction", "request_text": "pending",
            },
        },
    }
    bindings = SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state),
        workflows={},
        _update_session_cache=AsyncMock(),
        async_save_session=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(run_resume, "bindings", bindings)
    response = await run_resume._stop_analysis_locked(
        "s", "owner", SimpleNamespace(action="immediate"),
    )
    assert response.success is True
    assert first.resolution_phase == "consumed"
    assert second.status == "withdrawn"
    assert second.resolution_phase == "consumed"
    assert state.sandbox_state[
        "supplementary_requests_v1"
    ]["supp-1"]["status"] == "failed"


@pytest.mark.asyncio
async def test_stop_summarize_rolls_back_when_persistence_refuses(monkeypatch):
    from backend.models.schemas import RoundStopRecommendation
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume

    run_resume.bind_facade(lifecycle)
    state = _direction_state()
    state.status = TaskStatus.WAITING_INPUT
    state.round_wait_seconds = -1
    state.round_loop.round_stop_recommendation = RoundStopRecommendation(
        round_number=state.current_round, lineage_id="main",
    )
    signal = AsyncMock()
    bindings = SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state),
        workflows={state.id: SimpleNamespace(signal_continue=signal)},
        _update_session_cache=AsyncMock(),
        async_save_session=AsyncMock(return_value=False),
    )
    monkeypatch.setattr(run_resume, "bindings", bindings)
    monkeypatch.setattr(
        run_resume, "_resume_workflow",
        AsyncMock(side_effect=RuntimeError("not signalled")),
    )
    before = state.model_dump(mode="json")
    with pytest.raises(RuntimeError, match="not signalled"):
        await run_resume._stop_analysis_locked(
            state.id, "owner", SimpleNamespace(action="summarize"),
        )
    signal.assert_not_awaited()
    assert state.model_dump(mode="json") == before


@pytest.mark.asyncio
async def test_resume_helper_does_not_signal_when_save_refuses(monkeypatch):
    from backend.routes.lifecycle_parts import shared

    state = _direction_state()
    signal = AsyncMock()
    bindings = SimpleNamespace(
        _update_session_cache=AsyncMock(),
        async_save_session=AsyncMock(return_value=False),
        workflows={state.id: SimpleNamespace(signal_continue=signal)},
    )
    monkeypatch.setattr(shared, "bindings", bindings)
    with pytest.raises(RuntimeError, match="not signalled"):
        await shared._resume_workflow(state.id, state, signal_fn=signal)
    signal.assert_not_called()


@pytest.mark.asyncio
async def test_stop_summarize_rolls_back_withdrawn_questions_when_save_fails(
    monkeypatch,
):
    from backend.models.schemas import RoundStopRecommendation
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume
    from backend.services.escalations import build_safe_escalation

    run_resume.bind_facade(lifecycle)
    state = _direction_state()
    state.status = TaskStatus.WAITING_INPUT
    state.round_wait_seconds = -1
    state.round_loop.round_stop_recommendation = RoundStopRecommendation(
        round_number=state.current_round, lineage_id="main",
    )
    row = build_safe_escalation(
        state, "direction", reason="open-before-stop",
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
    )
    enqueue_escalation(state, row)
    assert row.status == "open"
    state.sandbox_state = {
        "supplementary_requests_v1": {
            "supp-x": {
                "request_id": "supp-x", "status": "queued",
                "request_text": "pending",
            },
        },
    }
    saved_states = []

    async def save(session_id, saved_state, force=False):
        saved_states.append(saved_state.model_dump(mode="json"))
        return False

    signal = AsyncMock()
    bindings = SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state),
        workflows={state.id: SimpleNamespace(signal_continue=signal)},
        _update_session_cache=AsyncMock(),
        async_save_session=save,
    )
    monkeypatch.setattr(run_resume, "bindings", bindings)

    async def resume_workflow(session_id, saved_state, signal_fn=None):
        # Mirror the real forced-save contract (see shared._resume_workflow):
        # the caller must not signal until the save has been accepted.
        await bindings._update_session_cache(session_id, saved_state)
        saved = await bindings.async_save_session(
            session_id, saved_state, force=True,
        )
        if saved is False:
            raise RuntimeError(
                "Could not persist the resumed workflow; it was not signalled"
            )
        return None

    monkeypatch.setattr(run_resume, "_resume_workflow", resume_workflow)
    before = state.model_dump(mode="json")
    with pytest.raises(RuntimeError, match="not signalled"):
        await run_resume._stop_analysis_locked(
            state.id, "owner", SimpleNamespace(action="summarize"),
        )
    signal.assert_not_awaited()
    # The withdrawal must roll back with the rest of the Stop transaction:
    # an in-memory withdrawn question whose cancellation never reached disk
    # is exactly the split this owner must not leave behind.
    assert row.status == "open"
    assert row.resolution_phase != "consumed"
    assert state.sandbox_state[
        "supplementary_requests_v1"
    ]["supp-x"]["status"] == "queued"
    assert state.model_dump(mode="json") == before
    assert saved_states, "the rolled-back state was never re-saved"
    attempted = saved_states[-1]
    assert next(
        item for item in attempted["escalations"] if item["id"] == row.id
    )["status"] == "open"


@pytest.mark.asyncio
async def test_stop_immediate_persists_the_rolled_back_projection(
    monkeypatch,
):
    """A refused immediate Stop must roll back and re-save the prior state."""
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume
    from backend.services.escalations import build_safe_escalation

    run_resume.bind_facade(lifecycle)
    state = _direction_state()
    state.status = TaskStatus.WAITING_INPUT
    row = build_safe_escalation(
        state, "direction", reason="open-before-stop",
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
    )
    enqueue_escalation(state, row)
    assert row.status == "open"
    saved_states = []

    async def save(session_id, saved_state, force=False):
        saved_states.append(saved_state.model_dump(mode="json"))
        return False

    bindings = SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state),
        workflows={},
        _update_session_cache=AsyncMock(),
        async_save_session=save,
    )
    monkeypatch.setattr(run_resume, "bindings", bindings)
    before = state.model_dump(mode="json")
    with pytest.raises(RuntimeError, match="Could not persist the stopped analysis"):
        await run_resume._stop_analysis_locked(
            state.id, "owner", SimpleNamespace(action="immediate"),
        )
    # The withdrawal, pause and cache update belong to the same transaction;
    # the caller must persist the rolled-back projection so a restart cannot
    # resurrect the uncommitted cancellation.
    assert state.model_dump(mode="json") == before
    assert row.status == "open"
    assert row.resolution_phase != "consumed"
    assert saved_states, "the rolled-back state was never re-saved"
    attempted = saved_states[-1]
    assert attempted["status"] == "waiting_input"
    assert next(
        item for item in attempted["escalations"] if item["id"] == row.id
    )["status"] == "open"


@pytest.mark.asyncio
async def test_stop_summarize_running_does_not_cancel_when_save_fails(
    monkeypatch,
):
    from backend.models.schemas import RoundStopRecommendation
    from backend.routes import lifecycle
    from backend.routes.lifecycle_parts import run_resume

    run_resume.bind_facade(lifecycle)
    state = _direction_state()
    state.status = TaskStatus.RUNNING
    state.round_loop.round_stop_recommendation = RoundStopRecommendation(
        round_number=state.current_round, lineage_id="main",
    )
    task = MagicMock()
    task.done.return_value = False
    monkeypatch.setattr(run_resume, "_run_tasks", {state.id: task})
    saved_states = []

    async def save(session_id, saved_state, force=False):
        saved_states.append(saved_state.model_dump(mode="json"))
        return False

    bindings = SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state),
        workflows={},
        _update_session_cache=AsyncMock(),
        async_save_session=save,
    )
    monkeypatch.setattr(run_resume, "bindings", bindings)
    with pytest.raises(
        RuntimeError, match="Could not persist the stopped analysis",
    ):
        await run_resume._stop_analysis_locked(
            state.id, "owner", SimpleNamespace(action="summarize"),
        )
    task.cancel.assert_not_called()
    assert state.status == TaskStatus.RUNNING
    assert state.round_loop.user_summary_requested is False
    assert state.round_loop.round_stop_recommendation.consumed is False
    assert saved_states[-1]["status"] == "running"


@pytest.mark.asyncio
async def test_plan_pause_during_model_await_does_not_apply():
    from backend.models.schemas import AnalysisPlan, PlanStep
    from backend.workflow import SingleCellAnalysisWorkflow

    state = AnalysisState(
        user_id="owner", current_round=1,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="tiered"),
    )
    state.current_plan = AnalysisPlan(
        phase="exploration", stage="stage1", overview="p",
        body="# Test plan\n\nQC the cells.",
        cohort_declaration_draft={"scope": "full"},
        steps=[],
        status="user_reviewing",
    )
    decision = SimpleNamespace(
        gate="plan_review", outcome="decide",
        action={"action": "approve"}, rationale="ok",
        question=None, proposed_category=None,
    )
    started = asyncio.Event()
    release = asyncio.Event()
    calls = {"n": 0}

    async def decide(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            started.set()
            await release.wait()
        return decision

    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._settings_provider = None
    wf._plan_review_event = asyncio.Event()
    wf._plan_review_action = None
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf.pi_agent = SimpleNamespace(
        review_bioinfo_plan=AsyncMock(side_effect=decide),
    )
    task = asyncio.create_task(wf._user_review_gate({
        "analysis_state": state, "planning_stage": "stage1",
    }))
    await asyncio.wait_for(started.wait(), 2)
    state.status = TaskStatus.PAUSED
    release.set()
    # A paused producer must remain blocked until the actual resume transition.
    for _ in range(10):
        await asyncio.sleep(0)
    assert not task.done()
    assert state.gate_decision_records == []
    assert calls["n"] == 1
    state.status = TaskStatus.RUNNING
    wf._pause_event.set()
    await asyncio.wait_for(task, 2)
    assert calls["n"] == 1
    record = state.gate_decision_records[0]
    assert record.actor == "co_pi"
    assert state.current_plan.status == "approved"


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", ["applied", "consumed"])
async def test_persisted_plan_modify_result_recovers_without_second_llm_call(cursor):
    from backend.models.schemas import AnalysisPlan, PlanStep
    from backend.services.gate_decisions import ensure_gate_context
    from backend.workflow import SingleCellAnalysisWorkflow

    state = AnalysisState(
        user_id="owner", current_round=1,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    state.current_plan = AnalysisPlan(
        phase="exploration", stage="stage1", overview="p",
        steps=[PlanStep(id=1, title="QC", method="scanpy")],
        status="user_reviewing",
    )
    ensure_gate_context(
        state, "plan_review", round_number=1, stage="stage1",
        plan_id=state.current_plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    row = build_safe_escalation(
        state, "plan_review", reason="modify",
        mandate=state.research_mandate,
        context=gate_context(state, "plan_review"),
    )
    row.status = "answered"
    row.answered_by = "user"
    row.answer = {"action": "modify", "user_input": "revise it"}
    row.result_summary = {
        "action": "modify", "outcome": "revise",
        "guidance": "use a paired design",
    }
    row.resolution_phase = cursor
    state.escalations.append(row)
    state = AnalysisState.model_validate_json(state.model_dump_json())
    row = state.escalations[0]

    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._settings_provider = None
    wf._plan_review_event = asyncio.Event()
    wf._plan_review_action = None
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf.pi_agent = SimpleNamespace(
        process_user_plan_feedback=AsyncMock(),
        review_bioinfo_plan=AsyncMock(return_value=None),
    )
    workflow_state = {
        "analysis_state": state, "planning_stage": "stage1",
    }
    await wf._user_review_gate(workflow_state)
    wf.pi_agent.process_user_plan_feedback.assert_not_called()
    assert row.resolution_phase == "consumed"
    assert workflow_state["user_plan_feedback"] == "use a paired design"
    assert workflow_state["plan_approved"] is False


@pytest.mark.asyncio
async def test_annotation_supplementary_runs_and_repark_keeps_identity(monkeypatch):
    from collections import deque

    from backend.models.schemas import (
        AnnotationConfirmationState,
        ClusterAnnotation,
    )
    from backend.agents.bioinformatics import annotation_preview
    from backend.routes import interaction
    from backend.services.report import stage_reviews
    from backend.workflow import annotation
    from backend.workflow.annotation_parts import callback

    state = AnalysisState(
        user_id="owner", current_round=1,
        analysis_phase=AnalysisPhase.EXPLORATION,
        status=TaskStatus.WAITING_ANNOTATION,
        plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    state.annotation_state = AnnotationConfirmationState(
        cluster_annotations=[
            ClusterAnnotation(cluster_id="0", cell_type="T", confidence="high"),
        ],
        annotation_source={"partition_digest": "digest"},
        validation_status="completed",
        pending=True,
    )
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    wf = annotation.AnnotationMixin()
    wf.session_id = "s"
    wf.pi_agent = SimpleNamespace(
        review_cluster_annotations=AsyncMock(return_value=None),
    )
    wf.bioinformatics_agent = SimpleNamespace(
        compute_cluster_group_proportions=AsyncMock(return_value={
            "group_labels": [], "dimension": "group",
        }),
        sandbox=object(),
        code_history=[],
    )
    annotations = {"0": {"cell_type": "T", "key_markers": ["M1"]}}
    wf._run_annotation_validation_round = AsyncMock(
        return_value=(annotations, {}),
    )
    wf._build_annotation_context_report = lambda *args, **kwargs: ""
    wf._build_and_save_detailed_segment = AsyncMock()
    wf._current_graph_state = {}
    wf._annotation_event = asyncio.Event()
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._supplementary_queue = deque()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf._set_status = lambda st, status: setattr(st, "status", status)
    wf._run_supplementary_analysis = AsyncMock(return_value=None)

    def signal_supplementary(request_text, target, request_id=None):
        wf._supplementary_queue.append((request_id, target))
        wf._annotation_event.set()

    wf.signal_supplementary_analysis = signal_supplementary
    callback.bind_facade(annotation)
    monkeypatch.setattr(
        "backend.services.round_snapshots.writer.capture_decision_snapshot",
        AsyncMock(return_value="snap"),
    )
    monkeypatch.setattr(
        stage_reviews, "build_stage_review", AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        annotation_preview, "render_candidate_annotation_preview",
        AsyncMock(return_value={"image": None, "note": ""}),
    )
    monkeypatch.setattr(interaction, "workflows", {"s": wf})
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(
        interaction, "mark_gate_action_received", AsyncMock(),
    )

    task = asyncio.create_task(callback.review_and_confirm_annotations(
        wf,
        {"state": state, "result": {}, "annotations": annotations},
        {"0": ["M1"]}, "", "",
        annotation_source={"adata_var": "chosen", "cluster_key": "groups", "partition_digest": "test-partition"},
    ))
    for _ in range(100):
        await asyncio.sleep(0)
        if state.escalations:
            break
    first_row = state.escalations[0]
    instance_id = gate_context(state, "annotation")["instance_id"]
    await interaction._answer_escalation_locked(
        "s", state, first_row,
        action={"action": "supplementary", "request_text": "more"},
    )
    assert list(wf._supplementary_queue)
    assert first_row.status == "answered"
    for _ in range(200):
        await asyncio.sleep(0)
        if wf._run_supplementary_analysis.await_count == 1 and len(
            state.escalations,
        ) >= 2:
            break
    assert not task.done(), task.exception()
    assert wf._run_supplementary_analysis.await_count == 1
    assert first_row.resolution_phase == "consumed"
    assert gate_context(state, "annotation")["instance_id"] == instance_id
    assert len(state.escalations) == 2
    assert state.escalations[1].gate_instance_id == instance_id
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_annotation_stop_does_not_reopen_gate_or_confirm(monkeypatch):
    from collections import deque

    from backend.models.schemas import (
        AnnotationConfirmationState,
        ClusterAnnotation,
    )
    from backend.routes.lifecycle_parts import run_resume
    from backend.services.escalations import withdraw_escalations
    from backend.services.report import stage_reviews
    from backend.workflow import annotation
    from backend.workflow.annotation_parts import callback
    from backend.agents.bioinformatics import annotation_preview

    state = AnalysisState(
        user_id="owner", current_round=1,
        analysis_phase=AnalysisPhase.EXPLORATION,
        status=TaskStatus.WAITING_ANNOTATION,
        plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    state.annotation_state = AnnotationConfirmationState(
        cluster_annotations=[
            ClusterAnnotation(cluster_id="0", cell_type="T", confidence="high"),
        ],
        annotation_source={"partition_digest": "digest"},
        validation_status="completed",
        pending=True,
    )
    begin_gate_context(state, "annotation", round_number=1, stage="exploration")
    wf = annotation.AnnotationMixin()
    wf.session_id = state.id
    wf.pi_agent = SimpleNamespace(
        review_cluster_annotations=AsyncMock(return_value=None),
    )
    wf.bioinformatics_agent = SimpleNamespace(
        compute_cluster_group_proportions=AsyncMock(return_value={
            "group_labels": [], "dimension": "group",
        }),
        sandbox=object(),
        code_history=[],
    )
    annotations = {"0": {"cell_type": "T", "key_markers": ["M1"]}}
    wf._run_annotation_validation_round = AsyncMock(
        return_value=(annotations, {}),
    )
    wf._build_annotation_context_report = lambda *args, **kwargs: ""
    wf._build_and_save_detailed_segment = AsyncMock()
    wf._current_graph_state = {}
    wf._annotation_event = asyncio.Event()
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._supplementary_queue = deque()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf._set_status = lambda st, status: setattr(st, "status", status)
    callback.bind_facade(annotation)

    async def capture(*args, **kwargs):
        run_resume._record_stop_decision(
            state, "annotation", {"reason": "stop_and_summarize"},
        )
        withdraw_escalations(state, reason="stop")
        wf._annotation_event.set()
        return "snap"

    monkeypatch.setattr(
        "backend.services.round_snapshots.writer.capture_decision_snapshot",
        capture,
    )
    monkeypatch.setattr(
        stage_reviews, "build_stage_review",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        annotation_preview, "render_candidate_annotation_preview",
        AsyncMock(return_value={"image": None, "note": ""}),
    )
    await callback.review_and_confirm_annotations(
        wf,
        {"state": state, "result": {}, "annotations": annotations},
        {"0": ["M1"]},
        "",
        "",
        annotation_source={"adata_var": "chosen", "cluster_key": "groups", "partition_digest": "test-partition"},
    )
    assert wf.pi_agent.review_cluster_annotations.await_count == 1
    assert state.annotation_state.confirmed is False
    assert gate_context(state, "annotation")["stop_recorded"] is True
    assert [record.gate for record in state.gate_decision_records] == [
        "annotation",
    ]
    assert state.gate_decision_records[0].action["reason"] == "stop_and_summarize"


@pytest.mark.asyncio
async def test_all_five_real_pi_gate_methods_build_evidence_and_decide():
    import json

    from backend.agents.pi_agent import PIAgent
    from backend.models.schemas import (
        AnalysisPlan,
        AnnotationConfirmationState,
        ClusterAnnotation,
        DirectionSelectionRecord,
        ExplorationReport,
        PlanStep,
        RoundResult,
        SelectionEntry,
    )
    from backend.workflow.gate_protocol import call_gate_model

    state = AnalysisState(
        user_id="owner", current_round=1,
        analysis_phase=AnalysisPhase.INNOVATION,
        research_mandate=ResearchMandate(
            objective="objective text", autonomy="tiered",
            red_lines=[{"id": "r1", "text": "no merge"}],
        ),
    )
    state.current_plan = AnalysisPlan(
        phase="exploration", stage="full", overview="plan",
        steps=[PlanStep(id=1, title="QC", method="scanpy")],
        status="user_reviewing",
    )
    state.annotation_state = AnnotationConfirmationState(
        cluster_annotations=[
            ClusterAnnotation(cluster_id="0", cell_type="T", confidence="high"),
        ],
        tissue="liver", organism="human",
        annotation_source={"partition_digest": "digest"},
        validation_status="completed",
    )
    state.exploration_report = ExplorationReport(
        research_direction_candidates=[{"direction": "A", "notes": ""}],
        pi_direction_assessment="assessment",
    )
    state.direction_selection_records = [DirectionSelectionRecord(
        round_number=0, phase="exploration",
        selections=[SelectionEntry(direction="old-user")],
        pi_selected=[{"direction": "old-co-pi", "notes": ""}],
    )]
    state.integration_gate_candidates = [{"direction": "B", "notes": ""}]
    state.round_results = [RoundResult(
        round_number=1, phase="innovation",
        new_findings=True,
        bioinformatics_findings=["finding"],
        pi_summary="round summary",
        next_steps=["next"],
    )]

    actions = {
        "plan_review": {"action": "approve"},
        "annotation": {"action": "accept_pi_labels"},
        "direction": {
            "action": "select",
            "selections": [{"direction": "A", "notes": ""}],
            "decision_outcome": "selected",
        },
        "round_acceptance": {"action": "continue"},
        "integration": {
            "action": "select",
            "selections": [{"direction": "B", "notes": ""}],
        },
    }

    async def chat(prompt, **kwargs):
        gate = next(
            name for name in actions if f"Gate: {name}" in prompt
        )
        return json.dumps({
            "gate": gate, "outcome": "decide",
            "action": actions[gate], "rationale": f"{gate} rationale",
        })

    agent = PIAgent(settings_provider=MagicMock())
    agent.chat = AsyncMock(side_effect=chat)
    workflow = SimpleNamespace(pi_agent=agent, session_id="s")
    context = {
        "round_number": 1, "stage": "exploration",
        "mandate": state.research_mandate,
    }
    results = {}
    for gate in actions:
        results[gate] = await call_gate_model(workflow, state, gate, context)
        assert results[gate] is not None
        assert results[gate].gate == gate
    direction_prompt = next(
        call.args[0] for call in agent.chat.await_args_list
        if "Gate: direction" in call.args[0]
    )
    assert "old-user" in direction_prompt
    assert "old-co-pi" in direction_prompt
    round_prompt = next(
        call.args[0] for call in agent.chat.await_args_list
        if "Gate: round_acceptance" in call.args[0]
    )
    assert "New findings: True" in round_prompt
    assert "bioinformatics_findings" in round_prompt
    assert "[r1] no merge" in direction_prompt


def test_supplementary_requests_use_per_request_slots_and_preserve_replay():
    state = _direction_state()
    context = gate_context(state, "direction")
    first = apply_gate_action(
        state, "direction",
        {"action": "supplementary", "request_text": "first"},
        actor="user", decision_id=None, effective_context=context,
    )
    replay = apply_gate_action(
        state, "direction",
        {"action": "supplementary", "request_text": "first"},
        actor="user", decision_id=first.record.id,
        effective_context=context,
    )
    second = apply_gate_action(
        state, "direction",
        {"action": "supplementary", "request_text": "second"},
        actor="user", decision_id=None, effective_context=context,
    )
    assert replay.already_applied is True
    assert replay.nonterminal is True
    assert replay.supplementary_request_id == first.supplementary_request_id
    assert first.supplementary_request_id != second.supplementary_request_id
    decision_ids = context["decision_ids"]
    assert decision_ids[
        f"supplementary:{first.supplementary_request_id}"
    ] == first.record.id
    assert decision_ids[
        f"supplementary:{second.supplementary_request_id}"
    ] == second.record.id
    assert "terminal" not in decision_ids
    terminal = apply_gate_action(
        state, "direction",
        {"action": "select", "selections": [
            {"direction": "A", "notes": ""},
        ], "decision_outcome": "selected"},
        actor="user",
        decision_id=gate_decision_id(state, "direction", "terminal"),
        effective_context=context,
    )
    assert terminal.record is not None
    assert len(state.gate_decision_records) == 3


def test_queued_escalation_promotes_when_gate_becomes_current():
    state = _direction_state()
    for gate in ("direction", "annotation"):
        if gate != "direction":
            begin_gate_context(state, gate, round_number=1, stage="exploration")
            bind_gate_mandate(state, gate)
    row_a = build_safe_escalation(
        state, "direction", reason="a",
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
    )
    enqueue_escalation(state, row_a)
    state.annotation_state = None
    row_b = build_safe_escalation(
        state, "annotation", reason="b",
        mandate=state.research_mandate,
        context=gate_context(state, "annotation"),
    )
    enqueue_escalation(state, row_b)
    assert row_a.status == "open"
    assert row_b.status == "queued"
    row_a.status = "answered"
    promoted = promote_next_queued_escalation(state)
    assert promoted is row_b
    assert open_escalation(state) is row_b


@pytest.mark.asyncio
async def test_plan_modify_is_not_consumed_before_feedback_completes(monkeypatch):
    from backend.models.schemas import AnalysisPlan, PlanStep
    from backend.services.gate_decisions import ensure_gate_context
    from backend.services.escalations import build_safe_escalation
    from backend.workflow import SingleCellAnalysisWorkflow

    state = AnalysisState(
        user_id="owner", current_round=1,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    state.current_plan = AnalysisPlan(
        phase="exploration", stage="stage1", overview="p",
        steps=[PlanStep(id=1, title="QC", method="scanpy")],
        status="user_reviewing",
    )
    ensure_gate_context(
        state, "plan_review", round_number=1, stage="stage1",
        plan_id=state.current_plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    row = build_safe_escalation(
        state, "plan_review", reason="modify",
        mandate=state.research_mandate,
        context=gate_context(state, "plan_review"),
    )
    row.status = "answered"
    row.answered_by = "user"
    row.answer = {"action": "modify", "user_input": "add QC"}
    row.resolution_phase = "received"
    state.escalations.append(row)

    started = asyncio.Event()
    release = asyncio.Event()

    async def feedback(*args, **kwargs):
        started.set()
        await release.wait()
        return {"action": "clarify_with_user", "clarification_question": "why?"}

    wf = object.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._settings_provider = None
    wf._plan_review_event = asyncio.Event()
    wf._plan_review_action = None
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf.pi_agent = SimpleNamespace(
        process_user_plan_feedback=AsyncMock(side_effect=feedback),
        review_bioinfo_plan=AsyncMock(return_value=None),
    )
    task = asyncio.create_task(wf._user_review_gate({
        "analysis_state": state, "planning_stage": "stage1",
    }))
    await asyncio.wait_for(started.wait(), 2)
    assert row.resolution_phase == "received"
    release.set()
    for _ in range(100):
        await asyncio.sleep(0)
        if row.resolution_phase == "consumed":
            break
    assert row.resolution_phase == "consumed"
    assert row.result_summary["outcome"] == "clarify"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_state_transaction_preserves_held_object_identities():
    from backend.models.schemas import (
        AnalysisPlan,
        AnnotationConfirmationState,
        ClusterAnnotation,
        PlanStep,
    )
    from backend.services.gate_decisions import record_gate_decision
    from backend.services.state_transaction import StateTransaction

    state = _direction_state()
    state.current_plan = AnalysisPlan(
        phase="exploration", stage="full", overview="original",
        steps=[PlanStep(id=1, title="QC", method="scanpy")],
    )
    state.annotation_state = AnnotationConfirmationState(
        cluster_annotations=[
            ClusterAnnotation(cluster_id="0", cell_type="T"),
        ],
        pending=True,
    )
    row = build_safe_escalation(
        state, "direction", reason="tx",
        mandate=state.research_mandate,
        context=gate_context(state, "direction"),
    )
    state.escalations.append(row)
    context = gate_context(state, "direction")
    record = record_gate_decision(
        state, gate="direction", actor="co_pi",
        action={"action": "select", "selections": []},
        decision_id="held-record",
    )
    plan = state.current_plan
    annotation = state.annotation_state
    transaction = StateTransaction(state)

    plan.overview = "mutated"
    annotation.confirmed = True
    annotation.cluster_annotations[0].cell_type = "B"
    row.status = "answered"
    context["terminal_recorded"] = True
    state.escalations[:] = []
    state.gate_decision_records[:] = []

    transaction.rollback()

    assert state.current_plan is plan and plan.overview == "original"
    assert state.annotation_state is annotation and annotation.confirmed is False
    assert annotation.cluster_annotations[0].cell_type == "T"
    assert gate_context(state, "direction") is context
    assert context.get("terminal_recorded") is False
    assert state.escalations == [row]
    assert state.escalations[0] is row and row.status == "open"
    assert state.gate_decision_records == [record]


def test_lifecycle_guard_blocks_nonlegacy_preparation_window():
    from backend.routes.lifecycle_parts.run_resume import (
        _unresolved_nonlegacy_gate,
    )

    state = _direction_state(autonomy="manual")
    assert _unresolved_nonlegacy_gate(state) is True
    state.research_mandate.autonomy = "legacy"
    context = gate_context(state, "direction")
    context["mode"] = "legacy"
    context["mandate_snapshot"] = state.research_mandate.model_dump(mode="json")
    assert _unresolved_nonlegacy_gate(state) is False


def test_direction_safe_question_single_option_has_no_timer():
    state = _direction_state()
    state.exploration_report = SimpleNamespace(
        research_direction_candidates=[], direction_literature_evidence=[],
    )
    state.research_mandate = ResearchMandate(
        objective="x", autonomy="tiered",
        soft_escalation_timeout_seconds=5,
        reserved_decisions=["direction"],
    )
    context = gate_context(state, "direction")
    context["mandate_snapshot"] = state.research_mandate.model_dump(mode="json")
    context["mode"] = "tiered"
    row = build_safe_escalation(
        state, "direction", reason="no candidates",
        recommendation={"action": "select", "selections": [],
                        "decision_outcome": "none_selected"},
        hard_trigger="reserved_decision",
        mandate=state.research_mandate,
        context=context,
    )
    assert len(row.question.options) == 1
    assert row.deadline_at is None
    assert row.soft_timeout_seconds is None


@pytest.mark.parametrize("latest", ["legacy", "tiered"])
@pytest.mark.parametrize("snapshot", [None, {}, {"autonomy": "broken"}])
def test_missing_captured_policy_cannot_keep_tiered_authority(latest, snapshot):
    from backend.services.gate_decisions import effective_gate_mandate, effective_gate_mode

    state = _direction_state(autonomy="tiered")
    context = gate_context(state, "direction")
    context["mandate_snapshot"] = snapshot
    state.research_mandate.autonomy = latest
    assert effective_gate_mode(state, "direction") == "manual"
    assert effective_gate_mandate(state, "direction").autonomy == "manual"


@pytest.mark.parametrize("actor", ["user", "co_pi"])
def test_service_replay_compares_full_supplementary_and_direction_intent(actor):
    from backend.services.gate_actions import GateActionError

    state = _direction_state(autonomy="tiered")
    first = apply_gate_action(
        state, "direction", {"action": "supplementary", "request_text": "first"},
        actor=actor, decision_id=None,
    )
    replay = apply_gate_action(
        state, "direction", {"action": "supplementary", "request_text": "first"},
        actor=actor, decision_id=first.record.id,
    )
    assert replay.already_applied and replay.nonterminal
    assert replay.supplementary_request_id == first.supplementary_request_id
    with pytest.raises(GateActionError):
        apply_gate_action(
            state, "direction", {"action": "supplementary", "request_text": "different"},
            actor=actor, decision_id=first.record.id,
        )
    second = apply_gate_action(
        state, "direction", {"action": "supplementary", "request_text": "different"},
        actor=actor, decision_id=None,
    )
    assert second.record.id != first.record.id
    assert not gate_context(state, "direction")["terminal_recorded"]
    action = {"action": "select", "selections": [{"direction": "A", "notes": "original"}]}
    terminal = apply_gate_action(state, "direction", action, actor=actor, decision_id="terminal")
    assert apply_gate_action(state, "direction", action, actor=actor, decision_id="terminal").record is terminal.record
    with pytest.raises(GateActionError):
        apply_gate_action(state, "direction", {
            **action, "selections": [{"direction": "A", "notes": "different"}],
        }, actor=actor, decision_id="terminal")
    assert len(state.gate_decision_records) == 3


@pytest.mark.parametrize("cited", [False, True])
def test_host_question_authority_and_no_candidate_choices(cited):
    state = _direction_state(autonomy="tiered")
    state.exploration_report.research_direction_candidates = []
    row = build_safe_escalation(
        state, "direction", reason="unavailable candidates",
        why_asking="[objective:objective]" if cited else "Please choose",
        mandate=state.research_mandate, context=gate_context(state, "direction"),
    )
    assert len(row.question.options) == (1 if cited else 2)
    assert any(o.action.get("action") == "let_pi_decide" for o in row.question.options) is not cited
    if cited:
        assert row.category == "authority"
        assert row.question.recommended is None and row.deadline_at is None
