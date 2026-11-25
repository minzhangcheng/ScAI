"""R1/H2 + M11: the three round-stop exits and read-only routing.

``round_stop_recommendation`` must be consumed by the answer owner, in the same
commit as the decision record, for every actor and action.  Routing is a pure
reader.  Stuck archives are repaired only when one decision record can be
proven to belong to this recommendation; otherwise the session returns to the
original gate under a fresh recovery instance and waits for the user.
"""
from __future__ import annotations

import asyncio
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from langgraph.graph import END, StateGraph

from backend.models.schemas import (
    AnalysisPhase,
    AnalysisPlan,
    AnalysisState,
    BatchReview,
    GateDecision,
    GateDecisionRecord,
    ResearchMandate,
    RoundResult,
    RoundStopRecommendation,
    TaskStatus,
)
from backend.services.gate_actions import apply_gate_action
from backend.models.schema_parts.round_loop import DispatchRecord, ReviewContinuation
from backend.services.gate_decisions import (
    begin_gate_context,
    gate_context,
    mark_gate_context,
)
from backend.workflow.synthesis import SynthesisMixin
from backend.workflow.initialize import InitializeMixin
from backend.workflow.routing import RoutingMixin
from backend.workflow.state import WorkflowState
from backend.workflow.synthesis_parts.phases import _apply_text_synthesis_continuation


def _plan(stage: str = "full", plan_id: str = "plan-1") -> AnalysisPlan:
    return AnalysisPlan(
        id=plan_id,
        phase="exploration",
        stage=stage,
        overview="round stop",
        body="# Plan\n\nRun the analysis.",
        steps=[],
        status="approved",
        approved_by="user",
        cohort_declaration_draft={"scope": "full"},
    )


def _state(
    *,
    autonomy: str = "legacy",
    current_round: int = 2,
    wait_seconds: int = 0,
    status: TaskStatus = TaskStatus.WAITING_INPUT,
    stage: str = "full",
) -> AnalysisState:
    return AnalysisState(
        id=f"r1-stop-{uuid4().hex[:12]}",
        user_id="owner",
        plan_format="text",
        current_round=current_round,
        status=status,
        round_wait_seconds=wait_seconds,
        analysis_phase=AnalysisPhase.EXPLORATION,
        research_mandate=ResearchMandate(objective="x", autonomy=autonomy),
        current_plan=_plan(stage),
    )


def _recommend_round_stop(
    state: AnalysisState, *, resume_stage: str | None = None,
) -> RoundStopRecommendation:
    state.round_loop.execution_review_continuation = ReviewContinuation(
        action="end_analysis",
        review_id="review-1",
        dispatch_id="dispatch-1",
        resume_stage=resume_stage,
    )
    result = RoundResult(round_number=state.current_round, pi_summary="The round is complete.")
    state.round_results = [result]
    _apply_text_synthesis_continuation({"analysis_state": state, "round_result": result})
    return state.round_loop.round_stop_recommendation


def _decision(
    state: AnalysisState,
    *,
    action: str = "continue",
    actor: str = "user",
    decision_id: str = "decision-1",
    instance_id: str = "round-gate-1",
    round_number: int | None = None,
) -> GateDecisionRecord:
    begin_gate_context(
        state,
        "round_acceptance",
        instance_id=instance_id,
        round_number=(
            state.current_round if round_number is None else round_number
        ),
        stage="exploration",
    )
    record = GateDecisionRecord(
        id=decision_id,
        gate="round_acceptance",
        round_number=state.current_round,
        lineage_id="main",
        stage="exploration",
        gate_instance_id=instance_id,
        actor=actor,
        action={"action": action},
    )
    state.gate_decision_records.append(record)
    context = mark_gate_context(
        state,
        "round_acceptance",
        terminal_recorded=True,
        presentation_resolved=True,
        decision_id=decision_id,
        slot="terminal",
    )
    context["record_ids"].append(decision_id)
    return record


def _batch_review(
    state: AnalysisState, *, continuation: str = "continue_workflow",
) -> BatchReview:
    record = BatchReview(
        id="review-1:close_review",
        review_attempt_id="batch-1",
        dispatch_id="dispatch-1",
        round_number=state.current_round,
        budget_scope=(
            f"r{state.current_round}:"
            f"{getattr(state.current_plan, 'stage', '') or 'full'}"
        ),
        plan_id="plan-1",
        plan_version="plan-1",
        actor="co_pi",
        control_action="close_review",
        continuation=continuation,
    )
    state.batch_reviews.append(record)
    return record


class _Workflow(InitializeMixin, RoutingMixin, SynthesisMixin):
    """Real initialize, gate wait and routing code with stubbed transport."""

    def __init__(self) -> None:
        self.session_id = "r1-round-stop"
        self.config = SimpleNamespace(max_rounds=8, bioinfo_max_steps=5)
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        self._pause_transition_event = asyncio.Event()
        self._continue_event = asyncio.Event()
        self._supplementary_queue: deque = deque()
        self._batch_review_event = asyncio.Event()
        self._batch_review_answer = None
        self._current_analysis_state = None
        self._current_graph_state = {}
        self.sandbox = None
        self.sent: list[str] = []
        self.pi_agent = SimpleNamespace(
            review_round_acceptance=AsyncMock(return_value=GateDecision(
                gate="round_acceptance",
                outcome="decide",
                action={"action": "continue"},
                rationale="co-PI would continue",
            )),
            review_bioinfo_plan=AsyncMock(return_value=None),
            review_cluster_annotations=AsyncMock(return_value=None),
            select_best_directions=AsyncMock(return_value=None),
            select_integration_directions=AsyncMock(return_value=None),
        )

    def _set_status(self, state: AnalysisState, status: TaskStatus) -> None:
        state.status = status

    def signal_continue(self) -> None:
        self._continue_event.set()

    async def _send_state_sync(self, state, change_type, **kwargs):
        self.sent.append(change_type)
        self._current_analysis_state = state

    async def _send_message(self, *args, **kwargs):
        return None

    async def _run_supplementary_analysis(self, *args, **kwargs):
        return None

    async def _generate_evidence_gated_exploration_report(self, *args, **kwargs):
        raise AssertionError("no supplementary report is expected")


_ACTORS = ("user", "timer", "co_pi")
_ACTIONS = ("continue", "stop")
_RESUME_STAGES = (None, "stage2")


@pytest.mark.parametrize("actor", _ACTORS)
@pytest.mark.parametrize("action", _ACTIONS)
@pytest.mark.parametrize("resume_stage", _RESUME_STAGES)
def test_round_stop_consumption_matrix(actor, action, resume_stage):
    """R1-05: every actor's terminal answer consumes its own recommendation."""
    state = _state()
    stop = _recommend_round_stop(state, resume_stage=resume_stage)
    begin_gate_context(
        state, "round_acceptance", round_number=state.current_round,
        stage="exploration",
    )

    result = apply_gate_action(
        state,
        "round_acceptance",
        {"action": action},
        actor=actor,
        decision_id=f"decision-{actor}-{action}-{resume_stage or 'none'}",
    )

    assert result.applied is True
    expected_consumed = action == "stop" or resume_stage != "stage2"
    assert stop.consumed is expected_consumed
    record = result.record
    assert record.actor == actor
    assert record.action["action"] == action
    if action == "stop":
        # Stop exits through the summary path, never a new round.
        assert state.max_rounds == state.current_round


def test_routing_does_not_consume_the_round_stop_recommendation():
    """R1-08 / M11: routing is read-only and repeatable."""
    state = _state(status=TaskStatus.RUNNING)
    stop = _recommend_round_stop(state)
    graph_state = {
        "analysis_state": state,
        "human_stop_requested": True,
        "should_continue": False,
    }
    router = _Router()
    before = state.model_dump(mode="json")

    assert router._should_continue(graph_state) == "stop"
    after_first = state.model_dump(mode="json")
    assert router._should_continue(graph_state) == "stop"

    assert stop.consumed is False
    assert after_first == before
    assert state.model_dump(mode="json") == before


def test_replaying_a_decision_leaves_a_later_recommendation_for_its_owner():
    state = _state()
    first = _recommend_round_stop(state)
    begin_gate_context(state, "round_acceptance", round_number=state.current_round)
    apply_gate_action(
        state, "round_acceptance", {"action": "continue"},
        actor="timer", decision_id="first-answer",
    )
    assert first.consumed

    later = first.model_copy(update={
        "review_id": "later-review", "dispatch_id": "later-dispatch", "consumed": False,
    })
    state.round_loop.round_stop_recommendation = later
    state.round_results[-1].pi_stop_recommendation = {
        "action": "end_analysis", "review_id": later.review_id, "dispatch_id": later.dispatch_id,
    }
    replay = apply_gate_action(
        state, "round_acceptance", {"action": "continue"},
        actor="timer", decision_id="first-answer",
    )
    assert replay.already_applied
    assert not later.consumed


class _Router(RoutingMixin):
    session_id = "r1-router"
    config = SimpleNamespace(max_rounds=8)


def _build_gate_graph(workflow: _Workflow, gate_entries: dict):
    """A real graph: initialize -> round gate -> initialize -> next round."""

    async def round_gate(graph_state):
        gate_entries["n"] += 1
        if gate_entries["n"] > 1:
            raise AssertionError(
                "initialize_round routed an answered round gate back to itself "
                "because the recommendation was never consumed"
            )
        return await workflow._wait_for_user_input(graph_state)

    graph = StateGraph(WorkflowState)
    graph.add_node("initialize_round", workflow._initialize_round)
    graph.add_node("round_gate", round_gate)
    graph.set_entry_point("round_gate")
    graph.add_conditional_edges(
        "initialize_round",
        workflow._should_continue_after_init,
        {"round_gate": "round_gate", "continue": END, "stop": END},
    )
    graph.add_edge("round_gate", "initialize_round")
    workflow.compiled_graph = graph.compile()
    return workflow.compiled_graph


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_seconds", [0, 1])
async def test_timer_continue_reaches_the_next_round_in_the_real_graph(
    wait_seconds,
):
    """R1-06: the legacy countdown continue must not reopen the same gate."""
    state = _state(wait_seconds=wait_seconds, status=TaskStatus.RUNNING)
    initial_round = state.current_round
    stop = _recommend_round_stop(state)
    workflow = _Workflow()
    gate_entries = {"n": 0}
    graph = _build_gate_graph(workflow, gate_entries)

    result = await asyncio.wait_for(
        graph.ainvoke(
            {"analysis_state": state, "current_round": state.current_round},
        ),
        timeout=10,
    )

    final = result["analysis_state"]
    assert gate_entries["n"] == 1
    assert stop.consumed is True
    assert final.current_round == initial_round + 1
    assert final.round_loop.round_stop_recommendation.consumed is True
    assert workflow._should_continue_after_init(result) == "continue"


@pytest.mark.asyncio
@pytest.mark.parametrize("refuse_write", [False, True])
async def test_first_saved_stage1_continue_already_owns_the_same_round_transition(tmp_path, refuse_write):
    state = _state(wait_seconds=0, stage="stage1")
    _recommend_round_stop(state, resume_stage="stage2")
    workflow = _Workflow()
    path = tmp_path / "first-decision.json"
    original_plan = state.current_plan
    graph = {"analysis_state": state, "round_result": state.round_results[0]}

    async def save_first_decision(current, _change, **kwargs):
        if kwargs.get("persist", True) and current.gate_decision_records and not path.exists():
            assert kwargs.get("raise_on_save_error"), "a throttled callback cannot acknowledge this decision"
            if refuse_write:
                raise OSError("round transition write failed")
            path.write_text(current.model_dump_json())

    workflow._send_state_sync = save_first_decision
    if refuse_write:
        with pytest.raises((OSError, RuntimeError)):
            await workflow._wait_for_user_input(graph)
        assert not path.exists()
        assert state.current_plan is original_plan
        assert not state.round_loop.round_stop_recommendation.consumed
        assert not state.gate_decision_records
        assert not graph.get("resume_stage2_same_round")
        return
    await workflow._wait_for_user_input(graph)
    saved = AnalysisState.model_validate_json(path.read_bytes())
    assert saved.gate_decision_records[-1].actor == "timer"
    assert saved.round_loop.round_stop_recommendation.consumed
    assert saved.current_plan is None


@pytest.mark.asyncio
async def test_archived_unique_continue_reaches_the_next_round():
    """R1-07(a): a uniquely provable Continue is consumed, not re-presented."""
    state = _state()
    stop = _recommend_round_stop(state)
    _decision(state, action="continue")
    _batch_review(state, continuation="end_analysis")
    workflow = _Workflow()

    returned = await workflow._initialize_round(
        {"analysis_state": state, "current_round": state.current_round},
    )

    assert stop.consumed is True
    assert returned["_resume_round_gate"] is False
    assert state.current_round == 3
    assert len(state.gate_decision_records) == 1
    assert workflow._should_continue_after_init(returned) == "continue"


@pytest.mark.asyncio
@pytest.mark.parametrize("actor", ["user", "co_pi", "timer"])
async def test_archived_unique_stop_enters_the_summary_not_a_new_round(actor):
    """R1-07(b): a uniquely provable Stop exits to the summary."""
    state = _state()
    stop = _recommend_round_stop(state)
    _decision(state, action="stop", actor=actor)
    _batch_review(state, continuation="end_analysis")
    foreign_dispatch = DispatchRecord(
        dispatch_id="sibling-work", round_number=state.current_round, stage="full",
        budget_scope="r2:full", plan_id="other-plan", plan_version="v1", lineage_id="sibling",
    )
    state.round_loop.additional_execution_dispatches.append(foreign_dispatch)
    workflow = _Workflow()

    returned = await workflow._initialize_round(
        {"analysis_state": state, "current_round": state.current_round},
    )

    assert stop.consumed is True
    assert state.current_round == 2
    assert len(state.gate_decision_records) == 1
    route = workflow._should_continue_after_init(returned)
    assert route in {"stop", "route_generate_final_report"}
    assert foreign_dispatch.state == "dispatched"
    if actor != "user":
        assert not state.round_loop.user_summary_requested
        continuation = state.round_loop.execution_review_continuation
        assert continuation is None or continuation.origin != "user"


@pytest.mark.asyncio
async def test_archived_stage1_continue_goes_to_same_round_stage2():
    """R1-07(d): Stage 1 Continue + a stage2 recommendation transitions."""
    state = _state(stage="stage1")
    stop = _recommend_round_stop(state, resume_stage="stage2")
    _decision(state, action="continue")
    _batch_review(state, continuation="end_analysis")
    workflow = _Workflow()

    returned = await workflow._initialize_round(
        {"analysis_state": state, "current_round": state.current_round},
    )

    assert stop.consumed is True
    assert state.current_round == 2
    assert returned["_resume_round_gate"] is False
    assert (
        returned.get("planning_stage") == "stage2"
        or returned.get("resume_stage2_same_round") is True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["stop", "continue"])
async def test_archived_stage1_exit_survives_restart_after_repair_write(action, tmp_path):
    state = _state(stage="stage1")
    _recommend_round_stop(state, resume_stage="stage2")
    _decision(state, action=action)
    _batch_review(state, continuation="end_analysis")
    saved_session = tmp_path / "session.json"
    workflow = _Workflow()

    async def save_repair(state, change_type, **kwargs):
        if kwargs.get("raise_on_save_error"):
            saved_session.write_text(state.model_dump_json())

    workflow._send_state_sync = save_repair
    await workflow._initialize_round({"analysis_state": state, "current_round": 2})
    del state, workflow

    reloaded = AnalysisState.model_validate_json(saved_session.read_bytes())
    restarted = _Workflow()
    result = await restarted._initialize_round({"analysis_state": reloaded, "current_round": 2})
    assert reloaded.current_round == 2
    assert len(reloaded.gate_decision_records) == 1
    if action == "stop":
        assert restarted._should_continue_after_init(result) in {"stop", "route_generate_final_report"}
    else:
        assert restarted._should_continue_after_init(result) == "route_planning_dialogue"
        assert result.get("planning_stage") == "stage2" or result.get("resume_stage2_same_round")


def _ambiguous_state(
    reason: str, *, autonomy: str = "legacy", resume_stage: str | None = None,
) -> AnalysisState:
    state = _state(autonomy=autonomy, wait_seconds=0)
    _recommend_round_stop(state, resume_stage=resume_stage)
    if reason == "two_decisions":
        _decision(state, action="continue", decision_id="decision-1")
        _decision(
            state, action="stop", decision_id="decision-2",
            instance_id="round-gate-1",
        )
        _batch_review(state, continuation="end_analysis")
    elif reason == "two_possible_instances":
        # Both gates answered after this round result. Legacy records do not
        # store which of those instances owned the recommendation.
        _decision(state, action="continue", decision_id="decision-1", instance_id="first")
        _decision(state, action="stop", decision_id="decision-2", instance_id="second")
        _batch_review(state, continuation="end_analysis")
    elif reason == "missing_batch_review":
        _decision(state, action="continue", decision_id="decision-1")
    elif reason == "wrong_instance":
        unrelated = _decision(state, action="continue", decision_id="decision-1")
        unrelated.gate_instance_id = "another-gate"
        _batch_review(state, continuation="end_analysis")
    elif reason == "unbound_decision":
        _decision(state, action="continue", decision_id="decision-1")
        context = gate_context(state, "round_acceptance")
        context.update(record_ids=[], decision_ids={})
        _batch_review(state, continuation="end_analysis")
    else:  # pragma: no cover - keeps the parametrization honest
        raise AssertionError(reason)
    return state


_AMBIGUOUS = (
    "two_decisions", "two_possible_instances", "missing_batch_review",
    "wrong_instance", "unbound_decision",
)


async def _until(predicate, *, task=None, tries: int = 400) -> None:
    for _ in range(tries):
        if predicate():
            return
        if task is not None and task.done():
            await task
            raise AssertionError(
                "the workflow finished before the expected gate was published"
            )
        await asyncio.sleep(0.005)
    raise AssertionError("condition was not reached")


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", _AMBIGUOUS)
async def test_ambiguous_archive_returns_to_a_fresh_legacy_wait(reason):
    """R1-07(c): no provable exit => a new recovery instance, manual wait."""
    state = _ambiguous_state(reason)
    stop = state.round_loop.round_stop_recommendation
    previous_ids = [record.id for record in state.gate_decision_records]
    old_instance = gate_context(state, "round_acceptance").get("instance_id")
    workflow = _Workflow()

    returned = await workflow._initialize_round(
        {"analysis_state": state, "current_round": state.current_round},
    )

    assert returned["_resume_round_gate"] is True
    assert stop.consumed is False
    context = gate_context(state, "round_acceptance")
    assert context.get("recovery_requires_user") is True
    assert context.get("instance_id") != old_instance
    assert context.get("terminal_recorded") is False
    assert context.get("presentation_resolved") is False
    recovery_of = context.get("recovery_of")
    assert recovery_of
    assert str(old_instance) in str(recovery_of)
    assert "review-1" in str(recovery_of)
    assert context.get("decision_ids", {}).get("terminal") != "decision-1"
    assert state.current_round == 2
    assert [record.id for record in state.gate_decision_records] == previous_ids

    task = asyncio.create_task(
        workflow._wait_for_user_input({"analysis_state": state})
    )
    try:
        await _until(
            lambda: gate_context(
                state, "round_acceptance",
            ).get("presentation_revision") is not None,
            task=task,
        )
        recorded = len(state.gate_decision_records)
        await asyncio.sleep(0.15)
        assert len(state.gate_decision_records) == recorded
        assert not task.done(), (
            "a recovery-required legacy gate must wait for the user even when "
            "round_wait_seconds is 0"
        )
        context = gate_context(state, "round_acceptance")
        assert context.get("wait_seconds") == -1
        assert context.get("deadline_at") is None

        from backend.tests.test_gate_decisions_round import record_round_click
        record_round_click(state)
        workflow._continue_event.set()
        await asyncio.wait_for(task, timeout=2)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert stop.consumed is True
    assert len(state.gate_decision_records) == recorded + 1
    record = state.gate_decision_records[-1]
    assert record.actor == "user"
    assert record.action["action"] == "continue"
    assert record.id not in {"decision-1", "decision-2"}
    assert record.gate_instance_id == context["instance_id"]
    assert not gate_context(
        state, "round_acceptance",
    ).get("recovery_requires_user")


@pytest.mark.asyncio
@pytest.mark.parametrize("autonomy", ["legacy", "tiered"])
async def test_recovery_instance_is_reused_after_restart(autonomy, tmp_path):
    """R1-07(c): a restart reuses the same recovery presentation."""
    state = _ambiguous_state("two_decisions", autonomy=autonomy)
    saved_session = tmp_path / "session.json"
    saved_session.write_text(state.model_dump_json())
    workflow = _Workflow()

    async def persist(state, change_type, **kwargs):
        if kwargs.get("raise_on_save_error"):
            saved_session.write_text(state.model_dump_json())
        return True

    workflow._send_state_sync = persist
    await workflow._initialize_round(
        {"analysis_state": state, "current_round": state.current_round},
    )
    context = gate_context(state, "round_acceptance")
    assert context.get("recovery_requires_user") is True
    instance_id = context.get("instance_id")
    assert "recovery_requires_user" in saved_session.read_text()

    del context, state, workflow
    reloaded = AnalysisState.model_validate_json(saved_session.read_bytes())
    restarted = _Workflow()
    returned = await restarted._initialize_round(
        {"analysis_state": reloaded, "current_round": reloaded.current_round},
    )

    assert returned["_resume_round_gate"] is True
    reused = gate_context(reloaded, "round_acceptance")
    assert reused.get("instance_id") == instance_id
    assert reused.get("recovery_requires_user") is True
    assert reloaded.round_loop.round_stop_recommendation.consumed is False


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_stage", [None, "stage2"])
async def test_tiered_recovery_asks_a_hard_question_and_applies_one_answer(
    monkeypatch, tmp_path, resume_stage,
):
    """R1-07(c): tiered never lets the co-PI decide an unprovable archive."""
    from backend.routes import interaction

    state = _ambiguous_state("two_decisions", autonomy="tiered", resume_stage=resume_stage)
    stop = state.round_loop.round_stop_recommendation
    old_records = len(state.gate_decision_records)
    workflow = _Workflow()

    returned = await workflow._initialize_round(
        {"analysis_state": state, "current_round": state.current_round},
    )
    assert returned["_resume_round_gate"] is True
    assert gate_context(
        state, "round_acceptance",
    ).get("recovery_requires_user") is True

    task = asyncio.create_task(
        workflow._wait_for_user_input({"analysis_state": state})
    )
    try:
        await _until(
            lambda: bool([
                row for row in state.escalations if row.status == "open"
            ]) and state.public_gate_protocol().get("ready") is True,
            task=task,
        )

        workflow.pi_agent.review_round_acceptance.assert_not_awaited()
        row = next(row for row in state.escalations if row.status == "open")
        assert row.category == "hard"
        assert row.hard_trigger == "recovery_requires_user"
        assert row.question.recommended is None
        assert row.deadline_at is None
        assert row.paused_remaining_seconds is None
        assert len(state.gate_decision_records) == old_records

        monkeypatch.setattr(interaction, "workflows", {state.id: workflow})
        monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
        path = tmp_path / "answer.json"
        async def save_answer(session_id, model, *, force):
            assert force
            path.write_text(model.model_dump_json())
            return True
        monkeypatch.setattr(interaction, "async_save_session", save_answer)
        monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
        monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
        monkeypatch.setattr(
            interaction, "mark_gate_action_received", AsyncMock(),
        )

        response = await interaction._answer_escalation_locked(
            state.id, state, row, action={"action": "continue"},
        )
        assert response.success is True
        disk = AnalysisState.model_validate_json(path.read_text())
        assert disk.gate_decision_records[-1].id == response.data["decision_id"]
        assert disk.round_loop.round_stop_recommendation.consumed
        graph = await asyncio.wait_for(task, timeout=2)
        if resume_stage == "stage2":
            assert disk.current_plan is None
            assert graph["resume_stage2_same_round"] and graph["planning_stage"] == "stage2"
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert len(state.gate_decision_records) == old_records + 1
    record = state.gate_decision_records[-1]
    assert record.actor == "user"
    assert record.action["action"] == "continue"
    assert record.id not in {"decision-1", "decision-2"}
    assert stop.consumed is True
    assert not gate_context(
        state, "round_acceptance",
    ).get("recovery_requires_user")
