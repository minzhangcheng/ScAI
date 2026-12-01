"""Regressions for the 0.68.2 execution-request ledger and continuation save.

The tests never call a model, executor or kernel. They use the real node
functions with a fake owner so the durable ordering itself is exercised.
"""
from __future__ import annotations

import asyncio
import copy
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    AgentType,
    AnalysisPlan,
    AnalysisState,
    MessageRole,
    TaskStatus,
)
from backend.models.schema_parts.round_loop import (
    DispatchRecord,
    MidBatchPark,
    PendingBatchReview,
)
from backend.services.state_transaction import mark_state_commit_confirmed
from backend.workflow.agent_nodes import bioinformatics_node as node
from backend.workflow.agent_nodes import mid_batch, text_plan_batch as batch
from backend.workflow.helpers import (
    MAX_EXECUTION_REVISION_ATTEMPTS,
    attempt_for_dispatch,
    begin_execution_request,
    consume_execution_revision_attempt,
    ensure_execution_attempt_id,
    execution_revision_budget,
    execution_revision_budget_key,
    mark_execution_attempt_outcome,
    pending_execution_request,
    reconcile_pending_execution_request,
)
from backend.workflow.loop_state import loop_entry_target, resolve_loop_entry


def _plan(stage: str = "full", plan_id: str = "plan-1") -> AnalysisPlan:
    return AnalysisPlan(
        id=plan_id, phase="exploration", stage=stage,
        body="# Plan\n\nQC and quantify.", steps=[], status="approved",
        approved_by="user",
    )


def _state(**updates) -> AnalysisState:
    state = AnalysisState(user_id="b1-ledger", current_round=2, plan_format="text")
    state.status = TaskStatus.RUNNING
    state.current_plan = _plan()
    for name, value in updates.items():
        setattr(state, name, value)
    return state


def _dispatch(
    state,
    dispatch_id="d1",
    *,
    state_name="dispatched",
    plan_id=None,
    round_number=None,
    stage=None,
) -> DispatchRecord:
    plan = state.current_plan
    record = DispatchRecord(
        dispatch_id=dispatch_id,
        round_number=(
            int(round_number)
            if round_number is not None else int(state.current_round)
        ),
        budget_scope=f"r{int(state.current_round)}:{(stage or plan.stage)}",
        stage=str(stage or plan.stage),
        plan_id=str(plan_id or plan.id),
        plan_version=str(plan_id or plan.id),
        state=state_name,
    )
    state.round_loop.additional_execution_dispatches.append(record)
    return record


def _ledger(
    state,
    attempt_id="exec-attempt",
    *,
    status="in_flight",
    dispatch_id="d1",
    round_number=2,
    **extra,
):
    record = {
        "attempt_id": attempt_id,
        "status": status,
        "request_status": status,
        "dispatch_id": dispatch_id,
        "round_number": int(round_number),
        "sources": [],
    }
    record.update(extra)
    state.execution_attempt_ledger[attempt_id] = record
    key = execution_revision_budget_key(state, "full")
    state.execution_attempt_active[key] = attempt_id
    state.execution_attempt_last[key] = attempt_id
    return record


def _workflow(*, sync=None, intervention=None, run=None, state_callback=None):
    return SimpleNamespace(
        session_id="b1-ledger",
        _send_state_sync=sync or AsyncMock(),
        _wait_for_llm_intervention=intervention,
        _send_message=AsyncMock(),
        _figure_review_callback=None,
        _supervisor_callback=None,
        _current_graph_state=None,
        _collect_agent_suggestions=lambda _result: [],
        state_callback=state_callback,
        supervisor_agent=None,
        _pause_event=None,
        _restore_superseded=False,
        bioinformatics_agent=SimpleNamespace(
            run_autonomous_analysis=run or AsyncMock(
                return_value={"status": "completed"}
            ),
        ),
        pi_agent=SimpleNamespace(
            review_execution_batch=AsyncMock(),
            summarize_bioinformatics_analysis=AsyncMock(return_value="summary"),
        ),
    )


def _ctx(state, **updates):
    payload = {
        "state": {"analysis_state": state},
        "analysis_state": state,
        "planning_stage": "full",
        "instruction": "run",
        "max_steps": 5,
        "all_findings": [],
        "all_figures": [],
        "audit_summary": {},
        "review_meta": {},
        "dispatch_id": "d1",
        "dispatch_blocked": False,
        "figure_followup": {},
    }
    payload.update(updates)
    return payload


@pytest.fixture(autouse=True)
def _bind_module_globals(monkeypatch):
    from backend.workflow import agents

    node.bind_facade(agents)
    monkeypatch.setattr(
        node, "cache_hit", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        node, "cache_invalidate", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        node, "cache_store", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(node, "logger", logging.getLogger("b1-ledger"), raising=False)
    monkeypatch.setattr(node, "AgentType", AgentType, raising=False)
    monkeypatch.setattr(node, "MessageRole", MessageRole, raising=False)
    monkeypatch.setattr(
        node, "count_saved_figures", lambda _log: 0, raising=False
    )
    monkeypatch.setattr(
        node, "ensure_exploration_diagnostic_figure", AsyncMock(), raising=False
    )
    monkeypatch.setattr(
        node, "ensure_stage1_baseline_figures", AsyncMock(), raising=False
    )
    monkeypatch.setattr(
        node, "ensure_innovation_baseline_figures", AsyncMock(), raising=False
    )
    monkeypatch.setattr(
        node, "should_render_innovation_baselines", lambda _round: False,
        raising=False,
    )


# --------------------------------------------------------------------- B1.1


@pytest.mark.asyncio
async def test_dispatch_blocked_never_writes_an_in_flight_request():
    """#1: a refused/run-budget dispatch leaves the executor and ledger alone."""
    state = _state()
    run = AsyncMock(return_value={"status": "completed"})
    wf = _workflow(run=run)
    ctx = _ctx(state, dispatch_blocked=True, run_budget_gate=True)

    result = await node.execute_bioinformatics_analysis(wf, ctx)

    assert result["dispatch_blocked"] is True
    assert run.await_count == 0
    assert state.execution_attempt_ledger == {}
    assert not any(
        call.args[1] == "execution_attempt_in_flight"
        for call in wf._send_state_sync.await_args_list
    )


@pytest.mark.asyncio
async def test_new_dispatch_saves_one_in_flight_attempt_and_executing_dispatch():
    """#2/#5: after the gate opens, one save carries both request markers."""
    state = _state()
    dispatch = _dispatch(state, "d1", state_name="dispatched")
    saved = []

    async def sync(analysis_state, change_type, **_kwargs):
        saved.append((change_type, analysis_state.model_copy(deep=True)))

    async def run(_state, _instruction, **_kwargs):
        return {"status": "completed"}

    wf = _workflow(sync=sync, run=run)
    wf._wait_for_llm_intervention = AsyncMock()
    ctx = _ctx(state)

    result = await node.execute_bioinformatics_analysis(wf, ctx)

    assert result["status"] == "completed"
    assert wf._wait_for_llm_intervention.await_count == 0
    assert [item[0] for item in saved] == ["execution_attempt_in_flight"]
    snapshot = saved[0][1]
    attempt_id = ctx["execution_attempt_id"]
    assert snapshot.execution_attempt_ledger[attempt_id]["status"] == "in_flight"
    assert snapshot.execution_attempt_ledger[attempt_id]["dispatch_id"] == "d1"
    assert (
        snapshot.round_loop.additional_execution_dispatches[0].dispatch_id
        == dispatch.dispatch_id
    )
    assert (
        snapshot.round_loop.additional_execution_dispatches[0].state
        == "executing"
    )


@pytest.mark.asyncio
async def test_cached_result_binds_its_own_attempt_without_a_new_marker():
    """#3: a delivered cache never creates a second in-flight identity."""
    state = _state()
    _dispatch(state, "d1", state_name="completed")
    run = AsyncMock(return_value={"status": "completed"})
    wf = _workflow(run=run)
    ctx = _ctx(
        state,
        cached_result={
            "status": "completed",
            "execution_attempt_id": "exec-cached",
        },
    )

    result = await node.execute_bioinformatics_analysis(wf, ctx)

    assert result["execution_attempt_id"] == "exec-cached"
    assert ctx["execution_attempt_id"] == "exec-cached"
    assert state.execution_attempt_ledger == {}
    assert run.await_count == 0
    assert wf._send_state_sync.await_count == 0


@pytest.mark.asyncio
async def test_resume_binds_the_attempt_for_the_exact_dispatch_only():
    """#4: a legacy dispatch-less record is never guessed into the binding."""
    state = _state()
    _dispatch(state, "d1", state_name="completed")
    _ledger(state, "exec-bound", dispatch_id="d1")
    state.execution_attempt_ledger["exec-legacy"] = {
        "attempt_id": "exec-legacy",
        "status": "in_flight",
        "request_status": "in_flight",
        "sources": [],
    }
    state.execution_attempt_active = {}
    state.execution_attempt_last = {}
    run = AsyncMock(return_value={"status": "completed"})
    wf = _workflow(run=run)
    ctx = _ctx(state, resume_batch_review=True, cached_result=None)

    await node.execute_bioinformatics_analysis(wf, ctx)

    assert ctx["execution_attempt_id"] == "exec-bound"
    assert attempt_for_dispatch(state, "d1") == "exec-bound"
    assert run.await_count == 0


@pytest.mark.asyncio
async def test_rejected_save_rolls_back_and_never_starts_the_executor():
    """#6a: an uncommitted write restores both the attempt and the dispatch."""
    state = _state()
    dispatch = _dispatch(state, "d1", state_name="dispatched")
    run = AsyncMock(return_value={"status": "completed"})

    async def failing_sync(*_args, **_kwargs):
        raise OSError("synthetic storage failure")

    wf = _workflow(sync=failing_sync, run=run)
    ctx = _ctx(state)

    result = await node.execute_bioinformatics_analysis(wf, ctx)

    assert result["status"] == "attempt_persistence_failed"
    assert ctx["execution_attempt_persistence_failed"] is True
    assert run.await_count == 0
    assert state.execution_attempt_ledger == {}
    assert state.execution_attempt_active == {}
    assert dispatch.state == "dispatched"


@pytest.mark.asyncio
async def test_cancelled_save_rolls_back_and_propagates():
    """#6b: cancellation before the commit re-raises after rolling back."""
    state = _state()
    dispatch = _dispatch(state, "d1", state_name="dispatched")
    run = AsyncMock(return_value={"status": "completed"})

    async def cancelled_sync(*_args, **_kwargs):
        raise asyncio.CancelledError()

    wf = _workflow(sync=cancelled_sync, run=run)
    ctx = _ctx(state)

    with pytest.raises(asyncio.CancelledError):
        await node.execute_bioinformatics_analysis(wf, ctx)

    assert run.await_count == 0
    assert state.execution_attempt_ledger == {}
    assert dispatch.state == "dispatched"


@pytest.mark.asyncio
async def test_committed_write_with_lost_notification_still_starts_the_executor():
    """#6c: a durable commit receipt wins over the notification failure."""
    state = _state()
    dispatch = _dispatch(state, "d1", state_name="dispatched")
    run = AsyncMock(return_value={"status": "completed"})
    committed = {"attempt": None}

    async def committed_sync(analysis_state, _change_type, **_kwargs):
        committed["attempt"] = analysis_state.execution_attempt_active[
            execution_revision_budget_key(analysis_state, "full")
        ]
        exc = OSError("synthetic notification failure")
        mark_state_commit_confirmed(exc)
        raise exc

    wf = _workflow(sync=committed_sync, run=run)
    ctx = _ctx(state)

    result = await node.execute_bioinformatics_analysis(wf, ctx)

    assert result["status"] == "completed"
    assert run.await_count == 1
    assert ctx["execution_attempt_id"] == committed["attempt"]
    assert dispatch.state == "executing"
    assert (
        state.execution_attempt_ledger[committed["attempt"]]["status"]
        == "in_flight"
    )


# --------------------------------------------------------------------- B1.1 reconciliation


@pytest.mark.asyncio
async def test_completed_dispatch_reconciles_and_the_new_dispatch_gets_a_new_attempt():
    """#7: a terminal dispatch proves the old request was delivered."""
    state = _state()
    _dispatch(state, "d-old", state_name="completed")
    _dispatch(state, "d-new", state_name="dispatched")
    _ledger(state, "exec-old", dispatch_id="d-old")
    run = AsyncMock(return_value={"status": "completed"})
    wf = _workflow(run=run)
    wf._wait_for_llm_intervention = AsyncMock()
    ctx = _ctx(state, dispatch_id="d-new")

    result = await node.execute_bioinformatics_analysis(wf, ctx)

    assert result["status"] == "completed"
    assert wf._wait_for_llm_intervention.await_count == 0
    assert state.execution_attempt_ledger["exec-old"]["status"] == "reconciled"
    assert (
        state.execution_attempt_ledger["exec-old"]["failure_category"]
        == "dispatch_completed"
    )
    assert ctx["execution_attempt_id"] != "exec-old"
    run.assert_awaited_once()
    assert run.await_args.kwargs["dispatch_id"] == "d-new"
    assert state.execution_attempt_ledger[ctx["execution_attempt_id"]][
        "dispatch_id"
    ] == "d-new"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dispatch_state, expected_next",
    [("parked", "mid_batch_resume"), ("dispatched", "redispatch")],
)
async def test_parked_or_dispatched_dispatch_is_acknowledged_without_a_prompt(
    dispatch_state, expected_next,
):
    """#8: both states prove the request did not need user adjudication."""
    state = _state()
    _dispatch(state, "d1", state_name=dispatch_state)
    _ledger(state, "exec-attempt", dispatch_id="d1")

    pending = reconcile_pending_execution_request(state, "full")

    assert pending is None
    record = state.execution_attempt_ledger["exec-attempt"]
    assert record["status"] == "allocated"
    assert record["request_status"] == "acknowledged"
    assert record["next_action"] == expected_next
    assert pending_execution_request(state, "full") is None


def test_executing_dispatch_stays_pending():
    """#9: an executing dispatch may have reached the executor."""
    state = _state()
    _dispatch(state, "d1", state_name="executing")
    _ledger(state, "exec-attempt", dispatch_id="d1")

    pending = reconcile_pending_execution_request(state, "full")

    assert pending is not None
    assert pending["attempt_id"] == "exec-attempt"
    assert state.execution_attempt_ledger["exec-attempt"]["status"] == "in_flight"


def test_legacy_record_settles_when_all_same_round_dispatches_are_terminal():
    """#10: an unbound 0.68.1 record can be attributed by round and branch."""
    state = _state()
    _dispatch(state, "d-any-plan", state_name="completed", plan_id="other-plan")
    _ledger(state, "exec-legacy", dispatch_id=None)
    state.execution_attempt_ledger["exec-legacy"].pop("ledger_version", None)

    pending = reconcile_pending_execution_request(state, "full")

    assert pending is None
    record = state.execution_attempt_ledger["exec-legacy"]
    assert record["status"] == "reconciled"
    assert record["failure_category"] == "legacy_no_dispatch_binding"


def test_legacy_record_stays_pending_when_another_plan_is_executing():
    """#11: an executing same-round dispatch could own this request."""
    state = _state()
    _dispatch(state, "d-executing", state_name="executing", plan_id="other-plan")
    _ledger(state, "exec-legacy", dispatch_id=None)
    state.execution_attempt_ledger["exec-legacy"].pop("ledger_version", None)

    pending = reconcile_pending_execution_request(state, "full")

    assert pending is not None
    assert state.execution_attempt_ledger["exec-legacy"]["status"] == "in_flight"


def test_unbindable_v2_and_no_dispatch_legacy_requests_still_prompt():
    """#12: v2 dispatch-less records and fully unbound legacy records prompt."""
    state = _state()
    _ledger(state, "exec-v2", dispatch_id=None, ledger_version=2)
    pending = reconcile_pending_execution_request(state, "full")
    assert pending is not None
    assert pending["attempt_id"] == "exec-v2"
    assert state.execution_attempt_ledger["exec-v2"]["status"] == "in_flight"

    state = _state()
    _ledger(state, "exec-legacy", dispatch_id=None)
    state.execution_attempt_ledger["exec-legacy"].pop("ledger_version", None)
    pending = reconcile_pending_execution_request(state, "full")
    assert pending is not None
    assert pending["attempt_id"] == "exec-legacy"
    assert state.execution_attempt_ledger["exec-legacy"]["status"] == "in_flight"


@pytest.mark.asyncio
async def test_attempt_bound_to_another_dispatch_is_superseded_and_replaced():
    """#13: the surviving identity belongs to another dispatch."""
    state = _state()
    _ledger(state, "exec-old", status="allocated", dispatch_id="d-old")
    _dispatch(state, "d-new", state_name="dispatched")
    run = AsyncMock(return_value={"status": "completed"})
    wf = _workflow(run=run)
    ctx = _ctx(state, dispatch_id="d-new")

    result = await node.execute_bioinformatics_analysis(wf, ctx)

    assert result["status"] == "completed"
    assert state.execution_attempt_ledger["exec-old"]["status"] == "reconciled"
    assert (
        state.execution_attempt_ledger["exec-old"]["failure_category"]
        == "superseded_dispatch"
    )
    assert ctx["execution_attempt_id"] != "exec-old"
    assert state.execution_attempt_ledger[ctx["execution_attempt_id"]][
        "dispatch_id"
    ] == "d-new"
    assert run.await_count == 1


# --------------------------------------------------------------------- B1.3/B1.4


def _park(state, *, status="pending", dispatch_id="d1"):
    park = MidBatchPark(
        id="park-1",
        park_key="park-key",
        dispatch_id=dispatch_id,
        round_number=int(state.current_round),
        stage=str(state.current_plan.stage),
        plan_id=state.current_plan.id,
        plan_version=state.current_plan.id,
        question={
            "text": "Choose",
            "options": [
                {"label": "A", "action": {"guidance": "A"}},
                {"label": "B", "action": {"guidance": "B"}},
            ],
        },
        status=status,
    )
    state.round_loop.mid_batch_parks = [park]
    state.round_loop.pending_mid_batch_park_id = park.id
    return park


@pytest.mark.asyncio
@pytest.mark.parametrize("park_status", ["pending", "answering"])
async def test_open_park_raises_before_any_request_marker_is_saved(park_status):
    """#14: the park check precedes the merged executing/in-flight save."""
    state = _state()
    dispatch = _dispatch(state, "d1", state_name="dispatched")
    _park(state, status=park_status)
    # The park acknowledgement left a live but non-in-flight attempt behind.
    _ledger(state, "exec-attempt", status="allocated", dispatch_id="d1")
    run = AsyncMock(return_value={"status": "completed"})
    wf = _workflow(run=run)
    ctx = _ctx(state)

    with pytest.raises(RuntimeError):
        await node.execute_bioinformatics_analysis(wf, ctx)

    assert run.await_count == 0
    assert state.execution_attempt_ledger["exec-attempt"]["status"] == "allocated"
    assert state.execution_attempt_ledger["exec-attempt"].get(
        "request_status"
    ) != "in_flight"
    assert dispatch.state == "dispatched"
    assert wf._send_state_sync.await_count == 0


# --------------------------------------------------------------------- B1.4/B1.1 idempotency


@pytest.mark.asyncio
async def test_restored_inherited_dispatch_binds_the_ledger_attempt_and_replays_once():
    """#17: a snapshot restore keeps the inherited attempt and charges once."""
    state = _state()
    _dispatch(state, "d1", state_name="completed")
    _ledger(state, "exec-inherited", dispatch_id="d1")
    # The restore keeps the ledger but loses the active pointer's budget key.
    state.execution_attempt_active = {}
    state.execution_attempt_last = {}
    restored = AnalysisState.model_validate_json(state.model_dump_json())
    run = AsyncMock(return_value={"status": "completed"})
    wf = _workflow(run=run)
    ctx = _ctx(restored, resume_batch_review=True)

    await node.execute_bioinformatics_analysis(wf, ctx)

    assert ctx["execution_attempt_id"] == "exec-inherited"
    assert run.await_count == 0
    first = consume_execution_revision_attempt(
        restored, "full", attempt_id="exec-inherited",
        failure_category="execution_incomplete",
    )
    second = consume_execution_revision_attempt(
        restored, "full", attempt_id="exec-inherited",
        failure_category="execution_incomplete",
    )
    assert first.consumed is True
    assert second.consumed is False
    assert execution_revision_budget(restored, "full").attempts == 1


def test_begin_execution_request_is_idempotent_for_the_same_dispatch():
    """#18: the executor call must not rewrite the node's request timestamp."""
    state = _state()
    attempt_id, _ = ensure_execution_attempt_id(state, "full")
    assert begin_execution_request(
        state, attempt_id, dispatch_id="d1"
    ) is True
    started = state.execution_attempt_ledger[attempt_id]["request_started_at"]

    assert begin_execution_request(
        state, attempt_id, dispatch_id="d1"
    ) is False
    assert (
        state.execution_attempt_ledger[attempt_id]["request_started_at"]
        == started
    )
    assert state.execution_attempt_ledger[attempt_id]["ledger_version"] == 2


def test_begin_refuses_terminal_records():
    state = _state()
    attempt_id, _ = ensure_execution_attempt_id(state, "full")
    mark_execution_attempt_outcome(
        state, attempt_id, status="reconciled",
        failure_category="dispatch_completed",
    )
    assert begin_execution_request(
        state, attempt_id, dispatch_id="d1"
    ) is False
    assert state.execution_attempt_ledger[attempt_id]["status"] == "reconciled"


def _park_data(state, *, question=None):
    from backend.models.schemas import EscalationQuestion

    return {
        "park_id": "park-1",
        "park_key": "park-key",
        "question": question or EscalationQuestion(
            text="Choose",
            options=[
                {"label": "A", "action": {"guidance": "A"}},
                {"label": "B", "action": {"guidance": "B"}},
            ],
        ),
        "question_digest": "digest",
        "checkpoint_name": "checkpoint-1",
        "dispatch_id": "d1",
        "plan_id": state.current_plan.id,
        "plan_version": state.current_plan.id,
        "round_number": int(state.current_round),
        "lineage_id": "main",
        "stage": str(state.current_plan.stage),
        "tool_call_id": "call-1",
        "runtime_identity": {"step_count": 1},
    }


async def _publish_park(monkeypatch, state):
    dispatch = _dispatch(state, "d1", state_name="executing")
    _ledger(state, "exec-attempt", dispatch_id="d1")
    persist = AsyncMock(return_value=True)
    monkeypatch.setattr(batch, "persist_review_state", persist)
    wf = SimpleNamespace(
        session_id="b1-ledger",
        _send_state_sync=AsyncMock(),
        _set_status=lambda current, status: setattr(current, "status", status),
    )
    result = {
        "status": "mid_batch_park",
        "mid_batch_park": _park_data(state),
        "steps_executed": 1,
    }
    ctx = {"dispatch_id": "d1", "execution_attempt_id": "exec-attempt"}
    published = await mid_batch.persist_mid_batch_park(
        wf, state, result, ctx
    )
    return dispatch, wf, published


@pytest.mark.asyncio
async def test_park_acknowledges_then_resume_reuses_one_attempt_and_one_charge(
    monkeypatch,
):
    """#15: park -> answer -> resume keeps one identity and one revision charge."""
    state = _state()
    dispatch, wf, published = await _publish_park(monkeypatch, state)

    assert published["status"] == "mid_batch_park"
    assert dispatch.state == "parked"
    assert pending_execution_request(state, "full") is None
    record = state.execution_attempt_ledger["exec-attempt"]
    assert record["status"] == "allocated"
    assert record["request_status"] == "acknowledged"
    assert record["next_action"] == "mid_batch_resume"

    attempt_id = await node._prepare_execution_attempt(
        wf, {"analysis_state": state}, state, "full", dispatch=dispatch
    )

    assert attempt_id == "exec-attempt"
    assert dispatch.state == "executing"
    assert state.execution_attempt_ledger["exec-attempt"]["status"] == "in_flight"
    first = consume_execution_revision_attempt(
        state, "full", attempt_id="exec-attempt",
        failure_category="execution_incomplete",
    )
    second = consume_execution_revision_attempt(
        state, "full", attempt_id="exec-attempt",
        failure_category="execution_incomplete",
    )
    assert first.consumed is True
    assert second.consumed is False
    assert execution_revision_budget(state, "full").attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending",
    ["stop", "plan_revision", "withdraw"],
)
async def test_park_endings_cancel_the_attempt_and_the_next_request_gets_a_new_id(
    monkeypatch, ending,
):
    """#16: abandoning a park settles the attempt without spending credit."""
    state = _state()
    dispatch, wf, published = await _publish_park(monkeypatch, state)
    park = published["park"]
    row = state.escalations[0]
    if ending == "withdraw":
        state.round_loop.user_summary_requested = True
        row.status = "open"
    else:
        row.status = "answered"
        row.resolution_phase = "received"
        row.answer = (
            {"action": "stop"}
            if ending == "stop"
            else {"action": "request_changes", "requested_change": "redo QC"}
        )
        row.answer_digest = "digest"
        park.status = "answered"
        park.answer_digest = "digest"
        park.answer_action = dict(row.answer)

    await mid_batch.mid_batch_park_node(
        wf, {"analysis_state": state, "should_continue": True}
    )

    record = state.execution_attempt_ledger["exec-attempt"]
    assert record["status"] == "cancelled"
    assert record["next_action"] == (
        "cancelled" if ending == "withdraw" else ending
    )
    attempts_before = execution_revision_budget(state, "full").attempts
    new_id, allocated = ensure_execution_attempt_id(
        state, state.current_plan.stage
    )
    assert allocated is True
    assert new_id != "exec-attempt"
    assert execution_revision_budget(state, "full").attempts == attempts_before == 0


# --------------------------------------------------------------------- B2


def _routing_stub():
    from backend.workflow.routing import RoutingMixin

    class _Stub(RoutingMixin):
        session_id = "b1-ledger"
        config = SimpleNamespace(max_rounds=5, convergence_rounds=3)

    return _Stub()


async def _run_decorated_bioinformatics(
    monkeypatch, state, *, sync, intervention=None, tail_lock=False,
):
    """Run the real node function through with_retry with a faked entry ctx."""
    from backend.workflow.retry import with_retry

    async def start(_owner, graph_state):
        return {"_continue": graph_state["analysis_state"]}

    async def prepare(_owner, graph_state, analysis_state):
        dispatch_id = "d1"
        if not any(
            str(getattr(record, "dispatch_id", "") or "") == dispatch_id
            for record in (
                analysis_state.round_loop.additional_execution_dispatches or []
            )
        ):
            _dispatch(analysis_state, dispatch_id, state_name="dispatched")
        return _ctx(analysis_state, dispatch_id=dispatch_id)

    collect = AsyncMock()
    finalize = AsyncMock()
    monkeypatch.setattr(node, "start_bioinformatics_analysis", start)
    monkeypatch.setattr(node, "prepare_bioinformatics_instruction", prepare)
    monkeypatch.setattr(node, "collect_bioinformatics_results", collect)
    monkeypatch.setattr(node, "finalize_bioinformatics_analysis", finalize)
    wf = _workflow(sync=sync, intervention=intervention)
    wf._pause_bioinformatics_tail_lock = asyncio.Lock() if tail_lock else None
    decorated = with_retry("bioinformatics_analysis")(
        node.run_bioinformatics_analysis
    )
    result = await decorated(wf, {"analysis_state": state})
    return wf, result, collect, finalize


@pytest.mark.asyncio
async def test_skip_returns_failed_without_collection_or_review_and_saves_stopped(
    monkeypatch,
):
    """#19: Skip is durable STOPPED, not a normal node return into synthesis."""
    from backend.constants import LlmFailureAction

    state = _state()
    _ledger(state, "exec-attempt", dispatch_id=None, ledger_version=2)
    saved = []

    async def sync(analysis_state, change_type, **_kwargs):
        saved.append((change_type, analysis_state.model_copy(deep=True)))

    wf, result, collect, finalize = await _run_decorated_bioinformatics(
        monkeypatch,
        state,
        sync=sync,
        intervention=AsyncMock(return_value=LlmFailureAction.SKIP),
    )

    assert collect.await_count == 0
    assert finalize.await_count == 0
    assert result["should_continue"] is False
    assert result["bioinformatics_early_return"] == "execution_request_blocked"
    assert result["failed_node"] is None  # with_retry clears it on a normal return
    assert _routing_stub()._after_bioinformatics(result) == "failed"
    assert state.status is TaskStatus.STOPPED
    # The STOPPED state is part of the abandonment save, so END reconnect
    # (which only rewrites non-terminal statuses) preserves it.
    assert [item[0] for item in saved] == ["execution_request_abandoned"]
    assert saved[0][1].status is TaskStatus.STOPPED
    assert saved[0][1].execution_attempt_ledger["exec-attempt"]["status"] == (
        "abandoned"
    )


@pytest.mark.asyncio
async def test_persistence_failure_returns_failed_and_marks_the_state_failed(
    monkeypatch,
):
    """#20: a failed pre-request save stops before collection with FAILED."""
    state = _state()
    _dispatch(state, "d1", state_name="dispatched")

    async def failing_sync(*_args, **_kwargs):
        raise OSError("synthetic storage failure")

    wf, result, collect, finalize = await _run_decorated_bioinformatics(
        monkeypatch, state, sync=failing_sync,
    )

    assert collect.await_count == 0
    assert finalize.await_count == 0
    assert result["execution_revision_save_failed"] is True
    assert result["bioinformatics_early_return"] == (
        "execution_attempt_persistence_failed"
    )
    assert _routing_stub()._after_bioinformatics(result) == "failed"
    assert state.status is TaskStatus.FAILED


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_lock", [False, True])
async def test_early_return_happens_with_or_without_the_tail_lock(
    monkeypatch, tail_lock,
):
    """#21: both tail configurations stop before collection or a lock wait."""
    state = _state()
    _dispatch(state, "d1", state_name="dispatched")

    async def sync(*_args, **_kwargs):
        raise OSError("synthetic storage failure")

    wf, result, collect, finalize = await _run_decorated_bioinformatics(
        monkeypatch, state, sync=sync, tail_lock=tail_lock,
    )

    assert collect.await_count == 0
    assert finalize.await_count == 0
    assert result["bioinformatics_early_return"] == (
        "execution_attempt_persistence_failed"
    )
    assert _routing_stub()._after_bioinformatics(result) == "failed"


# --------------------------------------------------------------------- B3


def _capturing_workflow(*, save_result=True):
    saved = []

    def callback(analysis_state, force=False):
        saved.append(analysis_state.model_copy(deep=True))
        return save_result

    wf = SimpleNamespace(
        session_id="b1-ledger",
        state_callback=callback,
        _send_message=AsyncMock(),
        bioinformatics_agent=SimpleNamespace(
            run_autonomous_analysis=AsyncMock(),
            model="test-model",
        ),
    )
    return wf, saved


def _finalize_ctx(state, *, result_status, attempt_id="exec-attempt",
                  batch_review=None):
    final_result = {
        "findings": [],
        "finding_records": [],
        "figures": [],
        "status": result_status,
        "execution_attempt_id": attempt_id,
        "dispatch_id": "d1",
        "summary": "summary",
    }
    return {
        "state": {"analysis_state": state},
        "analysis_state": state,
        "planning_stage": state.current_plan.stage,
        "final_result": final_result,
        "batch_review": batch_review or {
            "control_action": "close_review",
            "review": {
                "control_action": "close_review",
                "continuation": "end_analysis",
                "reasoning": "done",
            },
        },
    }


def _prepare_attempt(state, *, status="in_flight"):
    _ledger(state, "exec-attempt", status=status, dispatch_id="d1")
    _dispatch(state, "d1", state_name="completed")


@pytest.mark.asyncio
async def test_close_settles_the_attempt_in_the_same_save():
    """#22a: the saved close already carries a settled attempt."""
    state = _state()
    _prepare_attempt(state)
    wf, saved = _capturing_workflow()
    ctx = _finalize_ctx(state, result_status="completed")

    graph = await node._finalize_text_bioinformatics(
        wf, ctx, ctx["final_result"]
    )

    assert graph["plan_revision_needed"] is False
    assert len(saved) == 1
    assert saved[0].execution_attempt_ledger["exec-attempt"]["status"] == (
        "completed"
    )
    assert saved[0].round_loop.execution_review_continuation is not None


@pytest.mark.asyncio
async def test_request_changes_settles_and_marks_the_decision_applied():
    """#22b: revision decision and incomplete settlement share one save."""
    state = _state()
    _prepare_attempt(state)
    pending = PendingBatchReview(
        batch_id="d1", dispatch_id="d1",
        round_number=int(state.current_round), budget_scope="r2:full",
        plan_id=state.current_plan.id, review_id="r1",
        review={"control_action": "request_changes", "issues": "x",
                "reasoning": "y"},
        decision_finalized=True,
    )
    state.round_loop.pending_execution_review = pending
    state.round_loop.phase = "reviewing"
    wf, saved = _capturing_workflow()
    ctx = _finalize_ctx(
        state,
        result_status="failed",
        batch_review={
            "control_action": "request_changes",
            "review": {"control_action": "request_changes", "issues": "x",
                       "reasoning": "y"},
        },
    )

    graph = await node._finalize_text_bioinformatics(
        wf, ctx, ctx["final_result"]
    )

    assert graph["plan_revision_needed"] is True
    assert len(saved) == 1
    assert saved[0].execution_attempt_ledger["exec-attempt"]["status"] == (
        "incomplete"
    )
    assert saved[0].execution_attempt_ledger["exec-attempt"]["next_action"] == (
        "plan_revision"
    )
    assert saved[0].execution_attempt_ledger["exec-attempt"]["budget_after"] == 1
    assert saved[0].round_loop.pending_execution_review.continuation_applied is True


@pytest.mark.asyncio
async def test_non_close_early_return_also_settles_in_its_save():
    """#22c: a non-close/non-revision decision still settles the attempt."""
    state = _state()
    _prepare_attempt(state)
    wf, saved = _capturing_workflow()
    ctx = _finalize_ctx(
        state,
        result_status="completed",
        batch_review={
            "control_action": "continue_workflow",
            "review": {"control_action": "continue_workflow", "reasoning": "ok"},
        },
    )

    graph = await node._finalize_text_bioinformatics(
        wf, ctx, ctx["final_result"]
    )

    assert graph["plan_revision_needed"] is False
    assert len(saved) == 1
    assert saved[0].execution_attempt_ledger["exec-attempt"]["status"] == (
        "completed"
    )


@pytest.mark.asyncio
async def test_stage1_capture_runs_after_the_attempt_is_settled(monkeypatch):
    """#23: the capture's internal forced save already carries the settlement."""
    from backend.workflow import adata_checkpoint_hooks

    state = _state(current_round=1)
    state.current_plan = _plan("stage1")
    _ledger(state, "exec-attempt", status="in_flight", dispatch_id="d1")
    _dispatch(state, "d1", state_name="completed")
    seen = []

    async def capture(owner, analysis_state, **_kwargs):
        seen.append(copy.deepcopy(analysis_state.execution_attempt_ledger))
        assert owner.state_callback(analysis_state, force=True) is True

    monkeypatch.setattr(
        adata_checkpoint_hooks, "capture_and_persist_boundary", capture
    )
    wf, saved = _capturing_workflow()
    ctx = _finalize_ctx(
        state,
        result_status="completed",
        batch_review={
            "control_action": "close_review",
            "review": {
                "control_action": "close_review",
                "continuation": "stage2_planning",
                "reasoning": "stage one done",
            },
        },
    )

    graph = await node._finalize_text_bioinformatics(
        wf, ctx, ctx["final_result"]
    )

    assert graph["planning_stage"] == "stage2"
    assert seen[0]["exec-attempt"]["status"] == "completed"
    assert saved[0].execution_attempt_ledger["exec-attempt"]["status"] == (
        "completed"
    )


@pytest.mark.asyncio
async def test_failed_continuation_save_rolls_back_the_settlement():
    """#24: a save failure must not leave the attempt settled in memory."""
    state = _state()
    _prepare_attempt(state)
    wf, _saved = _capturing_workflow(save_result=False)
    ctx = _finalize_ctx(state, result_status="completed")

    with pytest.raises(RuntimeError):
        await node._finalize_text_bioinformatics(
            wf, ctx, ctx["final_result"]
        )

    assert state.execution_attempt_ledger["exec-attempt"]["status"] == "in_flight"
    assert state.round_loop.execution_review_continuation is None


@pytest.mark.asyncio
async def test_paused_for_revision_with_an_exhausted_budget_is_budget_exhausted():
    """#25: the close caused by an exhausted credit settles as degraded."""
    state = _state()
    _prepare_attempt(state)
    key = execution_revision_budget_key(state, "full")
    state.execution_revision_attempts = {key: MAX_EXECUTION_REVISION_ATTEMPTS}
    wf, saved = _capturing_workflow()
    ctx = _finalize_ctx(
        state,
        result_status="paused_for_revision",
        batch_review={
            "control_action": "request_changes",
            "review": {
                "control_action": "request_changes",
                "issues": "again",
                "reasoning": "again",
                "continuation": "end_analysis",
            },
        },
    )

    graph = await node._finalize_text_bioinformatics(
        wf, ctx, ctx["final_result"]
    )

    assert graph["plan_revision_needed"] is False
    assert graph["execution_revision_budget_exhausted"] is True
    record = saved[0].execution_attempt_ledger["exec-attempt"]
    assert record["status"] == "budget_exhausted"
    assert record["next_action"] == "settle_degraded"


# --------------------------------------------------------------------- B3.4


def _stored_request_changes_state(*, attempts=0):
    state = _state()
    dispatch = _dispatch(state, "d1", state_name="completed")
    dispatch.result_status = "failed"
    _ledger(state, "exec-attempt", dispatch_id="d1")
    state.round_loop.phase = "reviewing"
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="d1", dispatch_id="d1",
        round_number=int(state.current_round), budget_scope="r2:full",
        plan_id=state.current_plan.id, review_id="r1",
        batch={"status": "failed", "findings": [], "finding_records": [],
               "figures": [], "summary": ""},
        review={
            "control_action": "request_changes",
            "issues": "redo the failed step",
            "reasoning": "the batch failed",
            "round_status_decision": {"status": "completed"},
        },
        decision_finalized=True,
        continuation_applied=False,
    )
    if attempts:
        key = execution_revision_budget_key(state, "full")
        state.execution_revision_attempts = {key: int(attempts)}
    return state


async def _resume_finalized_request_changes(monkeypatch, state):
    """Simulate a cold restore between the decision save and its application."""
    restored = AnalysisState.model_validate_json(state.model_dump_json())
    entry = resolve_loop_entry(restored)
    assert entry.pending_review_retry is True
    assert entry.pending_request_changes is False
    assert loop_entry_target(entry) == "bioinformatics_analysis"

    saved = []

    def callback(analysis_state, force=False):
        saved.append(analysis_state.model_copy(deep=True))
        return True

    run = AsyncMock(side_effect=AssertionError("executor must not run"))
    wf = _workflow(run=run, state_callback=callback)
    wf.pi_agent.review_execution_batch = AsyncMock(
        side_effect=AssertionError("review model must not run")
    )
    ctx = _ctx(
        restored,
        resume_batch_review=True,
        cached_result=None,
    )
    result = await node.execute_bioinformatics_analysis(wf, ctx)
    await node.collect_bioinformatics_results(wf, ctx, result)
    final = await node.finalize_bioinformatics_analysis(wf, ctx, result)
    return restored, wf, final, saved


@pytest.mark.asyncio
async def test_stored_request_changes_is_reapplied_without_model_or_executor(
    monkeypatch,
):
    """#26a: the batch-review owner re-applies the stored decision once."""
    state = _stored_request_changes_state()

    restored, wf, final, saved = await _resume_finalized_request_changes(
        monkeypatch, state
    )

    assert final["plan_revision_needed"] is True
    assert wf.bioinformatics_agent.run_autonomous_analysis.await_count == 0
    assert wf.pi_agent.review_execution_batch.await_count == 0
    assert execution_revision_budget(restored, "full").attempts == 1
    assert restored.execution_attempt_ledger["exec-attempt"]["status"] == (
        "incomplete"
    )
    pending = restored.round_loop.pending_execution_review
    assert pending.continuation_applied is True
    assert saved[-1].round_loop.pending_execution_review.continuation_applied is True


@pytest.mark.asyncio
async def test_stored_request_changes_closes_the_batch_when_the_budget_is_spent(
    monkeypatch,
):
    """#26b: re-applying an exhausted revision closes instead of replanning."""
    state = _stored_request_changes_state(
        attempts=MAX_EXECUTION_REVISION_ATTEMPTS
    )

    restored, wf, final, saved = await _resume_finalized_request_changes(
        monkeypatch, state
    )

    assert final["plan_revision_needed"] is False
    assert final["execution_revision_budget_exhausted"] is True
    assert restored.round_loop.execution_review_continuation.action == (
        "end_analysis"
    )
    assert wf.bioinformatics_agent.run_autonomous_analysis.await_count == 0
    assert wf.pi_agent.review_execution_batch.await_count == 0
    assert execution_revision_budget(restored, "full").attempts == (
        MAX_EXECUTION_REVISION_ATTEMPTS
    )
    assert restored.execution_attempt_ledger["exec-attempt"]["status"] == (
        "budget_exhausted"
    )
    assert saved[-1].round_loop.pending_execution_review is None


def test_attempt_for_dispatch_rejects_ambiguous_matches(caplog):
    state = _state()
    _dispatch(state, "d1", state_name="executing")
    _ledger(state, "exec-a", dispatch_id="d1")
    _ledger(state, "exec-b", dispatch_id="d1")

    with caplog.at_level(logging.WARNING):
        assert attempt_for_dispatch(state, "d1") is None

    assert "attribution is ambiguous" in caplog.text


def test_begin_never_overwrites_an_existing_dispatch_attribution():
    state = _state()
    attempt_id, _ = ensure_execution_attempt_id(state, "full")
    assert begin_execution_request(
        state, attempt_id, dispatch_id="d1"
    ) is True
    assert begin_execution_request(
        state, attempt_id, dispatch_id="d2"
    ) is False
    assert state.execution_attempt_ledger[attempt_id]["dispatch_id"] == "d1"


@pytest.mark.asyncio
async def test_failed_revision_save_rolls_back_the_consumed_credit_and_attempt():
    """#24b: a failed revision save restores the budget and the attempt."""
    state = _state()
    _prepare_attempt(state)
    wf, _saved = _capturing_workflow(save_result=False)
    ctx = _finalize_ctx(
        state,
        result_status="failed",
        batch_review={
            "control_action": "request_changes",
            "review": {"control_action": "request_changes", "issues": "x",
                       "reasoning": "y"},
        },
    )

    with pytest.raises(RuntimeError):
        await node._finalize_text_bioinformatics(
            wf, ctx, ctx["final_result"]
        )

    assert execution_revision_budget(state, "full").attempts == 0
    assert state.execution_attempt_ledger["exec-attempt"]["status"] == "in_flight"
    assert state.round_loop.execution_review_continuation is None


@pytest.mark.asyncio
async def test_failed_park_save_rolls_back_the_acknowledgement(monkeypatch):
    """The park acknowledgement must not survive a rejected park save."""
    state = _state()
    dispatch = _dispatch(state, "d1", state_name="executing")
    _ledger(state, "exec-attempt", dispatch_id="d1")
    monkeypatch.setattr(batch, "persist_review_state", AsyncMock(return_value=False))
    wf = SimpleNamespace(
        session_id="b1-ledger",
        _send_state_sync=AsyncMock(),
        _set_status=lambda current, status: setattr(current, "status", status),
    )
    result = {
        "status": "mid_batch_park",
        "mid_batch_park": _park_data(state),
        "steps_executed": 1,
    }

    with pytest.raises(RuntimeError):
        await mid_batch.persist_mid_batch_park(
            wf, state, result,
            {"dispatch_id": "d1", "execution_attempt_id": "exec-attempt"},
        )

    assert state.execution_attempt_ledger["exec-attempt"]["status"] == "in_flight"
    assert state.execution_attempt_ledger["exec-attempt"]["request_status"] == (
        "in_flight"
    )
    assert dispatch.state == "executing"
    assert state.round_loop.pending_mid_batch_park_id is None


@pytest.mark.asyncio
async def test_retry_rechecks_the_dispatch_and_stops_when_it_is_gone():
    """B1.3: Retry must not proceed against a dispatch that disappeared."""
    from backend.constants import LlmFailureAction

    state = _state()
    dispatch = _dispatch(state, "d1", state_name="executing")
    _ledger(state, "exec-attempt", dispatch_id="d1")
    run = AsyncMock(return_value={"status": "completed"})

    async def retry(*_args, **_kwargs):
        state.round_loop.additional_execution_dispatches.remove(dispatch)
        return LlmFailureAction.RETRY

    wf = _workflow(run=run, intervention=retry)
    ctx = _ctx(state)

    result = await node.execute_bioinformatics_analysis(wf, ctx)

    assert result["dispatch_blocked"] is True
    assert ctx["dispatch_blocked"] is True
    assert ctx.get("execution_attempt_persistence_failed") is not True
    assert run.await_count == 0
    assert state.execution_attempt_ledger["exec-attempt"]["status"] == "allocated"


def test_direct_entry_request_gains_its_dispatch_without_restarting_the_clock():
    state = _state()
    attempt_id, _ = ensure_execution_attempt_id(state, "full")
    assert begin_execution_request(state, attempt_id) is True
    started = state.execution_attempt_ledger[attempt_id]["request_started_at"]

    assert begin_execution_request(
        state, attempt_id, dispatch_id="d1"
    ) is True
    record = state.execution_attempt_ledger[attempt_id]
    assert record["dispatch_id"] == "d1"
    assert record["request_started_at"] == started
    assert begin_execution_request(
        state, attempt_id, dispatch_id="d1"
    ) is False


@pytest.mark.asyncio
async def test_stale_exhausted_marker_does_not_taint_a_normal_close():
    """A reused graph_state must not settle a normal close as exhausted."""
    state = _state()
    _prepare_attempt(state)
    wf, saved = _capturing_workflow()
    ctx = _finalize_ctx(state, result_status="completed")
    # The workflow state dict is reused across attempts; a previous exhausted
    # settlement must not leak into this close.
    ctx["state"]["execution_revision_budget_exhausted"] = True

    graph = await node._finalize_text_bioinformatics(
        wf, ctx, ctx["final_result"]
    )

    assert "execution_revision_budget_exhausted" not in graph
    assert graph["plan_revision_needed"] is False
    assert saved[0].execution_attempt_ledger["exec-attempt"]["status"] == (
        "completed"
    )
