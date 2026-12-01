"""Exact §6.5 crash handoffs: pause serialization, repair evidence, budget."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from backend.models.api_requests import PlanReviewRequest
from backend.models.schema_parts.round_loop import PendingDispatchIntent
from backend.models.schemas import (
    AcceptedFoundationInventory, AnalysisPlan, AnalysisState, ResearchMandate,
    RunBudget, TaskStatus,
)
from backend.routes import interaction, lifecycle
from backend.services import session_store
from backend.services.execution_cycles import find_dispatch, record_dispatch
from backend.services.gate_decisions import (
    begin_gate_context, bind_gate_mandate, gate_context, gate_decision_id,
    mark_gate_context, mark_gate_protocol_ready, publish_gate_presentation,
    record_gate_decision,
)
from backend.services.restart_intent import (
    active_restart_intent, arm_restart_intent,
    reconcile_restart_intent_handoff, restart_intent_of,
)
from backend.services.run_budget_gate import (
    run_budget_row,
)
from backend.state import sessions, workflows
from backend.tests.test_phase1_cold_gate_recovery import _plan_state, _workflow
from backend.tests.test_t3_cold_restart import _clear_state  # noqa: F401
from backend.tests.test_round3_batch_serialization import session_disk  # noqa: F401
from backend.workflow.agent_nodes.bioinformatics_dispatch import (
    _bind_bioinformatics_dispatch_boundary,
)
from backend.workflow.state import WorkflowState


@pytest.fixture(autouse=True)
def _clear_registries():
    sessions.clear()
    workflows.clear()
    yield
    sessions.clear()
    workflows.clear()


def _reload(path):
    return AnalysisState.model_validate_json(path.read_bytes())


def _cold_plan_state(session_id: str = "t3-handoff", *, budget=None):
    state = _plan_state(budget=budget)
    state.id = session_id
    state.plan_format = "text"
    state.lifecycle_generation = 1
    state.accepted_foundation_inventories = [AcceptedFoundationInventory(
        inventory_id="foundation-v1-r1",
        round_number=1,
        plan_id="round1-plan",
        planning_stage="stage1",
        lineage_id="main",
        adata_checkpoint_id="checkpoint-r1",
        steps=[],
    )]
    context = gate_context(state, "plan_review")
    shown = publish_gate_presentation(
        state, "plan_review", wait_seconds=-1,
        plan_id=state.current_plan.id,
    )
    mark_gate_protocol_ready(
        state, "plan_review", ready=True,
        escalation_id=state.escalations[0].id,
        question_revision=state.escalations[0].question_revision,
        instance_id=context.get("instance_id"),
    )
    return state, {
        "gate_instance_id": shown["instance_id"],
        "presentation_revision": shown["presentation_revision"],
    }


async def _submit_cold_plan(
    monkeypatch, disk, action="approve", session_id="t3-handoff", *, budget=None,
):
    state, identity = _cold_plan_state(session_id, budget=budget)

    async def owner(*args, **kwargs):
        return state

    for route in (interaction, lifecycle):
        monkeypatch.setattr(route, "require_session_ownership", owner)
        monkeypatch.setattr(route, "workflows", {})
        monkeypatch.setattr(route, "_update_session_cache", AsyncMock())
        monkeypatch.setattr(
            route, "async_save_session", session_store.async_save_session,
        )
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())
    monkeypatch.setattr(interaction, "notify_reconnect", AsyncMock())
    request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    response = await interaction.submit_plan_review(
        state.id, request, PlanReviewRequest(
            action=action, origin="user", plan_id=state.current_plan.id,
            hard_wait_confirmed=True, client_request_id=f"cold-{action}",
            **identity,
        ),
    )
    assert response.success
    approved = _reload(disk)
    assert approved.current_plan.status == "approved"
    return approved


def _bind_lifecycle(monkeypatch, state):
    async def owner(*args, **kwargs):
        return sessions.get(state.id, state)

    monkeypatch.setattr(lifecycle, "require_session_ownership", owner)
    monkeypatch.setattr(lifecycle, "workflows", {})
    monkeypatch.setattr(lifecycle, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(
        lifecycle, "async_save_session", session_store.async_save_session,
    )
    from backend.routes.lifecycle_parts import run_resume
    monkeypatch.setattr(run_resume, "notify_reconnect", AsyncMock())


def _compiled(workflow, dispatch_node, saver=None, gate_probe=None, gate_node=None, budget_node=None):
    graph = StateGraph(WorkflowState)

    async def gate(gs):
        if gate_probe is not None:
            gate_probe.append(gs)
        return gs

    graph.add_node("restore_entry", workflow._restore_entry)
    graph.add_node("user_review_gate", gate_node or gate)
    graph.add_node("bioinformatics_analysis", dispatch_node)
    if budget_node:
        graph.add_node("run_budget_gate", budget_node)
        graph.add_edge("run_budget_gate", "bioinformatics_analysis")
    graph.set_entry_point("restore_entry")
    graph.add_conditional_edges(
        "restore_entry", workflow._route_from_restore_entry,
        {"hold": END, "route_user_review_gate": "user_review_gate",
         "route_bioinformatics_analysis": "bioinformatics_analysis",
         **({"route_run_budget_gate": "run_budget_gate"} if budget_node else {})},
    )
    graph.add_edge("user_review_gate", "bioinformatics_analysis")
    graph.add_edge("bioinformatics_analysis", END)
    return graph.compile(checkpointer=saver or MemorySaver())


def _dispatch_node(workflow, calls, *, persist=True, crash_after=False):
    async def dispatch(gs):
        from backend.workflow.gate_recovery import bind_cold_gate_state
        gs = bind_cold_gate_state(workflow, gs, "bioinformatics_analysis")
        actual = gs["analysis_state"]
        sessions[actual.id] = actual
        calls.append(actual)
        if persist:

            async def save():
                return await session_store.async_save_session(
                    actual.id, actual, force=True,
                )

            await _bind_bioinformatics_dispatch_boundary(
                workflow, gs, actual, actual.current_plan.stage, save,
            )
        if crash_after:
            raise RuntimeError("process exited after the dispatch commit")
        return gs

    return dispatch


async def _real_workflow(monkeypatch, state):
    workflow, _current = _workflow(monkeypatch, state)
    workflow.restore_entry_loader = None

    async def sync(current, change, *, persist=True, **kwargs):
        if persist:
            await session_store.async_save_session(
                current.id, current, force=True,
            )
        return True

    workflow._send_state_sync = sync
    return workflow


@pytest.mark.asyncio
async def test_t3_04_pause_after_cold_approval_holds_then_resume_dispatches_once(
    monkeypatch, session_disk,
):
    disk = session_disk[0]
    approved = await _submit_cold_plan(monkeypatch, disk)
    assert approved.status == TaskStatus.PAUSED
    assert active_restart_intent(approved) is not None

    sessions[approved.id] = approved
    _bind_lifecycle(monkeypatch, approved)
    request = SimpleNamespace(state=SimpleNamespace(user_id=approved.user_id))
    assert (await lifecycle.pause_analysis(approved.id, request)).success
    paused = _reload(disk)
    assert paused.status == TaskStatus.PAUSED
    assert restart_intent_of(paused).suspended
    assert restart_intent_of(paused).consumed_at is None

    calls, gate_entries = [], []
    workflow = await _real_workflow(monkeypatch, paused)
    sessions[paused.id] = paused
    workflow.compiled_graph = _compiled(
        workflow, _dispatch_node(workflow, calls), gate_probe=gate_entries,
    )
    first = await asyncio.wait_for(workflow.resume(paused.id, paused), 2)
    assert first.status == TaskStatus.PAUSED
    assert calls == [] and gate_entries == []
    assert paused.round_loop.additional_execution_dispatches == []

    response = await lifecycle.resume_analysis(approved.id, request, None)
    assert response.success and response.data["needs_reconnect"]
    resumed = _reload(disk)
    assert resumed.status == TaskStatus.PAUSED
    assert not restart_intent_of(resumed).suspended

    sessions[resumed.id] = resumed
    workflow2 = await _real_workflow(monkeypatch, resumed)
    workflow2.compiled_graph = _compiled(
        workflow2, _dispatch_node(workflow2, calls),
    )
    result = await asyncio.wait_for(workflow2.resume(resumed.id, resumed), 2)
    assert len(calls) == 1
    assert result.status == TaskStatus.RUNNING
    archived = _reload(disk)
    assert archived.status == TaskStatus.RUNNING
    intent = restart_intent_of(archived)
    assert intent.consumed_at and intent.consumed_by == intent.dispatch_intent_id
    records = [
        record for record in archived.round_loop.additional_execution_dispatches
        if record.dispatch_id == intent.dispatch_intent_id
    ]
    assert len(records) == 1


@pytest.mark.asyncio
async def test_t3_04b_late_automatic_resume_cannot_lift_a_user_pause(
    monkeypatch, session_disk,
):
    disk = session_disk[0]
    approved = await _submit_cold_plan(monkeypatch, disk)
    sessions[approved.id] = approved
    _bind_lifecycle(monkeypatch, approved)
    request = SimpleNamespace(state=SimpleNamespace(user_id=approved.user_id))
    assert (await lifecycle.pause_analysis(approved.id, request)).success
    paused = _reload(disk)
    before = disk.read_bytes()
    context = gate_context(paused, "plan_review")
    late = SimpleNamespace(
        gate="plan_review",
        gate_instance_id=context.get("instance_id"),
        presentation_revision=context.get("presentation_revision"),
        lineage_id="main",
        client_request_id="cold-approve",
    )
    with pytest.raises(HTTPException) as error:
        await lifecycle.resume_analysis(approved.id, request, late)
    assert error.value.status_code == 409
    assert error.value.detail == "paused_explicitly"
    assert disk.read_bytes() == before
    assert _reload(disk).status == TaskStatus.PAUSED


@pytest.mark.asyncio
async def test_t3_07b_reseed_before_first_commit_dispatches_exactly_once(
    monkeypatch, session_disk,
):
    disk = session_disk[0]
    approved = await _submit_cold_plan(monkeypatch, disk)
    saver = MemorySaver()
    sessions[approved.id] = approved
    first_calls = []
    workflow = await _real_workflow(monkeypatch, approved)
    workflow.compiled_graph = _compiled(
        workflow, _dispatch_node(workflow, first_calls, persist=False),
        saver=saver,
    )
    await asyncio.wait_for(workflow.resume(approved.id, approved), 2)
    seeded = _reload(disk)
    assert first_calls and seeded.round_loop.additional_execution_dispatches == []
    assert active_restart_intent(seeded) is not None

    sessions[seeded.id] = seeded
    calls = []
    restarted = await _real_workflow(monkeypatch, seeded)
    restarted.compiled_graph = _compiled(
        restarted, _dispatch_node(restarted, calls), saver=saver,
    )
    await asyncio.wait_for(restarted.resume(seeded.id, seeded), 2)
    archived = _reload(disk)
    assert len(calls) == 1
    assert len(archived.round_loop.additional_execution_dispatches) == 1
    assert restart_intent_of(archived).consumed_at is not None


@pytest.mark.asyncio
async def test_t3_07c_bound_dispatch_is_reused_after_a_crash(
    monkeypatch, session_disk,
):
    disk = session_disk[0]
    approved = await _submit_cold_plan(monkeypatch, disk)
    saver = MemorySaver()
    sessions[approved.id] = approved
    first_calls = []
    workflow = await _real_workflow(monkeypatch, approved)
    workflow.compiled_graph = _compiled(
        workflow, _dispatch_node(workflow, first_calls, crash_after=True),
        saver=saver,
    )
    with pytest.raises(RuntimeError, match="process exited"):
        await asyncio.wait_for(workflow.resume(approved.id, approved), 2)
    committed = _reload(disk)
    assert len(committed.round_loop.additional_execution_dispatches) == 1
    assert restart_intent_of(committed).consumed_at is not None
    dispatch_id = (
        committed.round_loop.additional_execution_dispatches[0].dispatch_id
    )

    sessions[committed.id] = committed
    calls = []
    restarted = await _real_workflow(monkeypatch, committed)
    restarted.compiled_graph = _compiled(
        restarted, _dispatch_node(restarted, calls), saver=saver,
    )
    await asyncio.wait_for(restarted.resume(committed.id, committed), 2)
    archived = _reload(disk)
    assert len(archived.round_loop.additional_execution_dispatches) == 1
    assert (
        archived.round_loop.additional_execution_dispatches[0].dispatch_id
        == dispatch_id
    )
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_t3_08_cold_skip_enters_the_live_successor(
    monkeypatch, session_disk,
):
    disk = session_disk[0]
    skipped = await _submit_cold_plan(monkeypatch, disk, action="skip")
    assert skipped.status == TaskStatus.PAUSED
    intent = active_restart_intent(skipped)
    assert intent is not None and intent.target_node == "bioinformatics_analysis"
    sessions[skipped.id] = skipped
    calls = []
    workflow = await _real_workflow(monkeypatch, skipped)
    workflow.compiled_graph = _compiled(
        workflow, _dispatch_node(workflow, calls),
    )
    await asyncio.wait_for(workflow.resume(skipped.id, skipped), 2)
    archived = _reload(disk)
    assert len(calls) == 1
    assert len(archived.round_loop.additional_execution_dispatches) == 1


def _legacy_state(session_id="t3-legacy", *, provable=True, with_dispatch=False):
    state = AnalysisState(
        id=session_id, user_id="owner", current_round=1,
        lifecycle_generation=1,
        status=TaskStatus.PAUSED, plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    state.current_plan = AnalysisPlan(
        id=f"plan-{session_id}", phase="exploration", stage="full",
        overview="legacy", body="# Legacy\n\nQC and cluster.",
        cohort_declaration_draft={"scope": "full"}, steps=[],
        status="approved" if provable else "user_reviewing",
    )
    state.restore_resume_kind = "graph_node"
    state.restore_resume_node = "bioinformatics_analysis"
    pending = PendingDispatchIntent(
        dispatch_id=f"dispatch-{session_id}",
        plan_id=state.current_plan.id,
        plan_version=state.current_plan.id,
        stage="full",
        budget_scope="r1:full",
        kind="initial",
        mandate_snapshot=state.research_mandate.model_copy(deep=True),
    )
    state.round_loop.pending_text_revision_dispatch = pending
    begin_gate_context(
        state, "plan_review", round_number=1, stage="full",
        plan_id=state.current_plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    context = gate_context(state, "plan_review")
    decision_id = gate_decision_id(state, "plan_review", "terminal")
    if provable:
        record_gate_decision(
            state, gate="plan_review", actor="user",
            action={"action": "approve"}, round_number=1, stage="full",
            decision_id=decision_id,
            gate_instance_id=context.get("instance_id"),
        )
        mark_gate_context(
            state, "plan_review", decision_id=decision_id, slot="terminal",
            terminal_recorded=True,
        )
    if with_dispatch:
        context["decision_ids"] = {}
        context["terminal_recorded"] = False
        record_dispatch(state, intent=pending)
    return state


@pytest.mark.asyncio
async def test_t3_09_legacy_cold_approval_holds_then_migrates_and_dispatches(
    monkeypatch, session_disk,
):
    disk = session_disk[0]
    state = _legacy_state(provable=True)
    await session_store.async_save_session(state.id, state, force=True)
    sessions[state.id] = state
    _bind_lifecycle(monkeypatch, state)
    request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    from backend.services.restart_intent import connection_start_action

    assert connection_start_action(state) == "hold"

    response = await lifecycle.resume_analysis(state.id, request, None)
    assert response.success and response.data["needs_reconnect"]
    resumed = _reload(disk)
    intent = active_restart_intent(resumed)
    assert intent is not None and intent.target_node == "bioinformatics_analysis"
    assert intent.dispatch_intent_id == f"dispatch-{state.id}"

    sessions[resumed.id] = resumed
    calls = []
    workflow = await _real_workflow(monkeypatch, resumed)
    workflow.compiled_graph = _compiled(
        workflow, _dispatch_node(workflow, calls),
    )
    await asyncio.wait_for(workflow.resume(resumed.id, resumed), 2)
    archived = _reload(disk)
    assert len(calls) == 1
    assert len(archived.round_loop.additional_execution_dispatches) == 1


@pytest.mark.asyncio
async def test_t3_09_legacy_handoff_result_is_adopted_without_a_second_dispatch(
    monkeypatch, session_disk,
):
    disk = session_disk[0]
    state = _legacy_state(provable=False, with_dispatch=True)
    await session_store.async_save_session(state.id, state, force=True)
    sessions[state.id] = state
    _bind_lifecycle(monkeypatch, state)
    request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    response = await lifecycle.resume_analysis(state.id, request, None)
    assert response.success and response.data["needs_reconnect"]
    archived = _reload(disk)
    assert len(archived.round_loop.additional_execution_dispatches) == 1
    intent = restart_intent_of(archived)
    assert intent is not None and intent.consumed_at is not None
    assert intent.consumed_by == f"dispatch-{state.id}"
    assert archived.status != TaskStatus.PAUSED


@pytest.mark.asyncio
async def test_t3_10_pause_at_dispatch_commit_waits_then_dispatches_once(
    monkeypatch, session_disk,
):
    disk = session_disk[0]
    approved = await _submit_cold_plan(monkeypatch, disk)
    sessions[approved.id] = approved
    _bind_lifecycle(monkeypatch, approved)
    request = SimpleNamespace(state=SimpleNamespace(user_id=approved.user_id))
    reached, release = asyncio.Event(), asyncio.Event()
    calls = []
    workflow = await _real_workflow(monkeypatch, approved)
    dispatch = _dispatch_node(workflow, calls)

    async def before_commit(graph_state):
        reached.set()
        await release.wait()
        return await dispatch(graph_state)

    workflow.compiled_graph = _compiled(workflow, before_commit)
    task = asyncio.create_task(workflow.resume(approved.id, approved))
    try:
        await asyncio.wait_for(reached.wait(), 2)
        assert (await lifecycle.pause_analysis(approved.id, request)).success
        paused = _reload(disk)
        assert paused.restart_intent.suspended
        release.set()
        await asyncio.sleep(0.06)
        assert not task.done()
        assert not _reload(disk).round_loop.additional_execution_dispatches
        checkpoint = await workflow.compiled_graph.aget_state(
            {"configurable": {"thread_id": approved.id}},
        )
        assert checkpoint.next == ("bioinformatics_analysis",)

        response = await lifecycle.resume_analysis(approved.id, request, None)
        assert response.success
        await asyncio.wait_for(task, 3)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    archived = _reload(disk)
    assert archived.status == TaskStatus.RUNNING
    assert len(archived.round_loop.additional_execution_dispatches) == 1
    assert restart_intent_of(archived).consumed_at is not None


@pytest.mark.asyncio
async def test_t3_11_budget_question_is_exact_and_dispatch_resumes_after_grant(
    monkeypatch, session_disk,
):
    disk = session_disk[0]
    from backend.services.escalations import host_question_ready
    from backend.workflow.agent_nodes.run_budget_gate import run_budget_gate_node
    from backend.workflow.gate_recovery import bind_cold_gate_state

    # The executor service is the sole costly dependency here. Use the real
    # budget row, extension, graph checkpoint, save callback and answer route.
    approved = await _submit_cold_plan(monkeypatch, disk, budget=RunBudget(max_wall_clock_minutes=1))
    approved.budget_usage.accumulated_active_seconds = 61
    sessions[approved.id] = approved
    saver = MemorySaver()
    first = await _real_workflow(monkeypatch, approved)
    first.compiled_graph = _compiled(first, _dispatch_node(first, [], crash_after=True), saver=saver)
    with pytest.raises(RuntimeError, match="process exited"):
        await asyncio.wait_for(first.resume(approved.id, approved), 3)
    archived = _reload(disk)
    pending = archived.round_loop.pending_text_revision_dispatch
    row = run_budget_row(archived)
    assert row is not None and row.result_summary["intent_dispatch_id"] == pending.dispatch_id
    assert archived.restart_intent.consumed_at and not archived.round_loop.additional_execution_dispatches
    sessions[archived.id] = archived
    workflow = await _real_workflow(monkeypatch, archived)
    workflow._batch_review_event = asyncio.Event()
    calls = []

    async def budget(gs):
        gs = bind_cold_gate_state(workflow, gs, "run_budget_gate")
        return await run_budget_gate_node(workflow, gs)

    workflow.compiled_graph = _compiled(workflow, _dispatch_node(workflow, calls), saver=saver, budget_node=budget)
    monkeypatch.setattr(interaction, "async_save_session", session_store.async_save_session)
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    task = asyncio.create_task(workflow.resume(archived.id, archived))
    try:
        for _ in range(500):
            saved = _reload(disk)
            reopened = run_budget_row(saved)
            if reopened and saved.status == TaskStatus.WAITING_INPUT and host_question_ready(row):
                break
            if task.done():
                await task
                pytest.fail("budget owner returned before the saved question was answered")
            await asyncio.sleep(0.005)
        assert reopened.id == row.id and host_question_ready(row)
        assert not saved.round_loop.additional_execution_dispatches
        assert (await workflow.compiled_graph.aget_state({"configurable": {"thread_id": archived.id}})).next == ("run_budget_gate",)
        response = await interaction._answer_run_budget_locked(archived.id, archived, row,
            action={"action": "extend_run_budget", "limit_kind": "wall_clock", "extra_wall_clock_minutes": 30})
        assert response.success
        await asyncio.wait_for(task, 3)
        final = _reload(disk)
        assert len(final.round_loop.budget_extensions) == 1
        assert len(final.round_loop.additional_execution_dispatches) == 1
        assert find_dispatch(final, pending.dispatch_id) is not None
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "old_end"), [("legacy", True), ("tiered", False)])
async def test_t3_09_unprovable_legacy_approval_opens_real_user_only_recovery(
    monkeypatch, session_disk, mode, old_end,
):
    disk = session_disk[0]
    state = _legacy_state("t3-recovery", provable=False)
    state.current_plan.status = "approved"
    state.research_mandate.autonomy = mode
    state.round_wait_seconds = 0
    old = gate_context(state, "plan_review")
    old["terminal_recorded"] = True
    old_instance = old["instance_id"]
    await session_store.async_save_session(state.id, state, force=True)
    sessions[state.id] = state
    _bind_lifecycle(monkeypatch, state)
    request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    assert (await lifecycle.resume_analysis(state.id, request, None)).success
    restored = _reload(disk)
    sessions[state.id] = restored
    assert restored.restart_intent.kind == "cold_plan_review"
    assert restored.quarantined_dispatch_intents
    saver = MemorySaver()
    config = {"configurable": {"thread_id": state.id}}
    calls = []

    async def start(current):
        workflow = await _real_workflow(monkeypatch, current)
        workflow.compiled_graph = _compiled(
            workflow, _dispatch_node(workflow, calls), saver=saver,
            gate_node=workflow._user_review_gate,
        )
        return workflow

    workflow = await start(restored)
    if old_end:
        await workflow.compiled_graph.aupdate_state(
            config, {"analysis_state": state}, as_node="bioinformatics_analysis",
        )
        assert not (await workflow.compiled_graph.aget_state(config)).next
    task = asyncio.create_task(workflow.resume(state.id, restored))
    try:
        for _ in range(500):
            archived = _reload(disk)
            shown = gate_context(archived, "plan_review")
            if (archived.status == TaskStatus.WAITING_PLAN_REVIEW
                    and shown.get("requires_explicit_user")
                    and (shown.get("presentation_revision") or archived.escalations)):
                break
            if task.done():
                await task
                pytest.fail("the recovery gate was left without an explicit answer")
            await asyncio.sleep(0.005)
        assert shown["instance_id"] != old_instance
        assert shown["requires_explicit_user"]
        assert shown["recovery_of"] == old_instance
        assert archived.restart_intent.consumed_at
        assert not calls and not archived.round_loop.additional_execution_dispatches
        workflow.pi_agent.review_bioinfo_plan.assert_not_awaited()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    # Reload after the first presentation has actually been published. A stale
    # browser tab cannot use the old identity, even if it knows the same plan.
    instance = shown["instance_id"]
    restored = _reload(disk)
    sessions[state.id] = restored
    workflow = await start(restored)
    task = asyncio.create_task(workflow.resume(state.id, restored))
    try:
        for _ in range(500):
            shown = gate_context(_reload(disk), "plan_review")
            if workflow._send_message.await_count or task.done():
                break
            await asyncio.sleep(0.005)
        assert shown["instance_id"] == instance
        if task.done():
            await task
            pytest.fail("restarting a recovery gate applied the old approval")
        monkeypatch.setattr(interaction, "async_save_session", session_store.async_save_session)
        monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())
        async def owner(*args, **kwargs):
            return sessions[state.id]
        monkeypatch.setattr(interaction, "require_session_ownership", owner)
        revision = int(shown.get("presentation_revision") or 1)
        def payload(identity):
            return PlanReviewRequest(
                action="approve", origin="user", plan_id=state.current_plan.id,
                gate_instance_id=identity, presentation_revision=revision,
                client_request_id="recovery-click-" + identity, hard_wait_confirmed=True,
            )
        with pytest.raises(HTTPException) as error:
            await interaction.submit_plan_review(state.id, request, payload(old_instance))
        assert error.value.status_code == 409
        response = await interaction.submit_plan_review(state.id, request, payload(instance))
        assert response.success
        await asyncio.wait_for(task, 3)
        final = _reload(disk)
        assert len(final.round_loop.additional_execution_dispatches) == 1
        assert final.round_loop.additional_execution_dispatches[0].dispatch_id != final.quarantined_dispatch_intents[0]["dispatch_id"]
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cold_answer_redrive_repairs_only_on_applied_evidence():
    state = AnalysisState(
        id="t3-redrive", user_id="owner", current_round=1,
        lifecycle_generation=1, plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    bind_gate_mandate(state, "direction")
    context = gate_context(state, "direction")
    decision_id = gate_decision_id(state, "direction", "user")
    record_gate_decision(
        state, gate="direction", actor="user",
        action={"action": "select", "selections": []},
        round_number=1, stage="exploration", decision_id=decision_id,
        gate_instance_id=context.get("instance_id"),
    )
    await arm_restart_intent(
        state, "cold_answer_redrive", target_node=None,
        gate="direction", instance_id=context.get("instance_id"),
        decision_id=decision_id, source="test",
    )
    # The HTTP decision row alone is not proof that the gate applied it.
    assert reconcile_restart_intent_handoff(state) is False
    assert restart_intent_of(state).consumed_at is None
    assert state.status == TaskStatus.PAUSED

    mark_gate_context(
        state, "direction", decision_id=decision_id, slot="user",
        terminal_recorded=True,
    )
    assert reconcile_restart_intent_handoff(state) is True
    assert restart_intent_of(state).consumed_at is not None
    assert state.status == TaskStatus.RUNNING


@pytest.mark.asyncio
async def test_cold_report_repairs_only_for_the_same_report_generation():
    state = AnalysisState(
        id="t3-report", user_id="owner", current_round=1,
        lifecycle_generation=1, plan_format="text",
        research_mandate=ResearchMandate(objective="x", autonomy="manual"),
    )
    await arm_restart_intent(
        state, "cold_report", decision_id="generation-1", source="test",
    )
    assert state.report_generation_id == "generation-1"
    assert state.status == TaskStatus.GENERATING_REPORT
    state.status = TaskStatus.COMPLETED
    state.report_generation_id = "generation-2"
    assert reconcile_restart_intent_handoff(state) is False
    state.report_generation_id = "generation-1"
    assert reconcile_restart_intent_handoff(state) is True
    assert restart_intent_of(state).consumed_by == "report:generation-1"
