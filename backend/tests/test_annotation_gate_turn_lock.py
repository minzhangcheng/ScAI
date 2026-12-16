"""Annotation confirmation waits must not hold the executor turn lock.

The executor holds ``_pause_turn_lock`` for the whole turn.  While
``handle_annotate_clusters`` awaits the human annotation callback, a
supplementary bioinformatics run (or a pause) on the same agent needs that
same non-reentrant lock.  Releasing it around the human wait keeps the gate
from deadlocking the workflow.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.agents import bioinformatics_agent as bio_facade
from backend.agents.bioinformatics import executor_collaboration, executor_loop
from backend.models.schemas import AnalysisState, AnalysisStep, CodeExecution, TaskStatus
from backend.workflow.core import SingleCellAnalysisWorkflow
from backend.agents.bioinformatics.executor_collaboration import ToolAction

CONFIRMED = {
    "status": "confirmed",
    "annotations": {"0": {"cell_type": "Hepatocyte", "confidence": "high"}},
    "tissue_summary": "liver",
}


def _tool_call():
    return SimpleNamespace(
        id="call-annotate",
        arguments={
            "cluster_markers": {"0": ["GeneA"]},
            "tissue": "liver",
            "organism": "human",
            "adata_var": "adata",
            "cluster_key": "leiden",
        },
    )


def _agent(*, callback, pause_event, turn_lock, run=None, state=None):
    agent = SimpleNamespace(
        _pause_event=pause_event,
        _pause_turn_lock=turn_lock,
        _pause_turn_active=False,
        _current_analysis_state=state,
        _sanitize_cluster_markers=lambda markers: markers,
        resolve_analysis_source_metadata=AsyncMock(
            return_value={
                "var": "adata",
                "cluster_key": "leiden",
                "partition_digest": "digest",
            }
        ),
        _notify=AsyncMock(),
        annotate_clusters_callback=callback,
        marker_db_intervention_callback=None,
        species_validation_callback=None,
        pending_tool_checkpoint=None,
        sandbox=None,
        analysis_context={},
    )
    if run is not None:
        agent.run_autonomous_analysis = run
    return agent


def _context(agent, state, *, run_role="outer", final_result=None):
    return SimpleNamespace(
        agent=agent,
        state=state,
        messages=[],
        analysis_log=[],
        step_count=0,
        max_steps=1,
        completed=False,
        agent_reasoning="annotate the clusters",
        planning_stage="full",
        resolved_adata_source_context={},
        save_checkpoint=MagicMock(),
        annotation_retry_required=False,
        annotation_retry_attempts=0,
        annotation_failure_reason="",
        annotation_completed=False,
        has_substantive_work=False,
        run_role=run_role,
        final_result=final_result or {},
    )


@pytest.fixture
def executor_hooks(monkeypatch):
    executor_collaboration.bind_facade(bio_facade)
    from backend.services import marker_priors

    monkeypatch.setattr(
        executor_collaboration,
        "_get_marker_db",
        lambda: SimpleNamespace(usable=lambda: True, reload=lambda: None),
    )
    monkeypatch.setattr(marker_priors, "top_up_missing_tables", lambda db: False)

    async def fake_start_turn(context):
        context.step_count += 1
        return SimpleNamespace(
            response=SimpleNamespace(content="turn"), exit=None
        )

    async def fake_process_response(context, response, agent_reasoning):
        if getattr(context, "run_role", "") == "nested":
            context.completed = True
            return object()
        context.final_action = await executor_collaboration.handle_annotate_clusters(
            context, _tool_call()
        )
        context.completed = True
        return object()

    async def fake_finish_turn(context, effects):
        return executor_loop.LoopExit.CONTINUE

    async def fake_finalize_run(context):
        return getattr(context, "final_result", {}) or {}

    monkeypatch.setattr(executor_loop, "start_turn", fake_start_turn)
    monkeypatch.setattr(executor_loop, "process_response", fake_process_response)
    monkeypatch.setattr(executor_loop, "finish_turn", fake_finish_turn)
    monkeypatch.setattr(executor_loop, "finalize_run", fake_finalize_run)


@pytest.mark.asyncio
async def test_supplementary_during_annotation_gate_does_not_deadlock(executor_hooks):
    state = AnalysisState(
        id="annotate-gate-lock", user_id="owner", status=TaskStatus.RUNNING
    )
    pause_event = asyncio.Event()
    pause_event.set()
    turn_lock = asyncio.Lock()
    nested_result = {
        "status": "completed",
        "findings": ["supplementary finding"],
        "code_history": [],
        "analysis_log": [],
    }
    seen = {}

    async def fake_run(analysis_state, instruction, **kwargs):
        nested = _context(
            agent, analysis_state, run_role="nested", final_result=nested_result
        )
        return await executor_loop.run_turn_loop(nested)

    agent = _agent(
        callback=None,
        pause_event=pause_event,
        turn_lock=turn_lock,
        run=fake_run,
        state=state,
    )

    async def callback(cluster_markers, tissue, organism, **kwargs):
        seen["nested"] = await agent.run_autonomous_analysis(
            state, "supplementary task", max_steps=1, run_kind="supplementary"
        )
        return dict(CONFIRMED)

    agent.annotate_clusters_callback = callback
    context = _context(agent, state)

    await asyncio.wait_for(executor_loop.run_turn_loop(context), 5)

    assert seen["nested"]["status"] == "completed"
    assert context.final_action is ToolAction.CONTINUE
    assert context.annotation_completed is True
    assert context.step_count == 1
    notify_payloads = [call.args[1] for call in agent._notify.await_args_list]
    assert any('"status": "confirmed"' in payload for payload in notify_payloads)


@pytest.mark.asyncio
async def test_pause_during_annotation_gate_acquires_turn_lock(executor_hooks):
    state = AnalysisState(
        id="annotate-gate-pause", user_id="owner", status=TaskStatus.RUNNING
    )
    pause_event = asyncio.Event()
    pause_event.set()
    turn_lock = asyncio.Lock()
    gate_entered = asyncio.Event()
    gate_release = asyncio.Event()

    async def callback(cluster_markers, tissue, organism, **kwargs):
        gate_entered.set()
        await gate_release.wait()
        return dict(CONFIRMED)

    agent = _agent(
        callback=callback,
        pause_event=pause_event,
        turn_lock=turn_lock,
        state=state,
    )
    context = _context(agent, state)

    workflow = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    workflow.session_id = state.id
    workflow._pause_event = pause_event
    workflow._continue_event = asyncio.Event()
    workflow._annotation_event = asyncio.Event()
    workflow._plan_review_event = asyncio.Event()
    workflow._species_event = asyncio.Event()
    workflow._species_user_response = None
    workflow.bioinformatics_agent = agent
    workflow.sandbox = SimpleNamespace(
        save_session=AsyncMock(return_value=True),
        sync_runtime_persistence_state=lambda s: {
            "status": "committed",
            "current_revision": 1,
            "saved_revision": 1,
        },
        notebook_state=SimpleNamespace(save=MagicMock()),
    )
    workflow.compiled_graph = SimpleNamespace(
        aget_state=AsyncMock(return_value=SimpleNamespace(values={}))
    )
    workflow.state_callback = None

    turn_task = asyncio.create_task(executor_loop.run_turn_loop(context))
    try:
        await asyncio.wait_for(gate_entered.wait(), 1)
        pause_result = await asyncio.wait_for(
            workflow.pause(state.id, analysis_state=state), 2
        )
        assert pause_result["success"] is True
        assert state.status is TaskStatus.PAUSED
    finally:
        gate_release.set()
    try:
        await asyncio.wait_for(turn_task, 2)
    finally:
        if not turn_task.done():
            turn_task.cancel()
    assert context.annotation_completed is True
    assert context.step_count == 1


@pytest.mark.asyncio
async def test_outer_annotation_turn_completes_after_nested_supplementary(
    executor_hooks, monkeypatch
):
    from backend.workflow.core_parts import supplementary

    state = AnalysisState(
        id="annotate-gate-supplementary",
        user_id="owner",
        current_round=1,
        status=TaskStatus.RUNNING,
    )
    pause_event = asyncio.Event()
    pause_event.set()
    turn_lock = asyncio.Lock()
    nested_result = {
        "status": "completed",
        "findings": ["supplementary finding"],
        "code_history": [CodeExecution(code="x")],
        "analysis_log": [
            AnalysisStep(step_number=1, step_type="execute_code", code="x")
        ],
        "settlement_attempt_execution_ids": [],
        "resolved_adata_source_context": {},
        "executor_settlement_scope_id": "supp-scope",
    }
    seen = {}

    async def fake_run(analysis_state, instruction, **kwargs):
        nested = _context(
            agent, analysis_state, run_role="nested", final_result=nested_result
        )
        return await executor_loop.run_turn_loop(nested)

    agent = _agent(
        callback=None,
        pause_event=pause_event,
        turn_lock=turn_lock,
        run=fake_run,
        state=state,
    )

    workflow = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    workflow.session_id = state.id
    workflow._pause_event = pause_event
    workflow._continue_event = asyncio.Event()
    workflow._annotation_event = asyncio.Event()
    workflow._plan_review_event = asyncio.Event()
    workflow._species_event = asyncio.Event()
    workflow._species_user_response = None
    workflow.bioinformatics_agent = agent
    workflow.state_callback = None
    workflow._send_message = AsyncMock()
    workflow._send_state_sync = AsyncMock()
    workflow._publish_plan_update = AsyncMock()
    workflow._wait_for_llm_intervention = AsyncMock()
    workflow._figure_review_callback = AsyncMock()
    workflow._current_graph_state = {
        "analysis_state": state,
        "bioinformatics_result": None,
        "literature_result": None,
    }
    workflow._build_and_save_detailed_segment = AsyncMock(
        return_value=SimpleNamespace(id="supp-segment", supplement_owner_key=None)
    )
    workflow.pi_agent = SimpleNamespace(
        plan_supplementary_analysis=AsyncMock(
            return_value={
                "bioinformatics_tasks": ["completed once"],
                "literature_topics": [],
            }
        ),
        plan_literature_search=AsyncMock(),
        review_literature_search=AsyncMock(),
    )
    workflow.literature_agent = None

    async def callback(cluster_markers, tissue, organism, **kwargs):
        seen["supplementary"] = await workflow._run_supplementary_analysis(
            state, "run supplementary", "annotation"
        )
        return dict(CONFIRMED)

    agent.annotate_clusters_callback = callback
    context = _context(agent, state)

    async def fake_save(*args, **kwargs):
        return None

    async def fake_capture(*args, before_state_save=None, **kwargs):
        outcome = SimpleNamespace(
            available=True, disclosure=None, error_summary=None, record=None
        )
        if before_state_save is not None:
            before_state_save(outcome)
        return outcome

    monkeypatch.setattr(
        "backend.services.session_store.async_save_session", fake_save
    )
    monkeypatch.setattr(
        "backend.workflow.adata_checkpoint_hooks.capture_and_persist_boundary",
        fake_capture,
    )

    await asyncio.wait_for(executor_loop.run_turn_loop(context), 5)

    assert any(
        step.step_type == "annotate_clusters" for step in context.analysis_log
    )
    assert workflow._current_graph_state["bioinformatics_result"]["findings"] == [
        "[Supplementary] supplementary finding"
    ]
    assert [c.code for c in state.code_history] == ["x"]
    assert any(step.code == "x" for step in state.analysis_log)
    assert context.step_count == 1
    assert context.annotation_completed is True
