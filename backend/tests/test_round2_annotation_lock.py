"""A supplementary executor must be able to run inside an annotation callback."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.agents import bioinformatics_agent as facade
from backend.agents.bioinformatics import executor_collaboration, executor_loop
from backend.agents.bioinformatics_agent import BioinformaticsAgent
from backend.constants import LlmFailureAction
from backend.models.schemas import AnalysisState, TaskStatus
from backend.tests.test_bioinfo_context_scopes import _bare_agent
from backend.tests.test_r1_pause_wait_loop import _landing_workflow, _run_with_watchdog
from backend.utils.llm_client import LLMToolResponse, ToolCall


@pytest.mark.parametrize("action", ["supplementary", "pause"])
def test_annotation_wait_releases_the_parent_turn(tmp_path, action):
    _run_with_watchdog(_nested_analysis_child, tmp_path, action)


def _nested_analysis_child(tmp_path, action):
    with pytest.MonkeyPatch.context() as mp:
        asyncio.run(_exercise_nested_analysis(mp, tmp_path, action))


async def _exercise_nested_analysis(monkeypatch, tmp_path, action):
    agent = _bare_agent(monkeypatch, tmp_path)
    state = AnalysisState(user_id="owner")
    agent.session_id = state.id
    client = MagicMock(base_url="https://example.invalid")
    monkeypatch.setattr(BioinformaticsAgent, "llm_client", property(lambda self: client))
    executor_loop.bind_facade(facade)
    executor_collaboration.bind_facade(facade)
    agent._pause_turn_lock = asyncio.Lock()
    agent._pause_event = asyncio.Event()
    agent._pause_event.set()
    parent = await executor_loop.prepare_loop_context(
        agent, state, "Review the annotations", max_steps=1, resume_from_checkpoint=False,
    )
    child = SimpleNamespace(
        agent=agent, analysis_state=state, completed=False, step_count=0, max_steps=1,
    )
    agent._current_analysis_state = state
    source = {"var": "adata", "cluster_key": "leiden", "object_name": "adata",
              "partition_digest": "partition-a"}
    agent.resolve_analysis_source_metadata = AsyncMock(side_effect=lambda *a, **k: dict(source))
    agent.sandbox.execute = AsyncMock(return_value=SimpleNamespace(success=True, result="ok"))
    marker_db = SimpleNamespace(usable=lambda: False)
    monkeypatch.setattr(executor_collaboration, "_get_marker_db", lambda: marker_db)
    agent.marker_db_intervention_callback = AsyncMock(return_value=LlmFailureAction.SKIP)
    response = LLMToolResponse(content="Inspect cluster labels", model="test", usage={},
        raw_response=None, tool_calls=[ToolCall(id="annotate", name="annotate_clusters",
        arguments={"cluster_markers": {"0": ["MarkerA"]}, "tissue": "test"})])
    observed = []

    async def start_turn(context):
        if context is child:
            assert agent._pause_turn_lock.locked()
            await agent.sandbox.execute("inspect_supplementary_result()")
            observed.append("child finished")
            return SimpleNamespace(exit=executor_loop.LoopExit.TERMINAL)
        return SimpleNamespace(exit=None, response=response)

    async def annotation(*args, **kwargs):
        observed.append("callback entered")
        await executor_loop.run_turn_loop(child)
        observed.append("callback returned")
        return {"annotations": {"0": {"cell_type": "curated label"}}}

    async def finish_turn(context, effects):
        context.completed = True
        return executor_loop.LoopExit.CONTINUE

    entered = asyncio.Event()
    if action == "pause":
        from backend.routes import lifecycle
        from backend.routes.lifecycle_parts import run_resume
        from backend.services.gate_decisions import gate_context, publish_gate_presentation
        from backend.workflow.gate_protocol import wait_for_gate_presentation_or_pause

        run_resume.bind_facade(lifecycle)
        from backend.models.schemas import AnnotationConfirmationState
        state.annotation_state = AnnotationConfirmationState(annotation_source=source, validation_status="completed")
        state.status = TaskStatus.WAITING_ANNOTATION
        state.plan_format = "text"
        wf = _landing_workflow(state)
        wf.bioinformatics_agent = agent
        wf._send_state_sync = AsyncMock()
        agent._pause_event = wf._pause_event
        path = tmp_path / "session.json"

        async def save(session_id, current, *, force=False):
            path.write_text(current.model_dump_json())
            return True

        monkeypatch.setattr(run_resume, "bindings", SimpleNamespace(
            validate_session_id=lambda _: None, workflows={state.id: wf},
            require_session_ownership=AsyncMock(return_value=state),
            _update_session_cache=AsyncMock(), async_save_session=save,
            assert_recovery_clear=lambda *args, **kwargs: None,
        ))
        monkeypatch.setattr(run_resume, "is_live_runtime_continuation_safe", lambda *_: True)

        async def annotation(*args, **kwargs):
            publish_gate_presentation(state, "annotation", wait_seconds=60)
            entered.set()
            outcome = await wait_for_gate_presentation_or_pause(wf, wf._annotation_event, state, "annotation")
            assert outcome == "signaled"
            return {"annotations": {"0": {"cell_type": "curated label"}}}

    agent.annotate_clusters_callback = annotation
    monkeypatch.setattr(executor_loop, "start_turn", start_turn)
    monkeypatch.setattr(executor_loop, "finish_turn", finish_turn)
    monkeypatch.setattr(executor_loop, "finalize_run", AsyncMock(return_value={}))
    task = asyncio.create_task(executor_loop.run_turn_loop(parent))
    if action == "pause":
        await asyncio.wait_for(entered.wait(), timeout=2)
        request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
        pause = asyncio.create_task(run_resume.pause_analysis(state.id, request))
        ticks = 0
        while not pause.done() and ticks < 5:
            await asyncio.sleep(0.01)
            ticks += 1
        try:
            assert (await asyncio.wait_for(pause, timeout=1)).success
            saved = AnalysisState.model_validate_json(path.read_bytes())
            assert saved.status == TaskStatus.PAUSED
            clock = gate_context(saved, "annotation")
            assert clock["deadline_at"] is None
            assert 0 < clock["paused_remaining_seconds"] <= 60
            assert not task.done()
            result = await run_resume._resume_analysis_locked(state.id, state.user_id)
            assert result.success
            wf._annotation_event.set()
            await asyncio.wait_for(task, 2)
            assert parent.annotation_completed
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        return

    ticks = 0
    while not task.done() and ticks < 10:
        await asyncio.sleep(0.01)
        ticks += 1
    try:
        await asyncio.wait_for(task, timeout=1)
    except asyncio.TimeoutError:
        assert ticks == 10
        pytest.fail(f"supplementary execution blocked under the parent lock: {observed}")
    assert observed == ["callback entered", "child finished", "callback returned"]
    assert parent.annotation_completed


def test_nested_turn_can_drain_while_pause_waits_for_the_tail_lock(tmp_path):
    _run_with_watchdog(_drain_tail_child, tmp_path)


def _drain_tail_child(tmp_path):
    async def run():
        state = AnalysisState(user_id="owner")
        gate = asyncio.Event()
        agent = SimpleNamespace(_pause_event=gate, _pause_turn_lock=asyncio.Lock(),
                                _pause_gate_deferred=True)
        context = SimpleNamespace(agent=agent, analysis_state=state, completed=False,
                                  step_count=0, max_steps=1)
        started = asyncio.Event()

        async def finish_in_flight_turn(_context):
            await asyncio.sleep(0.01)
            started.set()
            return SimpleNamespace(exit=executor_loop.LoopExit.TERMINAL)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(executor_loop, "start_turn", finish_in_flight_turn)
            patch.setattr(executor_loop, "finalize_run", AsyncMock(return_value={}))
            tail = asyncio.Lock()
            async with tail:
                await asyncio.wait_for(executor_loop.run_turn_loop(context), 1)
            assert started.is_set()
            assert not agent._pause_turn_lock.locked() and not tail.locked()

    asyncio.run(run())


@pytest.mark.asyncio
async def test_pause_between_supplementary_turns_settles_the_request_once(monkeypatch):
    from backend.tests.test_supplementary_request_persistence import (
        _capture_and_settle, _queued_state, _supplementary_workflow,
    )
    executor_loop.bind_facade(facade)
    state = _queued_state()
    state.status = TaskStatus.WAITING_ANNOTATION
    charge = state.round_loop.supplementary_charges[0]
    charge.mandate_snapshot = state.research_mandate.model_copy(deep=True)
    job = _supplementary_workflow(state, {"bioinformatics_tasks": ["inspect once"]}, AsyncMock())
    workflow = _landing_workflow(state)
    workflow.bioinformatics_agent = job.bioinformatics_agent
    agent = job.bioinformatics_agent
    agent._pause_event = workflow._pause_event
    agent._pause_turn_lock = asyncio.Lock()
    agent._notify = AsyncMock()
    active = asyncio.Event()
    release = asyncio.Event()
    turns = []
    capture = AsyncMock(side_effect=_capture_and_settle)

    async def turn(context):
        assert agent._pause_turn_lock.locked()
        context.step_count += 1
        turns.append(context.step_count)
        if context.step_count == 1:
            active.set()
            await release.wait()
            return SimpleNamespace(exit=None, response=None)
        return SimpleNamespace(exit=executor_loop.LoopExit.TERMINAL)

    async def execute(*args, **kwargs):
        return await executor_loop.run_turn_loop(SimpleNamespace(
            agent=agent, analysis_state=state, completed=False, step_count=0, max_steps=2,
        ))

    agent.run_autonomous_analysis.side_effect = execute
    monkeypatch.setattr(executor_loop, "start_turn", turn)
    monkeypatch.setattr(executor_loop, "finalize_run", AsyncMock(return_value={"status": "completed"}))
    monkeypatch.setattr("backend.services.session_store.async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr("backend.workflow.adata_checkpoint_hooks.capture_and_persist_boundary", capture)
    work = asyncio.create_task(job._run_supplementary_analysis(state, "supp-request", "annotation"))
    try:
        async with asyncio.timeout(3):
            await active.wait()
            pause = asyncio.create_task(workflow.pause(state.id, analysis_state=state))
            while agent._pause_event.is_set():
                await asyncio.sleep(0)
            assert not pause.done() and turns == [1]
            release.set()
            assert (await pause)["success"]
            await asyncio.sleep(0.01)
            assert turns == [1] and not work.done() and not capture.await_count
            state.status = TaskStatus.WAITING_ANNOTATION
            workflow.signal_resume()
            await work
        assert turns == [1, 2]
        capture.assert_awaited_once()
        assert state.sandbox_state["supplementary_requests_v1"]["supp-request"]["status"] == "settled"
    finally:
        if not work.done():
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
