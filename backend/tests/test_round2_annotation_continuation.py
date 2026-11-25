"""Exercise sibling tool ordering with the real executor and its on-disk checkpoint."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.agents import bioinformatics_agent as facade
from backend.agents.bioinformatics import executor_collaboration, executor_loop
from backend.agents.bioinformatics_agent import BioinformaticsAgent
from backend.constants import LlmFailureAction
from backend.models.schemas import AnalysisState, AnnotationConfirmationState, ClusterAnnotation
from backend.tests.test_bioinfo_context_scopes import _bare_agent
from backend.tests.test_r1_pause_wait_loop import _run_with_watchdog
from backend.utils.llm_client import LLMToolResponse, ToolCall
from backend.workflow.annotation_parts import callback


@pytest.mark.parametrize("boundary", ["pause", "restart", "write_failure", "cancel"])
def test_confirmed_annotation_precedes_its_sibling_tool(tmp_path, boundary):
    _run_with_watchdog(_run_reply, tmp_path, boundary)


def _run_reply(tmp_path, boundary):
    with pytest.MonkeyPatch.context() as monkeypatch:
        asyncio.run(_exercise_reply(monkeypatch, tmp_path, boundary))


async def _exercise_reply(monkeypatch, tmp_path, boundary):
    executor_loop.bind_facade(facade)
    executor_collaboration.bind_facade(facade)
    model = MagicMock(base_url="https://example.invalid")
    monkeypatch.setattr(BioinformaticsAgent, "llm_client", property(lambda _: model))
    monkeypatch.setattr(executor_collaboration, "_get_marker_db", lambda: SimpleNamespace(usable=lambda: False))
    source = {"var": "adata", "cluster_key": "leiden", "partition_digest": "partition-one"}
    confirmed = asyncio.Event()
    release_answer = asyncio.Event()
    consumed = []
    writes = []
    decisions = []
    retries = []
    labels = {}
    disk = tmp_path / "session.json"
    response = LLMToolResponse(
        content="Review labels and then inspect them", usage={}, model="test", raw_response=None,
        tool_calls=[
            ToolCall(id="annotation", name="annotate_clusters", arguments={"cluster_markers": {"0": ["marker"]}}),
            ToolCall(id="inspect", name="execute_code", arguments={"code": "read_curated_label()"}),
        ],
    )

    async def execute(code):
        if code == "read_curated_label()":
            consumed.append(labels.get("0"))
        else:
            assert "curated" in code and "cell_type" in code
            writes.append(code)
            if boundary == "write_failure" and len(writes) == 1:
                return SimpleNamespace(success=False, error="kernel write refused")
            labels["0"] = "curated"
        return SimpleNamespace(success=True, result="ok")

    async def inspect(runtime, call):
        await runtime.agent.sandbox.execute(call.arguments["code"])
        runtime.messages.append({"role": "tool", "tool_call_id": call.id, "content": "inspected"})
        return executor_loop.ToolAction.CONTINUE

    async def start(context):
        assert context.step_count == 0, "the saved reply must finish without requesting another model turn"
        context.step_count += 1
        return SimpleNamespace(exit=None, response=response)

    async def finish(context, effects):
        context.completed = True
        return executor_loop.LoopExit.CONTINUE

    monkeypatch.setattr(executor_loop, "handle_execute_code", inspect)
    monkeypatch.setattr(executor_loop, "start_turn", start)
    monkeypatch.setattr(executor_loop, "finish_turn", finish)
    monkeypatch.setattr(executor_loop, "finalize_run", AsyncMock(return_value={}))

    async def create_executor(state, restoring):
        agent = _bare_agent(monkeypatch, tmp_path)
        agent.sandbox.runtime_revision = 1
        agent.sandbox.execute = execute
        agent._pause_event = asyncio.Event()
        agent._pause_event.set()
        agent._pause_turn_lock = asyncio.Lock()
        agent.marker_db_intervention_callback = AsyncMock(return_value=LlmFailureAction.SKIP)
        agent.resolve_analysis_source_metadata = AsyncMock(side_effect=lambda *a, **kw: dict(source))

        async def retry(error):
            assert state.annotation_state.confirmed
            assert not consumed and not labels
            retries.append(str(error))
            return LlmFailureAction.RETRY

        async def review(*args, **kwargs):
            if not state.annotation_state or not state.annotation_state.confirmed:
                decisions.append("confirmed")
                state.annotation_state = AnnotationConfirmationState(
                    confirmed=True, annotation_source=dict(source),
                    cluster_annotations=[ClusterAnnotation(
                        cluster_id="0", cell_type="predicted", user_override="curated", user_confirmed=True,
                    )],
                )
                if boundary == "restart":
                    await agent.pending_tool_checkpoint.checkpoint_now(
                        "pre_annotation_confirmation", result_text=callback._ANNOTATION_RESUME_NOTE,
                    )
                    disk.write_text(state.model_dump_json())
                confirmed.set()
                await release_answer.wait()
            return await callback.begin_annotation(
                SimpleNamespace(_current_analysis_state=state, session_id=state.id), *args, **kwargs,
            )

        agent.annotate_clusters_callback = review
        agent.execution_intervention_callback = retry
        context = await executor_loop.prepare_loop_context(
            agent, state, "Use the curated labels", max_steps=1, resume_from_checkpoint=restoring,
        )
        return agent, context

    state = AnalysisState(id="test-session", user_id="owner")
    agent, context = await create_executor(state, False)
    task = asyncio.create_task(executor_loop.run_turn_loop(context))
    try:
        await asyncio.wait_for(confirmed.wait(), 2)
        if boundary in {"pause", "cancel"}:
            # Reproduce Pause or a child executor acquiring the turn before the
            # parent callback returns. Cancelling the parent must preserve it.
            async with asyncio.timeout(2):
                async with agent._pause_turn_lock:
                    agent._pause_event.clear()
                    release_answer.set()
                    await asyncio.sleep(0)
                    if boundary == "cancel":
                        task.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await task
                        probe = asyncio.create_task(agent._pause_turn_lock.acquire())
                        await asyncio.sleep(0)
                        try:
                            assert not probe.done() and agent._pause_turn_lock.locked()
                        finally:
                            probe.cancel()
                            await asyncio.gather(probe, return_exceptions=True)
                        assert agent.pending_tool_checkpoint is None
                        return
                    assert not writes and not consumed
            for _ in range(4):
                await asyncio.sleep(0.005)
                assert not task.done() and not writes and not consumed
            agent._pause_event.set()
        elif boundary == "restart":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            agent, context = await create_executor(AnalysisState.model_validate_json(disk.read_bytes()), True)
            assert not writes and not consumed
            task = asyncio.create_task(executor_loop.run_turn_loop(context))
        release_answer.set()
        await asyncio.wait_for(task, 3)
        assert decisions == ["confirmed"]
        assert consumed == ["curated"] and context.annotation_completed
        assert len(writes) == (2 if boundary == "write_failure" else 1)
        assert len(retries) == (1 if boundary == "write_failure" else 0)
        tools = [m for m in context.messages if m.get("role") == "tool"]
        assert [m["tool_call_id"] for m in tools] == ["annotation", "inspect"]
        assert "curated" in tools[0]["content"] and "inspected" in tools[1]["content"]
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
