"""An offline host answer wakes only the graph node that owns that receipt."""
import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import EscalationAnswerRequest
from backend.models.schema_parts.round_loop import DispatchRecord
from backend.models.schema_parts.review import ConclusionReadiness
from backend.models.schemas import AnalysisState, EscalationOption, EscalationRequest, RoundResult, RunBudget, TaskStatus
from backend.routes import interaction
from backend.services import restart_intent, session_store
from backend.services.run_budget_gate import build_run_budget_row
from backend.state import sessions
from backend.tests.test_round3_batch_serialization import _mid_batch_state, session_disk  # noqa: F401
from backend.workflow import gate_recovery, integration
from backend.workflow.agent_nodes.mid_batch import mid_batch_park_node
from backend.workflow.agent_nodes.run_budget_gate import run_budget_gate_node


def _fixture(kind):
    state, row, park = _mid_batch_state(f"host-answer-{kind}")
    state.lifecycle_generation = 1
    if kind == "mid_batch":
        row.question.options = [EscalationOption(label="Revise plan", action={
            "action": "request_plan_revision", "requested_change": "Review QC",
        })]
        state.round_loop.additional_execution_dispatches.append(DispatchRecord(
            dispatch_id=park.dispatch_id, round_number=1, budget_scope="round-1",
            stage=park.stage, plan_id=park.plan_id, plan_version=park.plan_version,
        ))
        park.question_digest = hashlib.sha256(row.question.model_dump_json().encode()).hexdigest()
    else:
        state.round_loop.pending_mid_batch_park_id = None
        state.round_loop.mid_batch_parks = []
        if kind == "run_budget":
            state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
            from backend.services.run_budget import budget_policy_digest
            issue = {"code": "wall_clock_budget_exhausted", "limit_kind": "wall_clock",
                     "policy_digest": budget_policy_digest(state.research_mandate, "wall_clock")}
            row = build_run_budget_row(state, issues=[issue], admission_identity=("main", 2), resume_target="initialize_round")
        else:
            readiness = ConclusionReadiness(scope="integration", checked_round=1, ready=False, fingerprint="unready")
            state.round_results.append(RoundResult(round_number=1, phase="integration", result_identity_key="result-1",
                                                  conclusion_readiness=readiness))
            row = EscalationRequest(
                gate="integration", gate_instance_id="integration-1", round_number=1,
                question={"text": "Conclude?", "options": [
                    {"label": "Stop integration", "action": {"action": "stop_integration"}},
                    {"label": "Finalize", "action": {"action": "finalize_with_limitations"}},
                ]},
                result_summary={"subcontext": kind, "result_identity": "result-1", "round_number": 1,
                                "lineage_id": "main", "fingerprint": "unready"},
            )
        row.result_summary.update(phase="ready", ready_question_revision=1)
        state.escalations = [row]
    return state, row


def _bind(monkeypatch, state):
    from backend.services import workflow_runner
    from backend.state import workflows as live_workflows

    monkeypatch.setitem(sessions, state.id, state)
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(side_effect=lambda **kw: sessions[state.id]))
    idle = SimpleNamespace(compiled_graph=None, session_id=state.id, signal_batch_review_answer=Mock(),
                           close=AsyncMock(return_value=True))
    # The startup slot is the process-wide registry, not a route-local view of
    # it; keep the idle object where the wake path actually looks, and leave
    # the actual reservation to the consumer test.
    monkeypatch.setitem(live_workflows, state.id, idle)
    monkeypatch.setattr(interaction, "workflows", live_workflows)
    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", AsyncMock(return_value=False))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "async_save_session", session_store.async_save_session)
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    reconnect = AsyncMock()
    monkeypatch.setattr(interaction, "notify_reconnect", reconnect)
    return idle, reconnect


async def _submit(state, row):
    option_index = len(row.question.options) - 1 if restart_intent.host_answer_kind(row) == "run_budget" else 0
    body = EscalationAnswerRequest(origin="user", option_index=option_index, expected_gate_instance_id=row.gate_instance_id,
                                   expected_question_revision=row.question_revision, hard_wait_confirmed=True)
    request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    return await interaction.answer_escalation(state.id, row.id, request, body)


@pytest.mark.parametrize("kind", ["mid_batch", "run_budget", "integration_conclusion_readiness"])
@pytest.mark.asyncio
async def test_cold_receipt_enters_exact_host_node(monkeypatch, session_disk, kind):
    state, row = _fixture(kind)
    prior = row.model_copy(deep=True, update={"id": "old-question", "status": "answered", "resolution_phase": "consumed"})
    prior.result_summary["applied"] = True
    state.escalations.insert(0, prior)
    idle, reconnect = _bind(monkeypatch, state)
    assert (await _submit(state, row)).success
    reconnect.assert_awaited_once_with(state.id)
    idle.signal_batch_review_answer.assert_not_called()
    path, writes = session_disk
    assert len(writes) == 1
    cold = AnalysisState.model_validate_json(path.read_bytes())
    row = cold.escalations[-1]
    intent = restart_intent.active_restart_intent(cold)
    assert intent.host_answer.escalation_id == row.id
    assert intent.host_answer.answer_digest == row.answer_digest
    assert intent.host_answer.question_revision == row.question_revision
    assert not restart_intent.handoff_result(cold, intent)
    assert restart_intent.connection_start_action(cold) == "resume"
    original_lineage = cold.restore_branch_id
    cold.restore_branch_id = "unrelated-branch"
    assert restart_intent.connection_start_action(cold) == "hold"
    cold.restore_branch_id = original_lineage
    monkeypatch.setitem(sessions, cold.id, cold)
    await _submit(cold, row)
    assert len(writes) == 1

    workflow = SimpleNamespace(_make_initial_workflow_state=lambda state, **kw: {"analysis_state": state},
                               _set_status=lambda state, value: setattr(state, "status", value),
                               _send_state_sync=AsyncMock(), session_id=cold.id)
    targets = []

    async def invoke(wf, current, seed, config, node, *, restart_intent_id):
        assert restart_intent_id == intent.id
        targets.append(node)
        if node == "mid_batch_park":
            await mid_batch_park_node(wf, seed)
        elif node == "run_budget_gate":
            await run_budget_gate_node(wf, seed)
        elif node == "integration_synthesis":
            result = current.round_results[-1]
            await integration._apply_integration_conclusion_action(
                wf, current, row, result, result.conclusion_readiness, "stop_integration",
            )
        return current

    monkeypatch.setattr(gate_recovery, "_resume_bound_graph_owner", invoke)
    await gate_recovery.resume_cold_restart_intent(workflow, cold, None, {})
    assert targets == [restart_intent.HOST_ANSWER_NODES[kind]]
    assert row.resolution_phase == "consumed"
    assert intent.consumed_at
    assert restart_intent.active_restart_intent(cold) is None
    await _submit(cold, row)
    assert len(writes) == 1


@pytest.mark.asyncio
async def test_refused_host_answer_does_not_restart(monkeypatch, session_disk):
    state, row = _fixture("mid_batch")
    _, notify = _bind(monkeypatch, state)
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=False))
    with pytest.raises(HTTPException) as error:
        await _submit(state, row)
    assert error.value.status_code == 503
    assert row.status == "open"
    assert state.restart_intent is None
    notify.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_unique_or_ambiguous_answer(monkeypatch, session_disk):
    state, row = _fixture("run_budget")
    _bind(monkeypatch, state)
    await _submit(state, row)
    from datetime import datetime, timezone
    from backend.models.schemas import RestartIntent
    state.restart_intent = RestartIntent(kind="cold_plan_review", consumed_at=datetime.now(timezone.utc))
    assert await restart_intent.recover_legacy_host_answers(state)
    assert state.restart_intent.host_answer.escalation_id == row.id
    state.restart_intent = None
    state.escalations.insert(0, row.model_copy(deep=True, update={"id": "older-budget-question"}))
    assert await restart_intent.recover_legacy_host_answers(state)
    assert state.restart_intent is None
    assert state.escalations[0].status == "withdrawn"
    assert row.status == "open"
    assert row.question_revision == 2
    assert row.hard_trigger == "recovery_requires_user"
    assert row.deadline_at is None and row.question.recommended is None
    assert row.result_summary["previous_host_answer"]["digest"]
    assert not await restart_intent.recover_legacy_host_answers(state)


@pytest.mark.asyncio
@pytest.mark.parametrize("already_closing", [False, True])
async def test_websocket_joins_one_host_answer_takeover(monkeypatch, session_disk, already_closing):
    import asyncio
    from starlette.websockets import WebSocketDisconnect
    from backend.routes import websockets
    from backend.services import workflow_runner
    from backend.state import _run_tasks, workflows, session_gate_consumer_state, session_has_live_gate_consumer

    state, row = _fixture("mid_batch")
    real_start = workflow_runner.start_workflow_if_needed
    prior, _ = _bind(monkeypatch, state)
    await _submit(state, row)
    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", real_start)
    release = asyncio.Event()

    async def close():
        await release.wait()
        prior._close_complete = True
        return True

    if already_closing:
        prior._close_complete = False
        prior._close_task = asyncio.create_task(close())
        assert session_gate_consumer_state(state.id) == "takeover_closing"
    else:
        async def discard(*, save_runtime):
            assert save_runtime is False
            return await close()
        prior.close.side_effect = discard
    driver = AsyncMock()
    monkeypatch.setattr(workflow_runner, "_headless_workflow_runner", driver)
    monkeypatch.setattr(websockets, "ws_authenticate_and_load", AsyncMock(return_value=(state.user_id, state)))
    monkeypatch.setattr(websockets, "resolve_config_for_user", AsyncMock(return_value=SimpleNamespace(max_rounds=5)))
    monkeypatch.setattr(websockets, "register_analysis_websocket", AsyncMock(return_value=object()))
    sends = AsyncMock()
    monkeypatch.setattr(websockets, "send_connection_json", sends)
    monkeypatch.setattr(websockets, "unregister_websocket", AsyncMock())
    monkeypatch.setattr(websockets, "_resend_wait_input_state_sync", AsyncMock())
    socket = AsyncMock()
    socket.receive_text.side_effect = WebSocketDisconnect
    try:
        await websockets.websocket_endpoint(socket, state.id)
        reserved = _run_tasks[state.id]
        await websockets.websocket_endpoint(socket, state.id)
        assert _run_tasks[state.id] is reserved and workflows[state.id] is prior
        assert not session_has_live_gate_consumer(state.id)
        messages = [str(call.args[1].get("content")) for call in sends.await_args_list]
        assert any("Analysis in progress" in message for message in messages)
        assert not any("retry cleanup" in message for message in messages)
        assert not await real_start(state.id, expected_state=state, host_answer_id=row.id)
        driver.assert_not_awaited()
    finally:
        release.set()
        if task := _run_tasks.get(state.id):
            await asyncio.wait_for(task, 3)
    if already_closing:
        prior.close.assert_not_awaited()
        assert not getattr(prior, "_restore_superseded", False)
    else:
        prior.close.assert_awaited_once_with(save_runtime=False)
    driver.assert_awaited_once()
    assert state.id not in workflows


@pytest.mark.asyncio
async def test_disk_load_upgrades_old_host_receipt_before_publication(monkeypatch, session_disk):
    state, row = _fixture("run_budget")
    _bind(monkeypatch, state)
    await _submit(state, row)
    state.restart_intent = None
    await session_store.async_save_session(state.id, state, force=True)
    sessions.pop(state.id)
    monkeypatch.setattr(session_store, "_recover_publication_transactions_on_load", AsyncMock(return_value=False))
    loaded = await session_store.ensure_session_loaded(state.id)
    assert loaded.restart_intent.host_answer.escalation_id == row.id
    assert restart_intent.connection_start_action(loaded) == "resume"
    path, writes = session_disk
    assert AnalysisState.model_validate_json(path.read_bytes()).restart_intent == loaded.restart_intent


@pytest.mark.asyncio
async def test_cold_text_retry_uses_original_interpreted_receipt(monkeypatch, session_disk):
    state, row = _fixture("mid_batch")
    _, reconnect = _bind(monkeypatch, state)
    text = "Please revise the plan"
    from backend.services.escalations import answer_digest
    await interaction._answer_mid_batch_locked(
        state.id, state, row, option_index=0,
        answer_extra={"text": text, "interpreted_by": "co_pi", "last_free_text_digest": answer_digest(text)},
    )
    response = await interaction.answer_escalation(
        state.id, row.id, SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)),
        EscalationAnswerRequest(origin="user", text=text, expected_question_revision=row.question_revision),
    )
    assert response.success
    assert len(session_disk[1]) == 1
    assert reconnect.await_count == 2


@pytest.mark.asyncio
async def test_api_only_cold_answer_starts_headless_consumer_after_durable_save(monkeypatch, session_disk):
    from backend.services import workflow_runner

    state, row = _fixture("run_budget")
    _bind(monkeypatch, state)
    monkeypatch.setattr(interaction, "workflows", {})

    async def reserve(session_id, *, expected_state, host_answer_id):
        assert expected_state is state and session_id == state.id
        path, _ = session_disk
        saved = AnalysisState.model_validate_json(path.read_bytes())
        intent = restart_intent.active_restart_intent(saved)
        assert intent.host_answer.escalation_id == row.id
        assert restart_intent.connection_start_action(saved) == "resume"
        # The reservation rechecks the exact receipt under its own lock.
        assert host_answer_id == row.id
        return True

    runner = AsyncMock(side_effect=reserve)
    monkeypatch.setattr(workflow_runner, "start_workflow_if_needed", runner)
    assert (await _submit(state, row)).success
    runner.assert_awaited_once()
