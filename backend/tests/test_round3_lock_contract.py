"""Catch direct state callbacks that would re-enter the session writer lock."""
import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest


BACKEND = Path(__file__).resolve().parents[1]
CALLBACKS = {
    "state_callback", "_send_state_sync", "persist_review_state", "_commit_review_state",
}


def _callee(call):
    if isinstance(call, ast.Call):
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
    return None


def test_workflow_does_not_call_session_writer_under_session_lock():
    violations = []
    for root in ("workflow", "agents", "services"):
        for source in sorted((BACKEND / root).rglob("*.py")):
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            for block in ast.walk(tree):
                if not isinstance(block, ast.AsyncWith):
                    continue
                if not any(_callee(item.context_expr) == "get_session_lock" for item in block.items):
                    continue
                for statement in block.body:
                    for node in ast.walk(statement):
                        name = _callee(node)
                        if name in CALLBACKS:
                            violations.append(f"{source.relative_to(BACKEND)}:{node.lineno} {name}")
    assert not violations, "Calls can re-enter the session lock:\n" + "\n".join(violations)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", [
    "confirm_annotations", "choose_direction", "finalize_from_integration",
    "request_supplementary_analysis", "species_input",
])
async def test_gate_request_queues_behind_pause_receipt(monkeypatch, endpoint):
    from backend.routes import interaction
    from backend.state import get_receipt_lock

    sid = "round3-" + endpoint.replace("_", "-")
    entered = asyncio.Event()

    class ReachedSessionCheck(Exception):
        pass

    async def ownership(**kwargs):
        entered.set()
        raise ReachedSessionCheck

    monkeypatch.setattr(interaction, "require_session_ownership", ownership)
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    async with get_receipt_lock(sid):
        submission = asyncio.create_task(getattr(interaction, endpoint)(sid, request, None))
        await asyncio.sleep(0)
        ran_before_release = entered.is_set()
    with pytest.raises(ReachedSessionCheck):
        await asyncio.wait_for(submission, timeout=1)
    assert not ran_before_release, "gate entered its mutation path during Pause"


@pytest.mark.asyncio
async def test_round_wait_change_is_refused_during_pause_landing(monkeypatch):
    from fastapi import HTTPException
    from unittest.mock import AsyncMock
    from backend.routes import session_config

    sid = "round3-landing-config"
    state = SimpleNamespace(round_wait_seconds=42)
    monkeypatch.setitem(session_config.workflows, sid, SimpleNamespace(_pause_landing=True))
    monkeypatch.setattr(session_config, "require_session_ownership", AsyncMock(return_value=state))
    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    with pytest.raises(HTTPException) as blocked:
        await session_config.update_round_wait(sid, request, SimpleNamespace(round_wait_seconds=0))
    assert blocked.value.status_code == 409
    assert blocked.value.detail["code"] == "pause_in_progress"
    assert state.round_wait_seconds == 42


@pytest.mark.asyncio
async def test_lock_checker_detects_inversion_before_waiting_and_is_task_local():
    from backend.utils.lock_order import LockOrderViolation, workflow_lock

    session, tail = workflow_lock("session"), workflow_lock("tail")
    async with session:
        async with asyncio.timeout(1):
            with pytest.raises(LockOrderViolation, match="session.*session"):
                await session.acquire()
            with pytest.raises(LockOrderViolation, match="session.*tail"):
                await tail.acquire()
            # New tasks can acquire an independent lock while the creator waits.
            await asyncio.create_task(tail.acquire())
            tail.release()


@pytest.mark.asyncio
async def test_pause_can_reach_runtime_locks_on_the_real_route(monkeypatch):
    from backend.services.session_store import async_save_session
    from backend.tests.test_round2_pause_results import (
        _bind_pause_route, _pause_state, _request, _workflow,
    )
    from backend.utils.lock_order import workflow_lock

    state = _pause_state("round3-real-pause-lock-order")
    workflow = _workflow(state)
    workflow._pause_bioinformatics_tail_lock = workflow_lock("tail")
    workflow.bioinformatics_agent._pause_turn_lock = workflow_lock("turn")
    route = _bind_pause_route(monkeypatch, state, workflow, async_save_session)
    response = await route.pause_analysis(state.id, _request(state))
    assert response.success


@pytest.mark.asyncio
async def test_due_batch_answer_persists_through_the_websocket_writer(monkeypatch):
    from backend.routes import websockets
    from backend.routes.websocket_parts import analysis_connection
    from backend.services.session_store import load_session_from_disk
    from backend.state import get_session_lock, sessions, workflows
    from backend.tests.test_r1_batch_pause_timer import _pending, _row, _workflow
    from backend.workflow.agent_nodes.text_plan_batch import _wait_for_batch_answer

    state, row = _row()
    state.escalations.append(row)
    owner = _workflow(paused_landing=False)
    monkeypatch.setitem(sessions, state.id, state)
    monkeypatch.setitem(workflows, state.id, owner)
    analysis_connection.bind_facade(websockets)
    owner.state_callback = analysis_connection.make_workflow_state_callback(
        state.id, lambda: owner, get_session_lock(state.id),
    )
    async with asyncio.timeout(2):
        await _wait_for_batch_answer(owner, state, row, _pending())
    restored = load_session_from_disk(state.id)
    assert restored.escalations[0].status == "timed_out"
    assert not get_session_lock(state.id).locked()
