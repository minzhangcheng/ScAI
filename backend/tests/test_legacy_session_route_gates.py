"""Regression tests for legacy-session gates at route and chat entry points.

Covers the B7 follow-ups (R-P2-30): the V1 headless start route and the
partial-report approval route must refuse a legacy session before anything is
persisted as RUNNING, and the chat-delegation branch must publish a
``chat_error`` terminal instead of running agents.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from fastapi import HTTPException

from backend.models.schemas import AnalysisState, TaskStatus
from backend.services.legacy_sessions import LEGACY_READ_ONLY_MESSAGE


def _legacy_state(**overrides) -> AnalysisState:
    values = {"user_id": "u", "scai_version": "0.69.1"}
    values.update(overrides)
    return AnalysisState(**values)


def _request() -> SimpleNamespace:
    return SimpleNamespace(state=SimpleNamespace(user_id="u"))


@pytest.mark.asyncio
async def test_v1_start_refuses_legacy_session_before_persisting_running(monkeypatch):
    from backend.routes import v1

    state = _legacy_state()
    started = []

    async def _ownership(**_kwargs):
        return state

    async def _forbidden_start(*_args, **_kwargs):
        started.append(True)
        raise AssertionError("legacy start must not reach the workflow runner")

    monkeypatch.setattr(v1, "require_session_ownership", _ownership)
    monkeypatch.setattr(
        "backend.services.workflow_runner.start_workflow_if_needed",
        _forbidden_start,
    )

    with pytest.raises(HTTPException) as excinfo:
        await v1.start_analysis("legacy-session", _request())

    assert excinfo.value.status_code == 409
    assert LEGACY_READ_ONLY_MESSAGE in str(excinfo.value.detail)
    assert started == []
    assert state.status == TaskStatus.PENDING


@pytest.mark.asyncio
async def test_partial_report_approval_refuses_legacy_session(monkeypatch):
    from backend.routes.reports_parts import publication

    state = _legacy_state()
    started = []

    async def _ownership(**_kwargs):
        return state

    async def _forbidden_start(*_args, **_kwargs):
        started.append(True)
        raise AssertionError(
            "legacy partial-report approval must not reach report generation"
        )

    monkeypatch.setattr(publication, "require_session_ownership", _ownership)
    monkeypatch.setattr(
        "backend.services.workflow_runner.start_report_generation",
        _forbidden_start,
    )

    with pytest.raises(HTTPException) as excinfo:
        await publication.approve_partial_report(
            "legacy-session", _request(), user_id="u"
        )

    assert excinfo.value.status_code == 409
    assert LEGACY_READ_ONLY_MESSAGE in str(excinfo.value.detail)
    assert started == []
    assert state.status == TaskStatus.PENDING


@pytest.mark.asyncio
async def test_chat_delegation_legacy_branch_sends_error_and_persists_terminal(
    monkeypatch,
):
    from backend.routes.chat_parts import delegation, delegation_flow

    state = _legacy_state(
        chat_messages=[
            {
                "role": "assistant",
                "content": "working",
                "delegation_active": True,
                "id": "msg-1",
                "reply_to": "user-1",
            }
        ]
    )
    persisted = []
    sent = []

    async def _persist(session_id, live_state):
        persisted.append((session_id, live_state))
        return True

    async def _send(session_id, msg_type, content):
        sent.append((session_id, msg_type, content))

    monkeypatch.setattr(delegation, "_persist_chat_terminal", _persist)
    monkeypatch.setattr(delegation, "_send_chat_ws", _send)

    outcome = await delegation._run_chat_delegation(
        "legacy-session", state, {"plan": "noop"}, "hello", [], [],
    )

    assert outcome is delegation_flow._DELEGATION_STOP
    assert len(persisted) == 1
    assert persisted[0][1] is state
    assert [item[1] for item in sent] == ["chat_error"]
    _, _, content = sent[0]
    assert content["error"] == LEGACY_READ_ONLY_MESSAGE
    terminal = state.chat_messages[-1]
    assert terminal["content"] == LEGACY_READ_ONLY_MESSAGE
    assert terminal["pending_figures"] is False
    assert terminal["id"] == "msg-1"
    assert terminal["reply_to"] == "user-1"
    assert "delegation_active" not in terminal
