"""Focused T5 §8.1-§8.3 regressions.

These tests exercise the production seams named by PLAN.md:
* the real ``load_session`` route body (live/resume_required),
* the WebSocket state-sync front doors (required ``live`` argument),
* the real read-only prepare path for a pending answer,
* the gate-receipt replay contract before row/status/presentation guards,
* the real ``/escalations/{id}/answer`` endpoint replaying a cold applied
  receipt after a successor presentation, a conflicting body and a legacy id,
* the version snapshot helper that prevents an older status being paired
  with a later state_version.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from backend.models.schemas import TaskStatus
from backend.services.escalations import answer_digest
from backend.services.gate_receipts import (
    ANSWER_APPLIED,
    REPLAY,
    answer_receipts,
    mark_answer_applied,
    record_pending_answer,
)


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# §8.1: explicit live at the load front door
# ---------------------------------------------------------------------------


def test_load_session_passes_live_and_cold_receipt(monkeypatch):
    import backend.routes.sessions as sessions_route

    captured = {}

    class FakeState:
        def to_api_dict(self, **kwargs):
            captured.update(kwargs)
            return {
                "gate_protocol": {
                    "answer_state": "answer_received",
                    "resume_required": True,
                }
            }

    async def fake_owner(**_kwargs):
        return FakeState()

    monkeypatch.setattr(
        sessions_route, "require_session_read_ownership", fake_owner,
    )
    monkeypatch.setattr(
        sessions_route,
        "session_has_live_gate_consumer",
        lambda session_id: False,
    )

    request = SimpleNamespace(
        state=SimpleNamespace(user_id="user-1"),
    )
    body = _run(sessions_route.load_session("session-1", request))

    assert captured["include_messages"] is False
    assert captured["live"] is False
    assert body["gate_protocol"]["resume_required"] is True


def test_load_session_reports_live_consumer(monkeypatch):
    import backend.routes.sessions as sessions_route

    captured = {}
    seen = []

    class FakeState:
        def to_api_dict(self, **kwargs):
            captured.update(kwargs)
            return {}

    async def fake_owner(**_kwargs):
        return FakeState()

    monkeypatch.setattr(
        sessions_route, "require_session_read_ownership", fake_owner,
    )

    def fake_has_live(session_id):
        seen.append(session_id)
        return True

    monkeypatch.setattr(
        sessions_route, "session_has_live_gate_consumer", fake_has_live,
    )

    request = SimpleNamespace(state=SimpleNamespace(user_id="user-1"))
    _run(sessions_route.load_session("session-live", request))

    assert seen == ["session-live"]
    assert captured["live"] is True


# ---------------------------------------------------------------------------
# §8.1: WebSocket resend front doors require an explicit live value
# ---------------------------------------------------------------------------


class _FakeWebSocket:
    def __init__(self):
        self.sent = []

    async def send_json(self, payload):
        self.sent.append(payload)


class _FakeState:
    status = SimpleNamespace(value="waiting_input")
    current_round = 2
    analysis_phase = SimpleNamespace(value="exploration")
    state_version = 12
    wait_input_reason = "llm_failure"
    llm_failure_info = {"agent": "pi"}
    agent_disabled_info = None
    species_input_info = None
    escalations = []
    gate_decision_records = []

    def __init__(self):
        self.live_values = []

    def public_gate_protocol(self, *, live=None):
        self.live_values.append(live)
        return {
            "gate": "round_acceptance",
            "answer_state": "answer_received",
            "resume_required": not live,
        }

    def get_unresolved_errors(self):
        return []


def test_resend_wait_input_state_sync_propagates_live_boolean():
    from backend.routes import websockets as state_sync

    state = _FakeState()
    socket = _FakeWebSocket()
    _run(state_sync._resend_wait_input_state_sync(
        socket, state, "session-1", live=False,
    ))

    assert state.live_values == [False]
    assert socket.sent[-1]["content"]["gate_protocol"]["resume_required"] is True


def test_restore_state_sync_propagates_live_boolean():
    from backend.routes import websockets as state_sync

    state = _FakeState()
    state.restore_resume_kind = "graph_node"
    state.restore_resume_node = "wait_for_user_input"
    state.restore_resume_gate = None
    state.restore_branch_id = "main"
    socket = _FakeWebSocket()
    _run(state_sync._send_restore_state_sync(
        socket, state, "session-1", live=True,
    ))

    assert state.live_values == [True]
    assert socket.sent[-1]["content"]["gate_protocol"]["resume_required"] is False


# ---------------------------------------------------------------------------
# §8.1.3: prepare must be read-only while an answer is pending
# ---------------------------------------------------------------------------


def test_prepare_is_read_only_for_pending_answer(monkeypatch):
    import backend.routes.interaction as interaction

    state = SimpleNamespace(
        id="session-1",
        status=TaskStatus.WAITING_INPUT,
        state_version=12,
        pending_gate_context={},
    )

    async def fake_owner(**_kwargs):
        return state

    class _Lock:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *_exc):
            return False

    monkeypatch.setattr(
        interaction, "require_session_ownership", fake_owner,
    )
    monkeypatch.setattr(interaction, "get_session_lock", lambda _sid: _Lock())
    monkeypatch.setattr(
        interaction, "_prepare_gate_for_state", lambda _state: "round_acceptance",
    )
    monkeypatch.setattr(
        interaction, "workflow_consumer_is_active", lambda _workflow: False,
    )
    monkeypatch.setattr(
        interaction, "pending_gate", lambda _state: "round_acceptance",
    )
    monkeypatch.setattr(
        interaction,
        "pending_gate_answer",
        lambda _state, _gate: {"client_request_id": "req-1"},
    )
    monkeypatch.setattr(
        interaction,
        "_native_prepare_data",
        lambda *_args, **_kwargs: {"resume_required": True},
    )

    def forbidden_writable(_state):
        raise AssertionError("pending prepare must not require write access")

    monkeypatch.setattr(interaction, "_ensure_writable", forbidden_writable)

    request = SimpleNamespace(state=SimpleNamespace(user_id="user-1"))
    response = _run(interaction._prepare_gate_presentation_locked(
        "session-1", request,
    ))

    assert response.success is True
    assert response.data["resume_required"] is True
    assert response.data["answer_state"] == "answer_received"


# ---------------------------------------------------------------------------
# §8.2: structured replay before row/status/presentation guards
# ---------------------------------------------------------------------------


def _receipt_state():
    return SimpleNamespace(
        id="session-1",
        restore_branch_id=None,
        pending_gate_context={
            "direction": {
                "instance_id": "instance-old",
                "gate": "direction",
                "presentation_revision": 3,
                "round_number": 1,
                "stage": "exploration",
                "plan_id": None,
            },
        },
    )


def _row():
    return SimpleNamespace(
        id="row-1",
        gate="direction",
        gate_instance_id="instance-old",
        question=SimpleNamespace(options=[]),
    )


def _body(client_request_id, action, *, instance="instance-old", revision=3):
    return SimpleNamespace(
        action=action,
        option_index=None,
        origin="user",
        hard_wait_confirmed=False,
        expected_gate_instance_id=instance,
        presentation_revision=revision,
        client_request_id=client_request_id,
    )


def _seed_applied_receipt(state, row, action, client_request_id):
    answer = record_pending_answer(
        state,
        row.gate,
        instance_id=row.gate_instance_id,
        presentation_revision=3,
        digest=answer_digest(action),
        action=action,
        client_request_id=client_request_id,
        extra={"escalation_id": row.id},
    )
    mark_answer_applied(
        state,
        row.gate,
        answer,
        decision_id="decision-1",
        result={"escalation_id": row.id, "decision_id": "decision-1"},
    )


def _publish_successor(state):
    state.pending_gate_context["direction"] = {
        "instance_id": "instance-new",
        "gate": "direction",
        "presentation_revision": 4,
        "round_number": 1,
        "stage": "exploration",
        "plan_id": None,
    }


def test_structured_retry_by_request_id_survives_successor_presentation():
    from backend.routes.interaction import _lookup_structured_replay

    state = _receipt_state()
    row = _row()
    action = {"action": "select", "selections": [{"direction": "A"}]}
    _seed_applied_receipt(state, row, action, "req-1")
    _publish_successor(state)

    lookup = _lookup_structured_replay(
        state, row, _body("req-1", action),
    )

    assert lookup is not None
    assert lookup.action == REPLAY
    assert lookup.receipt["state"] == ANSWER_APPLIED


def test_structured_retry_same_request_id_different_content_conflicts():
    from backend.routes.interaction import _lookup_structured_replay

    state = _receipt_state()
    row = _row()
    action = {"action": "select", "selections": [{"direction": "A"}]}
    _seed_applied_receipt(state, row, action, "req-1")
    _publish_successor(state)

    lookup = _lookup_structured_replay(
        state, row,
        _body("req-1", {"action": "select", "selections": [{"direction": "B"}]}),
    )

    assert lookup is not None
    assert lookup.action != REPLAY
    assert lookup.code == "client_request_id_conflict"


def test_legacy_no_id_replay_is_current_presentation_only():
    from backend.routes.interaction import _lookup_structured_replay

    state = _receipt_state()
    row = _row()
    action = {"action": "select", "selections": [{"direction": "A"}]}
    _seed_applied_receipt(state, row, action, None)

    current = _lookup_structured_replay(state, row, _body(None, action))
    assert current is not None and current.action == REPLAY

    _publish_successor(state)
    stale = _lookup_structured_replay(state, row, _body(None, action))
    assert stale is not None
    assert stale.action != REPLAY
    assert stale.code == "stale_presentation"


def test_cold_structured_application_writes_applied_receipt():
    from backend.routes.interaction import _record_structured_applied_receipt

    state = _receipt_state()
    row = _row()
    action = {"action": "select", "selections": [{"direction": "A"}]}
    _record_structured_applied_receipt(
        state,
        "direction",
        row,
        action,
        actor="user",
        client_request_id="req-cold",
        origin="user",
        hard_wait_confirmed=False,
        summary={
            "decision_id": "decision-cold",
            "applied": True,
            "nonterminal": False,
        },
        context=state.pending_gate_context["direction"],
    )

    receipts = answer_receipts(state, "direction")
    assert len(receipts) == 1
    assert receipts[0]["state"] == ANSWER_APPLIED
    assert receipts[0]["client_request_id"] == "req-cold"
    assert receipts[0]["result"]["decision_id"] == "decision-cold"
    assert receipts[0]["result"]["escalation_id"] == "row-1"


# ---------------------------------------------------------------------------
# §8.3: response status and version are captured together
# ---------------------------------------------------------------------------


def test_versioned_response_keeps_captured_status_and_version():
    from backend.routes.lifecycle_parts.run_resume import _versioned

    state = SimpleNamespace(state_version=12, status=SimpleNamespace(value="paused"))
    payload = _versioned({"needs_reconnect": False}, state)
    assert payload["state_version"] == 12

    # A workflow may advance the canonical object while a signal is being
    # delivered.  The response must still report the status/version captured
    # at the commit boundary, never pair the old status with a later version.
    later = _versioned(
        {"needs_reconnect": False},
        state,
        status="paused",
        version=12,
    )
    state.state_version = 99
    state.status = SimpleNamespace(value="running")
    assert later["status"] == "paused"
    assert later["state_version"] == 12


# ---------------------------------------------------------------------------
# §8.2: the real answer endpoint replays a cold applied click
# ---------------------------------------------------------------------------


class _Lock:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *_exc):
        return False


def _endpoint_state():
    """A real session state parked on the direction gate with one row."""
    from backend.models.schemas import AnalysisState, EscalationRequest
    from backend.services.gate_decisions import begin_gate_context, gate_context

    state = AnalysisState(
        id="session-1",
        user_id="owner",
        status=TaskStatus.WAITING_INPUT,
        current_round=1,
    )
    begin_gate_context(state, "direction", round_number=1, stage="exploration")
    gate_context(state, "direction").update({
        "instance_id": "instance-old",
        "presentation_revision": 3,
        "plan_id": None,
    })
    state.escalations.append(EscalationRequest(
        id="row-1",
        gate="direction",
        gate_instance_id="instance-old",
        question_revision=1,
        question={"text": "Choose a direction", "options": [{"label": "A", "action": _DIRECTION_ACTION}]},
        result_summary={},
        status="answered",
        resolution_phase="applied",
    ))
    return state


def _answer_body(action, *, client_request_id, instance="instance-old", revision=3):
    from backend.models.api_requests import EscalationAnswerRequest

    return EscalationAnswerRequest(
        action=action,
        origin="user",
        hard_wait_confirmed=False,
        expected_gate_instance_id=instance,
        presentation_revision=revision,
        client_request_id=client_request_id,
    )


def _patch_endpoint(monkeypatch, state):
    import backend.routes.interaction as interaction

    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(
        interaction, "require_session_ownership", AsyncMock(return_value=state),
    )
    monkeypatch.setattr(
        interaction, "_update_session_cache", AsyncMock(),
    )
    monkeypatch.setattr(interaction, "get_receipt_lock", lambda _sid: _Lock())
    monkeypatch.setattr(interaction, "get_session_lock", lambda _sid: _Lock())
    monkeypatch.setattr(interaction, "_state_lock", _Lock())
    monkeypatch.setattr(
        interaction, "workflow_consumer_is_active", lambda _workflow: False,
    )
    return interaction


_DIRECTION_ACTION = {"action": "select", "selections": [{"direction": "A"}]}


def test_endpoint_replays_a_cold_applied_click_after_a_successor(monkeypatch):
    """A lost 200 for a cold structured answer is reproduced by the real route.

    The row was applied, the session moved on and a successor presentation was
    published: the retry still gets the original result, and nothing is applied
    twice.
    """
    state = _endpoint_state()
    row = state.escalations[0]
    _seed_applied_receipt(state, row, _DIRECTION_ACTION, "click-1")
    _publish_successor(state)
    interaction = _patch_endpoint(monkeypatch, state)
    receipts_before = len(answer_receipts(state, "direction"))
    version_before = state.state_version

    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    response = _run(interaction.answer_escalation(
        "session-1", "row-1", request,
        _answer_body(_DIRECTION_ACTION, client_request_id="click-1"),
    ))

    assert response.success is True
    assert response.data["answer_state"] == ANSWER_APPLIED
    assert response.data["client_request_id"] == "click-1"
    assert response.data["decision_id"] == "decision-1"
    assert response.data["result"]["escalation_id"] == "row-1"
    # A cold replay starts no consumer, so the page is not told to Resume.
    assert response.data["resume_required"] is False
    assert len(answer_receipts(state, "direction")) == receipts_before
    assert state.state_version == version_before
    assert state.escalations[0].status == "answered"


def test_endpoint_rejects_the_same_click_id_with_a_different_body(monkeypatch):
    """The click id names one answer; different content is a conflict, never a
    second application."""
    from fastapi import HTTPException

    state = _endpoint_state()
    row = state.escalations[0]
    _seed_applied_receipt(state, row, _DIRECTION_ACTION, "click-1")
    _publish_successor(state)
    interaction = _patch_endpoint(monkeypatch, state)
    version_before = state.state_version

    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    try:
        _run(interaction.answer_escalation(
            "session-1", "row-1", request,
            _answer_body(
                {"action": "select", "selections": [{"direction": "B"}]},
                client_request_id="click-1",
            ),
        ))
    except HTTPException as error:
        assert error.status_code == 409
        assert error.detail == "client_request_id_conflict"
    else:  # pragma: no cover - the conflict is the contract
        raise AssertionError("a different body must not replay")
    assert state.state_version == version_before
    assert len(answer_receipts(state, "direction")) == 1


def test_endpoint_legacy_no_id_retry_after_successor_is_stale(monkeypatch):
    """A request without a click id may not cross into a later display."""
    from fastapi import HTTPException

    state = _endpoint_state()
    row = state.escalations[0]
    _seed_applied_receipt(state, row, _DIRECTION_ACTION, None)
    _publish_successor(state)
    interaction = _patch_endpoint(monkeypatch, state)

    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    try:
        _run(interaction.answer_escalation(
            "session-1", "row-1", request,
            _answer_body(_DIRECTION_ACTION, client_request_id=None),
        ))
    except HTTPException as error:
        assert error.status_code == 409
        assert error.detail == "stale_presentation"
    else:  # pragma: no cover - the stale display is the contract
        raise AssertionError("a legacy retry must not replay a successor")

    # While that same display is still current the legacy retry does replay.
    same_display = _endpoint_state()
    same_row = same_display.escalations[0]
    _seed_applied_receipt(same_display, same_row, _DIRECTION_ACTION, None)
    interaction = _patch_endpoint(monkeypatch, same_display)
    response = _run(interaction.answer_escalation(
        "session-1", "row-1", request,
        _answer_body(_DIRECTION_ACTION, client_request_id=None),
    ))
    assert response.success is True
    assert response.data["answer_state"] == ANSWER_APPLIED


def test_endpoint_replays_a_free_text_click_after_a_successor(monkeypatch):
    """The free-text submit is one identified click too (§8.2.3)."""
    from fastapi import HTTPException

    text = "focus on the paired samples"
    text_digest = answer_digest(text)
    state = _endpoint_state()
    row = state.escalations[0]
    answer = record_pending_answer(
        state,
        "direction",
        instance_id="instance-old",
        presentation_revision=3,
        digest=text_digest,
        text=text,
        action={"action": "continue"},
        client_request_id="text-click",
        extra={"escalation_id": "row-1"},
    )
    answer["free_text_digest"] = text_digest
    mark_answer_applied(
        state, "direction", answer,
        decision_id="decision-text",
        result={"escalation_id": "row-1", "decision_id": "decision-text"},
    )
    _publish_successor(state)
    interaction = _patch_endpoint(monkeypatch, state)

    request = SimpleNamespace(state=SimpleNamespace(user_id="owner"))
    from backend.models.api_requests import EscalationAnswerRequest

    body = EscalationAnswerRequest(
        text=text, origin="user", hard_wait_confirmed=False,
        expected_gate_instance_id="instance-old", presentation_revision=3,
        client_request_id="text-click",
    )
    response = _run(interaction.answer_escalation(
        "session-1", "row-1", request, body,
    ))
    assert response.success is True
    assert response.data["client_request_id"] == "text-click"
    assert response.data["decision_id"] == "decision-text"

    # The same id with other text is not that click.
    other = EscalationAnswerRequest(
        text="something else entirely", origin="user",
        client_request_id="text-click",
    )
    try:
        _run(interaction.answer_escalation(
            "session-1", "row-1", request, other,
        ))
    except HTTPException as error:
        assert error.status_code == 409
        assert error.detail == "client_request_id_conflict"
    else:  # pragma: no cover - the conflict is the contract
        raise AssertionError("a different text must not replay")
