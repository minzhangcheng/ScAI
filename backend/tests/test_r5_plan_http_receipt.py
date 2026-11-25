"""HTTP plan acceptance is recoverable before signalling and atomic on cold approval."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import PlanReviewRequest
from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes import interaction
from backend.services.gate_decisions import publish_gate_presentation
from backend.tests.test_gate_presentation_prepare import _state


@pytest.mark.asyncio
@pytest.mark.parametrize("live,fail", [(True, True), (False, True), (True, False)])
async def test_plan_save_owns_the_http_acknowledgment(monkeypatch, tmp_path, live, fail):
    state = _state()
    state.current_plan.stage = "stage1"
    ctx = publish_gate_presentation(state, "plan_review", wait_seconds=-1, hard_wait=True,
                                    hard_wait_reason="reserved_decision", plan_id=state.current_plan.id)
    file = tmp_path / "session.json"
    file.write_text(state.model_dump_json())
    req = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    body = PlanReviewRequest(action="approve", origin="user", plan_id=state.current_plan.id,
                             gate_instance_id=ctx["instance_id"], presentation_revision=ctx["presentation_revision"],
                             hard_wait_confirmed=True, client_request_id="click-r5")
    signal = MagicMock(return_value=True)
    restart = AsyncMock()
    monkeypatch.setattr(interaction, "workflows", {state.id: SimpleNamespace(signal_plan_review=signal)} if live else {})
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", restart)
    async def disk_save(_id, current, *, force=False):
        assert force, "approval and acceptance bypass save throttling"
        assert not signal.called and not restart.called
        if fail:
            raise OSError("save failed")
        file.write_text(current.model_dump_json())
        return True
    monkeypatch.setattr(interaction, "async_save_session", disk_save)
    if fail:
        with pytest.raises(HTTPException) as error:
            await interaction.submit_plan_review(state.id, req, body)
        assert error.value.status_code == 503 and not signal.called and not restart.called
    else:
        assert (await interaction.submit_plan_review(state.id, req, body)).success
        assert signal.call_count == 1
    saved = AnalysisState.model_validate_json(file.read_bytes())
    assert state.status == saved.status == TaskStatus.WAITING_PLAN_REVIEW
    assert not saved.gate_decision_records and saved.current_plan.status != "approved"
    assert (saved.public_gate_protocol().get("answer_state") == "answer_received") == (not fail)


@pytest.mark.asyncio
async def test_cold_approval_remains_retryable_after_crash_before_restart(monkeypatch, tmp_path):
    state = _state()
    state.current_plan.stage = "stage1"
    ctx = publish_gate_presentation(
        state, "plan_review", wait_seconds=-1, plan_id=state.current_plan.id,
    )
    req = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    body = PlanReviewRequest(
        action="approve", origin="user", plan_id=state.current_plan.id,
        gate_instance_id=ctx["instance_id"], presentation_revision=ctx["presentation_revision"],
        client_request_id="explicit-cold-click",
    )
    file = tmp_path / "session.json"
    file.write_text(state.model_dump_json())
    saves = []

    async def owner(*args, **kwargs):
        return state

    async def save(_id, current, *, force=False):
        if force:
            file.write_text(current.model_dump_json())
            saves.append(current.status)
        return force

    class ProcessExit(BaseException):
        pass

    async def disconnect(*args):
        raise ProcessExit

    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", disconnect)
    with pytest.raises(ProcessExit):
        await interaction.submit_plan_review(state.id, req, body)
    state = AnalysisState.model_validate_json(file.read_bytes())
    assert state.current_plan.status == "approved" and state.current_plan.approved_by == "user"
    assert len(state.gate_decision_records) == len(state.cohort_declarations) == 1
    intent_id = state.round_loop.pending_text_revision_dispatch.dispatch_id
    assert intent_id and state.gate_decision_records[0].gate_instance_id == body.gate_instance_id
    committed = state.model_dump(mode="json")
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", AsyncMock())
    assert (await interaction.submit_plan_review(state.id, req, body)).success
    assert state.model_dump(mode="json") == committed
    assert len(saves) == 1


@pytest.mark.asyncio
async def test_expired_client_and_cold_consumer_only_apply_the_persisted_user_answer(monkeypatch, tmp_path):
    import asyncio
    from datetime import datetime, timezone
    from backend.services.gate_decisions import gate_context
    from backend.tests.test_gate_decisions_plan_review import _workflow

    state = _state()
    state.current_plan.stage = "stage1"
    state.round_wait_seconds = 1
    state.plan_review_wait_seconds = 1
    ctx = publish_gate_presentation(state, "plan_review", wait_seconds=1, plan_id=state.current_plan.id)
    instance, revision = ctx["instance_id"], ctx["presentation_revision"]
    deadline = datetime.fromisoformat(ctx["deadline_at"])
    req = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    identity = dict(plan_id=state.current_plan.id, gate_instance_id=instance, presentation_revision=revision)
    answer = PlanReviewRequest(**identity, action="approve", origin="user", client_request_id="explicit-r5")
    countdown = PlanReviewRequest(**identity, action="skip", origin="client_countdown", client_request_id="timer-r5")
    file = tmp_path / "session.json"
    file.write_text(state.model_dump_json())

    async def owner(*args, **kwargs):
        return state

    async def save(_id, current, *, force=False):
        assert force
        file.write_text(current.model_dump_json())
        return True

    wf = _workflow()
    wf.signal_plan_review = MagicMock(return_value=True)
    owners = {state.id: wf}
    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", owners)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "send_gate_action_received", AsyncMock())
    monkeypatch.setattr(interaction, "async_save_session", save)
    assert (await interaction.submit_plan_review(state.id, req, answer)).success
    state = AnalysisState.model_validate_json(file.read_bytes())
    assert state.public_gate_protocol().get("answer_state") == "answer_received"
    await asyncio.sleep(max(0, (deadline - datetime.now(timezone.utc)).total_seconds()) + 0.02)
    assert datetime.now(timezone.utc) >= deadline

    with pytest.raises(HTTPException) as stale:
        await interaction.submit_plan_review(state.id, req, countdown)
    assert stale.value.status_code == 409
    assert not state.gate_decision_records
    owners.clear()
    prepared = await interaction.prepare_gate_presentation_route(state.id, req)
    assert (prepared.data["instance_id"], prepared.data["presentation_revision"]) == (instance, revision)
    assert prepared.data["answer_state"] == "answer_received"
    state = AnalysisState.model_validate_json(file.read_bytes())
    wf = _workflow()
    owners[state.id] = wf

    async def save_transition(current, change_type, **flags):
        if flags.get("raise_on_save_error"):
            await save(state.id, current, force=True)

    wf._send_state_sync.side_effect = save_transition
    result = await asyncio.wait_for(wf._user_review_gate({"analysis_state": state, "planning_stage": "stage1"}), 3)
    assert result["plan_approved"]
    state = AnalysisState.model_validate_json(file.read_bytes())
    assert [r.actor for r in state.gate_decision_records] == ["user"]
    assert state.gate_decision_records[0].gate_instance_id == instance
    assert state.gate_decision_records[0].action.get("action") == "approve"
    assert not gate_context(state, "plan_review").get("pending_answer")
    assert state.round_loop.pending_text_revision_dispatch.dispatch_id
