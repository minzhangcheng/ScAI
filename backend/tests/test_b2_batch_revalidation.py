"""Batch authorizations are bound to published choices, including on restart."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.agents.pi.execution_review_batch import normalize_escalation_question
from backend.models.api_requests import EscalationAnswerRequest
from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes import interaction
from backend.tests.test_phase1_escalation_routes import _request
from backend.tests.test_phase2_review_fixes import _batch_pending, _question, _review_state
from backend.workflow.agent_nodes import text_plan_batch as batch


CUSTOM = {"control_action": "request_changes", "requested_change": "Check the sample labels"}
GRANT = {**CUSTOM, "extension_cycles": 1}


async def _published(monkeypatch):
    state = _review_state()
    pending, _ = _batch_pending(state)
    owner = SimpleNamespace(
        session_id=state.id,
        pi_agent=SimpleNamespace(interpret_escalation_answer=AsyncMock()),
    )
    monkeypatch.setattr(batch, "persist_review_state", AsyncMock(return_value=True))
    monkeypatch.setattr(batch, "_wait_for_batch_answer", AsyncMock())
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(interaction, "workflows", {state.id: owner})
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    question = _question()
    question.options[1].action = GRANT.copy()
    await batch.ask_batch_review_question(
        owner, state, pending, question=question, mandate=pending.mandate_snapshot,
        hard_trigger="execution_cycle_budget_exhausted",
    )
    return owner, state, state.escalations[-1]


async def _submit(state, row, **fields):
    return await interaction.answer_escalation(
        state.id, row.id, _request(), EscalationAnswerRequest(**fields),
    )


@pytest.mark.parametrize("action", [
    {"control_action": "close_review", "continuation": "stage2_planning"},
    {"control_action": "request_changes", "requested_change": "   "},
    {**GRANT, "extension_cycles": "one"},
    {**GRANT, "extension_cycles": True},
    {**GRANT, "extension_cycles": 4},
    {**GRANT, "extension_cycles": 2},
    {**GRANT, "extension_wall_clock_minutes": 1},
    {**CUSTOM, "extension_wall_clock_minutes": 1441},
    {**CUSTOM, "extension_direction_rounds": 11},
    {**CUSTOM, "accept_design": True},
    {**GRANT, "requested_change": "Another task with the same grant"},
])
@pytest.mark.asyncio
async def test_invalid_or_unpublished_batch_answer_cannot_be_saved(monkeypatch, action):
    _, state, row = await _published(monkeypatch)
    before = state.model_dump_json()
    with pytest.raises(HTTPException) as exc:
        await _submit(state, row, action=action)
    assert exc.value.status_code == 422
    assert state.model_dump_json() == before
    interaction.async_save_session.assert_not_awaited()


@pytest.mark.parametrize("fields", [{"option_index": 1}, {"text": "Please recheck the labels."}])
@pytest.mark.asyncio
async def test_answer_waits_for_question_publication(monkeypatch, fields):
    owner, state, row = await _published(monkeypatch)
    owner.pi_agent.interpret_escalation_answer.return_value = {"action": CUSTOM.copy()}
    with row.publishing():
        with pytest.raises(HTTPException) as exc:
            await _submit(state, row, **fields)
    assert exc.value.status_code == 409
    assert row.status == "open" and row.answer is None
    owner.pi_agent.interpret_escalation_answer.assert_not_awaited()
    interaction.async_save_session.assert_not_awaited()


def test_bad_model_option_is_removed_before_publication():
    question = _question().model_dump()
    question["options"].append({"label": "Redo without instructions", "action": {
        "control_action": "request_changes", "requested_change": "",
    }})
    question["recommended"] = 2
    result = normalize_escalation_question(question, plan_stage="stage1")
    assert [opt["label"] for opt in result["options"]] == ["Close", "Change"]
    assert result["recommended"] is None


@pytest.mark.asyncio
async def test_interpreted_text_cannot_grant_but_can_request_a_custom_revision(monkeypatch):
    owner, state, row = await _published(monkeypatch)
    owner.pi_agent.interpret_escalation_answer.side_effect = [
        {"option_index": 1}, {"action": CUSTOM.copy()},
    ]
    text = "Do we need an extra cycle?"
    preview = await _submit(state, row, text=text)
    proposal = preview.data["proposal"]
    assert preview.data["status"] == "needs_confirmation" and proposal["action"] == GRANT
    assert row.status == "open" and row.answer is None and not state.round_loop.budget_extensions
    result = await _submit(state, row, text="Please check the sample labels.")
    assert result.success and row.answer["requested_change"] == CUSTOM["requested_change"]
    assert "extension_cycles" not in row.answer
    await batch._commit_received_batch_answer(owner, state, state.round_loop.pending_execution_review, row)
    assert row.resolution_phase == "consumed" and not state.round_loop.budget_extensions


@pytest.mark.asyncio
async def test_published_text_grant_requires_a_separate_human_confirmation(monkeypatch):
    owner, state, row = await _published(monkeypatch)
    owner.pi_agent.interpret_escalation_answer.return_value = {"option_index": 1}
    text = "Please grant one extra cycle."
    preview = await _submit(state, row, text=text)
    proposal = preview.data["proposal"]
    assert proposal["action"] == GRANT
    assert row.status == "open" and not state.round_loop.budget_extensions

    scope = proposal["scope"]
    confirmed = await _submit(
        state, row, text=text, confirmation_token=proposal["token"],
        expected_question_revision=scope["question_revision"],
        expected_gate_instance_id=scope["gate_instance_id"],
        presentation_revision=scope["presentation_revision"],
        origin="user", hard_wait_confirmed=True, client_request_id="confirm-cycle",
    )
    assert confirmed.success and row.answered_by == "user" and row.answer["extension_cycles"] == 1
    await batch._commit_received_batch_answer(owner, state, state.round_loop.pending_execution_review, row)
    assert row.resolution_phase == "consumed" and len(state.round_loop.budget_extensions) == 1
    owner.pi_agent.interpret_escalation_answer.assert_awaited_once()


async def _load_historical_answer(monkeypatch):
    owner, state, row = await _published(monkeypatch)
    row.status = "answered"
    row.resolution_phase = "received"
    row.answered_by = "user"
    row.answer = {**GRANT, "extension_cycles": "many"}
    row.answer_digest = "obsolete-digest"
    row.result_summary.update(client_request_id="old-request", status="answered", action=row.answer.copy())
    loaded = AnalysisState.model_validate_json(state.model_dump_json())
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=loaded))
    return owner, loaded, loaded.escalations[-1]


@pytest.mark.asyncio
async def test_reopened_answer_survives_reload_and_only_current_click_can_grant(monkeypatch):
    owner, state, row = await _load_historical_answer(monkeypatch)
    old_revision = row.question_revision
    row_id = row.id
    historical_answer = row.answer.copy()
    snapshots = []

    async def persist(_owner, current):
        if current.escalations[-1].status == "open":
            assert not current.public_batch_review_projection()["ready"]
        snapshots.append(current.model_dump_json())
        return True

    async def reanswer(_owner, current, displayed, _pending):
        durable = AnalysisState.model_validate_json(snapshots[-1])
        assert durable.status == TaskStatus.WAITING_INPUT
        assert len(durable.escalations) == 1
        reopened = durable.escalations[0]
        assert reopened.id == displayed.id == row_id
        assert reopened.status == "open" and reopened.question_revision > old_revision
        assert reopened.answer is None and reopened.answer_digest is None
        assert reopened.deadline_at is None and reopened.question.recommended is None
        assert historical_answer in [
            item["answer"] for item in reopened.result_summary["invalidated_answers"].values()
        ]
        assert durable.public_batch_review_projection()["ready"]
        for revision, request_id in [(old_revision, "another-tab"), (displayed.question_revision, "old-request")]:
            with pytest.raises(HTTPException) as exc:
                await _submit(current, displayed, expected_question_revision=revision,
                              client_request_id=request_id, option_index=1)
            assert exc.value.status_code == 409
        assert displayed.status == "open" and not current.round_loop.budget_extensions
        await _submit(current, displayed, expected_question_revision=displayed.question_revision,
                      client_request_id="replacement-request", option_index=1)

    monkeypatch.setattr(batch, "persist_review_state", persist)
    monkeypatch.setattr(batch, "_wait_for_batch_answer", reanswer)
    await batch._commit_received_batch_answer(owner, state, state.round_loop.pending_execution_review, row)
    assert row.resolution_phase == "consumed"
    assert len(state.round_loop.budget_extensions) == 1


@pytest.mark.asyncio
async def test_reopen_save_failure_preserves_old_answer_and_does_not_publish(monkeypatch):
    owner, state, row = await _load_historical_answer(monkeypatch)
    owner._send_state_sync = AsyncMock()
    monkeypatch.setattr(batch, "persist_review_state", AsyncMock(return_value=False))
    before = state.model_dump_json()
    with pytest.raises(RuntimeError, match="could not be saved"):
        await batch._commit_received_batch_answer(owner, state, state.round_loop.pending_execution_review, row)
    owner._send_state_sync.assert_not_awaited()
    assert state.escalations[-1] is row and state.model_dump_json() == before
