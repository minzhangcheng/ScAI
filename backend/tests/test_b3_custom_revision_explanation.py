"""B3: a free-text revision may carry an explanation, but not new authority."""
import pytest
from fastapi import HTTPException

from backend.services.escalations import answer_digest
from backend.routes import interaction
from backend.tests.test_b2_batch_revalidation import CUSTOM, GRANT, _published, _submit
from backend.workflow.agent_nodes import text_plan_batch as batch


REASONING = "The user asked to check the sample labels against the declaration."


def _answer_without_explanation(text):
    return {
        **CUSTOM,
        "text": text,
        "interpreted_by": "co_pi",
        "last_free_text_digest": answer_digest(text),
    }


@pytest.mark.asyncio
async def test_free_text_custom_revision_separates_its_explanation(monkeypatch):
    owner, state, row = await _published(monkeypatch)
    owner.pi_agent.interpret_escalation_answer.return_value = {
        "action": {**CUSTOM, "reasoning": REASONING},
    }
    text = "Please check the sample labels again."
    result = await _submit(state, row, text=text)

    assert result.success and row.status == "answered"
    assert row.answer == _answer_without_explanation(text)
    assert "reasoning" not in row.answer
    assert (row.result_summary or {})["action"] == CUSTOM
    # The original free text is the audit record of the explanation.
    assert row.answer["text"] == text

    # The same normalized action survives consumption and plan revision.
    await batch._commit_received_batch_answer(
        owner, state, state.round_loop.pending_execution_review, row,
    )
    assert row.resolution_phase == "consumed"


@pytest.mark.asyncio
async def test_interpreter_cannot_rewrite_a_published_grant_explanation(monkeypatch):
    owner, state, row = await _published(monkeypatch)
    owner.pi_agent.interpret_escalation_answer.return_value = {
        "action": {**GRANT, "reasoning": REASONING},
    }
    with pytest.raises(HTTPException) as exc:
        await _submit(state, row, text="Please grant one extra cycle.")
    assert exc.value.status_code == 422
    assert row.status == "open" and row.answer is None and not row.pending_text_proposal


@pytest.mark.asyncio
async def test_published_reasoning_reaches_the_confirmed_audit_unchanged(monkeypatch):
    owner, state, row = await _published(monkeypatch)
    published = {**GRANT, "reasoning": "Published explanation for this exact grant."}
    row.question.options[1].action = dict(published)
    owner.pi_agent.interpret_escalation_answer.return_value = {
        "action": dict(published),
    }
    text = "Please grant one extra cycle."
    preview = await _submit(state, row, text=text)
    proposal = preview.data["proposal"]
    assert proposal["action"] == published
    assert proposal["action_digest"] == answer_digest(published)

    scope = proposal["scope"]
    confirmed = await _submit(
        state, row, text=text, confirmation_token=proposal["token"],
        expected_question_revision=scope["question_revision"],
        expected_gate_instance_id=scope["gate_instance_id"],
        presentation_revision=scope["presentation_revision"],
        origin="user", hard_wait_confirmed=True, client_request_id="confirm-reasoned",
    )

    assert confirmed.success and row.status == "answered"
    assert row.answer["reasoning"] == published["reasoning"]
    assert all(row.answer[key] == value for key, value in published.items())
    # The normalized preview and the confirmed audit carry one identical action.
    assert (row.result_summary or {})["action"] == published
    assert proposal["action_digest"] == answer_digest(
        (row.result_summary or {})["action"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [
    {"extension_cycles": 1},
    {"extension_direction_rounds": 1},
    {"extension_wall_clock_minutes": 30},
    {"accept_design": True},
])
async def test_reasoning_cannot_smuggle_an_unpublished_authorization(monkeypatch, extra):
    owner, state, row = await _published(monkeypatch)
    owner.pi_agent.interpret_escalation_answer.return_value = {
        "action": {**CUSTOM, **extra, "reasoning": REASONING},
    }
    before = state.model_dump_json()
    with pytest.raises(HTTPException) as exc:
        await _submit(state, row, text="Please authorize this change.")
    assert exc.value.status_code == 422
    assert state.model_dump_json() == before
    interaction.async_save_session.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("explanation", [
    {"rationale": REASONING},
    {"issues": REASONING},
    {"reasoning": {"why": REASONING}},
    {"reasoning": ["not", "a", "string"]},
])
async def test_unknown_or_non_string_explanation_fields_stay_invalid(monkeypatch, explanation):
    owner, state, row = await _published(monkeypatch)
    owner.pi_agent.interpret_escalation_answer.return_value = {
        "action": {**CUSTOM, **explanation},
    }
    before = state.model_dump_json()
    with pytest.raises(HTTPException) as exc:
        await _submit(state, row, text="Please check the sample labels.")
    assert exc.value.status_code == 422
    assert state.model_dump_json() == before
    interaction.async_save_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_structured_custom_revision_cannot_carry_reasoning(monkeypatch):
    _, state, row = await _published(monkeypatch)
    before = state.model_dump_json()
    with pytest.raises(HTTPException) as exc:
        await _submit(
            state, row,
            action={**CUSTOM, "reasoning": REASONING},
        )
    assert exc.value.status_code == 422
    assert state.model_dump_json() == before
