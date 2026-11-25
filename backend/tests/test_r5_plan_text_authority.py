"""Text at a hard plan gate can request a revision or clarification."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import pytest
from fastapi import HTTPException

from backend.models.api_requests import EscalationAnswerRequest
from backend.models.schemas import EscalationOption
from backend.services.gate_decisions import gate_context, publish_gate_presentation
from backend.tests.test_plan_escalation_answer_identity import _plan_state
from backend.tests.test_phase1_escalation_routes import _patch_answer_route, _request
from backend.routes import interaction


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["plan_review", "plan_revision"])
@pytest.mark.parametrize("reply", ["approve_action", "approve_index", "modify", "stale"])
async def test_interpret_hard_plan_text_without_granting_approval(monkeypatch, gate, reply):
    state, row = _plan_state(gate=gate, hard=True)
    row.question.options = [
        EscalationOption(label="Approve", action={"action": "approve"}),
        EscalationOption(label="Modify", action={"action": "modify", "user_input": "clarify the design"}),
    ]
    publish_gate_presentation(state, gate, wait_seconds=-1, hard_wait=True, hard_wait_reason="reserved_decision",
                              question_revision=row.question_revision)
    revision = gate_context(state, gate)["presentation_revision"]
    inferred = {"action": row.question.options[1 if reply == "modify" else 0].action}
    if reply == "approve_index":
        inferred = {"option_index": 0}
    workflow = MagicMock()
    interpreter = AsyncMock(return_value=inferred)
    workflow.pi_agent = SimpleNamespace(interpret_escalation_answer=interpreter)
    _patch_answer_route(monkeypatch, state, workflow, save=AsyncMock(return_value=True))
    body = EscalationAnswerRequest(
        text="please review my note", origin="user", expected_gate_instance_id=row.gate_instance_id,
        expected_question_revision=row.question_revision, presentation_revision=revision + (reply == "stale"),
    )
    if reply == "stale":
        with pytest.raises(HTTPException) as error:
            await interaction.answer_escalation("s", row.id, _request(), body)
        assert error.value.status_code == 409
        interpreter.assert_not_awaited()
    else:
        try:
            await interaction.answer_escalation("s", row.id, _request(), body)
        except HTTPException as error:
            assert reply != "modify" and error.status_code in {409, 422}
        interpreter.assert_awaited_once()
        if reply == "modify":
            assert row.status == "answered" and row.answer["action"] == "modify"
        else:
            assert row.status == "open" and not row.decision_id and not state.gate_decision_records
