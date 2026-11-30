"""One interpreted high-impact action has one human confirmation on its exact display."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.models.schemas import EscalationOption
from backend.routes import interaction
from backend.services.gate_decisions import publish_gate_presentation
from backend.tests.test_b5a_decision_clients import _job
from backend.tests.test_phase1_escalation_routes import _state


def _round(monkeypatch, tmp_path):
    state, row = _state(gate="round_acceptance")
    row.question.options = [EscalationOption(label="Continue", action={"action": "continue"}),
                            EscalationOption(label="Stop", action={"action": "stop"})]
    job, wf = _job(monkeypatch, state, tmp_path)
    model = AsyncMock(return_value={"option_index": 1})
    wf.pi_agent = SimpleNamespace(interpret_escalation_answer=model)
    return job, state, row, model


def test_preview_replay_replace_confirm_and_retry_without_interpreter(monkeypatch, tmp_path):
    job, state, row, model = _round(monkeypatch, tmp_path)
    question = job.current_question()
    first = job.answer_question(question, text="Finish now")["data"]
    assert first["status"] == "needs_confirmation"
    old = first["proposal"]
    assert old["action"] == {"action": "stop"}
    assert old == job.answer_question(question, text="Finish now")["data"]["proposal"]
    assert row.status == "open" and not row.answer and not state.gate_decision_records
    assert job.current_question()["pending_proposal"] == old
    model.assert_awaited_once()
    second = job.answer_question(question, text="Stop here instead")["data"]["proposal"]
    assert second["token"] != old["token"]
    with pytest.raises(httpx.HTTPStatusError) as superseded:
        job.confirm_question(question, old)
    assert superseded.value.response.status_code == 409
    model.side_effect = AssertionError("Confirmation called the interpreter")
    first_result = job.confirm_question(question, second, client_request_id="confirm-click")
    assert first_result["success"] and row.answer["confirmed_proposal_token"] == second["token"]
    assert row.answer["text"] == second["text"]
    # The applied receipt outlives both the proposal preview and its display.
    row.pending_text_proposal = None
    publish_gate_presentation(state, "round_acceptance", wait_seconds=-1)
    cold = type(state).model_validate_json(state.model_dump_json())
    job, resumed = _job(monkeypatch, cold, tmp_path)
    replay = job.confirm_question(question, second, client_request_id="confirm-click")
    assert replay["success"] and replay["data"]["decision_id"] == first_result["data"]["decision_id"]
    with pytest.raises(httpx.HTTPStatusError) as conflicting:
        job.confirm_question(question, {**second, "text": "Stop  here instead"}, client_request_id="confirm-click")
    assert conflicting.value.response.status_code == 409
    assert len(cold.gate_decision_records) == 1 and model.await_count == 2
    resumed.signal_continue.assert_not_called()


@pytest.mark.parametrize("changed", ["revision", "lineage", "display", "body", "altered_action", "question_content"])
def test_wrong_proposal_target_is_rejected_before_applying(monkeypatch, tmp_path, changed):
    job, state, row, model = _round(monkeypatch, tmp_path)
    question = job.current_question()
    prior = job.answer_question(question, text="Stop here")["data"]["proposal"]
    if changed == "revision":
        row.question_revision += 1
    elif changed == "lineage":
        state.restore_branch_id = "alt"
    elif changed == "display":
        publish_gate_presentation(state, "round_acceptance", wait_seconds=-1)
    elif changed == "body":
        prior = {**prior, "text": "Stop  here"}
    elif changed == "altered_action":
        row.pending_text_proposal["action"] = {"action": "stop", "notes": "changed"}
    else:
        row.question.options[1].label = "Replace the displayed choice"
    with pytest.raises(httpx.HTTPStatusError) as stale:
        job.confirm_question(question, prior)
    assert stale.value.response.status_code == 409
    assert not row.answer and not state.gate_decision_records
    model.assert_awaited_once()


def test_interpreter_cannot_silently_replace_same_revision_proposal(monkeypatch, tmp_path):
    job, state, row, model = _round(monkeypatch, tmp_path)
    async def changing(*args, **kwargs):
        row.pending_text_proposal = {"token": "other-tab", "scope": {}}
        return {"option_index": 1}
    model.side_effect = changing
    with pytest.raises(httpx.HTTPStatusError) as conflict:
        job.answer_question(job.current_question(), text="Stop")
    assert conflict.value.response.status_code == 409
    assert row.pending_text_proposal["token"] == "other-tab" and row.status == "open"


def test_failed_proposal_save_leaves_nothing_to_confirm(monkeypatch, tmp_path):
    job, state, _, _ = _round(monkeypatch, tmp_path)
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=False))
    with pytest.raises(httpx.HTTPStatusError) as failed:
        job.answer_question(job.current_question(), text="Stop here")
    assert failed.value.response.status_code == 503
    assert not state.escalations[0].pending_text_proposal
    assert not state.gate_decision_records


@pytest.mark.parametrize("trigger,action", [
    ("execution_cycle_budget_exhausted", {"control_action": "request_changes", "requested_change": "Repeat QC", "extension_cycles": 1}),
    ("design_change_observed", {"control_action": "close_review", "continuation": "stage2_planning", "accept_design": True}),
])
def test_published_batch_authorization_requires_real_second_click(monkeypatch, tmp_path, trigger, action):
    from backend.models.schemas import ResearchMandate
    from backend.tests.test_round3_batch_serialization import _batch_state, _batch_pending, _batch_open_row

    state = _batch_state()
    mandate = ResearchMandate()
    pending = _batch_pending(state, mandate)
    row = _batch_open_row(state, pending, mandate)
    row.hard_trigger = trigger
    row.question.options = [EscalationOption(label="Authorize", action=action)]
    job, wf = _job(monkeypatch, state, tmp_path)
    interpreter = AsyncMock(return_value={"option_index": 0})
    wf.pi_agent = SimpleNamespace(interpret_escalation_answer=interpreter)
    question = job.current_question()
    proposed = job.answer_question(question, text="Authorize this decision", hard_wait_confirmed=True)["data"]
    assert proposed["status"] == "needs_confirmation" and row.status == "open" and row.answer is None
    assert proposed["proposal"]["action"] == action
    assert job.confirm_question(question, proposed["proposal"], hard_wait_confirmed=True)["success"]
    assert row.answer["confirmed_proposal_token"] == proposed["proposal"]["token"]
    assert row.answered_by == "user" and row.status == "answered"
    interpreter.assert_awaited_once()


def test_budget_limitation_confirmation_rechecks_the_displayed_limitations():
    from backend.services.text_answer_proposal import validated_proposal_action
    from backend.tests.test_b3_host_answer_restart import _fixture

    state, row = _fixture("run_budget")
    option = next(item.action for item in row.question.options
                  if item.action["action"] == "accept_run_budget_limitations")
    displayed = validated_proposal_action(state, row, option)
    assert displayed["remaining_limitations"]
    assert validated_proposal_action(state, row, displayed) == displayed

    row.result_summary["issues"] = [{"code": "a different limitation"}]
    with pytest.raises(ValueError):
        validated_proposal_action(state, row, displayed)
