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
@pytest.mark.parametrize("live", [True, False])
async def test_escalation_backed_plan_edit_is_received_before_a_consumer_applies_it(monkeypatch, tmp_path, live):
    from backend.models.api_requests import HumanInputWithdrawRequest
    from backend.models.schemas import AnalysisState, TaskStatus
    from backend.tests.test_phase1_cold_gate_recovery import _plan_state as _real_plan_state
    from backend.services.gate_decisions import mark_gate_protocol_ready

    state = _real_plan_state()
    gate = "plan_review"
    row = state.escalations[0]
    display = publish_gate_presentation(state, gate, wait_seconds=-1, plan_id=state.current_plan.id,
                                        hard_wait=True, hard_wait_reason="manual", question_revision=row.question_revision)
    mark_gate_protocol_ready(state, gate, ready=True, escalation_id=row.id, question_revision=row.question_revision)
    disk = tmp_path / "session.json"
    async def save(_id, current, *, force=False):
        assert force
        disk.write_text(current.model_dump_json())
        return True
    _patch_answer_route(monkeypatch, state, MagicMock() if live else None, save=save)
    monkeypatch.setattr(interaction, "close_analysis_websocket", AsyncMock())
    body = EscalationAnswerRequest(action={"action": "modify", "user_input": "use paired samples"}, origin="user",
                                   expected_gate_instance_id=row.gate_instance_id, expected_question_revision=row.question_revision,
                                   presentation_revision=display["presentation_revision"], client_request_id="first-click")
    response = await interaction.answer_escalation("s", row.id, _request(), body)
    restored = AnalysisState.model_validate_json(disk.read_bytes())
    assert response.success and response.data["answer_state"] == "answer_received"
    assert response.data["resume_required"] is (not live)
    assert restored.status == TaskStatus.WAITING_PLAN_REVIEW
    assert restored.public_gate_protocol(live=live)["answer_state"] == "answer_received"
    assert restored.escalations[0].status == "answered" and restored.escalations[0].answer["action"] == "modify"
    assert not restored.gate_decision_records and restored.round_loop.pending_text_revision_dispatch is None
    assert response.data["client_request_id"] == "first-click"
    withdrawal = HumanInputWithdrawRequest(
        gate=gate, gate_instance_id=row.gate_instance_id,
        presentation_revision=body.presentation_revision, client_request_id="first-click",
    )
    await interaction.withdraw_human_input("s", _request(), withdrawal)
    restored = AnalysisState.model_validate_json(disk.read_bytes())
    fresh = restored.public_gate_protocol(live=live)
    assert fresh["ready"] and fresh["presentation_revision"] > body.presentation_revision
    assert restored.escalations[0].status == "open"
    with pytest.raises(HTTPException) as stale:
        await interaction.answer_escalation("s", row.id, _request(), body)
    assert stale.value.status_code == 409
    second = body.model_copy(update={
        "presentation_revision": fresh["presentation_revision"],
        "expected_question_revision": row.question_revision,
        "client_request_id": "second-click", "action": {"action": "modify", "user_input": "keep both groups"},
    })
    assert (await interaction.answer_escalation("s", row.id, _request(), second)).data["client_request_id"] == "second-click"


def test_live_reload_and_cold_prepare_agree_on_plan_hints():
    from backend.models.schemas import SampleCountRecord, TreatmentGroup
    from backend.services.gate_presentation import presentation_material
    from backend.tests.test_gate_presentation_prepare import _state
    from backend.workflow.gate_protocol import gate_presentation_identity

    state = _state()
    state.treatment_groups = [TreatmentGroup(id="g", name="Reference", sample_count=3)]
    state.detected_sample_counts = [SampleCountRecord(
        group_id="g", section="sequencing", data_type="bulk", detected_count=2,
    )]
    gate = "plan_review"
    publish_gate_presentation(state, gate, wait_seconds=-1, hard_wait=True, hard_wait_reason="reserved_decision",
                              trigger={"code": "reserved_decision", "detail": "reserved by PI " * 200})
    for payload in (state.public_gate_protocol(), gate_presentation_identity(state, gate), presentation_material(state, gate)):
        assert payload["trigger_code"] == "reserved_decision"
        assert payload["trigger_detail"].startswith("reserved by PI") and len(payload["trigger_detail"]) <= 1800
        assert payload["sample_conflicts"] == [{
            "group_id": "g", "group": "Reference", "modality": "bulk", "detected_count": 2, "declared_count": 3,
        }]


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


@pytest.mark.asyncio
@pytest.mark.parametrize("withdraw", [False, True])
async def test_native_hard_edit_cannot_approve_even_if_pi_recommends_proceed(monkeypatch, tmp_path, withdraw):
    import asyncio
    from backend.models.api_requests import HumanInputWithdrawRequest
    from backend.models.schemas import AnalysisState, TaskStatus
    from backend.services.gate_decisions import bind_gate_mandate
    from backend.services.gate_receipts import answer_receipts, record_pending_answer
    from backend.tests.test_gate_decisions_plan_review import _workflow
    from backend.tests.test_gate_presentation_prepare import _state

    state = _state()
    state.current_plan.stage = "stage1"
    gate = "plan_review"
    state.research_mandate.reserved_decisions = [gate]
    bind_gate_mandate(state, gate)
    ctx = publish_gate_presentation(state, gate, wait_seconds=-1, hard_wait=True,
                                    hard_wait_reason="reserved_decision", plan_id=state.current_plan.id)
    revision = ctx["presentation_revision"]
    record_pending_answer(state, gate, instance_id=ctx["instance_id"], presentation_revision=revision,
                          action={"action": "modify", "user_input": "explain the group assignment"},
                          text="explain the group assignment", digest="edit", client_request_id="edit")
    disk = tmp_path / "state.json"
    disk.write_text(state.model_dump_json())
    started, release, republished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def interpret(**kwargs):
        started.set()
        await release.wait()
        return {"action": "proceed_to_execution"}
    async def save(_id, current, **flags):
        disk.write_text(current.model_dump_json())
        return True
    async def change(current, name, **flags):
        if flags.get("persist", True):
            await save(current.id, current)
        if gate_context(current, gate)["presentation_revision"] > revision:
            republished.set()
    wf = _workflow()
    wf.session_id = state.id
    wf.pi_agent = SimpleNamespace(process_user_plan_feedback=AsyncMock(side_effect=interpret))
    wf._send_state_sync.side_effect = change
    monkeypatch.setattr(interaction, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(interaction, "async_save_session", save)
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "workflows", {state.id: wf})
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    task = asyncio.create_task(wf._user_review_gate({"analysis_state": state, "planning_stage": "stage1"}))
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert AnalysisState.model_validate_json(disk.read_bytes()).status == TaskStatus.WAITING_PLAN_REVIEW
        if withdraw:
            await asyncio.wait_for(interaction.withdraw_human_input(state.id, _request(), HumanInputWithdrawRequest(
                gate=gate, gate_instance_id=ctx["instance_id"], presentation_revision=revision, client_request_id="edit",
            )), 1)
        release.set()
        if withdraw:
            await asyncio.sleep(.03)
        else:
            await asyncio.wait_for(republished.wait(), 2)
        saved = AnalysisState.model_validate_json(disk.read_bytes())
        assert gate_context(saved, gate)["presentation_revision"] > revision
        assert not saved.round_loop.pending_text_revision_dispatch and saved.current_plan.status != "approved"
        assert len(answer_receipts(saved, gate)) == 1
        receipt = answer_receipts(saved, gate)[0]
        assert receipt["state"] == ("answer_withdrawn" if withdraw else "answer_applied")
        assert not any(r.action.get("action") == "approve" for r in saved.gate_decision_records)
        assert not task.done()
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
