"""Interruption at the stream notification and recovery of an exact gate's pending work."""
import asyncio
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisState
from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate, publish_gate_presentation
from backend.services.gate_receipts import pending_answer, record_pending_answer
from backend.tests.test_gate_decisions_plan_review import _workflow
from backend.tests.test_r5_plan_http_receipt import _state as plan_state
from backend.tests.test_gate_decisions_round import _state as round_state


@pytest.mark.asyncio
async def test_stream_disconnect_after_commit_preserves_the_applied_plan(tmp_path):
    state = plan_state()
    wf = _workflow()
    wf.session_id = state.id
    state.current_plan.stage = "stage1"
    ctx = publish_gate_presentation(state, "plan_review", wait_seconds=-1, plan_id=state.current_plan.id)
    record_pending_answer(state, "plan_review", instance_id=ctx["instance_id"],
                          presentation_revision=ctx["presentation_revision"], digest="test-answer",
                          client_request_id="click", action={"action": "approve"}, actor="user",
                          extra={"origin": "user", "hard_wait_confirmed": True})
    file = tmp_path / "session.json"
    async def save(current, change, **kwargs):
        if change == "plan_approved":
            assert kwargs["raise_on_save_error"]
            file.write_text(current.model_dump_json())
    async def disconnect(kind, *args, **kwargs):
        if kind == "plan_approved":
            raise asyncio.CancelledError()
    wf._send_state_sync.side_effect = save
    wf._send_message.side_effect = disconnect
    try:
        await asyncio.wait_for(wf._user_review_gate({"analysis_state": state, "planning_stage": "stage1"}), 2)
    except asyncio.CancelledError:
        pass
    disk = AnalysisState.model_validate_json(file.read_bytes())
    assert state.current_plan.status == disk.current_plan.status == "approved"
    assert pending_answer(state, "plan_review") is None
    assert len(state.gate_decision_records) == len(disk.gate_decision_records) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("same_gate", [True, False])
async def test_restore_of_a_native_supplement_matches_the_exact_gate(monkeypatch, same_gate):
    from backend.services import session_store
    from backend.workflow.core_parts.initialization import _rebuild_supplementary_queue
    state = round_state()
    gate = "round_acceptance"
    begin_gate_context(state, gate, round_number=2, stage="innovation")
    bind_gate_mandate(state, gate)
    display = publish_gate_presentation(state, gate, wait_seconds=-1)
    state.sandbox_state = {"supplementary_requests_v1": {"req": {
        "request_id": "req", "decision_id": "", "request_text": "review the summary", "target": "round",
        "round_number": 2, "status": "queued", "client_lineage_id": "main",
        "gate_instance_id": display["instance_id"] if same_gate else "previous-instance",
        "presentation_revision": display["presentation_revision"],
    }}}
    wf = SimpleNamespace(_state=AnalysisState.model_validate_json(state.model_dump_json()), _continue_event=asyncio.Event(),
                         _annotation_event=asyncio.Event(), _supplementary_queue=deque())
    monkeypatch.setattr(session_store, "async_save_session", AsyncMock(return_value=True))
    await _rebuild_supplementary_queue(wf)
    assert list(wf._supplementary_queue) == ([("req", "round")] if same_gate else [])


@pytest.mark.parametrize("inherited", [True, False])
def test_round_supplement_reuses_only_its_visible_historical_decision(inherited):
    from backend.models.schemas import GateDecisionRecord
    from backend.services.supplementary_budget import ensure_request_admission
    from backend.workflow.gate_recovery import pending_gate_supplementary

    state = round_state()
    gate = "round_acceptance"
    context = begin_gate_context(state, gate, round_number=2)
    bind_gate_mandate(state, gate)
    decision = GateDecisionRecord(id="d", gate=gate, gate_instance_id=context["instance_id"],
                                  round_number=2, actor="user", action={"action": "supplementary"})
    state.gate_decision_records = [decision]
    state.restore_branch_id = "child"
    state.inherited_record_bindings = ([{"id": decision.id, "lineage_id": "main", "round_number": 2}] if inherited else [])
    request = {"request_id": "req", "decision_id": decision.id, "target": "round", "status": "queued",
               "gate_instance_id": context["instance_id"], "budget_scope": "r2:full", "round_number": 2,
               "client_lineage_id": "main", "dispatch_id": "original-dispatch"}
    state.sandbox_state["supplementary_requests_v1"] = {"req": request}
    found = pending_gate_supplementary(state, gate, context)
    assert [key for key, _ in found] == (["req"] if inherited else [])
    if inherited:
        charge = ensure_request_admission(state, request)
        assert charge.decision_id == decision.id and charge.gate == gate and charge.lineage_id == "main"
        reloaded = AnalysisState.model_validate_json(state.model_dump_json())
        assert ensure_request_admission(reloaded, request).id == charge.id


@pytest.mark.asyncio
@pytest.mark.parametrize("free_text", [False, True])
async def test_retry_of_applied_structured_plan_edit_survives_next_presentation(monkeypatch, free_text):
    from unittest.mock import MagicMock
    from fastapi import HTTPException
    from backend.models.api_requests import EscalationAnswerRequest
    from backend.routes import interaction
    from backend.services.gate_decisions import gate_context, mark_gate_protocol_ready
    from backend.services.gate_receipts import mark_answer_applied
    from backend.tests.test_phase1_cold_gate_recovery import _plan_state
    from backend.tests.test_phase1_escalation_routes import _patch_answer_route, _request

    state = _plan_state()
    row, = state.escalations
    gate = "plan_review"
    display = publish_gate_presentation(state, gate, wait_seconds=-1, plan_id=state.current_plan.id,
                                        hard_wait=True, question_revision=row.question_revision)
    mark_gate_protocol_ready(state, gate, ready=True, escalation_id=row.id, question_revision=row.question_revision)
    workflow = MagicMock()
    action = {"action": "modify", "user_input": "retain both groups"}
    interpreter = AsyncMock(return_value={"action": action})
    workflow.pi_agent = SimpleNamespace(interpret_escalation_answer=interpreter)
    save = AsyncMock(return_value=True)
    _patch_answer_route(monkeypatch, state, workflow, save)
    payload = {"text": "retain both groups"} if free_text else {"action": action}
    body = EscalationAnswerRequest(**payload, origin="user", hard_wait_confirmed=free_text,
                                   expected_gate_instance_id=row.gate_instance_id, expected_question_revision=row.question_revision,
                                   presentation_revision=display["presentation_revision"], client_request_id="submitted-edit")
    assert (await interaction.answer_escalation("s", row.id, _request(), body)).data["answer_state"] == "answer_received"
    save.reset_mock()
    assert (await interaction.answer_escalation("s", row.id, _request(), body)).data["answer_state"] == "answer_received"
    mark_answer_applied(state, gate, pending_answer(state, gate), result={"action": "modify", "outcome": "revise"})
    row.resolution_phase = "consumed"
    gate_context(state, gate)["presentation_revision"] += 1
    gate_context(state, gate)["presentation_plan_id"] = "next-plan"
    before = state.model_dump_json()
    retried = await interaction.answer_escalation("s", row.id, _request(), body)
    assert retried.success and retried.data["answer_state"] == "answer_applied"
    for changed in ({"hard_wait_confirmed": not free_text}, {"text": "different edit"} if free_text else {"action": {"action": "approve"}}):
        with pytest.raises(HTTPException) as conflict:
            await interaction.answer_escalation("s", row.id, _request(), body.model_copy(update=changed))
        assert conflict.value.status_code == 409
    assert interpreter.await_count == int(free_text)
    save.assert_not_awaited()
    assert before == state.model_dump_json()


@pytest.mark.asyncio
async def test_interrupted_direction_supplement_reopens_with_the_existing_report(monkeypatch):
    from backend.models.schemas import ExplorationReport, RoundResult
    from backend.services.gate_decisions import gate_context
    from backend.services.report import stage_reviews
    from backend.tests.test_gate_decisions_round import _Harness

    workflow = _Harness()
    state = round_state(current_round=1, round_wait_seconds=35)
    report = ExplorationReport(cluster_overview="already verified")
    state.exploration_report = report
    state.round_results = [RoundResult(round_number=1)]
    state.sandbox_state["supplementary_requests_v1"] = {"req": {"target": "direction", "status": "queued"}}
    workflow._supplementary_queue.append(("req", "direction"))
    workflow._continue_event.set()
    workflow._send_message = AsyncMock()
    workflow.pi_agent = object()
    workflow._current_graph_state = None
    workflow._generate_evidence_gated_exploration_report = AsyncMock(return_value=ExplorationReport())
    build = AsyncMock()
    monkeypatch.setattr(stage_reviews, "build_stage_review", build)
    async def interrupt_budget(state, request, target):
        state.sandbox_state["supplementary_requests_v1"][request]["status"] = "budget_blocked"
        gate_context(state, "direction")["supplementary_budget_blocked"] = True
    workflow._run_supplementary_analysis = interrupt_budget
    reopened = asyncio.Event()
    async def sync(state, change, **kwargs):
        if gate_context(state, "direction").get("presentation_supplement_id") == "req":
            reopened.set()
    workflow._send_state_sync = sync
    task = asyncio.create_task(workflow._wait_for_user_input({"analysis_state": state}))
    try:
        await asyncio.wait_for(reopened.wait(), 2)
        assert gate_context(state, "direction")["wait_seconds"] == -1
        workflow._generate_evidence_gated_exploration_report.assert_not_awaited()
        build.assert_not_awaited()
        assert state.exploration_report == report
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("paused", [False, True])
async def test_withdrawing_a_soft_plan_question_reuses_its_captured_timeout(monkeypatch, paused):
    from datetime import datetime, timezone
    from unittest.mock import MagicMock
    from backend.models.api_requests import EscalationAnswerRequest, HumanInputWithdrawRequest
    from backend.routes import interaction
    from backend.services.gate_decisions import mark_gate_protocol_ready
    from backend.tests.test_phase1_cold_gate_recovery import _plan_state
    from backend.tests.test_phase1_escalation_routes import _patch_answer_route, _request

    state = _plan_state()
    from backend.services.escalations import build_safe_escalation, enqueue_escalation
    gate = "plan_review"
    state.escalations.clear()
    state.research_mandate.autonomy = "tiered"
    state.research_mandate.soft_escalation_timeout_seconds = 23
    context = begin_gate_context(state, gate, plan_id=state.current_plan.id)
    bind_gate_mandate(state, gate)
    row = build_safe_escalation(state, gate, reason="review", context=context, recommendation={"action": "approve"})
    enqueue_escalation(state, row)
    assert row.soft_timeout_seconds == 23 and row.timeout_seconds is None
    display = publish_gate_presentation(state, gate, wait_seconds=23, plan_id=state.current_plan.id,
                                        question_revision=row.question_revision)
    mark_gate_protocol_ready(state, gate, ready=True, escalation_id=row.id, question_revision=row.question_revision)
    _patch_answer_route(monkeypatch, state, MagicMock(), AsyncMock(return_value=True))
    body = EscalationAnswerRequest(action={"action": "modify", "user_input": "keep both groups"}, origin="user",
                                   expected_gate_instance_id=row.gate_instance_id, expected_question_revision=row.question_revision,
                                   presentation_revision=display["presentation_revision"], client_request_id="edit")
    assert (await interaction.answer_escalation("s", row.id, _request(), body)).success
    if paused:
        from backend.models.schemas import TaskStatus
        state.status = TaskStatus.PAUSED
    await interaction.withdraw_human_input("s", _request(), HumanInputWithdrawRequest(
        gate=gate, gate_instance_id=row.gate_instance_id, presentation_revision=body.presentation_revision, client_request_id="edit",
    ))
    assert row.status == "open"
    if paused:
        assert row.paused_remaining_seconds == 23 and row.deadline_at is None
    else:
        assert 21 <= (row.deadline_at - datetime.now(timezone.utc)).total_seconds() <= 23


@pytest.mark.asyncio
@pytest.mark.parametrize("gate,action", [("plan_review", "approve"), ("plan_review", "modify"), ("round_acceptance", "continue")])
async def test_cancelled_state_sync_delivery_cannot_undo_a_durable_answer(tmp_path, gate, action):
    from backend.constants import GATE_ROUND_WAIT
    from backend.workflow.messaging import MessagingMixin
    from backend.workflow.planning_parts.review import _apply_pending_plan_answer
    from backend.workflow.synthesis_parts.phases import _consume_pending_round_answer

    plan = gate == "plan_review"
    state = plan_state() if plan else round_state()
    wf = _workflow()
    wf.session_id = state.id
    kwargs = {"plan_id": state.current_plan.id} if plan else {}
    begin_gate_context(state, gate, round_number=state.current_round, **kwargs)
    ctx = publish_gate_presentation(state, gate, wait_seconds=-1, **kwargs)
    user_action = {"action": action}
    if action == "modify":
        user_action["user_input"] = "Keep both groups"
        wf.pi_agent = SimpleNamespace(process_user_plan_feedback=AsyncMock(return_value={
            "action": "revise_with_bioinfo", "guidance_for_bioinfo": "Keep both groups",
        }))
    record_pending_answer(state, gate, instance_id=ctx["instance_id"], presentation_revision=ctx["presentation_revision"],
                          digest="received", client_request_id="a-click", actor="user",
                          action=user_action, extra={"origin": "user", "hard_wait_confirmed": True})
    disk = tmp_path / "session.json"
    async def commit(current, *, force=False):
        if force:
            disk.write_text(current.model_dump_json())
        return True
    delivery_attempted = asyncio.Event()
    async def lost_delivery(msg):
        if msg.type == "state_sync" and msg.content["change_type"] in {"plan_approved", "plan_modify_result", "answer_applied"}:
            delivery_attempted.set()
            raise asyncio.CancelledError
    wf.state_callback = commit
    wf.message_callback = lost_delivery
    wf._send_state_sync = MessagingMixin._send_state_sync.__get__(wf)
    graph = {"analysis_state": state}
    consume = _apply_pending_plan_answer(wf, graph, state.current_plan, state, gate) if plan else _consume_pending_round_answer(
        wf, graph, state, context=ctx, decision_gate=GATE_ROUND_WAIT,
    )
    await asyncio.wait_for(asyncio.gather(consume, return_exceptions=True), 2)
    assert delivery_attempted.is_set()
    saved = AnalysisState.model_validate_json(disk.read_bytes())
    assert saved.gate_decision_records == state.gate_decision_records
    if action != "modify":
        assert len(saved.gate_decision_records) == 1
    assert saved.status == state.status
    assert pending_answer(saved, gate) is None and pending_answer(state, gate) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("write_ok", [True, False])
async def test_cancelling_an_inflight_plan_commit_uses_the_disk_outcome(tmp_path, write_ok):
    from backend.workflow.messaging import MessagingMixin
    from backend.workflow.planning_parts.review import _apply_pending_plan_answer

    state = plan_state()
    wf = _workflow()
    wf.session_id = state.id
    gate = "plan_review"
    ctx = publish_gate_presentation(state, gate, wait_seconds=-1, plan_id=state.current_plan.id)
    record_pending_answer(state, gate, instance_id=ctx["instance_id"], presentation_revision=ctx["presentation_revision"],
                          digest="received", client_request_id="apply", action={"action": "approve"}, actor="user",
                          extra={"origin": "user", "hard_wait_confirmed": True})
    disk = tmp_path / "session.json"
    disk.write_text(state.model_dump_json())
    entered, release = asyncio.Event(), asyncio.Event()
    async def write(current, *, force):
        assert force
        entered.set()
        await release.wait()
        if not write_ok:
            raise OSError("storage failed")
        disk.write_text(current.model_dump_json())
        return True
    wf.state_callback, wf.message_callback = write, AsyncMock()
    wf._send_state_sync = MessagingMixin._send_state_sync.__get__(wf)
    task = asyncio.create_task(_apply_pending_plan_answer(wf, {"analysis_state": state}, state.current_plan, state, gate))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        saved = AnalysisState.model_validate_json(disk.read_bytes())
        assert bool(saved.gate_decision_records) is write_ok
        assert state.current_plan.status == saved.current_plan.status
        assert bool(pending_answer(state, gate)) is (not write_ok)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_plan_presentation_is_recoverable_after_its_notification_is_cancelled(tmp_path):
    from backend.services.gate_decisions import gate_context
    from backend.workflow.gate_protocol import publish_native_presentation
    from backend.workflow.messaging import MessagingMixin

    state = plan_state()
    wf = _workflow()
    wf.session_id = state.id
    file = tmp_path / "session.json"
    async def save(current, *, force):
        assert force
        file.write_text(current.model_dump_json())
        return True
    wf.state_callback = save
    wf.message_callback = AsyncMock(side_effect=asyncio.CancelledError)
    wf._send_state_sync = MessagingMixin._send_state_sync.__get__(wf)
    with pytest.raises(asyncio.CancelledError):
        await publish_native_presentation(wf, state, "plan_review", wait_seconds=35, plan_id=state.current_plan.id)
    disk = AnalysisState.model_validate_json(file.read_bytes())
    written = gate_context(disk, "plan_review")
    assert written["presentation_revision"] and written["deadline_at"]
    assert gate_context(state, "plan_review") == written
