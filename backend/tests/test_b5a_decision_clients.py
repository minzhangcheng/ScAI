"""The SDK polls V1 and submits to the same retained routes as the browser."""
from pathlib import Path
import sys
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.models.schemas import ResearchMandate, TaskStatus
from backend.routes import interaction, v1
from backend.services.gate_decisions import publish_gate_presentation
from backend.tests.test_phase1_escalation_routes import _state, _patch_answer_route

_CLIENT_ROOT = str(Path(__file__).resolve().parents[2] / "clients/python")
sys.path.insert(0, _CLIENT_ROOT)
try:
    from scai_client.errors import JobFailed, JobNeedsDecision, JobPaused
    from scai_client.job import Job
finally:
    sys.path.remove(_CLIENT_ROOT)


def _job(monkeypatch, state, tmp_path):
    from backend.state import workflows

    workflow = MagicMock()
    monkeypatch.setitem(workflows, state.id, workflow)
    _patch_answer_route(monkeypatch, state, workflow)
    monkeypatch.setattr(interaction, "workflows", {state.id: workflow})
    monkeypatch.setattr(v1, "require_session_ownership", AsyncMock(return_value=state))
    monkeypatch.setattr(v1, "resolve_published_report_dir", lambda *_: tmp_path)
    app = FastAPI()
    app.include_router(v1.router)
    app.include_router(interaction.router)
    return Job(TestClient(app), state.id), workflow


@pytest.mark.parametrize("code", ["authority_reference", "reserved_decision", "unrecognized_trigger", "recovery_requires_user"])
def test_sdk_can_answer_each_human_hold(monkeypatch, tmp_path, code):
    mandate = ResearchMandate(autonomy="manual", reserved_decisions=["direction"] if code == "reserved_decision" else [])
    state, row = _state(category="authority" if code == "authority_reference" else "judgement", mandate=mandate)
    if code not in {"authority_reference", "reserved_decision"}:
        row.hard_trigger = code
    job, workflow = _job(monkeypatch, state, tmp_path)
    with pytest.raises(JobNeedsDecision) as pending:
        job.wait(timeout=0)
    assert pending.value.job_id == state.id
    assert pending.value.status["job_id"] == state.id
    assert pending.value.status["run_state"] == "needs_decision"
    assert pending.value.status["blocking"] is pending.value.blocking
    assert pending.value.blocking["ids"]["question_revision"] == row.question_revision
    assert any(reason["code"] == code and reason["requires_human"]
               for reason in pending.value.blocking["reasons"])
    stale = job.wait(timeout=0, return_on_block=True)["blocking"]
    assert stale == pending.value.blocking
    row.question_revision += 1
    with pytest.raises(httpx.HTTPStatusError) as rejected:
        job.answer_question(stale, 0, hard_wait_confirmed=True)
    assert rejected.value.response.status_code == 409
    assert row.status == "open"
    current = job.current_question()
    assert current["ids"]["question_revision"] == row.question_revision
    assert any(reason["code"] == code and reason["requires_human"] for reason in current["reasons"])
    assert current["reasons"] == state.to_api_dict()["escalations"][0]["reasons"]
    assert current["hard_wait"] and current["deadline_at"] is None
    clicked = dict(client_request_id="sdk-click", hard_wait_confirmed=True)
    assert job.answer_question(current, 0, **clicked)["success"]
    assert job.answer_question(current, 0, **clicked)["success"]
    with pytest.raises(httpx.HTTPStatusError) as conflict:
        job.answer_question(current, 1, **clicked)
    assert conflict.value.response.status_code == 409
    assert len(state.gate_decision_records) == 1
    workflow.signal_continue.assert_called_once()
    assert job.status()["blocking"] is None


def test_sdk_native_gate_posts_displayed_identity(monkeypatch, tmp_path):
    state, _ = _state(gate="round_acceptance", mandate=ResearchMandate(autonomy="legacy"))
    state.escalations.clear()
    publish_gate_presentation(state, "round_acceptance", wait_seconds=-1, hard_wait=True)
    job, workflow = _job(monkeypatch, state, tmp_path)
    question = job.current_question()
    assert question["ids"]["escalation_id"] is None
    assert question["answer_endpoint"].endswith("/human-input")
    assert job.answer_question(question, 0, text="Continue QC", hard_wait_confirmed=True)["success"]
    assert job.answer_question(question, 0, text="Continue QC", hard_wait_confirmed=True)["success"]
    workflow.signal_continue.assert_called_once()


def test_sdk_poll_stops_on_pause_stop_and_completed(monkeypatch, tmp_path):
    state, row = _state()
    job, _ = _job(monkeypatch, state, tmp_path)
    with row.publishing():
        assert job.status()["blocking"] is None
    state.status = TaskStatus.PAUSED
    with pytest.raises(JobPaused) as paused:
        job.wait(timeout=0)
    assert paused.value.job_id == state.id
    assert paused.value.status["run_state"] == "paused"
    assert paused.value.blocking is None and paused.value.reason == "paused"
    assert job.wait(timeout=0, return_on_block=True)["run_state"] == "paused"
    state.stop_decisions = [{"action": "stop"}]
    with pytest.raises(JobFailed) as immediate_stop:
        job.wait(timeout=0)
    assert immediate_stop.value.status["run_state"] == "stopped"
    assert immediate_stop.value.error == "stopped"
    with pytest.raises(JobFailed):
        job.wait(timeout=0, return_on_block=True)
    state.status = TaskStatus.STOPPED
    with pytest.raises(JobFailed) as legacy_stop:
        job.wait(timeout=0)
    assert legacy_stop.value.status["status"] == "stopped"
    assert legacy_stop.value.error == "stopped"
    with pytest.raises(JobFailed):
        job.wait(timeout=0, return_on_block=True)
    state.status = TaskStatus.COMPLETED
    assert job.wait(timeout=0)["run_state"] == "completed"


def test_sdk_completed_wait_still_downloads_published_artifacts(monkeypatch, tmp_path):
    """The pre-decision script that waits and then downloads keeps working."""
    state, _ = _state()
    state.status = TaskStatus.COMPLETED
    (tmp_path / "report.html").write_text("<html>done</html>")
    job, _ = _job(monkeypatch, state, tmp_path)
    assert job.wait(timeout=0)["run_state"] == "completed"
    assert job.artifacts() == [{"name": "report.html", "size": len("<html>done</html>")}]
    dest = job.download_artifact("report.html", tmp_path / "downloads" / "report.html")
    assert dest.read_text() == "<html>done</html>"


def test_default_mid_batch_question_can_be_answered_and_retried_after_consumption(monkeypatch, tmp_path):
    from backend.models.schema_parts.round_loop import DispatchRecord
    from backend.tests.test_round3_batch_serialization import _mid_batch_state

    state, row, park = _mid_batch_state()
    state.round_wait_seconds = 0
    row.soft_timeout_seconds = row.deadline_at = None
    state.round_loop.additional_execution_dispatches = [DispatchRecord(
        dispatch_id=park.dispatch_id, plan_id=park.plan_id, plan_version=park.plan_version,
        round_number=state.current_round, stage=park.stage, budget_scope="r1:stage1",
    )]
    job, _ = _job(monkeypatch, state, tmp_path)
    waiting = job.wait(timeout=0, return_on_block=True)
    assert state.research_mandate.autonomy == "legacy"
    assert waiting["run_state"] == "needs_decision" and waiting["blocking"]["hard_wait"]
    question = waiting["blocking"]
    clicked = dict(client_request_id="mid-batch-click", hard_wait_confirmed=True)
    first = job.answer_question(question, 0, **clicked)
    assert park.answer_action["guidance"] == "keep going"
    assert park.status == "answered"
    park.status = "consumed"
    state.round_loop.pending_mid_batch_park_id = None
    assert job.answer_question(question, 0, **clicked)["data"] == first["data"]
    with pytest.raises(httpx.HTTPStatusError) as conflict:
        job.answer_question(question, None, text="Different answer", **clicked)
    assert conflict.value.response.status_code == 409


def test_sdk_prepares_old_native_display_before_offering_options(monkeypatch, tmp_path):
    state, _ = _state(gate="round_acceptance", mandate=ResearchMandate(autonomy="legacy"))
    state.escalations.clear()
    state.round_wait_seconds = -1
    job, _ = _job(monkeypatch, state, tmp_path)
    monkeypatch.setattr(interaction, "workflows", {})
    assert job.status()["prepare_presentation"]
    question = job.current_question()
    assert question["ids"]["presentation_revision"] > 0
    assert question["ids"]["gate_instance_id"] == state.public_gate_protocol()["instance_id"]
    assert question["material"]["presentation_revision"] == question["ids"]["presentation_revision"]
    assert job.current_question()["ids"] == question["ids"]


def test_sdk_budget_answer_reaches_report_through_headless_runner(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from backend.services import workflow_runner
    from backend.state import sessions, workflows
    from backend.tests.test_b3_host_answer_restart import _fixture
    from backend.workflow.agent_nodes.run_budget_gate import run_budget_gate_node

    state, row = _fixture("run_budget")
    job, _ = _job(monkeypatch, state, tmp_path)
    monkeypatch.setitem(sessions, state.id, state)
    monkeypatch.delitem(workflows, state.id, raising=False)
    monkeypatch.setattr(interaction, "workflows", workflows)
    workflow = SimpleNamespace(session_id=state.id, close=AsyncMock(return_value=True),
                               _send_state_sync=AsyncMock(),
                               _set_status=lambda owner, status: setattr(owner, "status", status))
    route = []

    async def resume(session_id, owner):
        assert owner is state
        next_node = await run_budget_gate_node(workflow, {"analysis_state": owner})
        route.append(next_node["_resume_loop_target"])
        # Deterministic report producer stands in for external scientific calls.
        assert route == ["generate_final_report"]
        owner.status = TaskStatus.COMPLETED

    workflow.resume = resume
    monkeypatch.setattr(workflow_runner, "_build_workflow_for_session", AsyncMock(return_value=(workflow, state)))
    with job._client:
        question = job.wait(timeout=0, return_on_block=True)["blocking"]
        index = next(i for i, item in enumerate(question["options"])
                     if item["action"]["action"] == "accept_run_budget_limitations")
        assert job.answer_question(question, index, hard_wait_confirmed=True)["success"]
        assert job.wait(interval=0.01, timeout=3)["run_state"] == "completed"
    assert row.resolution_phase == "consumed" and route == ["generate_final_report"]


def test_wait_on_saved_countdown_with_no_consumer(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from backend.state import workflows

    state, _ = _state(gate="round_acceptance", mandate=ResearchMandate(autonomy="legacy"))
    state.escalations.clear()
    publish_gate_presentation(state, "round_acceptance", wait_seconds=120)
    job, _ = _job(monkeypatch, state, tmp_path)
    with pytest.raises(TimeoutError):
        job.wait(timeout=0)
    # A retained workflow object after shutdown cannot advance this clock.
    monkeypatch.setitem(workflows, state.id, SimpleNamespace(compiled_graph=None))
    with pytest.raises(JobNeedsDecision) as pending:
        job.wait(timeout=0)
    assert pending.value.blocking["timeout_source"] is None
    assert pending.value.blocking["deadline_at"] is None
    # The legacy timer is still eligible; only a live consumer is missing.
    assert pending.value.blocking["timer_unavailable"] == "no_consumer"
    assert "No workflow is running" in pending.value.reason


def test_cold_b5b_budget_timer_reports_no_consumer(monkeypatch, tmp_path):
    from backend.services import escalations
    from backend.services.unattended_policy import revoke_unattended_timers
    from backend.state import workflows
    from backend.tests.test_b5b_unattended_timers import _budget, _text_state

    state = _text_state()
    state.research_mandate = ResearchMandate(unattended_hard_wait_seconds=0)
    row = escalations.enqueue_escalation(state, _budget(state))
    state.status = TaskStatus.WAITING_INPUT
    escalations.acknowledge_host_questions(state)
    job, _ = _job(monkeypatch, state, tmp_path)
    monkeypatch.delitem(workflows, state.id)

    question = job.current_question()
    assert row.deadline_at is not None
    assert question["timeout_source"] is None and question["deadline_at"] is None
    assert question["timer_unavailable"] == "no_consumer"
    revoke_unattended_timers(state)
    assert job.current_question().get("timer_unavailable") is None


def test_cold_manual_row_is_not_marked_no_consumer(monkeypatch, tmp_path):
    from backend.state import workflows

    state, row = _state()
    assert row.mode == "manual" and row.deadline_at is None
    job, _ = _job(monkeypatch, state, tmp_path)
    monkeypatch.delitem(workflows, state.id)

    question = job.current_question()
    assert question["timeout_source"] is None and question["deadline_at"] is None
    assert question.get("timer_unavailable") is None


def test_cold_manual_native_wait_is_not_marked_no_consumer(monkeypatch, tmp_path):
    from backend.state import workflows

    state, _ = _state(gate="round_acceptance", mandate=ResearchMandate(autonomy="legacy"))
    state.escalations.clear()
    publish_gate_presentation(state, "round_acceptance", wait_seconds=-1, hard_wait=True)
    job, _ = _job(monkeypatch, state, tmp_path)
    monkeypatch.delitem(workflows, state.id)

    question = job.current_question()
    assert question["timeout_source"] is None and question["deadline_at"] is None
    assert question.get("timer_unavailable") is None


def test_sdk_waits_through_budget_timer_until_report_completion(monkeypatch, tmp_path):
    import asyncio
    from scai_client.errors import ScaiError
    from backend.services import escalations
    from backend.tests.test_b5b_unattended_timers import _budget, _text_state, _wf
    from backend.workflow.agent_nodes import text_plan_batch
    from backend.workflow.agent_nodes.run_budget_gate import run_budget_gate_node

    state = _text_state()
    state.research_mandate = ResearchMandate(unattended_hard_wait_seconds=0)
    row = escalations.enqueue_escalation(state, _budget(state))
    state.status = TaskStatus.WAITING_INPUT
    escalations.acknowledge_host_questions(state)
    job, _ = _job(monkeypatch, state, tmp_path)
    monkeypatch.setattr(text_plan_batch, "persist_review_state", AsyncMock(return_value=True))

    # Observe an already-due clock before allowing the workflow to consume it.
    question = job.current_question()
    assert question["timeout_source"] == "unattended" and question["deadline_at"]
    assert question["requires_confirmation"]
    with pytest.raises(ScaiError, match="Confirm"):
        job.answer_question(question, 0)

    read_status = job.status
    seen = []

    def poll():
        if seen:
            result = asyncio.run(run_budget_gate_node(_wf(), {"analysis_state": state}))
            assert result["_resume_loop_target"] == "generate_final_report"
            assert row.answered_by == "timer" and row.resolution_phase == "consumed"
            # Stand in for the downstream report generator.
            state.status = TaskStatus.COMPLETED
        status = read_status()
        seen.append(status["run_state"])
        return status

    monkeypatch.setattr(job, "status", poll)
    assert job.wait(interval=0, timeout=3)["status"] == "completed"
    assert seen == ["needs_decision", "completed"]


def test_tiered_round_timer_remains_answerable_via_sdk(monkeypatch, tmp_path):
    from backend.services import escalations
    from backend.state import workflows
    from backend.services.gate_decisions import gate_context, mark_gate_protocol_ready

    gate = "round_acceptance"
    mandate = ResearchMandate(autonomy="tiered", soft_escalation_timeout_seconds=60)
    state, _ = _state(gate=gate, mandate=mandate)
    state.escalations.clear()
    row = escalations.build_safe_escalation(
        state, gate, reason="Round review", context=gate_context(state, gate),
        recommendation={"action": "continue"},
    )
    escalations.enqueue_escalation(state, row)
    mark_gate_protocol_ready(state, gate, ready=True, escalation_id=row.id,
                             question_revision=row.question_revision, instance_id=row.gate_instance_id)
    job, _ = _job(monkeypatch, state, tmp_path)
    question = job.wait(return_on_block=True)["blocking"]
    assert question["timeout_source"] == "soft" and question["deadline_at"] == row.deadline_at.isoformat()
    assert question.get("timer_unavailable") is None
    with pytest.raises(TimeoutError):
        job.wait(timeout=0)

    monkeypatch.delitem(workflows, state.id)
    cold = job.current_question()
    assert cold["timer_unavailable"] == "no_consumer"
    assert cold["timeout_source"] is None and cold["deadline_at"] is None
    state.status = TaskStatus.PAUSED
    assert job.status()["blocking"] is None


def test_republished_budget_question_does_not_inherit_an_old_timer(monkeypatch, tmp_path):
    from backend.services import escalations
    from backend.state import workflows
    from backend.tests.test_b5b_unattended_timers import _budget, _text_state

    state = _text_state()
    state.status = TaskStatus.WAITING_INPUT
    state.research_mandate = ResearchMandate(unattended_hard_wait_seconds=60)
    row = escalations.enqueue_escalation(state, _budget(state))
    escalations.acknowledge_host_questions(state)
    job, _ = _job(monkeypatch, state, tmp_path)
    assert job.current_question()["timeout_source"] == "unattended"

    row.question_revision += 1
    assert job.current_question() is None
    escalations.acknowledge_host_questions(state)
    with pytest.raises(JobNeedsDecision) as pending:
        job.wait(timeout=0)
    assert pending.value.blocking["ids"]["question_revision"] == row.question_revision
    assert pending.value.blocking["timeout_source"] is None and pending.value.blocking["deadline_at"] is None
    monkeypatch.delitem(workflows, state.id)
    assert job.current_question().get("timer_unavailable") is None


@pytest.mark.parametrize("consumer", ["takeover_closing", "cleanup_pending"])
def test_cleanup_projection_disables_only_eligible_timer_and_preserves_manual_holds(consumer):
    from backend.services.decision_projection import analysis_run_projection

    state, _ = _state(gate="round_acceptance", mandate=ResearchMandate(autonomy="legacy"))
    state.escalations.clear()
    publish_gate_presentation(state, "round_acceptance", wait_seconds=120)
    status = analysis_run_projection(state, consumer=consumer)
    if consumer == "cleanup_pending":
        assert status["run_state"] == "cleanup_pending"
        assert status["blocking"]["timer_unavailable"] == "cleanup_pending"
    else:
        assert status["run_state"] == "running"
        assert not status["blocking"].get("timer_unavailable")
    assert status["blocking"]["deadline_at"] is None and status["blocking"]["timeout_source"] is None

    publish_gate_presentation(state, "round_acceptance", wait_seconds=-1, hard_wait=True)
    manual = analysis_run_projection(state, consumer=consumer)
    assert manual["run_state"] == "needs_decision"
    assert not manual["blocking"].get("timer_unavailable")
    for terminal in (TaskStatus.PAUSED, TaskStatus.COMPLETED, TaskStatus.FAILED):
        state.status = terminal
        assert analysis_run_projection(state, consumer=consumer)["run_state"] == terminal.value
