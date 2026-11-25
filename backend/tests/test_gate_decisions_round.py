"""Round-boundary gate decisions, timer rules, supplements, and stop suppression."""
import asyncio
import types
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.constants import PI_DECIDE_SIGNAL
from backend.models.schemas import AnalysisPhase, AnalysisState, TaskStatus
from backend.services.gate_decisions import begin_gate_context, gate_context
from backend.workflow.synthesis import SynthesisMixin


def record_round_click(state):
    """Represent an explicit click on the current published round question."""
    from backend.services.gate_receipts import answer_digest, record_pending_answer

    gate = "round_acceptance"
    context = gate_context(state, gate)
    if not context.get("presentation_revision") or context.get("terminal_recorded"):
        return
    text = state.pending_human_input or ""
    return record_pending_answer(
        state, gate, instance_id=context["instance_id"],
        presentation_revision=context["presentation_revision"], digest=answer_digest(text=text),
        text=text, actor="user", client_request_id=f"test-click-{context['presentation_revision']}",
    )


class _Harness(SynthesisMixin):
    def __init__(self):
        self.session_id = "s"
        self.config = types.SimpleNamespace(max_rounds=5)
        self._continue_event = asyncio.Event()
        self._supplementary_queue = deque()
        self.sent = []
        self.supplementary_targets = []

    async def _send_state_sync(self, state, change_type, **kwargs):
        self.sent.append((state.status, change_type))
        if change_type == "waiting_input" and self._continue_event.is_set() and not self._supplementary_queue:
            record_round_click(state)

    def _set_status(self, state, status):
        state.status = status

    async def _run_supplementary_analysis(self, state, req, target):
        self.supplementary_targets.append(target)
        self._continue_event.set()


def _state(**kw):
    values = dict(
        name="t", user_id="u", initial_instruction="o",
        current_round=2, analysis_phase=AnalysisPhase.INNOVATION,
        status=TaskStatus.WAITING_INPUT, round_wait_seconds=-1,
        plan_format="text",
    )
    values.update(kw)
    return AnalysisState(**values)


@pytest.mark.asyncio
async def test_user_continue_records_has_input():
    workflow = _Harness()
    state = _state(pending_human_input="more data")
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})
    record = state.gate_decision_records[0]
    assert record.gate == "round_acceptance"
    assert record.actor == "user"
    assert record.action == {"action": "continue", "has_input": True}


@pytest.mark.asyncio
async def test_user_continue_consumes_the_matching_stop_recommendation():
    from backend.models.schemas import RoundStopRecommendation

    workflow = _Harness()
    state = _state(pending_human_input="more data")
    state.round_loop.round_stop_recommendation = RoundStopRecommendation(
        round_number=2, lineage_id="main",
    )
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})
    assert state.round_loop.round_stop_recommendation.consumed is True


@pytest.mark.asyncio
async def test_user_continue_leaves_another_round_stop_untouched():
    from backend.models.schemas import RoundStopRecommendation

    workflow = _Harness()
    state = _state(pending_human_input="more data")
    state.round_loop.round_stop_recommendation = RoundStopRecommendation(
        round_number=7, lineage_id="main",
    )
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})
    assert state.round_loop.round_stop_recommendation.consumed is False


@pytest.mark.asyncio
async def test_gate_answer_leaves_same_round_stage2_recommendation_to_its_owner():
    from backend.models.schemas import RoundStopRecommendation
    from backend.services.gate_actions import apply_gate_action

    state = _state()
    begin_gate_context(state, "round_acceptance", round_number=2, stage="stage1")
    state.round_loop.round_stop_recommendation = RoundStopRecommendation(
        round_number=2, lineage_id="main", resume_stage="stage2",
    )
    result = apply_gate_action(
        state, "round_acceptance", {"action": "continue"},
        actor="user", decision_id="decision-stage1-continue",
    )
    assert result.applied is True
    # The Stage 1 -> Stage 2 same-round transition owner consumes this
    # recommendation together with the transition it commits.  Consuming it
    # at answer time would make that owner skip the transition.
    assert state.round_loop.round_stop_recommendation.consumed is False


@pytest.mark.asyncio
async def test_timeout_round_records_timer_continue():
    workflow = _Harness()
    state = _state(round_wait_seconds=0)
    await workflow._wait_for_user_input({"analysis_state": state})
    record = state.gate_decision_records[0]
    assert record.actor == "timer"
    assert record.action == {"action": "continue"}


@pytest.mark.asyncio
async def test_selected_direction_at_no_wait_records_no_timer():
    workflow = _Harness()
    state = _state(
        current_round=1, round_wait_seconds=0,
        analysis_phase=AnalysisPhase.INNOVATION,
        user_chosen_direction="A",
    )
    await workflow._wait_for_user_input({"analysis_state": state})
    assert state.gate_decision_records == []


@pytest.mark.asyncio
async def test_direction_no_wait_marks_timer_but_writes_no_continue():
    workflow = _Harness()
    state = _state(current_round=1, round_wait_seconds=0)
    await workflow._wait_for_user_input({"analysis_state": state})
    assert state.gate_decision_records == []
    assert gate_context(state, "direction")["delegated_by"] == "timer"
    assert state.user_chosen_direction == PI_DECIDE_SIGNAL


async def _exercise_supplementary_clicks(ids):
    from backend.tests.test_t4_supplementary_retirement import _request, _retire

    state = _state()
    pending = deque(ids)
    executed = []

    class Workflow(_Harness):
        async def _send_state_sync(self, st, change_type, **kwargs):
            self.sent.append((st.status, change_type))
            if change_type != "waiting_input":
                return
            ctx = gate_context(st, "round_acceptance")
            if not ctx.get("presentation_revision") or ctx.get("terminal_recorded"):
                return
            if pending:
                rid = pending.popleft()
                _request(st, rid, request_text="same request")
                _retire(st, rid)
                self._supplementary_queue.append((rid, "round"))
            else:
                record_round_click(st)
            self._continue_event.set()

        async def _run_supplementary_analysis(self, gs, rid, target):
            executed.append(rid)
            state.sandbox_state["supplementary_requests_v1"][rid]["status"] = "settled"

    workflow = Workflow()
    await asyncio.wait_for(workflow._wait_for_user_input({"analysis_state": state}), 2)
    return state, workflow, executed


@pytest.mark.asyncio
async def test_two_identical_supplementary_requests_then_separate_continue():
    state, workflow, executed = await _exercise_supplementary_clicks(["supp_a", "supp_b"])
    assert executed == ["supp_a", "supp_b"]
    assert [row.action for row in state.gate_decision_records] == [
        {"action": "supplementary"}, {"action": "supplementary"},
        {"action": "continue", "has_input": False},
    ]
    assert len({row.id for row in state.gate_decision_records}) == 3


@pytest.mark.asyncio
async def test_durable_supplementary_request_replay_keeps_one_record():
    from backend.services.supplementary_authority import supplementary_execution_authority

    state, workflow, executed = await _exercise_supplementary_clicks(["supp_a"])
    assert executed == ["supp_a"]
    # Replaying the old queue entry against the finished display cannot execute
    # or audit the request a second time.
    verdict = supplementary_execution_authority(
        state, "round_acceptance", gate_context(state, "round_acceptance"), "supp_a",
    )
    assert not verdict.accepted
    assert [r.action["action"] for r in state.gate_decision_records] == ["supplementary", "continue"]


@pytest.mark.asyncio
async def test_unadmitted_legacy_queue_text_never_executes_or_continues_the_gate():
    from backend.workflow.synthesis_parts.phases import _decide_round_wake, ROUND_WAKE_REWAIT

    workflow, state = _Harness(), _state()
    begin_gate_context(state, "round_acceptance", round_number=2, stage="round")
    from backend.services.gate_decisions import publish_gate_presentation
    ctx = publish_gate_presentation(state, "round_acceptance", wait_seconds=-1)
    workflow._supplementary_queue.extend([("same raw text", "round"), ("same raw text", "round")])
    outcome = await _decide_round_wake(workflow, {"analysis_state": state}, state,
        waited=(ctx["instance_id"], ctx["presentation_revision"]), outcome="signaled")
    assert outcome == ROUND_WAKE_REWAIT
    assert not workflow.supplementary_targets and not state.gate_decision_records


@pytest.mark.asyncio
async def test_round_target_supplement_at_direction_gate_audits_direction():
    workflow = _Harness()
    state = _state(current_round=1, round_wait_seconds=-1)
    state.sandbox_state = {
        "supplementary_requests_v1": {
            "supp_round": {"request_id": "supp_round", "target": "round"},
        },
    }
    begin_gate_context(
        state, "direction", round_number=1, stage="exploration",
        snapshot_id="snap-dir",
    )
    workflow._supplementary_queue = deque([("supp_round", "round")])
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})

    assert workflow.supplementary_targets == ["round"]
    records = state.gate_decision_records
    assert len(records) == 1
    assert records[0].gate == "direction"
    assert records[0].action == {"action": "supplementary"}
    assert records[0].snapshot_id == "snap-dir"


@pytest.mark.asyncio
async def test_stop_record_suppresses_round_continue():
    from backend.routes.lifecycle_parts import run_resume

    workflow = _Harness()
    state = _state()
    run_resume._record_stop_decision(
        state, "round_acceptance", {"action": "stop"},
    )
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})
    assert [r.action for r in state.gate_decision_records] == [{"action": "stop"}]


@pytest.mark.asyncio
async def test_integration_stop_records_once_and_pi_selection_is_separate():
    from backend.routes.lifecycle_parts import run_resume

    workflow = _Harness()
    state = _state(
        analysis_phase=AnalysisPhase.INTEGRATION,
        integration_gate_candidates=[{"direction": "A"}],
        round_wait_seconds=-1,
    )
    run_resume._record_stop_decision(
        state, "integration", {"action": "stop"},
    )
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})
    assert [r.action for r in state.gate_decision_records] == [{"action": "stop"}]
    assert gate_context(state, "integration")["delegated_by"] == "user"


@pytest.mark.asyncio
async def test_continue_record_carries_gate_snapshot():
    workflow = _Harness()
    state = _state()
    begin_gate_context(
        state, "round_acceptance", round_number=2,
        stage="innovation", snapshot_id="snap",
    )
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})
    assert state.gate_decision_records[0].snapshot_id == "snap"


def _stop_state(case):
    if case == "direction":
        return _state(current_round=1)
    if case == "integration":
        return _state(
            analysis_phase=AnalysisPhase.INTEGRATION,
            integration_gate_candidates=[{"direction": "A"}],
        )
    return _state()


@pytest.mark.asyncio
async def test_stop_route_branches_record_before_resume(monkeypatch):
    import backend.routes.lifecycle as lifecycle
    from backend.routes.lifecycle_parts import run_resume

    run_resume.bind_facade(lifecycle)
    cases = [
        ("round", _stop_state("round"), "round_acceptance",
         {"action": "stop"}),
        ("direction", _stop_state("direction"), "direction",
         {"action": "stop"}),
        ("integration", _stop_state("integration"), "integration",
         {"action": "stop"}),
        ("annotation", _state(status=TaskStatus.WAITING_ANNOTATION), "annotation",
         {"reason": "stop_and_summarize"}),
        ("plan", _state(status=TaskStatus.WAITING_PLAN_REVIEW), "plan_review",
         {"action": "stop", "reason": "stop_and_summarize"}),
    ]
    for case, state, gate, action in cases:
        if case == "annotation":
            from backend.models.schemas import AnnotationConfirmationState

            state.annotation_state = AnnotationConfirmationState(pending=True)
        if case == "plan":
            from backend.models.schemas import AnalysisPlan

            state.current_plan = AnalysisPlan(
                phase="exploration", stage="full", overview="x",
                body="# Plan\n\nQC.",
                cohort_declaration_draft={"scope": "full"},
                steps=[],
            )
        resume_calls = []

        async def fake_resume(*args, **kwargs):
            resume_calls.append([r.action for r in state.gate_decision_records])
            return None

        monkeypatch.setattr(run_resume, "_resume_workflow", fake_resume)
        bindings = SimpleNamespace(
            require_session_ownership=AsyncMock(return_value=state),
            workflows={},
        )
        monkeypatch.setattr(run_resume, "bindings", bindings)
        response = await run_resume._stop_analysis_locked(
            "s", "owner", SimpleNamespace(action="summarize"),
        )
        assert response.success is True
        assert resume_calls and resume_calls[0] == [action]
        record = state.gate_decision_records[0]
        assert record.gate == gate
        assert record.action == action


@pytest.mark.asyncio
async def test_stop_route_annotation_confirmed_guard(monkeypatch):
    import backend.routes.lifecycle as lifecycle
    from backend.routes.lifecycle_parts import run_resume
    from backend.models.schemas import AnnotationConfirmationState

    state = _state(status=TaskStatus.WAITING_ANNOTATION)
    state.annotation_state = AnnotationConfirmationState(
        pending=False, confirmed=True,
    )
    run_resume.bind_facade(lifecycle)
    monkeypatch.setattr(run_resume, "_resume_workflow", AsyncMock(return_value=None))
    monkeypatch.setattr(
        run_resume, "bindings",
        SimpleNamespace(
            require_session_ownership=AsyncMock(return_value=state),
            workflows={},
        ),
    )
    await run_resume._stop_analysis_locked(
        "s", "owner", SimpleNamespace(action="summarize"),
    )
    assert state.gate_decision_records == []


@pytest.mark.asyncio
@pytest.mark.parametrize("old_gate,old_round", [
    ("annotation", 2), ("plan_review", 2), ("round_acceptance", 1),
])
async def test_completed_other_gate_does_not_suppress_current_boundary(old_gate, old_round):
    from backend.services.gate_decisions import mark_gate_context

    state = _state(round_wait_seconds=0)
    begin_gate_context(state, old_gate, round_number=old_round)
    mark_gate_context(state, old_gate, presentation_resolved=True, stop_recorded=True)
    await _Harness()._wait_for_user_input({"analysis_state": state})
    assert [(r.gate, r.actor) for r in state.gate_decision_records] == [
        ("round_acceptance", "timer"),
    ]


@pytest.mark.asyncio
async def test_declared_restored_boundary_overrides_stale_active_pointer():
    from backend.constants import GATE_INTEGRATION_SELECTION
    from backend.services.gate_decisions import mark_gate_context

    state = _state(round_wait_seconds=0)
    begin_gate_context(state, "direction", round_number=2, stage="exploration")
    mark_gate_context(state, "direction", presentation_resolved=True, stop_recorded=True)
    await _Harness()._wait_for_user_input({
        "analysis_state": state, "semantic_gate": GATE_INTEGRATION_SELECTION,
    })
    assert gate_context(state, "integration")["delegated_by"] == "timer"
    assert state.gate_decision_records == []


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["direction", "integration"])
async def test_legacy_selection_expiry_rechecks_pause_and_answer_under_receipt_lock(gate):
    from backend.services.gate_decisions import begin_gate_context, publish_gate_presentation
    from backend.state import get_receipt_lock
    from backend.workflow.synthesis_parts import phases

    workflow = _Harness()
    state = _state(current_round=1, round_wait_seconds=0)
    begin_gate_context(state, gate, round_number=1, stage="exploration")
    shown = publish_gate_presentation(state, gate, wait_seconds=0)
    identity = (shown["instance_id"], shown["presentation_revision"])
    graph = {"analysis_state": state}
    lock = get_receipt_lock(state.id)
    async with lock:
        timer = asyncio.create_task(phases._commit_selection_timeout(workflow, graph, gate, identity, no_wait=True))
        await asyncio.sleep(0)
        assert not timer.done()
        state.status = TaskStatus.PAUSED
    assert await asyncio.wait_for(timer, 1) == phases.ROUND_WAKE_WAIT
    assert state.user_chosen_direction is None and state.status == TaskStatus.PAUSED
    state.status = TaskStatus.RUNNING
    state.user_chosen_direction = "chosen by user"
    assert await phases._commit_selection_timeout(workflow, graph, gate, identity, no_wait=True) == phases.ROUND_WAKE_RECORDED
    assert state.user_chosen_direction == "chosen by user"


# ---------------------------------------------------------------------------
# Nonlegacy timer: the expiry is decided under the shared receipt lock
# ---------------------------------------------------------------------------

GATE_ROUND = "round_acceptance"


class _NonlegacyHarness:
    """The workflow surface ``_nonlegacy_wait_gate`` drives."""

    def __init__(self, state):
        self.session_id = state.id
        self._continue_event = asyncio.Event()
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        self._pause_transition_event = asyncio.Event()
        self._pause_landing = False
        self._supplementary_queue = deque()
        self.sent = []
        self.pi_agent = None

    async def _send_state_sync(self, state, change_type, **kwargs):
        self.sent.append(change_type)

    def _set_status(self, state, status):
        state.status = status

    async def _run_supplementary_analysis(self, state, request_id, target):
        raise AssertionError("a timer wake must not start supplementary work")


def _nonlegacy_round_state(state_id):
    """A published, protocol-ready round question with its due clock."""
    from backend.models.schemas import ResearchMandate
    from backend.services.escalations import (
        build_safe_escalation, enqueue_escalation,
    )
    from backend.services.gate_decisions import (
        mark_gate_protocol_ready, publish_gate_presentation,
    )

    state = _state(
        id=state_id, current_round=1, round_wait_seconds=1,
        status=TaskStatus.WAITING_INPUT,
    )
    state.research_mandate = ResearchMandate(
        autonomy="tiered", soft_escalation_timeout_seconds=1,
    )
    begin_gate_context(state, GATE_ROUND, round_number=1, stage="stage1")
    publish_gate_presentation(state, GATE_ROUND, wait_seconds=1)
    row = build_safe_escalation(
        state, GATE_ROUND,
        reason="round_acceptance_policy",
        recommendation={"action": "continue"},
        mandate=state.research_mandate,
        context=gate_context(state, GATE_ROUND),
        why_asking="Should the round continue with the stored results?",
    )
    row = enqueue_escalation(state, row)
    mark_gate_protocol_ready(
        state, GATE_ROUND, ready=True,
        escalation_id=row.id,
        question_revision=row.question_revision,
        instance_id=row.gate_instance_id,
    )
    return state, row


def _expire(row):
    """Make the row's own clock due without sleeping for it."""
    from datetime import datetime, timedelta, timezone

    row.deadline_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    row.paused_remaining_seconds = None


def _timer_wakes(monkeypatch, phases):
    """Stand in for the wait: every wake reports an expired clock."""
    calls = []

    async def wait_for_escalation_or_pause(workflow, event, state, row):
        calls.append(None if row is None else row.id)
        return "timeout"

    monkeypatch.setattr(
        phases, "wait_for_escalation_or_pause",
        wait_for_escalation_or_pause,
    )
    return calls


async def _run_nonlegacy_gate(workflow, state):
    from backend.constants import GATE_ROUND_WAIT
    from backend.workflow.synthesis_parts import phases

    return await phases._nonlegacy_wait_gate(
        workflow, {"analysis_state": state}, state,
        GATE_ROUND_WAIT, GATE_ROUND,
        context=gate_context(state, GATE_ROUND),
        active_resolved=False,
    )


@pytest.mark.asyncio
async def test_nonlegacy_timer_yields_to_an_answer_committed_while_it_waited(
    monkeypatch,
):
    """A receipt that wins the lock is never overwritten by the expiry."""
    from backend.services.escalations import utcnow
    from backend.services.gate_actions import apply_gate_action
    from backend.services.gate_decisions import gate_decision_id
    from backend.state import get_receipt_lock
    from backend.workflow.synthesis_parts import phases

    state, row = _nonlegacy_round_state("nonlegacy-timer-race")
    _expire(row)
    workflow = _NonlegacyHarness(state)
    _timer_wakes(monkeypatch, phases)

    async def answer_in_the_lock():
        """The durable half of the row answer, as the answer route commits it."""
        result = apply_gate_action(
            state, GATE_ROUND, {"action": "continue"}, actor="user",
            decision_id=gate_decision_id(state, GATE_ROUND, "terminal"),
            escalation=row,
        )
        row.status = "answered"
        row.answered_by = "user"
        row.answer = {"action": "continue"}
        row.answered_at = utcnow()
        row.decision_id = result.record.id if result.record else None
        row.resolution_phase = "applied"
        await workflow._send_state_sync(state, "gate_answer_applied")

    lock = get_receipt_lock(state.id)
    await lock.acquire()
    try:
        timer = asyncio.create_task(_run_nonlegacy_gate(workflow, state))
        await asyncio.sleep(0.05)
        assert not timer.done(), (
            "the expiry must wait for the receipt lock the answer holds"
        )
        await answer_in_the_lock()
    finally:
        lock.release()

    await asyncio.wait_for(timer, 3)
    assert [
        (record.actor, dict(record.action or {}).get("action"))
        for record in state.gate_decision_records
    ] == [("user", "continue")]
    assert row.resolution_phase == "consumed"
    assert state.status == TaskStatus.RUNNING


@pytest.mark.asyncio
async def test_nonlegacy_timer_waits_out_a_landing_pause_then_decides_once(
    monkeypatch,
):
    """A due clock does not decide while the Pause lands; Resume expires it once."""
    from backend.workflow.synthesis_parts import phases

    state, row = _nonlegacy_round_state("nonlegacy-timer-pause")
    _expire(row)
    workflow = _NonlegacyHarness(state)
    _timer_wakes(monkeypatch, phases)
    workflow._pause_landing = True
    workflow._pause_transition_event.set()
    releases = []

    async def wait_until_resumed(workflow_, analysis_state):
        releases.append(True)
        workflow_._pause_landing = False
        workflow_._pause_transition_event.clear()

    monkeypatch.setattr(phases, "wait_until_resumed", wait_until_resumed)

    await asyncio.wait_for(_run_nonlegacy_gate(workflow, state), 3)
    assert releases == [True]
    assert [
        (record.actor, dict(record.action or {}).get("action"))
        for record in state.gate_decision_records
    ] == [("timer", "continue")]
    assert row.resolution_phase == "consumed"


@pytest.mark.asyncio
async def test_persisted_timed_out_recovery_needs_the_lock_and_no_deadline(
    monkeypatch,
):
    """A recorded timeout is recovered once, even without a deadline."""
    from backend.state import get_receipt_lock
    from backend.workflow.synthesis_parts import phases

    state, row = _nonlegacy_round_state("nonlegacy-timed-out-recovery")
    row.status = "timed_out"
    row.answered_by = "timer"
    row.answer = {"action": "continue"}
    row.resolution_phase = "received"
    row.deadline_at = None
    row.paused_remaining_seconds = None
    workflow = _NonlegacyHarness(state)
    waits = _timer_wakes(monkeypatch, phases)

    lock = get_receipt_lock(state.id)
    await lock.acquire()
    try:
        task = asyncio.create_task(_run_nonlegacy_gate(workflow, state))
        await asyncio.sleep(0.05)
        assert not task.done(), (
            "the persisted recovery must wait for the receipt lock"
        )
        assert not state.gate_decision_records
        assert row.resolution_phase == "received"
    finally:
        lock.release()

    await asyncio.wait_for(task, 3)
    assert waits == [], "a recovered decision is not a new wait"
    assert [
        (record.actor, dict(record.action or {}).get("action"))
        for record in state.gate_decision_records
    ] == [("timer", "continue")]
    assert row.resolution_phase == "consumed"
    assert state.status == TaskStatus.RUNNING


@pytest.mark.asyncio
async def test_replaced_nonlegacy_instance_returns_to_the_current_question(monkeypatch):
    from backend.services.gate_decisions import mark_gate_protocol_ready, publish_gate_presentation
    from backend.workflow.synthesis_parts import phases

    state, old = _nonlegacy_round_state("new-instance-during-wait")
    _expire(old)
    workflow = _NonlegacyHarness(state)
    replacement_waiting = asyncio.Event()

    async def change_display_then_wait(_workflow, event, current, row):
        if row is old:
            context = begin_gate_context(current, GATE_ROUND, round_number=2, stage="stage2")
            publish_gate_presentation(current, GATE_ROUND, wait_seconds=-1)
            new = row.model_copy(deep=True, update={
                "id": "new-question", "gate_instance_id": context["instance_id"], "deadline_at": None,
            })
            current.escalations.append(new)
            mark_gate_protocol_ready(current, GATE_ROUND, ready=True, escalation_id=new.id,
                                     question_revision=new.question_revision, instance_id=new.gate_instance_id)
            return "timeout"
        assert row.id == "new-question"
        replacement_waiting.set()
        await event.wait()

    monkeypatch.setattr(phases, "wait_for_escalation_or_pause", change_display_then_wait)
    task = asyncio.create_task(_run_nonlegacy_gate(workflow, state))
    try:
        await asyncio.wait_for(replacement_waiting.wait(), 1)
        assert not task.done() and not state.gate_decision_records
        assert old.status == "open" and state.status == TaskStatus.WAITING_INPUT
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
