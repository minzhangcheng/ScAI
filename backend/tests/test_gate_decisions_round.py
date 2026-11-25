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


@pytest.mark.asyncio
async def test_two_identical_supplementary_requests_then_separate_continue():
    workflow = _Harness()
    state = _state()
    workflow._supplementary_queue = deque([
        ("same request", "round"),
        ("same request", "round"),
    ])
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})
    actions = [record.action for record in state.gate_decision_records]
    assert actions == [
        {"action": "supplementary"},
        {"action": "supplementary"},
        {"action": "continue", "has_input": False},
    ]
    assert len({r.id for r in state.gate_decision_records}) == 3


@pytest.mark.asyncio
async def test_durable_supplementary_request_replay_keeps_one_record():
    workflow = _Harness()
    state = _state()
    state.sandbox_state = {
        "supplementary_requests_v1": {
            "supp_a": {"request_id": "supp_a", "target": "round"},
        },
    }
    workflow._supplementary_queue = deque([("supp_a", "round")])
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})
    supplementary = [
        record for record in state.gate_decision_records
        if record.action == {"action": "supplementary"}
    ]
    assert len(supplementary) == 1

    # Same durable request is re-enqueued after a crash/restore: the audit id
    # is retained even though the terminal continue was already recorded.
    workflow._continue_event.set()
    workflow._supplementary_queue.append(("supp_a", "round"))
    await workflow._wait_for_user_input({"analysis_state": state})
    supplementary = [
        record for record in state.gate_decision_records
        if record.action == {"action": "supplementary"}
    ]
    assert len(supplementary) == 1
    assert len([r for r in state.gate_decision_records
                if r.action.get("action") == "continue"]) == 1


@pytest.mark.asyncio
async def test_distinct_durable_requests_with_identical_text_record_twice():
    workflow = _Harness()
    state = _state()
    state.sandbox_state = {
        "supplementary_requests_v1": {
            "supp_a": {"request_id": "supp_a", "target": "round"},
            "supp_b": {"request_id": "supp_b", "target": "round"},
        },
    }
    workflow._supplementary_queue = deque([
        ("supp_a", "round"), ("supp_b", "round"),
    ])
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})
    supplementary = [
        record for record in state.gate_decision_records
        if record.action == {"action": "supplementary"}
    ]
    assert len(supplementary) == 2
    assert len({record.id for record in supplementary}) == 2


@pytest.mark.asyncio
async def test_legacy_raw_text_supplementary_requests_remain_distinct():
    workflow = _Harness()
    state = _state()
    workflow._supplementary_queue = deque([
        ("same raw text", "round"),
        ("same raw text", "round"),
    ])
    workflow._continue_event.set()
    await workflow._wait_for_user_input({"analysis_state": state})
    supplementary = [
        record for record in state.gate_decision_records
        if record.action == {"action": "supplementary"}
    ]
    assert len(supplementary) == 2
    assert len({record.id for record in supplementary}) == 2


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
