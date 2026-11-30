"""Review-round regressions through the current owners (reviewer/budget/park)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    AnalysisPlan, AnalysisState, RunBudget, TaskStatus,
)
from backend.models.schema_parts.escalations import EscalationRequest
from backend.models.schema_parts.gate_decisions import EscalationQuestion
from backend.models.schema_parts.outputs import RoundResult
from backend.models.schema_parts.round_loop import (
    MidBatchPark, PendingDispatchIntent,
)
from backend.services import independent_review
from backend.services.escalations import (
    promote_next_queued_escalation,
)
from backend.services.independent_review import (
    ReviewerBusy, review_decision, review_is_agreement,
)
from backend.services.research_mandate import evaluate_predecision_triggers
from backend.services.run_budget_gate import (
    accepted_limitations,
)
from backend.workflow.agent_nodes.mid_batch import (
    persist_mid_batch_applied, persist_mid_batch_consumed,
)


def _state(**kwargs) -> AnalysisState:
    return AnalysisState(
        id="phase4-review-fix",
        name="Phase 4 review fix",
        user_id="owner",
        initial_instruction="test",
        plan_format="text",
        **kwargs,
    )


def _question(text: str = "Choose") -> EscalationQuestion:
    return EscalationQuestion(
        text=text,
        options=[
            {"label": "A", "description": "", "action": {"guidance": "A"}},
            {"label": "B", "description": "", "action": {"guidance": "B"}},
        ],
        recommended=0,
        why_asking="PI decision.",
        impact_if_wrong="Wrong guidance changes the batch.",
    )


class _Provider:
    model = "fake-supervisor"

    def __init__(self, *, outcome="agree", before_return=None):
        self.outcome = outcome
        self.calls = 0
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.before_return = before_return

    async def review_independent_decision(self, payload):
        self.calls += 1
        self.started.set()
        await self.release.wait()
        if self.before_return is not None:
            self.before_return()
        return {
            "outcome": self.outcome,
            "reasoning": "bounded review",
            "issues": [],
        }


class _WF:
    def __init__(self, provider=None):
        self.supervisor_agent = provider
        self.state_callback = None


async def _no_save(*args, **kwargs):
    return True


@pytest.mark.asyncio
async def test_reviewer_pending_and_settled_save_failures_do_not_apply(monkeypatch):
    calls = {"n": 0}

    async def failing_persist(workflow, state):
        calls["n"] += 1
        raise RuntimeError("save failed")

    monkeypatch.setattr(independent_review, "_persist", failing_persist)
    provider = _Provider()
    wf = _WF(provider)
    state = _state(status=TaskStatus.RUNNING)
    state.independent_reviewer_enabled = True
    with pytest.raises(RuntimeError):
        await review_decision(
            wf, state, kind="direction",
            proposal={"action": {"action": "select"}},
            gate="direction", gate_instance_id="gate-1",
            round_number=1, mandate=state.research_mandate,
            owner_cursor={"p": 1},
        )
    assert provider.calls == 0

    # Let the pending attempt commit, but fail the settled-result save. The
    # transaction must leave the exact attempt pending rather than settled.
    calls["n"] = 0

    async def fail_after_pending(workflow, state):
        calls["n"] += 1
        if calls["n"] == 1:
            return state
        raise RuntimeError("settled save failed")

    monkeypatch.setattr(
        independent_review, "_persist", fail_after_pending,
    )
    provider = _Provider()
    provider.release.set()
    wf = _WF(provider)
    state = _state(status=TaskStatus.RUNNING)
    state.independent_reviewer_enabled = True
    with pytest.raises(RuntimeError):
        await review_decision(
            wf, state, kind="direction",
            proposal={"action": {"action": "select"}},
            gate="direction", gate_instance_id="gate-1",
            round_number=1, mandate=state.research_mandate,
            owner_cursor={"p": 2},
        )
    assert provider.calls == 1
    assert state.independent_reviews[-1].status == "pending"


@pytest.mark.asyncio
async def test_reviewer_late_stop_settles_cancelled_and_not_applied(monkeypatch):
    from backend.state import sessions

    async def persist(workflow, state):
        return state

    monkeypatch.setattr(independent_review, "_persist", persist)
    state = _state(status=TaskStatus.RUNNING)
    state.independent_reviewer_enabled = True
    sessions[state.id] = state
    try:
        provider = _Provider(before_return=lambda: setattr(
            state, "status", TaskStatus.STOPPED,
        ))
        provider.release.set()
        record = await review_decision(
            _WF(provider), state, kind="direction",
            proposal={"action": {"action": "select"}},
            gate="direction", gate_instance_id="gate-stop",
            round_number=1, mandate=state.research_mandate,
            owner_cursor={"p": 3},
        )
    finally:
        sessions.pop(state.id, None)
    assert record is not None
    assert record.status == "cancelled"
    assert record.outcome == "agree"
    assert record.stale_reason
    assert not review_is_agreement(record)


@pytest.mark.asyncio
async def test_reviewer_state_replacement_is_not_overwritten(monkeypatch):
    from backend.state import sessions

    state = _state(status=TaskStatus.RUNNING)
    state.independent_reviewer_enabled = True
    replacement = state.model_copy(deep=True)
    sessions[state.id] = replacement
    try:
        with pytest.raises(ReviewerBusy):
            await review_decision(
                _WF(_Provider()), state, kind="direction",
                proposal={"action": {"action": "select"}},
                gate="direction", gate_instance_id="gate-replaced",
                round_number=1, mandate=state.research_mandate,
                owner_cursor={"p": 4},
            )
    finally:
        sessions.pop(state.id, None)


@pytest.mark.asyncio
async def test_disabled_reviewer_capture_is_prospective_and_not_reviewed(monkeypatch):
    from backend.state import sessions

    monkeypatch.setattr(independent_review, "_persist", _no_save)
    state = _state(status=TaskStatus.RUNNING)
    state.independent_reviewer_enabled = False
    sessions[state.id] = state
    provider = _Provider()
    wf = _WF(provider)
    try:
        assert await review_decision(
            wf, state, kind="direction",
            proposal={"action": {"action": "select"}},
            gate="direction", gate_instance_id="gate-disabled",
            round_number=1, mandate=state.research_mandate,
            owner_cursor={"p": 5},
        ) is None
        assert provider.calls == 0
        assert state.independent_reviews
        captured = state.independent_reviews[-1]
        assert captured.reviewer_enabled_snapshot is False
        assert captured.status == "cancelled"

        state.independent_reviewer_enabled = True
        assert await review_decision(
            wf, state, kind="direction",
            proposal={"action": {"action": "select"}},
            gate="direction", gate_instance_id="gate-disabled",
            round_number=1, mandate=state.research_mandate,
            owner_cursor={"p": 5},
        ) is None
        assert provider.calls == 0
    finally:
        sessions.pop(state.id, None)


def test_reviewer_availability_materializes_configured_supervisor():
    from backend.services.independent_review import reviewer_available

    state = _state(status=TaskStatus.RUNNING)
    state.independent_reviewer_enabled = True
    materialized = _Provider()

    class _WF:
        supervisor_agent = None

        def ensure_agent_ready(self, agent_name):
            assert agent_name == "supervisor"
            self.supervisor_agent = materialized
            return True

    assert reviewer_available(_WF(), state) is True
    materialized.model = ""
    assert reviewer_available(_WF(), state) is False


@pytest.mark.asyncio
async def test_live_duplicate_review_is_busy_with_one_provider_call(monkeypatch):
    from backend.state import sessions

    async def persisted(workflow, state):
        return state

    monkeypatch.setattr(independent_review, "_persist", persisted)
    state = _state(status=TaskStatus.RUNNING)
    state.independent_reviewer_enabled = True
    sessions[state.id] = state
    provider = _Provider()
    wf = _WF(provider)
    try:
        first = asyncio.create_task(review_decision(
            wf, state, kind="direction",
            proposal={"action": {"action": "select"}},
            gate="direction", gate_instance_id="gate-busy",
            round_number=1, mandate=state.research_mandate,
            owner_cursor={"p": 6},
        ))
        await provider.started.wait()
        with pytest.raises(ReviewerBusy):
            await review_decision(
                wf, state, kind="direction",
                proposal={"action": {"action": "select"}},
                gate="direction", gate_instance_id="gate-busy",
                round_number=1, mandate=state.research_mandate,
                owner_cursor={"p": 6},
            )
        provider.release.set()
        record = await first
    finally:
        sessions.pop(state.id, None)
    assert provider.calls == 1
    assert record.status == "settled"


def test_readiness_assessment_failure_is_a_hard_user_trigger(monkeypatch):
    import backend.services.conclusion_readiness as readiness

    state = _state(current_round=1)
    state.claims = []
    state.round_results = [
        RoundResult(round_number=1, phase="innovation", claim_ids=[]),
    ]

    def explode(*args, **kwargs):
        raise RuntimeError("corrupt relations")

    monkeypatch.setattr(readiness, "assess_conclusion_readiness", explode)
    trigger = evaluate_predecision_triggers(
        state, "round_acceptance", state.research_mandate,
    )
    assert trigger is not None
    assert trigger["code"] == "conclusion_not_ready"
    assert "assessment_unavailable" in trigger["detail"]


def test_queued_midbatch_and_run_budget_rows_promote_by_owner():
    state = _state(current_round=2)
    state.escalations = [
        EscalationRequest(
            id="open-other", context="gate", gate="annotation",
            question=_question("other"), status="open",
        ),
        EscalationRequest(
            id="mid-queued", context="mid_batch", gate=None,
            dispatch_id="dispatch-1", question=_question("mid"),
            status="queued",
        ),
        EscalationRequest(
            id="budget-queued", context="gate", gate="round_acceptance",
            question=_question("budget"), status="queued",
            result_summary={
                "subcontext": "run_budget",
                "admission_identity": {
                    "origin_lineage_id": "main", "round_number": 3,
                },
                "resume_target": "initialize_round",
                "fingerprint": "fp",
            },
        ),
    ]
    park = MidBatchPark(
        id="park-1", park_key="k", dispatch_id="dispatch-1",
        round_number=2, stage="stage1", question=_question("mid"),
        checkpoint_name="cp", escalation_id="mid-queued",
    )
    state.round_loop.mid_batch_parks = [park]
    state.round_loop.pending_mid_batch_park_id = park.id
    state.escalations[0].status = "answered"
    promoted = promote_next_queued_escalation(state)
    assert promoted is state.escalations[1]
    state.escalations[0].status = "withdrawn"
    state.escalations[1].status = "withdrawn"
    promoted = promote_next_queued_escalation(state)
    assert promoted is state.escalations[2]


def test_queued_timer_starts_only_when_the_row_opens():
    from datetime import timedelta

    from backend.services.escalations import (
        enqueue_escalation, utcnow,
    )

    state = _state()
    state.escalations = []
    # The first row's captured owner is the current plan-review instance; the
    # queued row's instance only becomes current after the overwrite below.
    state.pending_gate_context = {
        "plan_review": {
            "instance_id": "g1", "terminal_recorded": False,
            "stop_recorded": False,
        },
    }
    open_row = EscalationRequest(
        id="open-row", context="gate", gate="plan_review",
        gate_instance_id="g1", question=_question("open"),
        soft_timeout_seconds=300,
    )
    queued = EscalationRequest(
        id="queued-row", context="gate", gate="plan_review",
        gate_instance_id="g2", question=_question("queued"),
        soft_timeout_seconds=30,
    )
    enqueue_escalation(state, open_row)
    enqueue_escalation(state, queued)
    assert open_row.status == "open" and open_row.deadline_at is not None
    assert queued.status == "queued"
    assert queued.deadline_at is None
    first_deadline = open_row.deadline_at

    # A duplicate enqueue cannot extend an already running timer.
    enqueue_escalation(state, open_row)
    assert open_row.deadline_at == first_deadline

    state.pending_gate_context = {
        "plan_review": {
            "instance_id": "g2", "terminal_recorded": False,
            "stop_recorded": False,
        },
    }
    # Even an old queued row that still carried an absolute deadline gets the
    # full captured answer window the first time it is promoted.
    queued.deadline_at = utcnow() - timedelta(seconds=500)
    open_row.status = "answered"
    before = utcnow()
    promoted = promote_next_queued_escalation(state)
    assert promoted is queued
    assert queued.status == "open"
    remaining = (queued.deadline_at - before).total_seconds()
    assert 28 <= remaining <= 31


@pytest.mark.asyncio
async def test_cross_owner_promotion_is_saved_and_published():
    from datetime import timedelta

    from backend.services.escalations import (
        batch_review_context_key, utcnow,
    )
    from backend.workflow.agent_nodes.text_plan_batch import (
        _wait_for_batch_answer,
    )

    state = _state(status=TaskStatus.WAITING_INPUT)
    plan_row = EscalationRequest(
        id="plan-row", context="gate", gate="plan_review",
        gate_instance_id="g1", question=_question("plan"),
        status="queued", soft_timeout_seconds=30,
    )
    plan_row.created_at = utcnow() - timedelta(seconds=60)
    batch_row = EscalationRequest(
        id="batch-row", context="batch_review", dispatch_id="d1",
        review_id="r1", question=_question("batch"), status="queued",
    )
    state.escalations = [plan_row, batch_row]
    key = batch_review_context_key("d1", "r1")
    state.pending_gate_context = {
        "plan_review": {
            "instance_id": "g1", "terminal_recorded": False,
            "stop_recorded": False,
        },
        key: {
            "ready": False, "terminal_recorded": False,
            "stop_recorded": False,
        },
    }
    saved = []

    async def state_callback(saved_state, force=False):
        saved.append(saved_state.model_dump(mode="json"))
        return True

    class Harness:
        _pause_event = asyncio.Event()
        _send_state_sync = AsyncMock()

    harness = Harness()
    harness.state_callback = state_callback
    harness._pause_event.set()
    try:
        await asyncio.wait_for(
            _wait_for_batch_answer(harness, state, batch_row, None),
            timeout=0.2,
        )
    except asyncio.TimeoutError:
        pass
    # The batch owner keeps waiting on its own queued row, but the shared queue
    # promoted a different owner's question: that promotion must be durable and
    # published before it is exposed, not left as in-memory-only state.
    assert plan_row.status == "open"
    assert plan_row.deadline_at is not None
    assert batch_row.status == "queued"
    # A generic gate row must also point its gate protocol at the now-open
    # question; otherwise the UI can see an escalation nobody is allowed to
    # answer.
    plan_context = state.pending_gate_context["plan_review"]
    assert plan_context["protocol_ready"] is True
    assert plan_context["escalation_id"] == "plan-row"
    assert int(plan_context["question_revision"]) == plan_row.question_revision
    assert saved, "the promoted question was never persisted"
    persisted = next(
        item for item in saved[-1]["escalations"] if item["id"] == "plan-row"
    )
    assert persisted["status"] == "open"
    persisted_context = saved[-1]["pending_gate_context"]["plan_review"]
    assert persisted_context["protocol_ready"] is True
    assert persisted_context["escalation_id"] == "plan-row"
    harness._send_state_sync.assert_awaited()
    change_types = [
        call.args[1] for call in harness._send_state_sync.await_args_list
    ]
    assert "gate_protocol_ready" in change_types

    # Publishing the same promotion again is idempotent: it neither duplicates
    # the escalation row nor loses the ready projection.
    from backend.workflow.agent_nodes.text_plan_batch import (
        publish_promoted_question,
    )

    saved.clear()
    await publish_promoted_question(harness, state, plan_row)
    assert sum(
        1 for item in state.escalations if item.id == "plan-row"
    ) == 1
    assert state.pending_gate_context["plan_review"][
        "protocol_ready"
    ] is True
    assert saved and saved[-1]["pending_gate_context"]["plan_review"][
        "escalation_id"
    ] == "plan-row"


@pytest.mark.asyncio
async def test_run_budget_cross_owner_promotion_rolls_back_when_save_refuses():
    """A refused save must undo the promotion, not leak an unsaved open row."""
    from datetime import timedelta

    from backend.services.escalations import utcnow
    from backend.workflow.agent_nodes.run_budget_gate import (
        run_budget_gate_node,
    )

    state = _state(status=TaskStatus.WAITING_INPUT)
    plan_row = EscalationRequest(
        id="plan-row", context="gate", gate="plan_review",
        gate_instance_id="g1", question=_question("plan"),
        status="queued", soft_timeout_seconds=30,
    )
    plan_row.created_at = utcnow() - timedelta(seconds=60)
    budget_row = EscalationRequest(
        id="budget-queued", context="gate", gate="round_acceptance",
        question=_question("budget"), status="queued",
        result_summary={
            "subcontext": "run_budget",
            "admission_identity": {
                "origin_lineage_id": "main", "round_number": 3,
            },
            "resume_target": "initialize_round",
            "fingerprint": "fp",
        },
    )
    state.escalations = [plan_row, budget_row]
    state.pending_gate_context = {
        "plan_review": {
            "instance_id": "g1", "terminal_recorded": False,
            "stop_recorded": False,
        },
    }

    async def refusing_state_callback(saved_state, force=False):
        return False

    class Harness:
        _send_state_sync = AsyncMock()
        state_callback = refusing_state_callback

        def _set_status(self, analysis_state, status):
            analysis_state.status = status

    with pytest.raises(RuntimeError, match="could not be saved"):
        await run_budget_gate_node(Harness(), {"analysis_state": state})
    # The promotion and its ready projection belong to the same transaction:
    # both must be rolled back when the forced save refuses.
    assert plan_row.status == "queued"
    assert plan_row.deadline_at is None
    assert state.pending_gate_context["plan_review"].get(
        "protocol_ready",
    ) is not True
    assert state.pending_gate_context["plan_review"].get(
        "escalation_id",
    ) in (None, "")


@pytest.mark.asyncio
async def test_promoted_question_without_gate_context_is_rejected():
    """No publishable gate projection means fail closed, never a silent open row."""
    from backend.services.state_transaction import StateTransaction
    from backend.workflow.agent_nodes.text_plan_batch import (
        publish_promoted_question,
    )

    state = _state()
    plan_row = EscalationRequest(
        id="plan-row", context="gate", gate="plan_review",
        gate_instance_id="g1", question=_question("plan"), status="queued",
    )
    state.escalations = [plan_row]
    transaction = StateTransaction(state)
    # Simulate the promotion performed by promote_next_queued_escalation.
    plan_row.status = "open"

    class Harness:
        _send_state_sync = AsyncMock()

        async def state_callback(self, saved_state, force=False):
            return True

    with pytest.raises(RuntimeError, match="no usable gate context"):
        await publish_promoted_question(
            Harness(), state, plan_row, transaction,
        )
    assert plan_row.status == "queued"
    Harness._send_state_sync.assert_not_awaited()


@pytest.mark.asyncio
async def test_integration_cross_owner_promotion_publishes_readiness():
    """Integration as waiter must publish another owner's promoted question."""
    from datetime import timedelta

    from backend.services.escalations import utcnow
    from backend.workflow.integration import _wait_for_integration_answer

    state = _state(status=TaskStatus.WAITING_INPUT)
    plan_row = EscalationRequest(
        id="plan-row", context="gate", gate="plan_review",
        gate_instance_id="g1", question=_question("plan"),
        status="queued", soft_timeout_seconds=30,
    )
    plan_row.created_at = utcnow() - timedelta(seconds=60)
    integration_row = EscalationRequest(
        id="integ-row", context="gate", gate="integration",
        gate_instance_id="g-int", question=_question("integration"),
        status="queued",
    )
    state.escalations = [plan_row, integration_row]
    state.pending_gate_context = {
        "plan_review": {
            "instance_id": "g1", "terminal_recorded": False,
            "stop_recorded": False,
        },
        "integration": {
            "instance_id": "g-int", "integration_readiness": True,
            "protocol_ready": False, "terminal_recorded": False,
            "stop_recorded": False,
        },
    }
    saved = []

    async def state_callback(saved_state, force=False):
        saved.append(saved_state.model_dump(mode="json"))
        return True

    class Harness:
        _pause_event = asyncio.Event()
        _send_state_sync = AsyncMock()
        _restore_superseded = False

    harness = Harness()
    harness.state_callback = state_callback
    harness._pause_event.set()
    try:
        await asyncio.wait_for(
            _wait_for_integration_answer(
                harness, state, integration_row,
                what="integration readiness",
            ),
            timeout=0.2,
        )
    except asyncio.TimeoutError:
        pass
    assert plan_row.status == "open"
    assert plan_row.deadline_at is not None
    assert integration_row.status == "queued"
    plan_context = state.pending_gate_context["plan_review"]
    assert plan_context["protocol_ready"] is True
    assert plan_context["escalation_id"] == "plan-row"
    # The integration gate's own projection is untouched by another gate's
    # promotion.
    assert state.pending_gate_context["integration"]["protocol_ready"] is False
    assert saved
    assert saved[-1]["pending_gate_context"]["plan_review"][
        "protocol_ready"
    ] is True
    change_types = [
        call.args[1] for call in harness._send_state_sync.await_args_list
    ]
    assert "gate_protocol_ready" in change_types


@pytest.mark.asyncio
async def test_run_budget_answer_persists_structured_limitations(monkeypatch):
    from backend.routes import interaction
    from backend.services.run_budget import budget_policy_digest

    state = _state(status=TaskStatus.WAITING_INPUT)
    row = EscalationRequest(
        id="budget-row", context="gate", gate="round_acceptance",
        question=_question("budget"), status="open",
        result_summary={
            "subcontext": "run_budget", "phase": "ready", "ready_question_revision": 1,
            "issues": [{
                "limit_kind": "wall_clock",
                "code": "wall_clock_budget_exhausted",
            }],
            "admission_identity": {
                "origin_lineage_id": "main",
                "round_number": 0,
            },
            "policy_digest": budget_policy_digest(state.research_mandate),
            "resume_target": "initialize_round",
            "budget_scope": "r2:stage1",
            "stage": "stage1",
        },
    )
    state.escalations = [row]
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    response = await interaction._answer_run_budget_locked(
        state.id, state, row,
        action={"action": "accept_run_budget_limitations"},
    )
    assert response.success is True
    assert row.result_summary["remaining_limitations"] == [
        "wall_clock_budget_exhausted"
    ]
    assert accepted_limitations(state, row) == [
        "wall_clock_budget_exhausted"
    ]


@pytest.mark.asyncio
async def test_executor_step_budget_uses_captured_dispatch_mandate(monkeypatch):
    from backend.agents.bioinformatics import executor_loop

    state = _state(status=TaskStatus.RUNNING)
    state.budget_usage.accumulated_active_seconds = 120
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=100)
    captured = state.research_mandate.model_copy(deep=True)
    captured.budget = RunBudget(max_wall_clock_minutes=1)
    calls = {"start": 0}

    async def should_not_start(context):
        calls["start"] += 1
        return SimpleNamespace(response=None, exit=None)

    async def budget_result(context, issues):
        return {"status": "budget_exhausted", "issues": issues}

    monkeypatch.setattr(executor_loop, "start_turn", should_not_start)
    monkeypatch.setattr(executor_loop, "budget_exhausted_result", budget_result)
    context = SimpleNamespace(
        agent=SimpleNamespace(
            _pause_event=asyncio.Event(),
            _pause_turn_lock=asyncio.Lock(),
        ),
        analysis_state=state,
        step_count=0,
        max_steps=1,
        completed=False,
        mandate_snapshot=captured,
    )
    context.agent._pause_event.set()
    result = await executor_loop.run_turn_loop(context)
    assert result["status"] == "budget_exhausted"
    assert calls["start"] == 0
    assert result["issues"][0]["limit_kind"] == "wall_clock"


def test_results_only_scrub_settles_parks_dispatch_and_clock():
    from backend.services.adata_checkpoints import (
        scrub_runtime_dependent_state,
    )

    payload = {
        "id": "scrub-test",
        "round_loop": {
            "additional_execution_dispatches": [{
                "dispatch_id": "parked-dispatch", "state": "parked",
            }],
            "mid_batch_parks": [{
                "id": "parked-park", "status": "answered",
            }],
            "pending_mid_batch_park_id": "parked-park",
        },
        "budget_usage": {
            "accumulated_active_seconds": 5.0,
            "active_since": "2026-01-01T00:00:00+00:00",
            "parked_reasons": {},
        },
        "escalations": [],
    }
    scrubbed = scrub_runtime_dependent_state(payload)
    dispatch = scrubbed["round_loop"]["additional_execution_dispatches"][0]
    assert dispatch["state"] == "failed"
    assert dispatch["outcome_uncertain"] is True
    assert dispatch["runtime_resume_available"] is False
    assert scrubbed["round_loop"]["mid_batch_parks"][0]["status"] == "uncertain"
    assert scrubbed["round_loop"]["pending_mid_batch_park_id"] is None
    usage = scrubbed["budget_usage"]
    assert usage["accumulated_active_seconds"] == 5.0
    assert usage["active_since"] is None
    assert "results_only_export" in usage["parked_reasons"]


@pytest.mark.asyncio
async def test_run_budget_gate_grant_resumes_exact_pre_admission_owner():
    from backend.workflow.agent_nodes.run_budget_gate import run_budget_gate_node
    from backend.services.run_budget import budget_policy_digest

    state = _state(current_round=1, status=TaskStatus.WAITING_INPUT)
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 120
    row = EscalationRequest(
        id="budget-grant", context="gate", gate="round_acceptance",
        gate_instance_id="runbudget-1", round_number=2,
        question=_question("extend?"), status="answered",
        answered_by="user",
        answer={
            "action": "extend_run_budget",
            "limit_kind": "wall_clock",
            "extra_wall_clock_minutes": 30,
        },
        result_summary={
            "subcontext": "run_budget",
            "resume_target": "initialize_round",
            "budget_scope": "r2:stage1",
            "policy_digest": budget_policy_digest(state.research_mandate),
            "issues": [{
                "limit_kind": "wall_clock",
                "code": "wall_clock_budget_exhausted",
                "base_limit_minutes": 1,
            }],
            "admission_identity": {
                "origin_lineage_id": "main", "round_number": 2,
            },
        },
    )
    state.escalations = [row]

    class _WF:
        async def _send_state_sync(self, *args, **kwargs):
            return None

        def _set_status(self, analysis_state, status):
            analysis_state.status = status

    result = await run_budget_gate_node(_WF(), {"analysis_state": state})
    assert result["_resume_loop_target"] == "initialize_round"
    grant = state.round_loop.budget_extensions[-1]
    assert grant.limit_kind == "wall_clock"
    assert grant.extra_wall_clock_minutes == 30
    assert row.resolution_phase == "consumed"


@pytest.mark.asyncio
async def test_dispatch_wall_budget_refusal_creates_resumable_gate_without_dispatch():
    from backend.workflow.agent_nodes.bioinformatics_dispatch import (
        _bind_bioinformatics_dispatch_boundary,
    )

    state = _state(current_round=2)
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=1)
    state.budget_usage.accumulated_active_seconds = 120
    state.current_plan = AnalysisPlan(
        id="plan-stage1", phase="exploration", stage="stage1",
        body="# Plan", status="approved", approved_by="co_pi",
        cohort_declaration_id="cohort-1",
    )
    intent = PendingDispatchIntent(
        dispatch_id="refused-dispatch", plan_id="plan-stage1",
        plan_version="plan-stage1", stage="stage1",
        budget_scope="r2:stage1", kind="additional",
        mandate_snapshot=state.research_mandate.model_copy(deep=True),
    )
    state.round_loop.pending_text_revision_dispatch = intent

    async def _persist():
        return True

    blocked = await _bind_bioinformatics_dispatch_boundary(
        SimpleNamespace(session_id="s"), {}, state, "stage1", _persist,
    )
    assert blocked is not None
    assert blocked.get("run_budget_gate") is True
    assert not any(
        record.dispatch_id == "refused-dispatch"
        for record in state.round_loop.additional_execution_dispatches
    )
    row = next(
        item for item in state.escalations
        if (item.result_summary or {}).get("subcontext") == "run_budget"
    )
    assert row.result_summary["resume_target"] == "bioinformatics_analysis"
    assert row.result_summary["budget_scope"] == "r2:stage1"
    assert state.round_loop.pending_text_revision_dispatch is intent


def test_direction_usage_uses_visible_inherited_admissions_only():
    from backend.services.run_budget import (
        direction_rounds_used, record_direction_admission,
    )

    state = _state(current_round=2)
    state.restore_branch_id = "child"
    state.round_results = [RoundResult(
        round_number=2, phase="innovation", lineage_id="child",
        inherited_from_lineage_id="main", claim_ids=[],
    )]
    # The cloned result grants the exact inherited (main, 2) scope.
    record_direction_admission(
        state, origin_lineage_id="main", round_number=2,
        budget_policy_digest="d",
    )
    # A sibling branch record is not bound by that inherited scope.
    record_direction_admission(
        state, origin_lineage_id="sibling", round_number=2,
        budget_policy_digest="d",
    )
    assert direction_rounds_used(state) == 1


def test_conclusion_limitation_is_rendered_as_report_caution():
    from backend.services.independent_review import report_material
    from backend.services.report.quality import build_quality_disclosures

    state = _state()
    state.sandbox_state = {
        "conclusion_limitations": [{
            "trigger": "conclusion_not_ready",
            "detail": "claim c1 has no status reason",
            "round_number": 1,
            "lineage_id": "main",
            "accepted_by": "user",
        }],
    }
    material = report_material(state, "main")
    assert material["conclusion_limitations"][0]["trigger"] == (
        "conclusion_not_ready"
    )
    quality = build_quality_disclosures(state)
    assert any(
        "conclusion-readiness" in caution
        for caution in quality["cautions"]
    )


def test_report_budget_projection_freezes_active_interval():
    from datetime import datetime, timedelta, timezone
    from backend.services.run_budget import report_projection

    state = _state()
    state.research_mandate.budget = RunBudget(max_wall_clock_minutes=10)
    state.budget_usage.accumulated_active_seconds = 5.0
    state.budget_usage.active_since = datetime.now(timezone.utc) - timedelta(
        seconds=60
    )
    first = report_projection(state, state.research_mandate)
    second = report_projection(state, state.research_mandate)
    assert first == second
    assert first["accumulated_active_seconds"] >= 60.0
    assert first["report_frozen_at"] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("answer_action", [
    {"guidance": "use A"},
    {"action": "request_plan_revision", "requested_change": "Use paired design"},
])
async def test_real_executor_midbatch_checkpoint_resume_is_exact(
    monkeypatch, tmp_path, answer_action,
):
    from backend.agents import bioinformatics_agent as facade
    from backend.agents.bioinformatics import executor_loop
    from backend.agents.bioinformatics_agent import BioinformaticsAgent
    from backend.models.schemas import AnalysisStep
    from backend.tests.test_bioinfo_context_scopes import _bare_agent
    from backend.utils.settings_provider import BudgetedTextDispatch

    revision_requested = (
        answer_action.get("action") == "request_plan_revision"
    )
    answer_text = (
        str(answer_action.get("requested_change"))
        if revision_requested else "use A"
    )
    agent = _bare_agent(monkeypatch, tmp_path)
    agent.session_id = "phase4-checkpoint-resume"
    agent.sandbox.save_session = AsyncMock(return_value=True)
    agent.sandbox.runtime_revision = 1
    client = SimpleNamespace()
    monkeypatch.setattr(
        BioinformaticsAgent, "llm_client",
        property(lambda self: client),
    )
    agent._apply_context_budget = AsyncMock(
        side_effect=lambda messages, **kwargs: BudgetedTextDispatch(
            messages=messages, report=None, max_tokens=None,
        )
    )
    agent._acknowledge_context_budget = AsyncMock()
    executor_loop.bind_facade(facade)
    state = _state(status=TaskStatus.RUNNING)
    state.id = "phase4-checkpoint-resume"
    state.current_round = 1
    context = await executor_loop.prepare_loop_context(
        agent, state, "Run the batch", max_steps=5,
        resume_from_checkpoint=False, dispatch_id="dispatch-mid",
    )
    assert context.plan_revision_needed is False
    context.messages.append({
        "role": "tool", "tool_call_id": "call-mid",
        "content": "[Parked for PI input.]",
    })
    context.analysis_log.append(AnalysisStep(
        step_number=context.step_count, step_type="consult_pi",
        tool_call_id="call-mid", pi_question="Which method?",
        pi_response="Awaiting PI answer before this consultation can continue.",
    ))
    binding = {
        "park_id": "park-mid", "park_key": "key-mid",
        "dispatch_id": "dispatch-mid", "plan_id": "", "plan_version": "",
        "round_number": 1, "lineage_id": "main", "stage": "full",
        "question_digest": "qdigest", "tool_call_id": "call-mid",
        "executed_tool_ids": [],
        "runtime_identity": {"step_count": context.step_count},
    }
    await context.save_checkpoint(
        "step_mid_park", save_sandbox=False,
        mid_batch_binding=binding, mandatory_runtime_pair=True,
    )
    question = _question("Which method?")
    row = EscalationRequest(
        id="mid-row", context="mid_batch", gate=None,
        dispatch_id="dispatch-mid", question=question, status="answered",
        answered_by="user", answer=dict(answer_action),
        result_summary={"subcontext": "mid_batch", "park_id": "park-mid"},
    )
    park = MidBatchPark(
        id="park-mid", park_key="key-mid", dispatch_id="dispatch-mid",
        round_number=1, stage="full", question=question,
        checkpoint_name="step_mid_park", escalation_id=row.id,
        tool_call_id="call-mid", status="answered",
        resolution_phase="received", answer_digest="adigest",
        answer_action=dict(answer_action),
    )
    state.escalations = [row]
    state.round_loop.mid_batch_parks = [park]
    state.round_loop.pending_mid_batch_park_id = park.id
    applied = AsyncMock()
    consumed = AsyncMock()
    monkeypatch.setattr(
        "backend.workflow.agent_nodes.mid_batch.persist_mid_batch_applied",
        applied,
    )
    monkeypatch.setattr(
        "backend.workflow.agent_nodes.mid_batch.persist_mid_batch_consumed",
        consumed,
    )
    resumed = await executor_loop.prepare_loop_context(
        agent, state, "Run the batch", max_steps=5,
        resume_from_checkpoint=True, dispatch_id="dispatch-mid",
        mid_batch_resume={
            "park_id": "park-mid",
            "checkpoint_name": "step_mid_park",
            "question_digest": "qdigest",
            "dispatch_id": "dispatch-mid",
            "tool_call_id": "call-mid",
            "answer_digest": "adigest",
            "answer_guidance": answer_text,
            "answer_action": dict(answer_action),
        },
    )
    applied.assert_awaited_once()
    consumed.assert_awaited_once()
    exact = next(
        message for message in resumed.messages
        if message.get("tool_call_id") == "call-mid"
    )
    assert f"PI Response: {answer_text}" in exact["content"]
    step = next(
        item for item in resumed.analysis_log
        if item.tool_call_id == "call-mid"
    )
    assert step.pi_response == answer_text
    # The exact answer is applied to this context, and only this context: the
    # plan-revision flags are carried by the returned loop context.
    assert resumed.plan_revision_needed is revision_requested
    if revision_requested:
        assert resumed.plan_revision_context == {
            "origin": "mid_batch_pi_answer",
            "park_id": "park-mid",
            "dispatch_id": "dispatch-mid",
            "tool_call_id": "call-mid",
            "requested_change": "Use paired design",
        }
    else:
        assert resumed.plan_revision_context == {}
    assert context.plan_revision_needed is False
    assert context.plan_revision_context == {}
    # The answered park recorded exactly this answer through both receipts.
    assert applied.await_args.kwargs["answer_digest"] == "adigest"
    assert applied.await_args.kwargs["answer_checkpoint_name"] == (
        "step_mid_park_answer_adigest"
    )
    assert consumed.await_args.kwargs["park_id"] == "park-mid"

    # Cold restart: a fresh executor context loads the exact answer checkpoint
    # and does not ask for a new dispatch/cycle or call the provider.
    cold_agent = _bare_agent(monkeypatch, tmp_path)
    cold_agent.session_id = "phase4-checkpoint-resume"
    cold_agent.sandbox.save_session = AsyncMock(return_value=True)
    cold_agent.sandbox.runtime_revision = 1
    cold_agent._apply_context_budget = AsyncMock(
        side_effect=lambda messages, **kwargs: BudgetedTextDispatch(
            messages=messages, report=None, max_tokens=None,
        )
    )
    cold_agent._acknowledge_context_budget = AsyncMock()
    cold = await executor_loop.prepare_loop_context(
        cold_agent, state, "Run the batch", max_steps=5,
        resume_from_checkpoint=True, dispatch_id="dispatch-mid",
        mid_batch_resume={
            "park_id": "park-mid",
            "checkpoint_name": "step_mid_park",
            "question_digest": "qdigest",
            "dispatch_id": "dispatch-mid",
            "tool_call_id": "call-mid",
            "answer_digest": "adigest",
            "answer_guidance": answer_text,
            "answer_action": dict(answer_action),
        },
    )
    cold_exact = next(
        message for message in cold.messages
        if message.get("tool_call_id") == "call-mid"
    )
    assert f"PI Response: {answer_text}" in cold_exact["content"]
    assert cold.plan_revision_needed is revision_requested


@pytest.mark.asyncio
async def test_midbatch_judgement_timer_marks_exact_answer_for_resume(monkeypatch):
    from backend.workflow.agent_nodes import mid_batch
    import backend.workflow.agent_nodes.text_plan_batch as batch
    from datetime import datetime, timedelta, timezone

    state = _state(status=TaskStatus.WAITING_INPUT, current_round=1)
    question = _question("timer")
    row = EscalationRequest(
        id="timer-row", context="mid_batch", gate=None,
        dispatch_id="dispatch-timer", question=question, status="open",
        category="judgement",
        deadline_at=datetime.now(timezone.utc) - timedelta(seconds=1),
    )
    park = MidBatchPark(
        id="park-timer", park_key="k", dispatch_id="dispatch-timer",
        round_number=1, stage="stage1", question=question,
        checkpoint_name="cp", escalation_id=row.id,
        tool_call_id="call-timer", status="pending",
    )
    state.escalations = [row]
    state.round_loop.mid_batch_parks = [park]
    state.round_loop.pending_mid_batch_park_id = park.id
    monkeypatch.setattr(batch, "persist_review_state", AsyncMock(return_value=True))

    class _WF:
        async def _send_state_sync(self, *args, **kwargs):
            return None

        def _set_status(self, analysis_state, status):
            analysis_state.status = status

    result = await mid_batch.mid_batch_park_node(
        _WF(), {"analysis_state": state},
    )
    assert result["_resume_loop_target"] == "bioinformatics_analysis"
    assert row.status == "timed_out"
    assert row.answered_by == "timer"
    assert row.answer == {"guidance": "A"}
    assert park.status == "answered"
    assert park.answer_digest


@pytest.mark.asyncio
async def test_mandatory_runtime_pair_rejects_unacknowledged_save():
    from backend.agents.bioinformatics.executor_loop import (
        save_mandatory_runtime_pair,
    )

    class _Sandbox:
        runtime_revision = 2

        def __init__(self, value):
            self.value = value

        async def save_session(self):
            return self.value

        def sync_runtime_persistence_state(self, state):
            return {"status": "current", "current_revision": 2}

    binding = {}
    with pytest.raises(RuntimeError, match="not acknowledged"):
        await save_mandatory_runtime_pair(_Sandbox(None), _state(), binding)
    assert binding == {}
    await save_mandatory_runtime_pair(_Sandbox(True), _state(), binding)
    assert binding["runtime_pair_acknowledged"] is True
    assert binding["runtime_identity"]["runtime_revision"] == 2


@pytest.mark.asyncio
async def test_mid_batch_applied_then_consumed_uses_current_owner(monkeypatch):
    from backend.services import session_store
    from backend.state import sessions

    state = _state(status=TaskStatus.RUNNING)
    sessions[state.id] = state
    question = _question("mid")
    row = EscalationRequest(
        id="mid-row", context="mid_batch", gate=None,
        dispatch_id="dispatch-1", question=question,
        status="answered", answered_by="user",
        result_summary={"subcontext": "mid_batch", "park_id": "park-2"},
    )
    park = MidBatchPark(
        id="park-2", park_key="k2", dispatch_id="dispatch-1",
        round_number=1, stage="stage1", question=question,
        checkpoint_name="cp-2", escalation_id=row.id,
        status="answered", resolution_phase="received",
        answer_digest="answer-digest", answer_action={"guidance": "A"},
    )
    state.escalations = [row]
    state.round_loop.mid_batch_parks = [park]
    state.round_loop.pending_mid_batch_park_id = park.id
    monkeypatch.setattr(
        session_store, "async_save_session", AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        session_store, "update_session_cache", AsyncMock(),
    )
    try:
        await persist_mid_batch_applied(
            _WF(), state, park_id=park.id,
            answer_digest="answer-digest",
            answer_checkpoint_name="cp-2-answer",
        )
        assert park.resolution_phase == "applied"
        assert park.checkpoint_answer_digest == "answer-digest"
        await persist_mid_batch_consumed(
            _WF(), state, park_id=park.id,
            answer_digest="answer-digest",
        )
        assert park.status == "consumed"
        assert row.resolution_phase == "consumed"
        assert state.round_loop.pending_mid_batch_park_id is None
    finally:
        sessions.pop(state.id, None)


@pytest.mark.asyncio
async def test_midbatch_timer_uses_captured_tiered_policy():
    from backend.workflow.agent_nodes.mid_batch import persist_mid_batch_park

    class _WF:
        async def _send_state_sync(self, *args, **kwargs):
            return None

    state = _state(status=TaskStatus.RUNNING, current_round=1)
    state.current_plan = SimpleNamespace(id="plan-1", stage="stage1")
    state.research_mandate.autonomy = "tiered"
    state.research_mandate.soft_escalation_timeout_seconds = 30
    state.research_mandate.budget = RunBudget()
    question = _question("timer")
    result = {
        "status": "mid_batch_park",
        "mid_batch_park": {
            "park_id": "park-timer",
            "park_key": "key-timer",
            "question": question,
            "question_digest": "digest-timer",
            "checkpoint_name": "cp-timer",
            "dispatch_id": "dispatch-timer",
            "plan_id": "plan-1",
            "plan_version": "plan-1",
            "round_number": 1,
            "lineage_id": "main",
            "stage": "stage1",
            "tool_call_id": "call-timer",
            "runtime_pair_acknowledged": True,
            "runtime_identity": {"runtime_revision": 1, "step_count": 1},
            "mandate_snapshot": state.research_mandate.model_dump(mode="json"),
        },
    }
    import backend.workflow.agent_nodes.text_plan_batch as batch

    original = batch.persist_review_state
    batch.persist_review_state = AsyncMock(return_value=True)
    try:
        outcome = await persist_mid_batch_park(
            _WF(), state, result, {"dispatch_id": "dispatch-timer"},
        )
    finally:
        batch.persist_review_state = original
    row = next(
        item for item in state.escalations
        if item.id == outcome["park"].escalation_id
    )
    assert row.category == "judgement"
    assert row.soft_timeout_seconds == 30
    assert row.deadline_at is not None
