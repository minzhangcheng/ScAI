"""Focused Phase 4 service contracts: readiness, triggers, budget, review, park."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisState, RunBudget, TaskStatus
from backend.models.schema_parts.gate_decisions import EscalationQuestion
from backend.models.schema_parts.ledger import Claim, ClaimRelation, EvidenceLink
from backend.models.schema_parts.outputs import RoundResult
from backend.models.schema_parts.review import IndependentReviewRecord
from backend.services.conclusion_readiness import assess_conclusion_readiness
from backend.services.execution_cycles import (
    DispatchAdmissionError,
    record_budget_extension,
)
from backend.services.independent_review import (
    build_review_payload,
    owner_cursor_digest,
    policy_digest,
    review_decision,
    review_key,
)
from backend.services.ledger_triggers import find_core_claim_contradictions
from backend.services.run_budget import (
    check_run_budget,
    direction_rounds_used,
    park,
    record_direction_admission,
    resume,
    wall_clock_seconds,
)


def _state(**kwargs) -> AnalysisState:
    return AnalysisState(
        id="phase4-session",
        name="Phase 4",
        user_id="owner",
        initial_instruction="test",
        plan_format="text",
        **kwargs,
    )


def _claim(
    claim_id: str,
    *,
    scope: str = "direction",
    status: str = "supported",
    reason: str = "bounded reason",
    core: bool = False,
    created_round: int = 1,
    lineage: str = "main",
    lifecycle: str = "active",
) -> Claim:
    return Claim(
        id=claim_id,
        text=f"claim {claim_id}",
        scope=scope,
        core=core,
        status=status,
        status_reason=reason,
        created_round=created_round,
        lineage_id=lineage,
        lifecycle=lifecycle,
    )


def _link(
    link_id: str,
    claim_id: str,
    *,
    stance: str = "contradicts",
    source_valid=None,
) -> EvidenceLink:
    return EvidenceLink(
        id=link_id,
        claim_id=claim_id,
        kind="pathology",
        ref={"source": "pathology"},
        source_valid=source_valid,
        stance=stance,
        strength="moderate",
        assessed_by="co_pi",
        assessed_in="test",
    )


def test_direction_readiness_uses_exact_result_ids_including_older_claim():
    state = _state(current_round=2)
    state.claims = [
        _claim("c-old", created_round=1),
        _claim("c-new", created_round=2),
    ]
    result = RoundResult(
        round_number=2,
        phase="innovation",
        lineage_id="main",
        claim_ids=["c-old"],
    )
    readiness = assess_conclusion_readiness(state, result)
    assert readiness.ready is True
    assert readiness.target_claim_ids == ["c-old"]

    result.claim_ids = []
    readiness = assess_conclusion_readiness(state, result)
    assert readiness.ready is False
    assert any("no_target_claims" in item for item in readiness.missing)


def test_direction_readiness_requires_non_candidate_status_and_reason():
    state = _state(current_round=2)
    state.claims = [_claim("c1", status="candidate", reason="")]
    result = RoundResult(
        round_number=2, phase="innovation", claim_ids=["c1"],
    )
    readiness = assess_conclusion_readiness(state, result)
    assert readiness.ready is False
    assert any("candidate" in item for item in readiness.missing)
    assert any("status reason" in item for item in readiness.missing)


def test_integration_readiness_requires_exact_direction_source_relation():
    state = _state(current_round=2)
    state.claims = [
        _claim("d1", scope="direction"),
        _claim("d2", scope="direction"),
        _claim("i1", scope="integration", status="supported"),
    ]
    state.claim_relations = [
        ClaimRelation(from_claim="i1", to_claim="d1", relation="aggregates"),
    ]
    result = RoundResult(
        round_number=2, phase="integration", claim_ids=["i1"],
    )
    readiness = assess_conclusion_readiness(
        state, result, direction_sources=[{"claim_ids": ["d1"]}],
    )
    assert readiness.ready is True
    assert readiness.scope == "integration"

    state.claim_relations = [
        ClaimRelation(from_claim="i1", to_claim="d2", relation="aggregates"),
    ]
    readiness = assess_conclusion_readiness(
        state, result, direction_sources=[{"claim_ids": ["d1"]}],
    )
    assert readiness.ready is False
    assert any("direction-source" in item for item in readiness.missing)


def test_exploration_discovery_result_does_not_gain_new_readiness():
    state = _state(current_round=1)
    state.claims = []
    result = RoundResult(
        round_number=1, phase="exploration", claim_ids=[],
    )
    readiness = assess_conclusion_readiness(state, result)
    assert readiness.ready is False
    assert readiness.missing == []


@pytest.mark.parametrize("stored", [True, False, None])
def test_core_contradiction_trigger_is_not_suppressed_by_technical_validity(stored):
    state = _state(current_round=2)
    state.claims = [
        _claim("core", core=True, created_round=1),
        _claim("not-core", core=False, created_round=2),
    ]
    state.evidence_links = [
        _link("l1", "core", source_valid=stored),
        _link("l2", "not-core", source_valid=stored),
    ]
    records = find_core_claim_contradictions(
        state,
        round_number=2,
        lineage_id="main",
        target_claim_ids=["core", "not-core"],
    )
    assert len(records) == 1
    assert records[0].claim_id == "core"
    assert records[0].evidence_link_ids == ["l1"]
    assert records[0].stored_source_valid == [stored]
    assert records[0].escalation_id is None
    # Re-entry reuses the exact deterministic row.
    assert find_core_claim_contradictions(
        state,
        round_number=2,
        lineage_id="main",
        target_claim_ids=["core", "not-core"],
    )[0].id == records[0].id


def test_round_acceptance_trigger_exposes_readiness_and_core_contradiction():
    from backend.services.research_mandate import evaluate_predecision_triggers

    state = _state(current_round=2)
    state.claims = [
        _claim("core", core=True, created_round=1, status="candidate", reason=""),
    ]
    state.round_results = [
        RoundResult(
            round_number=2, phase="innovation", claim_ids=["core"],
        ),
    ]
    trigger = evaluate_predecision_triggers(
        state, "round_acceptance", state.research_mandate,
    )
    assert trigger is not None
    assert trigger["code"] == "conclusion_not_ready"
    assert "candidate" in trigger["detail"]

    state.claims[0].status = "supported"
    state.claims[0].status_reason = "bounded reason"
    state.evidence_links = [_link("l1", "core", source_valid=False)]
    trigger = evaluate_predecision_triggers(
        state, "round_acceptance", state.research_mandate,
    )
    assert trigger is not None
    assert trigger["code"] == "core_claim_contradiction"
    assert "stored=False" in trigger["detail"]
    assert state.claims[0].status == "supported"


def test_wall_clock_excludes_nested_park_and_resumes_once():
    state = _state()
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    park(state, "native_gate", "gate-a", now)
    park(state, "escalation", "row-a", now + timedelta(seconds=10))
    assert wall_clock_seconds(state, now + timedelta(minutes=5)) == 0
    resume(state, "native_gate", "gate-a", now + timedelta(minutes=6))
    assert wall_clock_seconds(state, now + timedelta(minutes=7)) == 0
    resume(state, "escalation", "row-a", now + timedelta(minutes=8))
    assert wall_clock_seconds(state, now + timedelta(minutes=9)) == 60
    # Out-of-order/duplicate resumes do not restart the interval.
    resume(state, "escalation", "row-a", now + timedelta(minutes=10))
    assert wall_clock_seconds(state, now + timedelta(minutes=10)) == 120


def test_direction_admission_and_capacity_are_origin_round_identities():
    state = _state(current_round=2)
    state.research_mandate.budget = RunBudget(max_direction_rounds=1)
    record_direction_admission(
        state,
        origin_lineage_id="main",
        round_number=2,
        budget_policy_digest="d",
    )
    record_direction_admission(
        state,
        origin_lineage_id="main",
        round_number=2,
        budget_policy_digest="d",
    )
    assert direction_rounds_used(state) == 1
    issues = check_run_budget(
        state,
        mandate=state.research_mandate,
        admission_identity=("main", 3),
        new_direction=True,
    )
    assert issues and issues[0]["limit_kind"] == "direction_rounds"
    # An already-admitted direction is not rejected merely because the count
    # equals the limit.
    assert not check_run_budget(
        state,
        mandate=state.research_mandate,
        admission_identity=("main", 2),
        new_direction=False,
    )


def test_budget_extension_rejects_mixed_and_zero_grants():
    state = _state()
    with pytest.raises(DispatchAdmissionError):
        record_budget_extension(
            state, budget_scope="r1:stage1",
            extra_cycles=1, extra_direction_rounds=1,
        )
    with pytest.raises(DispatchAdmissionError):
        record_budget_extension(state, budget_scope="r1:stage1")
    grant = record_budget_extension(
        state, budget_scope="r1:stage1",
        extra_direction_rounds=1, limit_kind="direction_rounds",
        mandate_version=2, budget_policy_digest_value="d",
        captured_base_limit=1, escalation_id="row-1",
    )
    assert grant.limit_kind == "direction_rounds"
    assert grant.extra_direction_rounds == 1
    assert grant.extra_cycles == 0
    assert record_budget_extension(
        state, budget_scope="r1:stage1",
        extra_direction_rounds=1, limit_kind="direction_rounds",
        mandate_version=2, budget_policy_digest_value="d",
        captured_base_limit=1, escalation_id="row-1",
    ).id == grant.id


class _Request:
    class State:
        user_id = "owner"

    state = State()


@pytest.mark.asyncio
async def test_mandate_budget_route_omitted_null_and_partial(monkeypatch):
    from backend.models.api_requests import (
        IndependentReviewerRequest, MandateUpdateRequest, RunBudgetUpdate,
    )
    from backend.routes import session_config

    state = _state()
    state.research_mandate.budget = RunBudget(
        max_additional_cycles=2,
        max_direction_rounds=4,
        max_wall_clock_minutes=90,
    )
    monkeypatch.setattr(
        session_config, "require_session_ownership",
        AsyncMock(return_value=state),
    )
    monkeypatch.setattr(
        session_config, "async_save_session",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        session_config, "update_session_cache",
        AsyncMock(return_value=None),
    )

    await session_config.update_research_mandate(
        "phase4-session", _Request(), MandateUpdateRequest(objective="objective"),
    )
    assert state.research_mandate.budget.max_direction_rounds == 4
    assert state.research_mandate.budget.max_wall_clock_minutes == 90
    assert state.research_mandate.budget.max_additional_cycles == 2

    await session_config.update_research_mandate(
        "phase4-session", _Request(),
        MandateUpdateRequest(objective="objective", budget=None),
    )
    assert state.research_mandate.budget.max_direction_rounds is None
    assert state.research_mandate.budget.max_wall_clock_minutes is None
    assert state.research_mandate.budget.max_additional_cycles == 2

    await session_config.update_research_mandate(
        "phase4-session", _Request(),
        MandateUpdateRequest(
            objective="objective",
            budget=RunBudgetUpdate(max_direction_rounds=6),
        ),
    )
    assert state.research_mandate.budget.max_direction_rounds == 6
    assert state.research_mandate.budget.max_wall_clock_minutes is None
    assert state.research_mandate.budget.max_additional_cycles == 2

    await session_config.update_independent_reviewer(
        "phase4-session", _Request(), IndependentReviewerRequest(enabled=True),
    )
    assert state.independent_reviewer_enabled is True
    await session_config.update_independent_reviewer(
        "phase4-session", _Request(), IndependentReviewerRequest(enabled=False),
    )
    assert state.independent_reviewer_enabled is False


class _Reviewer:
    model = "fake-supervisor"

    def __init__(self, outcome: str = "agree"):
        self.outcome = outcome
        self.calls = 0

    async def review_independent_decision(self, payload):
        self.calls += 1
        return {
            "outcome": self.outcome,
            "reasoning": "bounded review",
            "issues": ["limitation"] if self.outcome == "disagree" else [],
        }


class _Workflow:
    def __init__(self, reviewer):
        self.supervisor_agent = reviewer


@pytest.mark.asyncio
async def test_review_decision_persists_pending_then_reuses_settled_attempt(
    monkeypatch,
):
    import backend.services.independent_review as independent_review

    async def _noop_persist(workflow, state):
        return None

    monkeypatch.setattr(independent_review, "_persist", _noop_persist)
    state = _state(status=TaskStatus.RUNNING)
    state.independent_reviewer_enabled = True
    reviewer = _Reviewer("agree")
    workflow = _Workflow(reviewer)
    first = await review_decision(
        workflow,
        state,
        kind="direction",
        proposal={"action": {"action": "select"}, "rationale": "r"},
        gate="direction",
        gate_instance_id="gate-1",
        round_number=2,
        mandate=state.research_mandate,
        owner_cursor={"proposal": 1},
    )
    assert first.status == "settled"
    assert first.outcome == "agree"
    assert first.reviewer_enabled_snapshot is True
    assert reviewer.calls == 1
    second = await review_decision(
        workflow,
        state,
        kind="direction",
        proposal={"action": {"action": "select"}, "rationale": "r"},
        gate="direction",
        gate_instance_id="gate-1",
        round_number=2,
        mandate=state.research_mandate,
        owner_cursor={"proposal": 1},
    )
    assert second.id == first.id
    assert reviewer.calls == 1


@pytest.mark.asyncio
async def test_cold_pending_review_becomes_uncertain_without_provider_call(
    monkeypatch,
):
    import backend.services.independent_review as independent_review

    async def _noop_persist(workflow, state):
        return None

    monkeypatch.setattr(independent_review, "_persist", _noop_persist)
    state = _state(status=TaskStatus.RUNNING)
    state.independent_reviewer_enabled = True
    reviewer = _Reviewer("agree")
    workflow = _Workflow(reviewer)
    proposal = {"action": {"action": "select"}, "rationale": "r"}
    payload = build_review_payload(
        kind="direction", proposal=proposal, rationale="r",
        gate_context={"gate": "direction", "instance_id": "gate-1"},
        mandate=state.research_mandate,
    )
    key = review_key(
        kind="direction", gate="direction", gate_instance_id="gate-1",
        review_id=None, dispatch_id=None, proposal_revision=0,
        round_number=2, lineage_id="main",
        proposal_digest=independent_review._digest(proposal),
        evidence_fingerprint=independent_review._digest(payload),
        policy_digest_value=policy_digest(
            state.research_mandate, reviewer_enabled=True,
        ),
        owner_digest=owner_cursor_digest({"proposal": 1}),
    )
    record = IndependentReviewRecord(
        id="ir-pending",
        attempt_id="attempt-pending",
        review_key=key,
        kind="direction",
        gate="direction",
        gate_instance_id="gate-1",
        round_number=2,
        status="pending",
    )
    state.independent_reviews = [record]
    settled = await review_decision(
        workflow, state, kind="direction", proposal=proposal,
        rationale="r", gate="direction", gate_instance_id="gate-1",
        round_number=2, mandate=state.research_mandate,
        gate_context={"gate": "direction", "instance_id": "gate-1"},
        owner_cursor={"proposal": 1},
    )
    assert settled.status == "uncertain"
    assert reviewer.calls == 0
    assert "without a live owner" in settled.stale_reason


@pytest.mark.asyncio
async def test_mid_batch_park_persists_row_dispatch_and_clock(monkeypatch):
    from backend.workflow.agent_nodes import mid_batch

    async def _saved(workflow, state):
        return True

    monkeypatch.setattr(
        "backend.workflow.agent_nodes.text_plan_batch.persist_review_state",
        _saved,
    )

    class _WF:
        async def _send_state_sync(self, *args, **kwargs):
            return None

    state = _state(status=TaskStatus.RUNNING, current_round=2)
    state.current_plan = SimpleNamespace(id="plan-1", stage="stage1")
    question = EscalationQuestion(
        text="Which bounded option should this batch use?",
        options=[
            {"label": "A", "description": "", "action": {"guidance": "A"}},
            {"label": "B", "description": "", "action": {"guidance": "B"}},
        ],
        recommended=None,
        why_asking="Executor needs PI guidance.",
        impact_if_wrong="The batch may continue with the wrong method.",
    )
    result = {
        "status": "mid_batch_park",
        "steps_executed": 3,
        "mid_batch_park": {
            "park_id": "mbpark_test",
            "park_key": "key",
            "question": question,
            "question_digest": "digest",
            "checkpoint_name": "step_3_mid_batch_test",
            "dispatch_id": "dispatch-1",
            "plan_id": "plan-1",
            "plan_version": "plan-1",
            "round_number": 2,
            "lineage_id": "main",
            "stage": "stage1",
            "tool_call_id": "call-1",
            "executed_tool_ids": ["call-0"],
            "runtime_identity": {"runtime_revision": 1, "step_count": 3},
        },
    }
    outcome = await mid_batch.persist_mid_batch_park(
        _WF(), state, result, {"dispatch_id": "dispatch-1"},
    )
    assert outcome["park"].status == "pending"
    assert state.round_loop.pending_mid_batch_park_id == "mbpark_test"
    row = next(
        item for item in state.escalations
        if item.id == outcome["park"].escalation_id
    )
    assert row.context == "mid_batch"
    assert row.question.text == question.text
    assert "mid_batch:mbpark_test" in state.budget_usage.parked_reasons
    assert state.status == TaskStatus.WAITING_INPUT
    public = state.public_mid_batch_park_projection()
    assert public["ready"] is True
    assert public["escalation_id"] == row.id
    assert public["park_id"] == "mbpark_test"

    # Cold load republishes readiness from the durable row, not from a random
    # in-memory flag; the question identity remains exact.
    row.result_summary = {**row.result_summary, "phase": "published"}
    assert state.public_mid_batch_park_projection()["ready"] is False
    assert mid_batch.republish_mid_batch_readiness(state) is True
    republished = state.public_mid_batch_park_projection()
    assert republished["ready"] is True
    assert republished["question_digest"] == "digest"
