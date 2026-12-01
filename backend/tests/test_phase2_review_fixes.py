"""Focused regressions for the Phase 2 independent-review findings."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.agents.bioinformatics import planning as bio_planning
from backend.agents.pi import execution_review_batch
from backend.agents.pi import research_planning
from backend.models.schemas import (
    AcceptedFoundationInventory,
    AnalysisPhase,
    AnalysisPlan,
    AnalysisState,
    AnnotationClusterEntry,
    AnnotationConfirmationState,
    AnnotationRecord,
    BatchReview,
    ClusterAnnotation,
    CodeExecution,
    EscalationOption,
    EscalationQuestion,
    EscalationRequest,
    PendingBatchReview,
    RedLine,
    ResearchMandate,
    RoundResult,
    TaskStatus,
    TreatmentGroup,
)
from backend.models.schema_parts.round_loop import (
    DispatchRecord,
    PendingDispatchIntent,
    ReviewContinuation,
)
from backend.services import batch_dossier
from backend.services.cohort_design import mandate_authorization
from backend.services.execution_cycles import record_dispatch
from backend.services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    gate_context,
    mark_gate_protocol_ready,
    republish_integration_readiness,
)
from backend.services.escalations import republish_batch_review_readiness
from backend.services.plan_format import (
    StructuredReadOnlyError,
    structured_artifacts_present,
)
from backend.services.review_history import bounded_review_projection
from backend.services.working_memory.rejected import record_rejected_attempt
from backend.workflow.agent_nodes import text_plan_batch
from backend.workflow.agent_nodes.bioinformatics_dispatch import (
    _bind_bioinformatics_dispatch_boundary,
)
from backend.workflow.loop_state import resolve_loop_entry


def _plan(plan_id="plan-1", *, stage="stage1", body="# Plan\n\nQC.", **kwargs):
    payload = dict(
        id=plan_id,
        phase="exploration",
        stage=stage,
        body=body,
        steps=[],
        status="approved",
        approved_by="user",
    )
    payload.update(kwargs)
    return AnalysisPlan(**payload)


def _state(*, stage="stage1", mandate=None, plan=None, **kwargs):
    state = AnalysisState(
        user_id="u",
        plan_format="text",
        current_round=1,
        status=TaskStatus.RUNNING,
        research_mandate=mandate or ResearchMandate(objective="x"),
        **kwargs,
    )
    state.current_plan = plan or _plan(stage=stage)
    return state


def _foundation_inventory() -> AcceptedFoundationInventory:
    return AcceptedFoundationInventory(
        inventory_id="foundation-v1-r1",
        round_number=1,
        plan_id="round1-plan",
        planning_stage="stage1",
        lineage_id="main",
        adata_checkpoint_id="checkpoint-r1",
        steps=[],
    )


def _dispatch(state, dispatch_id="dispatch-1", *, state_value="completed"):
    scope = f"r{state.current_round}:{state.current_plan.stage}"
    record = record_dispatch(
        state,
        intent=PendingDispatchIntent(
            dispatch_id=dispatch_id,
            plan_id=state.current_plan.id,
            plan_version=state.current_plan.id,
            stage=state.current_plan.stage,
            budget_scope=scope,
            kind="initial",
            mandate_snapshot=state.research_mandate.model_copy(deep=True),
        ),
    )
    record.state = state_value
    record.result_status = "completed"
    record.started_at = "2026-01-01T00:00:00+00:00"
    return record


def _question():
    return EscalationQuestion(
        text="Choose how to proceed.",
        options=[
            EscalationOption(
                label="Close",
                action={"control_action": "close_review", "continuation": "end_analysis"},
            ),
            EscalationOption(
                label="Change",
                action={"control_action": "request_changes", "requested_change": "redo"},
            ),
        ],
    )


def _review_state(**kwargs):
    state = _state(**kwargs)
    state.round_loop.phase = "reviewing"
    state.annotation_state = AnnotationConfirmationState(
        annotation_source={"partition_digest": "digest-1", "observed_cluster_ids": ["0"]},
        cluster_annotations=[
            ClusterAnnotation(
                cluster_id="0", cell_type="T cell", key_markers=["CD3D"],
            ),
        ],
        confirmed=True,
    )
    state.annotation_record = AnnotationRecord(
        annotation_source={"partition_digest": "digest-1", "observed_cluster_ids": ["0"]},
        clusters=[
            AnnotationClusterEntry(
                cluster_id="0", original_cell_type="T cell",
                final_cell_type="T cell", key_markers=["CD3D"],
            ),
        ],
    )
    return state


def _batch_pending(state, *, review_id="review-1", mandate=None):
    record = _dispatch(state)
    pending = PendingBatchReview(
        batch_id=record.dispatch_id,
        dispatch_id=record.dispatch_id,
        round_number=state.current_round,
        budget_scope=record.budget_scope,
        plan_id=state.current_plan.id,
        plan_version_text=state.current_plan.id,
        batch={},
        review={},
        review_id=review_id,
        mandate_snapshot=(mandate or state.research_mandate).model_copy(deep=True),
        mandate_captured=True,
    )
    state.round_loop.pending_execution_review = pending
    return pending, record


# ------------------------------------------------------------------ F1/F2


@pytest.mark.asyncio
async def test_batch_question_publishes_ready_and_reload_republishes(monkeypatch):
    state = _review_state()
    pending, _ = _batch_pending(state)
    state.status = TaskStatus.WAITING_INPUT
    owner = SimpleNamespace(
        session_id="s", _send_state_sync=AsyncMock(),
    )
    ready_seen = []
    durable = {}

    async def persist(owner, st):
        assert not st.public_batch_review_projection()["ready"]
        durable["json"] = st.model_dump_json()
        return True

    async def wait(owner, st, row, pending_row):
        projection = st.public_batch_review_projection() or {}
        ready_seen.append(projection.get("ready"))
        row.answer = {
            "control_action": "close_review",
            "continuation": "end_analysis",
        }
        row.status = "answered"

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    monkeypatch.setattr(text_plan_batch, "_wait_for_batch_answer", wait)
    answer = await text_plan_batch.ask_batch_review_question(
        owner,
        state,
        pending,
        question=_question(),
        mandate=pending.mandate_snapshot,
        hard_trigger="execution_readiness",
        proposed_category="judgement",
    )
    assert answer["control_action"] == "close_review"
    assert ready_seen == [True]
    assert any(
        call.args[1] == "gate_protocol_ready"
        and call.kwargs.get("persist") is False
        for call in owner._send_state_sync.await_args_list
    )

    reloaded = AnalysisState.model_validate_json(durable["json"])
    assert reloaded.public_batch_review_projection() is not None
    assert reloaded.public_batch_review_projection()["ready"] is True
    assert republish_batch_review_readiness(reloaded) is False
    # Older sessions saved the open row before projecting readiness.
    from backend.services.escalations import batch_review_context_key
    reloaded.pending_gate_context[batch_review_context_key(pending.dispatch_id, pending.review_id)]["ready"] = False
    assert republish_batch_review_readiness(reloaded) is True
    assert reloaded.public_batch_review_projection()["ready"] is True


def _integration_state():
    state = _state()
    state.analysis_phase = AnalysisPhase.INTEGRATION
    state.current_round = 1
    begin_gate_context(
        state, "integration", round_number=1, stage="integration",
    )
    bind_gate_mandate(state, "integration")
    return state


async def _answer_integration_question(owner, row, action):
    row.answer = {"action": action}
    row.status = "answered"
    owner._batch_review_answer = {"escalation_id": row.id}
    owner._batch_review_event.set()


async def _wait_for_integration_row(state, timeout=2.0):
    async def poll():
        while True:
            row = next(
                (item for item in state.escalations
                 if item.gate == "integration" and item.status == "open"),
                None,
            )
            context = gate_context(state, "integration")
            if row is not None and context.get("protocol_ready") is True:
                return row
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(poll(), timeout)


@pytest.mark.asyncio
async def test_integration_retry_creates_a_fresh_actionable_question():
    from backend.workflow.integration import IntegrationMixin

    state = _integration_state()
    owner = SimpleNamespace(
        session_id="s",
        _batch_review_event=asyncio.Event(),
        _batch_review_answer=None,
        _send_state_sync=AsyncMock(),
        _set_status=lambda st, status: setattr(st, "status", status),
    )
    readiness = SimpleNamespace(
        prepared={"available": [], "required": ["d1"]},
        missing=["d1"], fingerprint="fingerprint-1",
    )
    first = asyncio.create_task(
        IntegrationMixin._ask_integration_readiness(
            owner, {}, state, readiness, [],
        )
    )
    try:
        row = await _wait_for_integration_row(state)
        first_id = row.id
        await _answer_integration_question(
            owner, row, "retry_integration_readiness",
        )
        assert await asyncio.wait_for(first, 2) == "retry"
    finally:
        if not first.done():
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first

    assert row.status == "answered"
    assert row.resolution_phase == "consumed"

    second = asyncio.create_task(
        IntegrationMixin._ask_integration_readiness(
            owner, {}, state, readiness, [],
        )
    )
    try:
        # The consumed row cannot be replayed; a new question must be open.
        async def next_row():
            while True:
                candidate = next(
                    (item for item in state.escalations
                     if item.gate == "integration"
                     and item.status == "open"
                     and item.id != first_id),
                    None,
                )
                if candidate is not None:
                    return candidate
                await asyncio.sleep(0.01)

        fresh = await asyncio.wait_for(next_row(), 2)
        assert fresh.id != first_id
        await _answer_integration_question(owner, fresh, "stop_integration")
        assert await asyncio.wait_for(second, 2) == "stop"
    finally:
        if not second.done():
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second


def test_integration_republish_requires_exact_open_row():
    state = _integration_state()
    question = _question()
    row = EscalationRequest(
        context="gate", gate="integration",
        gate_instance_id=gate_context(state, "integration")["instance_id"],
        round_number=1, stage="integration", question=question,
        category="hard", mode="manual",
        result_summary={"subcontext": "integration_readiness"},
    )
    state.escalations.append(row)
    row.status = "open"
    context = gate_context(state, "integration")
    context["integration_readiness"] = True
    context["protocol_ready"] = False
    assert republish_integration_readiness(state) is True
    assert context["protocol_ready"] is True
    mark_gate_protocol_ready(
        state, "integration", ready=False, escalation_id=row.id,
        instance_id=context["instance_id"],
    )
    row.status = "withdrawn"
    assert republish_integration_readiness(state) is False


# --------------------------------------------------------------- F3/F4


def _plan_gate_state(plan, *, stage="stage2"):
    state = _state(plan=plan)
    state.current_plan = plan
    state.status = TaskStatus.WAITING_PLAN_REVIEW
    context = begin_gate_context(
        state, "plan_review", round_number=1, stage=stage, plan_id=plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    row = EscalationRequest(
        gate="plan_review",
        gate_instance_id=context["instance_id"],
        round_number=1,
        stage=stage,
        question=_question(),
        category="judgement",
        mode="manual",
        mandate_snapshot=state.research_mandate.model_copy(deep=True),
    )
    state.escalations.append(row)
    row.status = "open"
    mark_gate_protocol_ready(
        state, "plan_review", ready=True, escalation_id=row.id,
        instance_id=context["instance_id"],
    )
    return state, row


def _stage2_plan():
    return _plan(
        "stage2-plan",
        stage="stage2",
        cohort_declaration_draft={"scope": "full"},
        status="user_reviewing",
    )


@pytest.mark.asyncio
async def test_cold_plan_approval_consumes_stage2_and_records_version():
    from backend.routes.interaction import _apply_structured_answer

    plan = _stage2_plan()
    state, row = _plan_gate_state(plan)
    state.accepted_foundation_inventories = [_foundation_inventory()]
    state.round_loop.execution_review_continuation = ReviewContinuation(
        action="stage2_planning", reason="Stage 1 closed.",
    )
    answer = await _apply_structured_answer(
        "s", state, row, {"action": "approve"},
        coordinator={"workflow": None},
    )
    assert answer["applied"] is True
    assert state.current_plan.status == "approved"
    assert state.current_plan.approved_by == "user"
    assert state.round_loop.execution_review_continuation.consumed is True
    assert state.cohort_declarations[0].accepted_by == "user"
    assert state.plan_versions[0].id == plan.id


@pytest.mark.asyncio
async def test_cold_plan_approval_routes_revision_and_rejects_invalid_draft():
    from backend.routes.interaction import _apply_structured_answer

    previous = _plan("previous", stage="stage2", status="approved", approved_at="2026-01-01T00:00:00")
    revision = _plan(
        "revision",
        stage="stage2",
        revision_of="previous",
        change_explanation="Use the corrected clustering resolution.",
        cohort_declaration_draft={"scope": "full"},
        status="user_reviewing",
    )
    state, row = _plan_gate_state(revision)
    state.accepted_foundation_inventories = [_foundation_inventory()]
    state.plan_versions = [previous]
    state.current_plan = revision
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="batch", dispatch_id="dispatch", round_number=1,
        budget_scope="r1:stage2", plan_id=revision.id, plan_version_text=previous.id,
        review={"reasoning": "Resolution mismatch."},
        review_id="review-revision",
    )
    answer = await _apply_structured_answer(
        "s", state, row, {"action": "approve"},
        coordinator={"workflow": None},
    )
    assert answer["applied"] is True
    assert state.current_plan.id == revision.id
    assert state.round_loop.pending_execution_review is None
    assert any(
        record.gate == "plan_revision" and record.id == "plan_revision:revision"
        for record in state.gate_decision_records
    )

    invalid = _plan(
        "invalid",
        cohort_declaration_draft={"scope": "subset"},
        status="user_reviewing",
    )
    bad_state, bad_row = _plan_gate_state(invalid)
    with pytest.raises(HTTPException) as caught:
        await _apply_structured_answer(
            "s", bad_state, bad_row, {"action": "approve"},
            coordinator={"workflow": None},
        )
    assert caught.value.status_code == 422
    assert bad_state.current_plan.status != "approved"
    assert bad_state.gate_decision_records == []


def _revision_state(*, mandate=None):
    previous = _plan("previous", status="approved", approved_at="2026-01-01T00:00:00")
    revision = _plan(
        "revision",
        revision_of="previous",
        change_explanation="Apply the requested clustering change.",
        cohort_declaration_draft={"scope": "full"},
        status="user_reviewing",
        overview="revised",
    )
    state = _state(plan=revision, mandate=mandate or ResearchMandate(
        objective="x", autonomy="tiered",
    ))
    state.plan_versions = [previous]
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="batch", dispatch_id="dispatch", round_number=1,
        budget_scope="r1:stage1", plan_id=revision.id, plan_version_text=previous.id,
        review={"reasoning": "Clustering resolution mismatch."},
        review_id="review-1",
    )
    state.round_loop.pending_execution_review.revision_mandate_snapshot = (
        state.research_mandate.model_copy(deep=True)
    )
    return state, previous, revision


@pytest.mark.asyncio
async def test_direct_revision_installs_version_accepts_declaration_and_provenance():
    from backend.workflow.planning_parts import dialogue

    state, previous, revision = _revision_state()
    owner = SimpleNamespace(session_id="s", _send_state_sync=AsyncMock())
    ok = await dialogue._approve_text_revision_directly(
        owner, {}, state, revision, previous_plan=previous,
    )
    assert ok is True
    assert state.current_plan.id == "revision"
    assert {item.id for item in state.plan_versions} == {"previous", "revision"}
    assert revision.approved_by == "co_pi"
    assert revision.round_number == state.current_round
    assert revision.direction == state.current_round_direction
    declaration = state.cohort_declarations[0]
    assert declaration.accepted_by == "co_pi"
    assert declaration.accepted_decision_id == "plan_revision:revision"
    assert state.round_loop.pending_execution_review is None
    assert state.round_loop.phase == "executing"
    assert state.round_loop.pending_text_revision_dispatch.mandate_snapshot.version == (
        state.research_mandate.version
    )


@pytest.mark.asyncio
async def test_direct_revision_reserved_or_authority_goes_to_user_gate():
    from backend.workflow.planning_parts import dialogue

    mandate = ResearchMandate(
        objective="x", autonomy="tiered",
        reserved_decisions=["plan_review"],
    )
    state, previous, revision = _revision_state(mandate=mandate)
    owner = SimpleNamespace(session_id="s", _send_state_sync=AsyncMock())
    ok = await dialogue._approve_text_revision_directly(
        owner, {}, state, revision, previous_plan=previous,
    )
    assert ok is False
    assert revision.status == "user_reviewing"
    assert state.current_plan is revision
    assert revision.id not in {item.id for item in state.plan_versions if item.status == "approved"}

    mandate = ResearchMandate(
        objective="x", autonomy="tiered",
        red_lines=[RedLine(id="red-1", text="Do not change the cohort.")],
    )
    state, previous, revision = _revision_state(mandate=mandate)
    revision.change_explanation += " [red_line:red-1]"
    owner = SimpleNamespace(session_id="s", _send_state_sync=AsyncMock())
    ok = await dialogue._approve_text_revision_directly(
        owner, {}, state, revision, previous_plan=previous,
    )
    assert ok is False
    assert revision.id not in {item.id for item in state.plan_versions if item.status == "approved"}


# ----------------------------------------------------------------- F5/F6


class _CapturingPI:
    def __init__(self, action="request_changes"):
        self.action = action
        self.calls = []

    async def review_execution_batch(self, state, **kwargs):
        self.calls.append(kwargs)
        return {
            "control_action": self.action,
            "reasoning": "The batch needs a revised plan.",
            "issues": "clustering",
            "requested_change": "redo clustering",
            "reviewed_plan_version": kwargs["plan"].id,
            "work_done": [],
            "round_status_decision": {},
        }


@pytest.mark.asyncio
async def test_batch_review_captures_then_effective_policy_once(monkeypatch):
    state = _review_state()
    dispatch = _dispatch(state)
    state.research_mandate = ResearchMandate(
        objective="review policy", version=2,
    )
    state.code_history = [CodeExecution(
        id="e1", code="qc", execution_status="succeeded",
        evidence_schema_version=2, plan_id=state.current_plan.id,
        dispatch_id=dispatch.dispatch_id, round_number=1,
    )]
    pi = _CapturingPI("request_changes")
    owner = SimpleNamespace(pi_agent=pi, session_id="s")

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    first = await text_plan_batch._run_text_plan_batch_review(
        owner, state, {"findings": [], "finding_records": [], "figures": []},
        "stage1", direction="", summary="", graph_state={},
    )
    pending = state.round_loop.pending_execution_review
    assert first["control_action"] == "request_changes"
    assert pending.mandate_captured is True
    assert pending.mandate_snapshot.objective == "review policy"
    assert pending.mandate_snapshot.version == 2
    assert pi.calls[0]["batch"]["mandate"]["objective"] == "review policy"
    assert state.analysis_journal.rejected_attempts[-1]["review_id"] == (
        pending.review_id
    )
    assert state.analysis_journal.rejected_attempts[-1]["review_attempt_id"] == (
        pending.batch_id
    )

    # The user edits the mandate while the review is parked.  Re-entry keeps
    # this review's own snapshot and still evaluates under it.
    state.research_mandate = ResearchMandate(
        objective="later edit", version=3,
    )
    second = await text_plan_batch._run_text_plan_batch_review(
        owner, state, {"findings": [], "finding_records": [], "figures": []},
        "stage1", direction="", summary="", graph_state={},
    )
    assert second["control_action"] == "request_changes"
    assert pending.mandate_snapshot.objective == "review policy"
    assert len(pi.calls) == 1
    assert second["review"] == first["review"]

    graph_state = {}
    await text_plan_batch.apply_text_continuation(
        owner, state, second["review"], second,
        graph_state=graph_state,
    )
    # A later plan_revision is a new gate: it captures the then-current
    # policy, not the review/dispatch snapshot.
    assert pending.revision_mandate_snapshot.objective == "later edit"
    assert pending.revision_mandate_snapshot.version == 3
    assert graph_state["plan_revision_needed"] is True


@pytest.mark.asyncio
async def test_captured_default_policy_is_not_refreshed_on_reentry(monkeypatch):
    state = _review_state()
    dispatch = _dispatch(state)
    state.research_mandate = ResearchMandate()
    state.code_history = [CodeExecution(
        id="e1", code="qc", execution_status="succeeded",
        evidence_schema_version=2, plan_id=state.current_plan.id,
        dispatch_id=dispatch.dispatch_id, round_number=1,
    )]
    pi = _CapturingPI("request_changes")
    owner = SimpleNamespace(pi_agent=pi, session_id="s")

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    await text_plan_batch._run_text_plan_batch_review(
        owner, state, {"findings": [], "finding_records": [], "figures": []},
        "stage1", direction="", summary="", graph_state={},
    )
    pending = state.round_loop.pending_execution_review
    assert pending.mandate_captured is True
    assert pending.mandate_snapshot.objective == ""
    assert pending.mandate_snapshot.version == 1

    state.research_mandate = ResearchMandate(objective="edited", version=9)
    await text_plan_batch._run_text_plan_batch_review(
        owner, state, {"findings": [], "finding_records": [], "figures": []},
        "stage1", direction="", summary="", graph_state={},
    )
    assert pending.mandate_snapshot.objective == ""
    assert pending.mandate_snapshot.version == 1
    assert pi.calls[-1]["batch"]["mandate"]["objective"] == ""


@pytest.mark.asyncio
async def test_terminal_started_dispatch_is_recovered_not_replaced():
    state = _review_state()
    dispatch = _dispatch(state)
    state.round_loop.pending_execution_review = None
    before = len(state.round_loop.additional_execution_dispatches)

    async def persist():
        return True

    blocked = await _bind_bioinformatics_dispatch_boundary(
        SimpleNamespace(session_id="s"), {}, state, "stage1", persist,
    )
    assert blocked is not None
    assert blocked.get("resume_batch_review") is True
    assert blocked["dispatch_id"] == dispatch.dispatch_id
    assert len(state.round_loop.additional_execution_dispatches) == before


@pytest.mark.asyncio
async def test_adata_source_error_collection_terminalizes_dispatch(monkeypatch):
    from backend.workflow import agents as facade
    from backend.workflow.agent_nodes import bioinformatics_node

    bioinformatics_node.bind_facade(facade)
    state = _review_state()
    dispatch = _dispatch(state, state_value="executing")
    owner = SimpleNamespace(
        session_id="s", supervisor_agent=None,
        _send_message=AsyncMock(),
    )

    async def persist(owner, st):
        return True

    monkeypatch.setattr(bioinformatics_node, "persist_review_state", persist)
    await bioinformatics_node._collect_text_bioinformatics_results(
        owner,
        {
            "state": {}, "analysis_state": state,
            "planning_stage": "stage1", "dispatch_id": dispatch.dispatch_id,
        },
        {"status": "adata_source_error", "error": "missing source"},
    )
    assert dispatch.state == "failed"
    assert dispatch.result_status == "adata_source_error"
    assert dispatch.outcome_uncertain is False


@pytest.mark.asyncio
async def test_adata_source_error_dispatch_is_terminal_not_replayed():
    state = _review_state()
    dispatch = _dispatch(state, state_value="failed")
    dispatch.result_status = "adata_source_error"
    state.round_loop.pending_execution_review = None

    async def persist():
        return True

    graph_state = {}
    blocked = await _bind_bioinformatics_dispatch_boundary(
        SimpleNamespace(session_id="s"), graph_state, state, "stage1", persist,
    )
    assert blocked is not None
    assert blocked.get("resume_batch_review") is not True
    assert graph_state["unified_dispatch_blocked"] is True
    assert dispatch.state == "failed"
    assert len(state.round_loop.additional_execution_dispatches) == 1


@pytest.mark.asyncio
async def test_review_save_failure_aborts_before_continuation(monkeypatch):
    state = _review_state()
    pending, _ = _batch_pending(state)
    state.code_history = [CodeExecution(
        id="e1", code="qc", execution_status="succeeded",
        evidence_schema_version=2, plan_id=state.current_plan.id,
        dispatch_id=pending.dispatch_id, round_number=1,
    )]
    pi = _CapturingPI("close_review")
    owner = SimpleNamespace(pi_agent=pi, session_id="s")
    saves = {"count": 0}

    async def persist(owner, st):
        saves["count"] += 1
        # The dossier save succeeds; the post-review decision save does not.
        return saves["count"] < 2

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    with pytest.raises(RuntimeError):
        await text_plan_batch._run_text_plan_batch_review(
            owner, state, {"findings": [], "finding_records": [], "figures": []},
            "stage1", direction="", summary="", graph_state={},
        )
    assert state.round_loop.execution_review_continuation is None
    assert state.round_loop.pending_execution_review is not None


# ------------------------------------------------------------------- F7


@pytest.mark.asyncio
async def test_workflow_run_resume_and_cold_owner_refuse_structured_state():
    from backend.workflow.core import SingleCellAnalysisWorkflow
    from backend.workflow.gate_recovery import resume_cold_gate_owner

    state = AnalysisState(
        user_id="u", plan_format="text", current_round=1,
        current_plan=_plan(body="", steps=[{"id": 1, "title": "Step", "method": "m"}]),
    )
    workflow = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    workflow.session_id = "s"
    with pytest.raises(StructuredReadOnlyError):
        await workflow.run(state, "s")
    with pytest.raises(StructuredReadOnlyError):
        await workflow.resume("s", state)
    with pytest.raises(StructuredReadOnlyError):
        await resume_cold_gate_owner(workflow, state, None, {})


@pytest.mark.asyncio
async def test_chat_delegation_wrapper_refuses_bioinformatics_for_structured(monkeypatch):
    from backend.routes.chat_parts import delegation

    state = AnalysisState(
        user_id="u", plan_format="structured",
        current_plan=_plan(body="", steps=[{"id": 1, "title": "Step", "method": "m"}]),
    )
    sent = []

    async def deliver(session_id, payload):
        sent.append(payload)
        return True

    monkeypatch.setattr(delegation, "send_analysis_json", deliver)
    await delegation._run_chat_delegation(
        "s", state, {"delegates": [{"agent": "bioinformatics"}]},
        "analyse", [], [],
    )
    assert sent
    assert sent[0]["type"] == "chat_error"
    assert "disabled" in sent[0]["content"]["message"]


# ------------------------------------------------------------------- F8


def _batch_review(lineage, review_id):
    return BatchReview(
        id=f"review-{review_id}",
        review_attempt_id=f"batch-{review_id}",
        dispatch_id=f"dispatch-{review_id}",
        round_number=1,
        budget_scope="r1:stage1",
        plan_id="plan-1",
        plan_version="plan-1",
        actor="co_pi",
        control_action="close_review",
        lineage_id=lineage,
    )


def test_two_generation_visibility_excludes_siblings_and_includes_source():
    state = _state()
    state.restore_branch_id = "child"
    state.restore_source_lineage_id = "main"
    # Exact inherited source round; main work at this round is visible, while
    # unrelated main rounds and sibling lineages are not.
    state.round_results = [RoundResult(
        round_number=1, lineage_id="child", inherited_from_lineage_id="main",
    )]
    state.batch_reviews = [
        _batch_review("main", "source"),
        _batch_review("child", "child"),
        _batch_review("sibling", "sibling"),
    ]
    projection = bounded_review_projection(
        state, lineage_id="child", limit=10,
    )
    assert {item["id"] for item in projection} == {"review-source", "review-child"}

    source_dispatch = DispatchRecord(
        dispatch_id="source-dispatch", round_number=1,
        budget_scope="r1:stage1", stage="stage1", plan_id="plan-1",
        plan_version="plan-1", state="completed", lineage_id="main",
    )
    sibling_dispatch = source_dispatch.model_copy(deep=True, update={
        "dispatch_id": "sibling-dispatch", "lineage_id": "sibling",
    })
    state.round_loop.additional_execution_dispatches = [
        source_dispatch, sibling_dispatch,
    ]
    entry = resolve_loop_entry(state)
    assert [item.dispatch_id for item in entry.current_round_dispatches] == [
        "source-dispatch",
    ]
    summaries = state.batch_summaries(round_number=1)
    assert {item["dispatch_id"] for item in summaries} == {"source-dispatch"}


def test_second_generation_restore_keeps_exact_source_bindings():
    from backend.services.lineage_visibility import (
        inherited_round_keys, record_visible_for_state,
    )
    from backend.services.round_snapshots.restore import (
        _capture_inherited_execution_bindings,
    )

    state = _state()
    source = DispatchRecord(
        dispatch_id="main-dispatch", round_number=1,
        budget_scope="r1:stage1", stage="stage1", plan_id="plan-1",
        plan_version="plan-1", state="completed", review_id="review-main",
        lineage_id="main",
    )
    state.round_loop.additional_execution_dispatches = [source]
    state.round_results = [RoundResult(
        round_number=1, lineage_id="main",
    )]
    # First restore: child inherits the exact main attempt identity.
    _capture_inherited_execution_bindings(state, "main")
    state.restore_source_lineage_id = "main"
    state.restore_branch_id = "child"
    state.round_results = [
        RoundResult(
            round_number=1, lineage_id="child",
            inherited_from_lineage_id="main",
        ),
        RoundResult(round_number=2, lineage_id="child"),
    ]
    child_attempt = DispatchRecord(
        dispatch_id="child-dispatch", round_number=2,
        budget_scope="r2:stage1", stage="stage1", plan_id="plan-2",
        plan_version="plan-2", state="completed", lineage_id="child",
    )
    state.round_loop.additional_execution_dispatches.append(child_attempt)
    # Second restore: grandchild must retain main and child exact bindings.
    _capture_inherited_execution_bindings(state, "child")
    state.restore_source_lineage_id = "child"
    state.restore_branch_id = "grandchild"
    state.round_results = [
        RoundResult(
            round_number=1, lineage_id="grandchild",
            inherited_from_lineage_id="main",
        ),
        RoundResult(
            round_number=2, lineage_id="grandchild",
            inherited_from_lineage_id="child",
        ),
    ]
    assert inherited_round_keys(state) == {("main", 1), ("child", 2)}
    assert record_visible_for_state(source, state) is True
    assert record_visible_for_state(child_attempt, state) is True
    assert record_visible_for_state(
        DispatchRecord(
            dispatch_id="sibling", round_number=1,
            budget_scope="r1:stage1", stage="stage1", plan_id="p",
            plan_version="p", state="completed", lineage_id="sibling",
        ),
        state,
    ) is False
    # Main work at a different round is not visible through ancestry alone.
    assert record_visible_for_state(
        DispatchRecord(
            dispatch_id="main-round-9", round_number=9,
            budget_scope="r9:stage1", stage="stage1", plan_id="p",
            plan_version="p", state="completed", lineage_id="main",
        ),
        state,
    ) is False


# ----------------------------------------------------------- F9/F11/F12


def test_structured_producers_and_ordinary_followup_tool_are_removed():
    from backend.agents.bioinformatics.tool_schemas import (
        FIGURE_FOLLOWUP_TOOL_NAMES, TOOLS,
    )
    from backend.workflow.core import SingleCellAnalysisWorkflow

    ordinary_names = {
        tool["function"]["name"] for tool in TOOLS
    }
    assert "complete_figure_followup" not in ordinary_names
    assert "complete_figure_followup" in FIGURE_FOLLOWUP_TOOL_NAMES
    assert not hasattr(SingleCellAnalysisWorkflow, "review_round_execution")
    assert not hasattr(SingleCellAnalysisWorkflow, "assess_supplementary_result")
    state = AnalysisState(user_id="u")
    with pytest.raises(StructuredReadOnlyError):
        asyncio.run(bio_planning.PlanningMixin.generate_analysis_plan(
            bio_planning.PlanningMixin(), state, [], "", "exploration",
        ))


def test_same_round_stage2_is_innovation_scope_and_renders_foundation():
    from backend.services.plan_scope import (
        is_innovation_scope, render_innovation_text_context,
    )

    state = _state()
    state.current_round = 1
    state.analysis_phase = AnalysisPhase.EXPLORATION
    plan = _plan(stage="stage2")
    assert is_innovation_scope(state, plan, planning_stage="stage2") is True
    context = render_innovation_text_context(
        state, plan=plan, phase="exploration", planning_stage="stage2",
    )
    assert "Prior Foundation" in context


# ------------------------------------------------------------- F13/F14


def test_capped_finding_ids_remain_inspectable_and_withdraw_is_not_legal():
    from backend.agents.pi.execution_review_batch import (
        _legal_option_action, collect_inspection_evidence,
    )

    records = [
        {"id": f"finding-{index}", "text": f"finding {index}"}
        for index in range(31)
    ]
    plan = _plan()
    dossier = batch_dossier.build_batch_dossier(
        _state(plan=plan),
        {"status": "completed", "findings": [], "finding_records": records},
        plan=plan,
        dispatch=None,
        batch_id="batch-1",
        mandate=ResearchMandate(),
    )
    assert "finding-30" in dossier["omitted"]["finding"]
    evidence = collect_inspection_evidence(
        _state(plan=plan), dossier, ["finding-30"],
    )
    assert evidence[0]["kind"] == "finding"
    assert evidence[0]["was_omitted_from_dossier"] is True

    assert _legal_option_action(
        {"control_action": "withdraw"}, "stage1",
    ) is False
    assert _legal_option_action(
        {"control_action": "close_with_limitations"}, "stage1",
    ) is False
    assert _legal_option_action(
        {"control_action": "close_with_limitations", "continuation": "end_analysis"},
        "stage1",
    ) is True


def test_public_projections_use_round_scope_and_captured_budget():
    state = _state()
    state.current_round = 2
    state.round_loop.additional_execution_dispatches = []
    projection = state.public_loop_projection()
    assert projection["round_number"] == 2
    assert projection["lineage_id"] == "main"
    assert projection["additional_execution_cycles_used"] is None
    assert projection["budget_source"] is None

    mandate = ResearchMandate(objective="captured", version=7)
    intent = PendingDispatchIntent(
        dispatch_id="dispatch-intent", plan_id=state.current_plan.id,
        plan_version=state.current_plan.id, stage="stage1",
        budget_scope="r2:stage1", kind="initial",
        mandate_snapshot=mandate,
    )
    record = record_dispatch(state, intent=intent)
    projection = state.public_loop_projection()
    assert projection["budget_source"] == "captured_dispatch"
    assert projection["budget_mandate_version"] == 7
    assert projection["additional_execution_cycles_limit"] == 3

    prior = record.model_copy(deep=True, update={
        "dispatch_id": "prior", "round_number": 1, "budget_scope": "r1:stage1",
    })
    state.round_loop.additional_execution_dispatches = [prior]
    assert state.public_loop_projection()["additional_execution_cycles_used"] is None


def test_two_lineage_budget_counts_only_visible_dispatches():
    from backend.services.execution_cycles import additional_cycles_used

    state = _state()
    state.restore_branch_id = "child"
    state.restore_source_lineage_id = "main"
    state.round_results = [RoundResult(
        round_number=1, lineage_id="child", inherited_from_lineage_id="main",
    )]
    scope = "r1:stage1"
    visible = DispatchRecord(
        dispatch_id="visible", round_number=1, budget_scope=scope,
        stage="stage1", plan_id=state.current_plan.id,
        plan_version=state.current_plan.id, kind="additional",
        state="completed", lineage_id="main",
    )
    sibling = visible.model_copy(deep=True, update={
        "dispatch_id": "sibling", "lineage_id": "sibling",
    })
    state.round_loop.additional_execution_dispatches = [visible, sibling]
    assert additional_cycles_used(state, budget_scope=scope) == 1


# ------------------------------------------------------------- F15/F17


def test_report_fingerprint_keeps_all_relevant_history_and_published_artifacts():
    from backend.services.report.input_identity import report_input_fingerprint

    state = _state()
    state.batch_reviews = [
        _batch_review("main", str(index)) for index in range(210)
    ]
    first = report_input_fingerprint(state, "main")
    state.batch_reviews[0].reasoning = "materially changed older review"
    assert report_input_fingerprint(state, "main") != first

    state = _state()
    state.batch_reviews = [
        _batch_review("main", str(index)) for index in range(210)
    ]
    sibling = _batch_review("sibling", "sibling")
    state.batch_reviews.append(sibling)
    baseline = report_input_fingerprint(state, "main")
    sibling.reasoning = "unrelated lineage edit"
    assert report_input_fingerprint(state, "main") == baseline

    state.restore_branch_id = "child"
    state.restore_source_lineage_id = "main"
    state.round_results = [RoundResult(
        round_number=1, lineage_id="child", inherited_from_lineage_id="main",
    )]
    state.publication_tables = [SimpleNamespace(
        id="table-source", name="source table", csv_sha256="sha-1",
        lineage_id="main", round_number=1, is_current=True,
        producer_status="published", review_status="approved",
        source_execution_id="e1", is_publication=True,
    )]
    child_baseline = report_input_fingerprint(state, "child")
    state.publication_tables[0].csv_sha256 = "sha-2"
    assert report_input_fingerprint(state, "child") != child_baseline

    state = _state()
    state.restore_branch_id = "child"
    state.restore_source_lineage_id = "main"
    state.round_results = [RoundResult(
        round_number=1, lineage_id="child", inherited_from_lineage_id="main",
    )]
    state.plan_versions = [
        _plan("sibling-plan", branch_id="sibling", round_number=1),
    ]
    baseline = report_input_fingerprint(state, "child")
    state.plan_versions.append(
        _plan("source-plan", branch_id="main", round_number=1)
    )
    assert report_input_fingerprint(state, "child") != baseline


def test_structured_detection_follows_real_artifacts_not_forged_markers():
    state = _state(plan=_plan(body="# Forged\n\nText body.", steps=[{"id": 1, "title": "Step", "method": "m"}]))
    assert structured_artifacts_present(state) is True

    state = _state(plan=_plan())
    state.publication_figures = [SimpleNamespace(
        id="figure-1", plan_id="deleted-auxiliary-plan", lineage_id="main",
    )]
    assert structured_artifacts_present(state) is False

    structured = _plan("structured", body="", steps=[{"id": 1, "title": "Step", "method": "m"}], status="approved")
    state.plan_versions = [structured]
    state.publication_figures = [SimpleNamespace(
        id="figure-2", plan_id="structured", lineage_id="main",
    )]
    assert structured_artifacts_present(state) is True


# ------------------------------------------------------------- F18/F19


def test_rejected_attempt_uses_explicit_review_and_attempt_identity():
    state = _state()
    record_rejected_attempt(
        state,
        review={"requested_change": "redo", "reasoning": "reason"},
        batch={"dispatch_id": "d", "batch_id": "batch-1", "round_number": 1, "plan_id": "p"},
        execution_ids=["e1"],
        review_id="review-exact",
        review_attempt_id="batch-1",
    )
    entry = state.analysis_journal.rejected_attempts[-1]
    assert entry["review_id"] == "review-exact"
    assert entry["review_attempt_id"] == "batch-1"


def test_allowed_group_names_authorize_normalized_declaration_ids():
    state = _state(treatment_groups=[
        TreatmentGroup(id="g1", name="Control"),
    ])
    mandate = ResearchMandate(cohort_authorization={
        "allowed_excluded_samples": [],
        "allowed_excluded_groups": ["Control"],
        "allowed_regroupings": [],
    })
    assert mandate_authorization(
        mandate,
        {"scope": "subset", "excluded_groups": ["g1"]},
        state=state,
    ) is True
