"""Production graph acceptance for the Phase 2 text-plan loop."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.models.schemas import (
    AcceptedFoundationInventory,
    AcceptedFoundationStep,
    AnalysisPhase,
    BatchReview,
    AnalysisPlan,
    AnalysisState,
    CodeExecution,
    DataFile,
    ResearchMandate,
    TaskStatus,
    TreatmentGroup,
)
from backend.models.schema_parts.cohort import CohortDeclaration
from backend.services.escalations import (
    batch_review_context_key, build_batch_review_escalation,
    enqueue_escalation,
)
from backend.services.execution_cycles import (
    additional_cycles_remaining,
    additional_cycles_used,
    dispatch_records,
)
from backend.models.schema_parts.round_loop import (
    PendingBatchReview, PendingDispatchIntent,
)
from backend.services.execution_cycles import record_dispatch
from backend.services.plan_versions import (
    bind_cohort_declaration, record_approved_version,
)


def _text_plan(plan_id: str = "plan-initial") -> AnalysisPlan:
    return AnalysisPlan(
        id=plan_id,
        phase="exploration",
        stage="full",
        body="# Approved plan\n\nRun the analysis and report it.",
        steps=[],
        status="approved",
        approved_by="user",
        cohort_declaration_draft={"scope": "full"},
    )


def _graph_state() -> AnalysisState:
    state = AnalysisState(
        id="graph-acceptance",
        user_id="owner",
        plan_format="text",
        current_round=2,
        status=TaskStatus.RUNNING,
        analysis_phase=AnalysisPhase.EXPLORATION,
        research_mandate=ResearchMandate(
            objective="graph policy", autonomy="tiered",
        ),
        treatment_groups=[
            TreatmentGroup(id="g1", name="Control", sample_count=1),
        ],
        data_files=[DataFile(
            id="file-1", filename="data.h5ad", file_path="/tmp/data.h5ad",
            section="sequencing", data_type="scRNA-seq", group_id="g1",
        )],
        # A Round 2 (and Stage 2) plan is an Innovation plan: it needs a
        # resolved Round 1 foundation identity to be planned and approved.
        accepted_foundation_inventories=[AcceptedFoundationInventory(
            inventory_id="foundation-graph-r1",
            round_number=1,
            plan_id="round1-plan",
            planning_stage="stage1",
            lineage_id="main",
            adata_checkpoint_id="checkpoint-graph-r1",
            steps=[AcceptedFoundationStep(
                plan_step_id=1,
                title="Baseline",
                method="scanpy.pp.filter_cells",
                evidence_execution_ids=["receipt-graph-r1"],
            )],
        )],
    )
    state.current_plan = _text_plan()
    bind_cohort_declaration(
        state,
        state.current_plan,
        {"scope": "full"},
        actor="user",
        decision_id="initial-approval",
    )
    record_approved_version(state, state.current_plan)
    state.round_loop.phase = "executing"
    state.restore_resume_kind = "graph_node"
    state.restore_resume_node = "bioinformatics_analysis"
    return state


class _BioAgent:
    def __init__(self):
        self.execution_count = 0
        self.revision_count = 0

    def reset_history(self):
        return None

    async def run_autonomous_analysis(
        self, state, instruction, *, max_steps, **kwargs,
    ):
        self.execution_count += 1
        dispatch_id = str(kwargs.get("dispatch_id") or "")
        durable = AnalysisState.model_validate_json(self.durable_snapshots[-1])
        admitted = next(item for item in dispatch_records(durable) if item.dispatch_id == dispatch_id)
        assert admitted.state == "executing"
        assert admitted.plan_id == state.current_plan.id
        execution_id = f"exec-{self.execution_count}"
        return {
            "status": "completed",
            "findings": [f"finding {self.execution_count}"],
            "finding_records": [],
            "figures": [],
            "summary": f"batch {self.execution_count} completed",
            "steps_executed": 1,
            "code_history": [CodeExecution(
                id=execution_id,
                code="print('ok')",
                execution_status="succeeded",
                evidence_schema_version=2,
                plan_id=state.current_plan.id,
                dispatch_id=dispatch_id,
                round_number=state.current_round,
                lineage_id=state.restore_branch_id or "main",
            )],
            "analysis_log": [],
            "attempt_execution_ids": [execution_id],
            "settlement_attempt_execution_ids": [execution_id],
            "execution_receipt_ids": [execution_id],
        }

    async def revise_plan_incrementally(
        self, state, current_plan, pi_feedback, **kwargs,
    ):
        self.revision_count += 1
        return AnalysisPlan(
            id=f"plan-revision-{self.revision_count}",
            phase=current_plan.phase,
            stage=current_plan.stage,
            body=(
                f"# Revised plan {self.revision_count}\n\n"
                f"Apply: {pi_feedback[:200]}"
            ),
            steps=[],
            status="draft",
            revision_of=current_plan.id,
            revision_reason=str(pi_feedback)[:500],
            change_explanation=f"Revision {self.revision_count}",
            cohort_declaration_draft={"scope": "full"},
        )

    async def generate_analysis_plan(self, *args, **kwargs):
        raise AssertionError("initial plan must not be regenerated")


class _PIAgent:
    def __init__(self, actions):
        self.actions = list(actions)
        self.review_calls = []

    async def review_execution_batch(self, state, **kwargs):
        self.review_calls.append(kwargs)
        action = self.actions.pop(0)
        plan = kwargs["plan"]
        receipts = list((kwargs.get("batch") or {}).get("execution_receipts") or [])
        execution_id = str(receipts[0].get("execution_id") or "") if receipts else ""
        work_done = (
            [
                {"kind": "qc", "text": "QC filtering completed", "execution_ids": [execution_id]},
                {"kind": "clustering", "text": "Leiden clustering completed", "execution_ids": [execution_id]},
            ]
            if str(getattr(plan, "stage", "")) == "stage1" and execution_id
            else []
        )
        return {
            "control_action": action,
            "reasoning": f"review action {action}",
            "issues": "needs a change" if action == "request_changes" else "",
            "requested_change": (
                "revise the next batch" if action == "request_changes" else ""
            ),
            "continuation": (
                "end_analysis"
                if action == "close_review" and str(getattr(plan, "stage", "")) == "stage1"
                else "continue_workflow" if action == "close_review" else ""
            ),
            "reviewed_plan_version": plan.id,
            "work_done": work_done,
            "round_status_decision": {},
        }

    async def review_bioinfo_plan(self, *args, **kwargs):
        return {
            "decision": "approved",
            "feedback": "",
            "modifications": [],
            "modification_dispositions": [],
        }


class _GraphHarness:
    def __init__(self, state, pi_actions, node_overrides=None):
        from langgraph.checkpoint.memory import MemorySaver
        from backend.workflow.core import SingleCellAnalysisWorkflow

        self.snapshots = []
        self.wf = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
        self.wf.session_id = state.id
        self.wf.config = SimpleNamespace(
            max_rounds=6, bioinfo_max_steps=5, convergence_rounds=2,
        )
        self.wf.checkpointer = MemorySaver()
        self.wf.restore_entry_loader = None
        self.wf.message_callback = self._message
        self.wf.state_callback = self._persist
        self.wf._settings_provider = SimpleNamespace(
            get_model=lambda name: "" if name == "supervisor" else "test-model",
        )
        self.wf._pause_event = asyncio.Event()
        self.wf._pause_event.set()
        self.wf._batch_review_event = asyncio.Event()
        self.wf._batch_review_answer = None
        self.wf._pause_bioinformatics_tail_lock = None
        self.wf.bioinformatics_agent = _BioAgent()
        self.wf.bioinformatics_agent.durable_snapshots = self.snapshots
        self.wf.pi_agent = _PIAgent(pi_actions)
        self.wf.supervisor_agent = None
        self.wf._figure_review_callback = None
        self.wf._supervisor_callback = None
        self.wf._build_planning_context = lambda graph_state: {}
        self.wf._collect_agent_suggestions = lambda result: []
        self.wf._require_core_agent = AsyncMock(return_value=None)
        self.wf._wait_for_llm_intervention = AsyncMock()

        async def stop_node(graph_state):
            graph_state["should_continue"] = False
            return graph_state

        self.wf._literature_research = stop_node
        self.wf._pi_synthesis = stop_node
        self.wf._wait_for_user_input = stop_node
        self.wf._generate_final_report = stop_node
        self.wf._generate_graphic_abstract = stop_node
        self.wf._generate_detailed_report = stop_node
        self.planning_state = None
        if node_overrides:
            for name, value in node_overrides.items():
                setattr(self.wf, name, value)
        self.wf._build_graph()

    async def _message(self, *args, **kwargs):
        return None

    async def _persist(self, state, *, force=False):
        summaries = tuple((r.round_number, r.pi_summary) for r in state.round_results)
        if summaries and summaries != getattr(self, "_saved_round_summaries", ()):
            assert force, "new synthesis must be force-saved before routing"
        self._saved_round_summaries = summaries
        self.snapshots.append(state.model_dump_json())
        return True

    async def run(self, state, *, timeout=10.0):
        workflow_state = self.wf._make_initial_workflow_state(
            state, current_round=state.current_round,
        )
        return await asyncio.wait_for(
            self.wf.compiled_graph.ainvoke(
                workflow_state,
                {"configurable": {"thread_id": state.id}},
            ),
            timeout,
        )


@pytest.mark.asyncio
async def test_production_graph_runs_initial_plus_three_revisions_and_reloads():
    state = _graph_state()
    harness = _GraphHarness(state, [
        "request_changes",
        "request_changes",
        "request_changes",
        "close_review",
    ])
    result = await harness.run(state)
    final = result["analysis_state"]

    records = dispatch_records(final)
    assert len(records) == 4, (
        result.get("_restore_entry_plan"),
        result.get("_restore_resume_node"),
        result.get("_resume_loop_target"),
        final.status,
        final.current_plan.id if final.current_plan else None,
        len(harness.snapshots),
    )
    assert [record.kind for record in records] == [
        "initial", "additional", "additional", "additional",
    ]
    assert additional_cycles_used(final, budget_scope="r2:full") == 3
    assert additional_cycles_remaining(
        final, budget_scope="r2:full", mandate=final.research_mandate,
    ) == 0
    assert all(record.review_id for record in records)
    assert all(record.review_status == "reviewed" for record in records)
    assert harness.wf.bioinformatics_agent.execution_count == 4
    assert harness.wf.bioinformatics_agent.revision_count == 3
    assert len(harness.wf.pi_agent.review_calls) == 4
    assert {plan.id for plan in final.plan_versions} == {
        "plan-initial",
        "plan-revision-1",
        "plan-revision-2",
        "plan-revision-3",
    }
    assert final.current_plan.id == "plan-revision-3"
    assert final.current_plan.status == "approved"
    assert final.round_loop.pending_execution_review is None
    assert final.round_loop.execution_review_continuation.action == (
        "continue_workflow"
    )

    # Every durable state callback gets reloaded from bytes; the last one is
    # the post-close loop state and must retain exact dispatch/review identity.
    reloaded = AnalysisState.model_validate_json(harness.snapshots[-1])
    reloaded_records = dispatch_records(reloaded)
    assert [record.dispatch_id for record in reloaded_records] == [
        record.dispatch_id for record in records
    ]
    assert [record.review_id for record in reloaded_records] == [
        record.review_id for record in records
    ]
    assert {review.id for review in reloaded.batch_reviews} == {
        review.id for review in final.batch_reviews
    }
    assert reloaded.round_loop.pending_execution_review is None


def _seed_dispatch(
    state, dispatch_id, *, kind="initial", state_value="completed",
):
    record = record_dispatch(
        state,
        intent=PendingDispatchIntent(
            dispatch_id=dispatch_id,
            plan_id=state.current_plan.id,
            plan_version=state.current_plan.id,
            stage=state.current_plan.stage,
            budget_scope=f"r{state.current_round}:{state.current_plan.stage}",
            kind=kind,
            mandate_snapshot=state.research_mandate.model_copy(deep=True),
        ),
    )
    record.state = state_value
    record.result_status = "completed"
    record.started_at = "2026-01-01T00:00:00+00:00"
    return record


def _execution(state, dispatch_id, execution_id="exec-existing"):
    return CodeExecution(
        id=execution_id,
        code="print('existing')",
        execution_status="succeeded",
        evidence_schema_version=2,
        plan_id=state.current_plan.id,
        dispatch_id=dispatch_id,
        round_number=state.current_round,
        lineage_id=state.restore_branch_id or "main",
    )


async def _answer_open_batch_review(harness, option_label, monkeypatch, timeout=5.0):
    from backend.routes import interaction

    monkeypatch.setattr(
        interaction, "workflows", {harness.wf.session_id: harness.wf},
    )
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())

    async def save(*args, **kwargs):
        return True

    monkeypatch.setattr(interaction, "async_save_session", save)

    async def poll():
        while True:
            state = getattr(
                harness.wf, "_current_analysis_state", None,
            )
            if state is not None:
                row = next(
                    (item for item in state.escalations
                     if item.context == "batch_review" and item.status == "open"),
                    None,
                )
                if row is not None:
                    await interaction._answer_batch_review_locked(
                        harness.wf.session_id, state, row, option_index=next(
                            i for i, option in enumerate(row.question.options)
                            if option.label == option_label
                        ),
                    )
                    return row
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(poll(), timeout)


@pytest.mark.asyncio
async def test_graph_uncertain_started_dispatch_is_reviewed_without_replay():
    state = _graph_state()
    record = _seed_dispatch(state, "dispatch-uncertain", state_value="executing")
    state.code_history = [_execution(state, record.dispatch_id)]
    harness = _GraphHarness(state, ["close_review"])
    result = await harness.run(state)
    final = result["analysis_state"]

    records = dispatch_records(final)
    assert len(records) == 1
    assert records[0].dispatch_id == "dispatch-uncertain"
    assert records[0].state == "completed"
    assert records[0].outcome_uncertain is True
    assert records[0].review_id
    assert harness.wf.bioinformatics_agent.execution_count == 0
    assert harness.wf.pi_agent.review_calls
    assert "uncertain" in str(
        harness.wf.pi_agent.review_calls[0]["batch"].get("summary") or ""
    ).lower()


@pytest.mark.asyncio
async def test_graph_budget_exhaustion_asks_user_and_never_admits_fifth_dispatch(monkeypatch):
    state = _graph_state()
    _seed_dispatch(state, "dispatch-initial", kind="initial")
    for index in range(3):
        _seed_dispatch(state, f"dispatch-extra-{index}", kind="additional")
    latest = state.round_loop.additional_execution_dispatches[-1]
    for record in state.round_loop.additional_execution_dispatches[:-1]:
        review_id = f"review-{record.dispatch_id}"
        record.review_id = review_id
        record.review_status = "reviewed"
        state.batch_reviews.append(BatchReview(
            id=review_id,
            review_attempt_id=record.dispatch_id,
            dispatch_id=record.dispatch_id,
            round_number=record.round_number,
            budget_scope=record.budget_scope,
            plan_id=record.plan_id,
            plan_version=record.plan_version,
            actor="co_pi",
            control_action="close_review",
            lineage_id=record.lineage_id,
        ))
    state.code_history = [_execution(state, latest.dispatch_id)]
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id=latest.dispatch_id,
        dispatch_id=latest.dispatch_id,
        round_number=state.current_round,
        budget_scope=latest.budget_scope,
        plan_id=state.current_plan.id,
        plan_version_text=state.current_plan.id,
        batch={"status": "completed", "summary": "third extra"},
        review={},
        review_id="review-budget",
        mandate_snapshot=state.research_mandate.model_copy(deep=True),
        mandate_captured=True,
    )
    harness = _GraphHarness(state, ["request_changes"])
    run_task = asyncio.create_task(harness.run(state, timeout=8.0))
    answer_task = asyncio.create_task(_answer_open_batch_review(
        harness, "Stop and report stored results", monkeypatch,
    ))
    try:
        result, row = await asyncio.wait_for(
            asyncio.gather(run_task, answer_task), timeout=10.0,
        )
    finally:
        for task in (run_task, answer_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(run_task, answer_task, return_exceptions=True)
    final = result["analysis_state"]

    assert len(dispatch_records(final)) == 4
    assert additional_cycles_used(final, budget_scope="r2:full") == 3
    assert not final.round_loop.budget_extensions
    assert row.status == "answered"
    row = next(item for item in final.escalations if item.id == row.id)
    assert row.resolution_phase == "consumed"
    assert final.round_loop.pending_execution_review is None
    last_review = final.batch_reviews[-1]
    assert last_review.actor == "user"
    assert last_review.control_action == "close_review"
    assert harness.wf.bioinformatics_agent.execution_count == 0


@pytest.mark.asyncio
async def test_graph_started_runtime_unavailable_without_receipts_still_reviews():
    state = _graph_state()
    record = _seed_dispatch(state, "dispatch-no-runtime", state_value="executing")
    record.runtime_resume_available = False
    harness = _GraphHarness(state, ["close_review"])
    result = await harness.run(state)
    final = result["analysis_state"]

    assert len(dispatch_records(final)) == 1
    assert harness.wf.bioinformatics_agent.execution_count == 0
    assert harness.wf.pi_agent.review_calls
    assert "uncertain" in str(
        harness.wf.pi_agent.review_calls[0]["batch"].get("summary") or ""
    ).lower()
    assert final.round_loop.pending_execution_review is None
    assert final.round_loop.execution_review_continuation.action != "end_analysis"


def _open_batch_question(state, pending, *, raw_action="close_review"):
    from backend.models.schema_parts.gate_decisions import (
        EscalationOption, EscalationQuestion,
    )
    from backend.models.schemas import GateDecisionRecord

    pending.review = {
        "control_action": raw_action,
        "reasoning": "The PI proposed this action.",
        "requested_change": "revise" if raw_action == "request_changes" else "",
        "continuation": "continue_workflow",
        "round_status_decision": {"decided": "completed"},
        "review_available": True,
    }
    question = EscalationQuestion(
        text="A host readiness gate needs your answer.",
        options=[
            EscalationOption(
                label="Close",
                action={
                    "control_action": "close_review",
                    "continuation": "end_analysis",
                },
            ),
            EscalationOption(
                label="Change",
                action={
                    "control_action": "request_changes",
                    "requested_change": "redo",
                },
            ),
        ],
    )
    row = build_batch_review_escalation(
        state,
        dispatch_id=pending.dispatch_id,
        review_id=pending.review_id,
        batch_id=pending.batch_id,
        question=question,
        mandate=pending.mandate_snapshot,
        hard_trigger="execution_readiness",
        proposed_category="judgement",
        context_extra={"proposed_continuation": "end_analysis"},
        round_number=pending.round_number,
        stage=state.current_plan.stage,
    )
    # The pending context is the question's exact owner; it must exist before
    # the row can open and start its captured clock.
    contexts = state.pending_gate_context
    contexts[batch_review_context_key(
        pending.dispatch_id, pending.review_id,
    )] = {
        "instance_id": row.gate_instance_id,
        "batch_id": pending.batch_id,
        "dispatch_id": pending.dispatch_id,
        "review_id": pending.review_id,
        "ready": True,
        "terminal_recorded": False,
        "stop_recorded": False,
    }
    enqueue_escalation(state, row)
    pending.escalation_id = row.id
    return row


def _pending_close_fixture(state, *, pilot_review_id="review-open"):
    dispatch = _seed_dispatch(state, "dispatch-open")
    state.code_history = [_execution(state, dispatch.dispatch_id)]
    pending = PendingBatchReview(
        batch_id=dispatch.dispatch_id,
        dispatch_id=dispatch.dispatch_id,
        round_number=state.current_round,
        budget_scope=dispatch.budget_scope,
        plan_id=state.current_plan.id,
        plan_version_text=state.current_plan.id,
        batch={"status": "completed", "summary": "stored batch"},
        review={},
        review_id=pilot_review_id,
        mandate_snapshot=state.research_mandate.model_copy(deep=True),
        mandate_captured=True,
    )
    state.round_loop.pending_execution_review = pending
    state.status = TaskStatus.WAITING_INPUT
    return pending


@pytest.mark.asyncio
async def test_cold_open_question_waits_for_authorized_answer_without_replay(monkeypatch):
    state = _graph_state()
    pending = _pending_close_fixture(state)
    row = _open_batch_question(state, pending)
    state = AnalysisState.model_validate_json(state.model_dump_json())
    row = next(item for item in state.escalations if item.id == row.id)
    harness = _GraphHarness(state, [])
    run_task = asyncio.create_task(harness.run(state, timeout=8.0))
    answer_task = asyncio.create_task(_answer_open_batch_review(
        harness, "Close", monkeypatch,
    ))
    try:
        result, answered = await asyncio.wait_for(
            asyncio.gather(run_task, answer_task), timeout=10.0,
        )
    finally:
        for task in (run_task, answer_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(run_task, answer_task, return_exceptions=True)
    final = result["analysis_state"]
    assert answered.id == row.id
    assert not harness.wf.pi_agent.review_calls
    assert harness.wf.bioinformatics_agent.execution_count == 0
    assert next(item for item in final.escalations if item.id == row.id).resolution_phase == "consumed"
    assert final.round_loop.pending_execution_review is None
    assert final.batch_reviews[-1].actor == "user"
    assert final.batch_reviews[-1].control_action == "close_review"


@pytest.mark.asyncio
async def test_cold_received_answer_is_consumed_without_replaying_the_model(monkeypatch):
    from backend.routes import interaction

    state = _graph_state()
    pending = _pending_close_fixture(state, pilot_review_id="review-received")
    row = _open_batch_question(state, pending)
    state = AnalysisState.model_validate_json(state.model_dump_json())
    row = next(item for item in state.escalations if item.id == row.id)
    harness = _GraphHarness(state, [])
    monkeypatch.setattr(
        interaction, "workflows", {harness.wf.session_id: harness.wf},
    )
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())

    async def save(*args, **kwargs):
        return True

    monkeypatch.setattr(interaction, "async_save_session", save)
    await interaction._answer_batch_review_locked(
        harness.wf.session_id, state, row,
        action={"control_action": "close_review", "continuation": "end_analysis"},
    )
    assert row.status == "answered"
    harness.wf._batch_review_event.clear()
    result = await harness.run(state, timeout=8.0)
    final = result["analysis_state"]
    assert not harness.wf.pi_agent.review_calls
    assert harness.wf.bioinformatics_agent.execution_count == 0
    assert next(item for item in final.escalations if item.id == row.id).resolution_phase == "consumed"
    assert final.round_loop.pending_execution_review is None
    assert final.batch_reviews[-1].actor == "user"


def _add_stage1_annotation(state):
    from backend.models.schemas import (
        AnnotationClusterEntry, AnnotationConfirmationState,
        AnnotationRecord, ClusterAnnotation,
    )

    state.annotation_state = AnnotationConfirmationState(
        annotation_source={"partition_digest": "stage1-digest", "observed_cluster_ids": ["0"]},
        cluster_annotations=[ClusterAnnotation(
            cluster_id="0", cell_type="T cell", key_markers=["CD3D"],
        )],
        confirmed=True,
    )
    state.annotation_record = AnnotationRecord(
        annotation_source={"partition_digest": "stage1-digest", "observed_cluster_ids": ["0"]},
        clusters=[AnnotationClusterEntry(
            cluster_id="0", original_cell_type="T cell",
            final_cell_type="T cell", key_markers=["CD3D"],
        )],
    )


@pytest.mark.asyncio
async def test_stage1_end_analysis_continues_stage2_in_same_round(monkeypatch):
    from backend.models.schemas import RoundResult
    from backend.workflow.synthesis_parts.phases import (
        _apply_text_synthesis_continuation,
    )

    state = _graph_state()
    state.current_plan = _text_plan("plan-stage1")
    state.current_plan.stage = "stage1"
    state.current_plan.body = "# Stage 1 plan\n\nQC, cluster and annotate."
    bind_cohort_declaration(
        state, state.current_plan, {"scope": "full"},
        actor="user", decision_id="stage1-approval",
    )
    record_approved_version(state, state.current_plan)
    _add_stage1_annotation(state)
    state.current_round = 2
    state.restore_resume_kind = "graph_node"
    state.restore_resume_node = "bioinformatics_analysis"
    harness = None

    async def synthesis(graph_state):
        round_result = RoundResult(
            round_number=graph_state["analysis_state"].current_round,
            pi_summary="Stage 1 batch settled.",
            bioinformatics_findings=["finding 0"],
        )
        _apply_text_synthesis_continuation({
            "analysis_state": graph_state["analysis_state"],
            "round_result": round_result,
            "state": graph_state,
        })
        # Synthesis persists the recommendation with its owning round result.
        # A graph-local result alone cannot authorize the Stage 2 transition.
        graph_state["analysis_state"].round_results.append(round_result)
        await harness._persist(graph_state["analysis_state"], force=True)
        graph_state["round_result"] = round_result
        return graph_state

    async def user_continues(graph_state):
        loop = graph_state["analysis_state"].round_loop
        assert loop.round_stop_recommendation is not None
        assert loop.round_stop_recommendation.resume_stage == "stage2"
        graph_state["should_continue"] = True
        graph_state["human_stop_requested"] = False
        # The real gate-answer transition owner must durably commit the
        # same-round Stage 2 decision before routing; the override only stands
        # in for the user's click, not for that owner.
        from backend.workflow.synthesis_parts.phases import (
            _commit_stage1_same_round_continue,
        )

        await _commit_stage1_same_round_continue(harness.wf, graph_state)
        return graph_state

    async def stop_planning(graph_state):
        graph_state["failed_node"] = "planning_dialogue"
        graph_state["should_continue"] = False
        return graph_state

    harness = _GraphHarness(
        state, ["close_review"],
        node_overrides={
            "_pi_synthesis": synthesis,
            "_wait_for_user_input": user_continues,
            "_planning_dialogue": stop_planning,
        },
    )
    # Phase 4 persists the disabled-review setting snapshot against the live
    # session owner, even when Supervisor is not enabled.
    from backend.state import sessions
    from backend.services import session_store
    monkeypatch.setitem(sessions, state.id, state)
    async def save_owner(session_id, current, *, force=False):
        assert session_id == state.id
        return await harness._persist(current, force=force)
    monkeypatch.setattr(session_store, "async_save_session", save_owner)
    async def publish_owner(current, *, force=False):
        # Match the application state callback: graph checkpoints may produce
        # a new state object, which becomes current before review starts.
        monkeypatch.setitem(sessions, current.id, current)
        return await harness._persist(current, force=force)
    harness.wf.state_callback = publish_owner
    result = await harness.run(state)
    final = result["analysis_state"]

    stop = final.round_loop.round_stop_recommendation
    assert stop is not None
    assert stop.resume_stage == "stage2"
    assert stop.consumed is True
    assert final.current_round == 2
    assert final.current_plan is None
    assert final.final_report_requested is False
    assert len(dispatch_records(final)) == 1
    assert final.batch_reviews[-1].continuation == "end_analysis"
    # The same-round router did not increment or reinitialize the round.
    assert final.round_loop.execution_review_continuation.consumed is True


@pytest.mark.asyncio
async def test_graph_branch_inherits_source_records_and_hides_siblings():
    from backend.services.review_history import (
        bounded_review_projection,
    )

    state = _graph_state()
    state.restore_source_lineage_id = "main"
    source_plan_id = "source-plan"
    source_intent = PendingDispatchIntent(
        dispatch_id="source-dispatch",
        plan_id=source_plan_id,
        plan_version=source_plan_id,
        stage="full",
        budget_scope="r2:full",
        kind="initial",
        mandate_snapshot=state.research_mandate.model_copy(deep=True),
    )
    source = record_dispatch(state, intent=source_intent)
    source.state = "completed"
    source.review_id = "review-source"
    source.review_status = "reviewed"
    source.lineage_id = "main"
    # Capture the exact inherited dispatch identity before the branch changes,
    # as the real restore owner does.
    from backend.services.round_snapshots.restore import (
        _capture_inherited_execution_bindings,
    )

    _capture_inherited_execution_bindings(state, "main")
    state.restore_branch_id = "child"
    sibling = source.model_copy(deep=True, update={
        "dispatch_id": "sibling-dispatch", "lineage_id": "sibling",
    })
    state.round_loop.additional_execution_dispatches.append(sibling)
    state.batch_reviews = [
        BatchReview(
            id="review-source", review_attempt_id="source-dispatch",
            dispatch_id="source-dispatch", round_number=2,
            budget_scope="r2:full", plan_id=source_plan_id,
            plan_version=source_plan_id, actor="co_pi",
            control_action="close_review", lineage_id="main",
        ),
        BatchReview(
            id="review-sibling", review_attempt_id="sibling-dispatch",
            dispatch_id="sibling-dispatch", round_number=2,
            budget_scope="r2:full", plan_id=source_plan_id,
            plan_version=source_plan_id, actor="co_pi",
            control_action="close_review", lineage_id="sibling",
        ),
    ]
    harness = _GraphHarness(state, ["close_review"])
    result = await harness.run(state)
    final = result["analysis_state"]

    summaries = final.batch_summaries(round_number=2)
    summary_ids = {item["dispatch_id"] for item in summaries}
    assert "source-dispatch" in summary_ids
    assert "sibling-dispatch" not in summary_ids
    assert any(item["dispatch_id"] != "source-dispatch" for item in summaries)
    projected = bounded_review_projection(
        final, lineage_id="child", limit=20,
    )
    projected_ids = {item["id"] for item in projected}
    assert "review-source" in projected_ids
    assert "review-sibling" not in projected_ids
    assert any(item.startswith("review_") for item in projected_ids)


def test_batch_answer_save_failure_rolls_back_without_consuming_question(monkeypatch):
    from backend.routes import interaction

    state = _graph_state()
    pending = _pending_close_fixture(state)
    row = _open_batch_question(state, pending)
    harness = _GraphHarness(state, [])
    monkeypatch.setattr(
        interaction, "workflows", {harness.wf.session_id: harness.wf},
    )
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())

    async def fail_save(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(interaction, "async_save_session", fail_save)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(interaction._answer_batch_review_locked(
            harness.wf.session_id, state, row,
            action={
                "control_action": "close_review",
                "continuation": "end_analysis",
            },
        ))
    assert caught.value.status_code == 503
    restored = next(item for item in state.escalations if item.id == row.id)
    assert restored.status == "open"
    assert restored.answer is None
    assert restored.resolution_phase != "received"
    assert state.round_loop.pending_execution_review is not None
