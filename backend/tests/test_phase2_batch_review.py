"""Phase 2 dispatch and mandatory batch-review behavior through owners."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    AnalysisPlan, AnalysisState, AnnotationClusterEntry,
    AnnotationConfirmationState, AnnotationRecord, ClusterAnnotation,
    CodeExecution, PendingBatchReview, ResearchMandate, RoundLoopState, TaskStatus,
)
from backend.models.schema_parts.cohort import CohortDeclaration
from backend.services.execution_cycles import record_dispatch
from backend.models.schema_parts.round_loop import PendingDispatchIntent
from backend.workflow.agent_nodes import text_plan_batch
from backend.workflow.agent_nodes.bioinformatics_dispatch import (
    _bind_bioinformatics_dispatch_boundary, _execution_cache_key,
)


def _text_state(*, stage="stage1"):
    plan = AnalysisPlan(
        id="plan-1", phase="exploration", stage=stage,
        body="# Plan\n\nQC, cluster and annotate every cluster.",
        status="approved", approved_by="user",
        cohort_declaration_id="cohort-1",
    )
    return AnalysisState(
        user_id="u", plan_format="text", current_round=1,
        status=TaskStatus.RUNNING, round_loop=RoundLoopState(phase="reviewing"),
        current_plan=plan,
        annotation_state=AnnotationConfirmationState(
            annotation_source={"partition_digest": "digest", "observed_cluster_ids": ["0"]},
            cluster_annotations=[
                ClusterAnnotation(
                    cluster_id="0", cell_type="T cell",
                    key_markers=["CD3D"], n_cells=10,
                    n_cells_known=True,
                ),
            ],
            confirmed=True,
        ),
        annotation_record=AnnotationRecord(
            annotation_source={"partition_digest": "digest", "observed_cluster_ids": ["0"]},
            clusters=[
                AnnotationClusterEntry(
                    cluster_id="0", original_cell_type="T cell",
                    final_cell_type="T cell", key_markers=["CD3D"],
                ),
            ],
            auto_confirmed=False,
        ),
        cohort_declarations=[CohortDeclaration(
            id="cohort-1", plan_id="plan-1", plan_version="plan-1",
            scope="full", accepted_by="user",
        )],
        research_mandate=ResearchMandate(),
    )


def _dispatch(state):
    record = record_dispatch(
        state,
        intent=PendingDispatchIntent(
            dispatch_id="dispatch-1", plan_id="plan-1",
            plan_version="plan-1", stage="stage1",
            budget_scope="r1:stage1", kind="initial",
            mandate_snapshot=ResearchMandate(),
        ),
    )
    record.state = "completed"
    record.result_status = "completed"
    return record


class _PI:
    def __init__(self, action="close_review"):
        self.action = action
        self.calls = 0

    async def review_execution_batch(self, state, **kwargs):
        self.calls += 1
        review = {
            "control_action": self.action,
            "reasoning": "The batch executed QC and clustered every cell.",
            "issues": "",
            "requested_change": "redo clustering" if self.action == "request_changes" else "",
            "continuation": "stage2_planning" if self.action == "close_review" else "",
            "reviewed_plan_version": "plan-1",
            "work_done": [
                {"kind": "qc", "text": "QC filtering completed", "execution_ids": ["e1"]},
                {"kind": "clustering", "text": "Clustering completed", "execution_ids": ["e1"]},
            ],
            "round_status_decision": {},
        }
        return review


@pytest.mark.asyncio
async def test_dispatch_boundary_persists_and_reuses_one_identity(monkeypatch):
    state = _text_state()
    state.round_loop.pending_text_revision_dispatch = None
    saves = []

    async def persist():
        saves.append(True)
        return True

    blocked = await _bind_bioinformatics_dispatch_boundary(
        SimpleNamespace(session_id="s"), {}, state, "stage1", persist,
    )
    assert blocked is None
    record = state.round_loop.additional_execution_dispatches[0]
    assert record.dispatch_id
    assert record.kind == "initial"
    first_key = _execution_cache_key(state, "stage1", record.dispatch_id)

    # A second boundary call with an active record reuses it; no extra budget.
    blocked = await _bind_bioinformatics_dispatch_boundary(
        SimpleNamespace(session_id="s"), {}, state, "stage1", persist,
    )
    assert blocked is None
    assert len(state.round_loop.additional_execution_dispatches) == 1
    assert first_key != _execution_cache_key(state, "stage1", "another")


@pytest.mark.asyncio
async def test_batch_review_close_writes_auditable_action(monkeypatch):
    state = _text_state()
    record = _dispatch(state)
    state.code_history = [CodeExecution(
        id="e1", code="qc", execution_status="succeeded",
        evidence_schema_version=2, plan_id="plan-1",
        dispatch_id=record.dispatch_id, round_number=1,
    )]
    pi = _PI("close_review")
    handler = SimpleNamespace(pi_agent=pi, session_id="s")

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    reviewed = await text_plan_batch._run_text_plan_batch_review(
        handler, state,
        {"findings": ["A finding"], "finding_records": [], "figures": []},
        "stage1", direction="", summary="ok", graph_state={},
    )
    assert reviewed["control_action"] == "close_review"
    assert state.batch_reviews[-1].actor == "co_pi"
    assert state.batch_reviews[-1].dispatch_id == record.dispatch_id
    assert state.round_loop.pending_execution_review.review_id
    assert state.round_loop.pending_execution_review.review["control_action"] == "close_review"


@pytest.mark.asyncio
async def test_new_review_captures_round_wait_at_review_start(monkeypatch):
    state = _text_state()
    state.round_wait_seconds = 45
    record = _dispatch(state)
    state.code_history = [CodeExecution(
        id="e1", code="qc", execution_status="succeeded",
        evidence_schema_version=2, plan_id="plan-1",
        dispatch_id=record.dispatch_id, round_number=1,
    )]
    handler = SimpleNamespace(pi_agent=_PI("close_review"), session_id="s")

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    await text_plan_batch._run_text_plan_batch_review(
        handler, state,
        {"findings": [], "finding_records": [], "figures": []},
        "stage1", graph_state={},
    )
    pending = state.round_loop.pending_execution_review
    assert pending is not None
    assert pending.round_wait_seconds == 45


@pytest.mark.asyncio
async def test_batch_review_request_changes_routes_to_discussion(monkeypatch):
    state = _text_state()
    _dispatch(state)
    pi = _PI("request_changes")
    supplementary = AsyncMock()
    handler = SimpleNamespace(
        pi_agent=pi, session_id="s",
        _run_supplementary_analysis=supplementary,
    )

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    reviewed = await text_plan_batch._run_text_plan_batch_review(
        handler, state,
        {"findings": [], "finding_records": [], "figures": []},
        "stage1", graph_state={},
    )
    assert reviewed["control_action"] == "request_changes"
    assert state.round_loop.phase == "discussing"
    assert state.batch_reviews[-1].requested_changes == "redo clustering"
    supplementary.assert_not_awaited()


@pytest.mark.asyncio
async def test_batch_review_failure_never_becomes_approval(monkeypatch):
    from backend.utils.llm_client import UpstreamExhaustedError

    state = _text_state()
    _dispatch(state)

    class BadPI:
        async def review_execution_batch(self, state, **kwargs):
            return {}

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    with pytest.raises(UpstreamExhaustedError):
        await text_plan_batch._run_text_plan_batch_review(
            SimpleNamespace(pi_agent=BadPI(), session_id="s"), state,
            {"findings": [], "finding_records": [], "figures": []},
            "stage1", graph_state={},
        )
    assert state.batch_reviews[-1].control_action == "review_failed"
    assert state.round_loop.pending_execution_review.review["control_action"] == "review_failed"


def test_inspection_resolves_current_prior_omitted_and_unknown_ids():
    from backend.agents.pi.execution_review_batch import collect_inspection_evidence
    from backend.models.schemas import CodeExecution

    state = _text_state()
    state.code_history = [CodeExecution(
        id="e2", code="omitted code", execution_status="succeeded",
        plan_id="plan-1", dispatch_id="dispatch-1", round_number=1,
    )]
    batch = {
        "execution_receipts": [{
            "execution_id": "e1", "status": "succeeded",
            "code": "print(1)", "output": "1",
        }],
        "prior_batch_receipts": [{
            "execution_id": "old", "status": "succeeded",
            "code": "old()", "output": "old",
        }],
        "finding_records": [{"id": "f1", "text": "finding"}],
        "figures": [{"id": "fig1", "name": "UMAP"}],
        "omitted": {"execution": ["e2"]},
    }
    evidence = collect_inspection_evidence(
        state, batch, ["e1", "old", "f1", "fig1", "e2", "unknown"],
    )
    by_id = {item["id"]: item for item in evidence}
    assert by_id["e1"]["kind"] == "execution"
    assert by_id["old"]["kind"] == "execution"
    assert by_id["f1"]["kind"] == "finding"
    assert by_id["fig1"]["kind"] == "figure"
    assert by_id["e2"]["was_omitted_from_dossier"] is True
    assert by_id["unknown"]["kind"] == "not_found"


def test_inspection_images_are_bounded_and_text_fallback_is_explicit(
    tmp_path, monkeypatch,
):
    from backend.agents.pi.execution_review_batch import (
        MAX_INSPECTION_FIGURES_PER_REVIEW,
        collect_inspection_figure_images,
    )

    image = tmp_path / "fig.png"
    image.write_bytes(b"png")
    figures = [
        SimpleNamespace(
            id=f"fig{i}", name=f"Figure {i}", png_path=str(image),
            lineage_id="main", description="d", interpretation="i",
            review_status="pending",
        )
        for i in range(10)
    ]
    state = _text_state()
    state.publication_figures.extend(figures)
    monkeypatch.setattr(
        "backend.utils.image_utils.compress_image_to_base64",
        lambda *args, **kwargs: "base64",
    )
    evidence, images, image_ids = collect_inspection_figure_images(
        state, {}, [figure.id for figure in figures],
        vision_enabled=True, total_so_far=0,
    )
    assert len(images) == 4
    assert image_ids == ["fig0", "fig1", "fig2", "fig3"]
    assert len(evidence) == 4

    evidence, images, image_ids = collect_inspection_figure_images(
        state, {}, [figure.id for figure in figures],
        vision_enabled=True,
        total_so_far=MAX_INSPECTION_FIGURES_PER_REVIEW - 2,
    )
    assert len(images) == 2
    assert len(image_ids) == 2

    evidence, images, image_ids = collect_inspection_figure_images(
        state, {}, ["fig0"], vision_enabled=False,
    )
    assert images == [] and image_ids == []
    assert evidence[0]["status"] == "vision_unavailable"


def _normalized(parsed, *, stage="stage1", remaining=2):
    from backend.agents.pi.execution_review_batch import (
        normalize_batch_review_result,
    )

    plan = SimpleNamespace(id="plan-1", stage=stage)
    return normalize_batch_review_result(
        parsed,
        plan=plan,
        batch={"batch_id": "batch-1", "dispatch_id": "dispatch-1"},
        plan_stage=stage,
        projected_round_status="completed",
        additional_cycles_remaining=remaining,
        inspection_rounds_used=0,
        inspection_ids=[],
        inspection_evidence=[],
        inspected_figure_ids=[],
    )


def test_close_continuation_is_stage_legal_and_invalid_actions_fail():
    close = _normalized({
        "control_action": "close_review",
        "continuation": "continue_workflow",
        "reasoning": "done",
    })
    assert close["continuation"] == "stage2_planning"

    assert _normalized({
        "control_action": "close_review",
        "continuation": "stage2_planning",
        "reasoning": "done",
    }, stage="stage2") is None
    assert _normalized({
        "control_action": "request_changes",
        "requested_change": "redo",
        "reasoning": "issue",
    }, remaining=0) is None


@pytest.mark.asyncio
async def test_soft_judgement_timer_applies_only_its_recommended_action(monkeypatch):
    from datetime import timedelta

    from backend.models.schemas import (
        EscalationOption, EscalationQuestion, EscalationRequest, ResearchMandate,
    )
    from backend.models.schema_parts.round_loop import PendingBatchReview
    from backend.services.escalations import utcnow
    from backend.workflow.agent_nodes import text_plan_batch

    state = _text_state(stage="stage1")
    mandate = ResearchMandate(
        objective="x", autonomy="tiered", soft_escalation_timeout_seconds=0,
    )
    pending = PendingBatchReview(
        batch_id="batch-1", dispatch_id="dispatch-1",
        round_number=1, budget_scope="r1:stage1", plan_id="plan-1",
        review_id="review-1", mandate_snapshot=mandate,
    )
    state.round_loop.pending_execution_review = pending
    question = EscalationQuestion(
        text="Choose",
        options=[EscalationOption(
            label="Close",
            action={
                "control_action": "close_review",
                "continuation": "stage2_planning",
            },
        )],
        recommended=0,
    )
    row = EscalationRequest(
        context="batch_review", gate=None, dispatch_id="dispatch-1",
        review_id="review-1", round_number=1, question=question,
        category="judgement", mandate_snapshot=mandate, status="open",
        deadline_at=utcnow() - timedelta(seconds=1),
    )

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    state.escalations.append(row)
    await text_plan_batch._wait_for_batch_answer(
        SimpleNamespace(), state, row, pending,
    )
    assert row.status == "timed_out"
    assert row.answered_by == "timer"
    assert row.answer["control_action"] == "close_review"

    # Hard/authority questions never acquire a timer action, even if a stale
    # deadline were present.
    row.category = "hard"
    row.deadline_at = utcnow() - timedelta(seconds=1)
    assert text_plan_batch._timer_batch_action(state, pending, row) is None


@pytest.mark.asyncio
async def test_batch_questions_freeze_round_wait_at_review_start(monkeypatch):
    from backend.models.schema_parts.round_loop import PendingBatchReview
    from backend.models.schemas import (
        EscalationOption, EscalationQuestion, ResearchMandate,
    )

    state = _text_state()
    state.round_wait_seconds = 45
    pending = PendingBatchReview(
        batch_id="batch-1", dispatch_id="dispatch-1",
        round_number=1, budget_scope="r1:stage1", plan_id="plan-1",
        review_id="review-1",
        mandate_snapshot=ResearchMandate(
            autonomy="legacy", soft_escalation_timeout_seconds=-1,
        ),
        mandate_captured=True,
    )
    state.round_loop.pending_execution_review = pending
    published = []

    async def persist(owner, st):
        return True

    async def owner_ok(owner, st, pend):
        return None

    async def answer_now(owner, st, row, pend=None):
        published.append(row)
        row.status = "answered"
        row.answered_by = "user"
        row.answer = {
            "control_action": "close_review",
            "continuation": "stage2_planning",
            "reasoning": "ok",
        }

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    monkeypatch.setattr(text_plan_batch, "_check_review_owner", owner_ok)
    monkeypatch.setattr(text_plan_batch, "_wait_for_batch_answer", answer_now)

    def question():
        return EscalationQuestion(
            text="Review the batch",
            options=[EscalationOption(
                label="Close",
                action={
                    "control_action": "close_review",
                    "continuation": "stage2_planning",
                },
            )],
            recommended=0,
            why_asking="legacy batch review",
            impact_if_wrong="wrong wait",
        )

    async def publish():
        return await text_plan_batch.ask_batch_review_question(
            SimpleNamespace(), state, pending, question=question(),
            mandate=pending.mandate_snapshot,
            proposed_category="judgement",
        )

    # An older review row without the captured field migrates once.
    await publish()
    assert pending.round_wait_seconds == 45
    assert published[0].timeout_source == "round_wait"
    assert published[0].timeout_seconds == 45
    assert published[0].soft_timeout_seconds == 45

    # A mid-review round-wait edit must not move this review's inherited wait.
    state.round_wait_seconds = 0
    await publish()
    assert published[1].timeout_source == "round_wait"
    assert published[1].timeout_seconds == 45
    assert published[1].captured_round_wait_seconds == 45
    assert published[1].soft_timeout_seconds == 45


def test_timer_never_grants_budget_extension():
    from backend.models.schema_parts.round_loop import PendingBatchReview
    from backend.workflow.agent_nodes import text_plan_batch

    state = _text_state()
    pending = PendingBatchReview(
        batch_id="batch-1", dispatch_id="dispatch-1",
        round_number=1, budget_scope="r1:stage1", plan_id="plan-1",
        review_id="review-1",
    )
    text_plan_batch._record_extension_from_answer(
        state, pending,
        {"extension_cycles": 2, "answered_by": "timer"},
    )
    assert state.round_loop.budget_extensions == []


@pytest.mark.asyncio
async def test_budget_exhausted_request_changes_requires_durable_extension(
    monkeypatch,
):
    from backend.models.schema_parts.round_loop import PendingDispatchIntent
    from backend.services.execution_cycles import record_dispatch

    state = _text_state()
    _dispatch(state)
    for index in range(3):
        record = record_dispatch(
            state,
            intent=PendingDispatchIntent(
                dispatch_id=f"additional-{index}", plan_id="plan-1",
                plan_version="plan-1", stage="stage1",
                budget_scope="r1:stage1", kind="additional",
                mandate_snapshot=ResearchMandate(),
            ),
        )
        record.state = "failed"
    pi = _PI("request_changes")
    handler = SimpleNamespace(pi_agent=pi, session_id="s")

    async def persist(owner, st):
        return True

    from backend.routes import interaction
    monkeypatch.setattr(interaction, "workflows", {state.id: handler})
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())

    async def answer(owner, st, row, pending):
        await interaction._answer_batch_review_locked(
            st.id, st, row, action={
                "control_action": "request_changes",
                "requested_change": "one revised plan",
                "extension_cycles": 1,
                "reasoning": "explicit user budget grant",
            },
        )

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    monkeypatch.setattr(text_plan_batch, "_wait_for_batch_answer", answer)
    reviewed = await text_plan_batch._run_text_plan_batch_review(
        handler, state,
        {"findings": [], "finding_records": [], "figures": []},
        "stage1", graph_state={},
    )
    assert reviewed["control_action"] == "request_changes"
    assert len(state.round_loop.budget_extensions) == 1
    assert state.round_loop.budget_extensions[0].extra_cycles == 1
