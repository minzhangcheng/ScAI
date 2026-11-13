"""Execution-readiness host facts for batch close and integration."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    AnnotationClusterEntry,
    AnnotationConfirmationState,
    AnnotationRecord,
    ClusterAnnotation,
    CodeExecution,
    ExplorationReport,
    ResearchMandate,
)
from backend.services.execution_readiness import (
    assess_batch_close_readiness,
    assess_integration_readiness,
    prepare_direction_discovery,
)


def _state(stage: str = "stage1") -> AnalysisState:
    plan = AnalysisPlan(
        id="plan-1",
        phase="exploration",
        stage=stage,
        body="# Plan\n\nQC and cluster.",
        status="approved",
        steps=[],
    )
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=1,
        current_plan=plan, research_mandate=ResearchMandate(),
    )
    state.code_history = [
        CodeExecution(
            id="e1", code="scanpy.pp.qc", execution_status="succeeded",
            evidence_schema_version=2, plan_id="plan-1", round_number=1,
            lineage_id="main", adata_source_preparation_id="prep-1",
        ),
        CodeExecution(
            id="e2", code="leiden", execution_status="succeeded",
            evidence_schema_version=2, plan_id="plan-1", round_number=1,
            lineage_id="main", adata_source_preparation_id="prep-1",
        ),
    ]
    state.annotation_state = AnnotationConfirmationState(
        annotation_source={
            "partition_digest": "digest-1", "preparation_id": "prep-1",
            "observed_cluster_ids": ["0"],
        },
        cluster_annotations=[
            ClusterAnnotation(
                cluster_id="0", cell_type="T cell", key_markers=["CD3D"],
            ),
        ],
        confirmed=True,
    )
    state.annotation_record = AnnotationRecord(
        annotation_source={
            "partition_digest": "digest-1", "preparation_id": "prep-1",
            "observed_cluster_ids": ["0"],
        },
        clusters=[
            AnnotationClusterEntry(
                cluster_id="0", original_cell_type="T cell",
                final_cell_type="T cell", key_markers=["CD3D"],
            ),
        ],
        auto_confirmed=False,
    )
    return state


def _pending(state: AnalysisState, work_done):
    from backend.models.schema_parts.round_loop import PendingBatchReview

    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="batch-1", dispatch_id="dispatch-1",
        round_number=1, budget_scope="r1:stage1", plan_id="plan-1",
        batch={}, review={"control_action": "close_review", "work_done": work_done},
        review_id="review-1",
    )


def test_stage1_close_requires_receipt_cited_qc_and_clustering_facts():
    state = _state()
    _pending(state, [
        {"kind": "qc", "text": "QC filtering completed", "execution_ids": ["e1"]},
        {"kind": "clustering", "text": "Leiden clustering completed", "execution_ids": ["e2"]},
    ])
    result = assess_batch_close_readiness(
        state, plan=state.current_plan, stage="stage1", round_number=1,
    )
    assert result.ready is True
    assert result.missing == []

    _pending(state, [
        {"text": "QC filtering completed", "execution_ids": ["missing"]},
    ])
    result = assess_batch_close_readiness(
        state, plan=state.current_plan, stage="stage1", round_number=1,
    )
    assert result.ready is False
    assert any("successful QC/clustering receipts" in item for item in result.missing)

    # A cited receipt without an explicit host work kind cannot pass through
    # prose inference.
    _pending(state, [
        {"text": "QC filtering completed", "execution_ids": ["e1"]},
        {"text": "Leiden clustering completed", "execution_ids": ["e2"]},
    ])
    result = assess_batch_close_readiness(
        state, plan=state.current_plan, stage="stage1", round_number=1,
    )
    assert result.ready is False
    assert any("no receipt-cited QC" in item for item in result.missing)


def test_stage1_close_rejects_combined_facts_and_incomplete_annotation_record():
    state = _state()
    _pending(state, [
        {"kind": "qc", "text": "QC and clustering completed", "execution_ids": ["e1", "e2"]},
    ])
    result = assess_batch_close_readiness(
        state, plan=state.current_plan, stage="stage1", round_number=1,
    )
    assert result.ready is False
    assert any("no receipt-cited clustering" in item for item in result.missing)

    _pending(state, [
        {"kind": "qc", "text": "QC filtering completed", "execution_ids": ["e1"]},
        {"kind": "clustering", "text": "Leiden clustering completed", "execution_ids": ["e2"]},
    ])
    state.annotation_record = None
    result = assess_batch_close_readiness(
        state, plan=state.current_plan, stage="stage1", round_number=1,
    )
    assert any("confirmed annotation record is missing" in item for item in result.missing)

    state = _state()
    _pending(state, [
        {"kind": "qc", "text": "QC filtering completed", "execution_ids": ["e1"]},
        {"kind": "clustering", "text": "Leiden clustering completed", "execution_ids": ["e2"]},
    ])
    state.annotation_state.cluster_annotations.append(
        ClusterAnnotation(
            cluster_id="1", cell_type="B cell", key_markers=["CD79A"],
        ),
    )
    result = assess_batch_close_readiness(
        state, plan=state.current_plan, stage="stage1", round_number=1,
    )
    assert any("full observed cluster inventory" in item for item in result.missing)

    state = _state()
    _pending(state, [
        {"kind": "qc", "text": "QC filtering completed", "execution_ids": ["e1"]},
        {"kind": "clustering", "text": "Leiden clustering completed", "execution_ids": ["e2"]},
    ])
    state.annotation_state.confirmed = False
    state.annotation_record.auto_confirmed = False
    result = assess_batch_close_readiness(
        state, plan=state.current_plan, stage="stage1", round_number=1,
    )
    assert any("was not confirmed" in item for item in result.missing)


def test_stage1_close_accepts_receipts_from_approved_predecessor_revision():
    state = _state()
    predecessor = AnalysisPlan(
        id="plan-0", phase="exploration", stage="stage1",
        body="# Earlier\n\nQC.", status="approved", approved_by="user",
    )
    state.plan_versions = [predecessor]
    state.code_history = [
        CodeExecution(
            id="e-old", code="scanpy.pp.qc", execution_status="succeeded",
            evidence_schema_version=2, plan_id="plan-0", round_number=1,
            lineage_id="main", adata_source_preparation_id="prep-1",
        ),
        CodeExecution(
            id="e-new", code="leiden", execution_status="succeeded",
            evidence_schema_version=2, plan_id="plan-1", round_number=1,
            lineage_id="main", adata_source_preparation_id="prep-1",
        ),
    ]
    _pending(state, [
        {"kind": "qc", "text": "QC completed", "execution_ids": ["e-old"]},
        {"kind": "clustering", "text": "Clustering completed", "execution_ids": ["e-new"]},
    ])
    result = assess_batch_close_readiness(
        state, plan=state.current_plan, stage="stage1", round_number=1,
    )
    assert result.ready is True


def test_stage1_close_requires_full_labels_markers_and_matching_source():
    state = _state()
    _pending(state, [
        {"kind": "qc", "text": "QC filtering completed", "execution_ids": ["e1"]},
        {"kind": "clustering", "text": "Leiden clustering completed", "execution_ids": ["e2"]},
    ])
    state.annotation_state.cluster_annotations.append(
        ClusterAnnotation(cluster_id="1", cell_type="", key_markers=[]),
    )
    result = assess_batch_close_readiness(
        state, plan=state.current_plan, stage="stage1", round_number=1,
    )
    assert any("cluster 1 has no label" in item for item in result.missing)
    assert any("cluster 1 has no marker evidence" in item for item in result.missing)

    state.annotation_state.cluster_annotations.pop()
    state.annotation_state.annotation_source["preparation_id"] = "other-prep"
    result = assess_batch_close_readiness(
        state, plan=state.current_plan, stage="stage1", round_number=1,
    )
    assert any("source preparation" in item for item in result.missing)


class _PI:
    def __init__(self, *, raw, report, generation_error="", scoring_error=""):
        self.raw = raw
        self.report = report
        self.last_candidate_generation_error = generation_error
        self.last_candidate_scoring_error = scoring_error
        self.calls = 0

    async def generate_raw_direction_candidates(self, state, provisional):
        self.calls += 1
        return list(self.raw)

    async def score_directions_with_evidence(
        self, state, provisional, raw_candidates, evidence,
    ):
        return self.report

    async def plan_direction_literature_search(self, *args, **kwargs):
        return {}

    async def review_direction_literature_search(self, *args, **kwargs):
        return {}


class _Literature:
    def __init__(self, status="assessed"):
        self.status = status

    async def evaluate_direction_literature_search(self, candidates, **kwargs):
        return [
            {
                "direction_id": candidate.get("direction_id", ""),
                "assessment_status": self.status,
                "summary": "evidence",
            }
            for candidate in candidates
        ]


def _provisional():
    return SimpleNamespace(
        bioinformatics_findings=["A finding"],
        evidence_execution_ids=["e1"],
    )


@pytest.mark.asyncio
async def test_direction_preflight_accepts_assessed_empty_and_reuses_fingerprint():
    pi = _PI(raw=[], report=ExplorationReport())
    workflow = SimpleNamespace(
        pi_agent=pi, literature_agent=_Literature(), _wait_for_llm_intervention=None,
    )
    state = _state("stage2")
    first = await prepare_direction_discovery(
        workflow, state, provisional_result=_provisional(), graph_state={},
    )
    assert first.ready is True and first.assessed_empty is True

    second = await prepare_direction_discovery(
        workflow, state, provisional_result=_provisional(), graph_state={},
    )
    assert second.ready is True
    assert pi.calls == 1
    assert second.prepared is state.direction_discovery_readiness


@pytest.mark.asyncio
async def test_direction_preflight_propagates_workflow_termination():
    from backend.workflow.helpers import WorkflowTerminatedError

    class TerminatingPI:
        last_candidate_generation_error = ""
        last_candidate_scoring_error = ""

        async def generate_raw_direction_candidates(self, state, provisional):
            raise WorkflowTerminatedError("user terminated")

    workflow = SimpleNamespace(
        pi_agent=TerminatingPI(), literature_agent=_Literature(),
        _wait_for_llm_intervention=None,
    )
    state = _state("stage2")
    with pytest.raises(WorkflowTerminatedError):
        await prepare_direction_discovery(
            workflow, state, provisional_result=_provisional(), graph_state={},
        )
    assert state.direction_discovery_readiness is None


@pytest.mark.asyncio
async def test_direction_preflight_never_calls_disabled_literature_owner():
    class CountingLiterature(_Literature):
        def __init__(self):
            super().__init__()
            self.calls = 0

        async def evaluate_direction_literature_search(self, *args, **kwargs):
            self.calls += 1
            return await super().evaluate_direction_literature_search(
                *args, **kwargs,
            )

    report = ExplorationReport(
        research_direction_candidates=[{
            "direction_id": "d1",
            "direction": "A",
            "data_support_summary": "data",
            "literature_support_summary": "unavailable",
        }],
    )
    pi = _PI(raw=[{"direction_id": "d1", "direction": "A"}], report=report)
    literature = CountingLiterature()
    workflow = SimpleNamespace(
        pi_agent=pi, literature_agent=literature,
        _wait_for_llm_intervention=None,
    )
    result = await prepare_direction_discovery(
        workflow, _state("stage2"), provisional_result=_provisional(),
        graph_state={"literature_result": {"status": "skipped"}},
    )
    assert literature.calls == 0
    assert result.ready is True
    # A skipped literature stage is an unavailable input, not a success.
    assert result.prepared.direction_literature_evidence[0]["status"] == "skipped"


@pytest.mark.asyncio
async def test_direction_preflight_without_review_uses_current_policy():
    pi = _PI(raw=[], report=ExplorationReport())
    workflow = SimpleNamespace(
        pi_agent=pi, literature_agent=_Literature(),
        _wait_for_llm_intervention=None,
    )
    state = _state("stage2")
    await prepare_direction_discovery(
        workflow, state, provisional_result=_provisional(), graph_state={},
    )
    state.research_mandate = ResearchMandate(objective="changed", version=2)
    await prepare_direction_discovery(
        workflow, state, provisional_result=_provisional(), graph_state={},
    )
    assert pi.calls == 2


@pytest.mark.asyncio
async def test_direction_preflight_technical_marker_fails_without_assessed_empty():
    pi = _PI(raw=[], report=ExplorationReport(), generation_error="upstream down")
    workflow = SimpleNamespace(
        pi_agent=pi, literature_agent=_Literature(), _wait_for_llm_intervention=None,
    )
    result = await prepare_direction_discovery(
        workflow, _state("stage2"), provisional_result=_provisional(), graph_state={},
    )
    assert result.ready is False
    assert result.assessed_empty is False
    assert any("upstream down" in item for item in result.missing)


@pytest.mark.asyncio
async def test_direction_preflight_requires_candidate_support():
    report = ExplorationReport(
        research_direction_candidates=[{
            "direction_id": "d1",
            "direction": "A",
            "data_support_summary": "",
            "literature_support_summary": "",
        }],
    )
    pi = _PI(raw=[{"direction_id": "d1", "direction": "A"}], report=report)
    workflow = SimpleNamespace(
        pi_agent=pi, literature_agent=_Literature("assessed"),
        _wait_for_llm_intervention=None,
    )
    result = await prepare_direction_discovery(
        workflow, _state("stage2"), provisional_result=_provisional(), graph_state={},
    )
    assert result.ready is False
    assert any("no data-support summary" in item for item in result.missing)
    assert any("no literature-support summary" in item for item in result.missing)


def test_integration_readiness_keeps_missing_directions_and_accepts_waiver():
    state = _state("stage2")
    state.active_direction_batch = [
        {"direction": "A", "direction_key": "a"},
        {"direction": "B", "direction_key": "b"},
    ]
    available = {"a": SimpleNamespace(round_status="partial")}
    result = assess_integration_readiness(state, available)
    assert result.ready is False
    assert result.missing == ["b"]
    assert result.prepared["partial"] == ["a"]

    state.sandbox_state["integration_scope_waivers"] = ["b"]
    result = assess_integration_readiness(state, available)
    assert result.ready is True
    assert result.prepared["waivers"] == ["b"]


def test_integration_readiness_accepts_real_integration_owner_list_shape():
    from backend.workflow.synthesis_parts.support import (
        _build_directions_with_results_for_correlation,
    )
    from backend.models.schemas import RoundResult

    state = _state("stage2")
    state.analysis_phase = "innovation"
    state.current_round = 3
    state.active_direction_batch = [{"direction": "A"}, {"direction": "B"}]
    state.user_chosen_directions = list(state.active_direction_batch)
    state.round_results = [
        RoundResult(
            round_number=2, phase="innovation", direction="A",
            pi_summary="A", bioinformatics_findings=["A finding"],
            round_status="completed", evidence_status="substantive",
            direction_coverage_eligible=True,
        ),
        RoundResult(
            round_number=3, phase="innovation", direction="B",
            pi_summary="B", bioinformatics_findings=["B finding"],
            round_status="completed", evidence_status="substantive",
            direction_coverage_eligible=True,
        ),
    ]
    directions = _build_directions_with_results_for_correlation(state)
    result = assess_integration_readiness(state, directions)
    assert result.ready is True, result.prepared


@pytest.mark.parametrize("observed", [None, ["0", "1"], ["wrong"]])
def test_matching_annotation_subsets_do_not_prove_observed_partition_coverage(observed):
    state = _state()
    _pending(state, [
        {"kind": "qc", "text": "完成质控", "execution_ids": ["e1"]},
        {"kind": "clustering", "text": "完成聚类", "execution_ids": ["e2"]},
    ])
    if observed is None:
        state.annotation_state.annotation_source.pop("observed_cluster_ids")
    else:
        state.annotation_state.annotation_source["observed_cluster_ids"] = observed
    # Both submitted annotations and the confirmation still contain cluster0,
    # with matching digests. Only the host's inventory reveals the gap.
    result = assess_batch_close_readiness(
        state, plan=state.current_plan, stage="stage1", round_number=1,
    )
    assert not result.ready
    assert any("observed" in message for message in result.missing)


@pytest.mark.asyncio
async def test_direction_preflight_uses_captured_review_policy_after_edit_and_reload():
    pi = _PI(raw=[], report=ExplorationReport())
    seen = []
    generate = pi.generate_raw_direction_candidates
    async def capture(state, provisional):
        seen.append(state.research_mandate.objective)
        return await generate(state, provisional)
    pi.generate_raw_direction_candidates = capture
    workflow = SimpleNamespace(pi_agent=pi, literature_agent=_Literature())
    state = _state("stage2")
    _pending(state, [])
    pending = state.round_loop.pending_execution_review
    pending.mandate_snapshot = ResearchMandate(objective="frozen", version=2)
    pending.mandate_captured = True
    state.research_mandate = ResearchMandate(objective="edited", version=3)
    first = await prepare_direction_discovery(workflow, state, provisional_result=_provisional())
    state = AnalysisState.model_validate_json(state.model_dump_json())
    state.research_mandate = ResearchMandate(objective="edited again", version=4)
    second = await prepare_direction_discovery(workflow, state, provisional_result=_provisional())
    assert seen == ["frozen"]
    assert first.fingerprint == second.fingerprint
    assert second.prepared.policy_identity["mandate"]["objective"] == "frozen"
    assert state.research_mandate.objective == "edited again"
