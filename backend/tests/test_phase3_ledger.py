"""Phase 3 ledger/reference/consultation behavior through real owners."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    AnalysisPlan, AnalysisState, AnnotationClusterEntry,
    AnnotationConfirmationState, AnnotationRecord, ClusterAnnotation,
    AnalysisStep, CodeExecution, PendingBatchReview, ResearchMandate,
    RoundLoopState, RoundResult, TaskStatus,
)
from backend.models.schema_parts.ledger import (
    Claim, EvidenceLink, LiteratureConsultation, LiteratureReference,
)
from backend.models.schema_parts.round_report import (
    RoundReportBlock, RoundReportChapter,
)
from backend.services import claim_ledger, literature_ledger
from backend.services.execution_cycles import record_dispatch
from backend.models.schema_parts.round_loop import PendingDispatchIntent
from backend.workflow.agent_nodes import text_plan_batch


def _state(*, stage="stage1"):
    plan = AnalysisPlan(
        id="plan-1", phase="exploration", stage=stage,
        body="# Plan\n\nQC and cluster.", status="approved",
        approved_by="user",
    )
    return AnalysisState(
        user_id="u", plan_format="text", current_round=1,
        status=TaskStatus.RUNNING, round_loop=RoundLoopState(phase="reviewing"),
        current_plan=plan, research_mandate=ResearchMandate(),
        annotation_state=AnnotationConfirmationState(
            annotation_source={
                "partition_digest": "digest",
                "observed_cluster_ids": ["0"],
            },
            cluster_annotations=[ClusterAnnotation(
                cluster_id="0", cell_type="T cell", key_markers=["CD3D"],
                n_cells=10, n_cells_known=True,
            )],
            confirmed=True,
        ),
        annotation_record=AnnotationRecord(
            annotation_source={
                "partition_digest": "digest",
                "observed_cluster_ids": ["0"],
            },
            clusters=[AnnotationClusterEntry(
                cluster_id="0", original_cell_type="T cell",
                final_cell_type="T cell", key_markers=["CD3D"],
            )],
            auto_confirmed=False,
        ),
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


def _finding():
    return {
        "id": "f1", "text": "QC retained 100 cells.", "plan_id": "plan-1",
        "evidence_status": "verified", "semantic_status": "verified",
        "evidence_execution_ids": ["e1"],
        "claimed_evidence_execution_ids": ["e1"],
        "round_number": 1,
    }


class _ClaimPI:
    def __init__(self, claims, relations=None):
        self.claims = claims
        self.relations = relations or []
        self.calls = 0

    async def review_execution_batch(self, state, **kwargs):
        self.calls += 1
        return {
            "control_action": "close_review",
            "reasoning": "The batch is supported by the exact finding.",
            "continuation": "stage2_planning",
            "requested_change": "",
            "reviewed_plan_version": "plan-1",
            "proposed_claims": self.claims,
            "claim_relations": self.relations,
            "work_done": [
                {"kind": "qc", "text": "QC completed", "execution_ids": ["e1"]},
                {"kind": "clustering", "text": "Clustering completed", "execution_ids": ["e1"]},
            ],
            "round_status_decision": {},
        }


@pytest.mark.asyncio
async def test_batch_review_writes_claim_with_technical_source_resolution(monkeypatch):
    state = _state()
    record = _dispatch(state)
    state.code_history = [CodeExecution(
        id="e1", code="print('ok')", output="100 cells",
        execution_status="succeeded", evidence_schema_version=2,
        plan_id="plan-1", dispatch_id=record.dispatch_id,
        round_number=1, analysis_generation=1, cohort_generation=1,
        cohort_digest="cohort-digest", lineage_id="main",
    )]
    pi = _ClaimPI([{
        "claim_key": "c1", "text": "QC retained 100 cells.",
        "status": "supported", "core": True,
        "evidence": [{
            "kind": "finding", "ref": {"finding_id": "f1"},
            "stance": "supports", "strength": "strong",
            "rationale": "The verified finding cites the successful receipt.",
        }],
    }])
    handler = SimpleNamespace(pi_agent=pi, session_id="s")

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    reviewed = await text_plan_batch._run_text_plan_batch_review(
        handler, state,
        {"findings": ["QC retained 100 cells."], "finding_records": [_finding()],
         "figures": []},
        "stage1", direction="", summary="ok", graph_state={},
    )
    assert reviewed["control_action"] == "close_review"
    assert len(state.claims) == 1
    claim = state.claims[0]
    assert claim.status == "supported"
    assert claim.scope == "annotation"
    assert claim.source_kind == "batch_review"
    assert claim.last_assessed_by == "co_pi"
    link = state.evidence_links[0]
    assert link.kind == "finding"
    assert link.source_valid is True
    assert link.stance == "supports"
    assert link.assessed_in == f"{claim.source_id}"
    record = state.batch_reviews[-1]
    assert record.claim_ids == [claim.id]
    assert record.id == f"{state.round_loop.pending_execution_review.review_id}:close_review"


@pytest.mark.asyncio
async def test_inherited_claim_is_visible_but_read_only(monkeypatch):
    state = _state()
    record = _dispatch(state)
    state.code_history = [CodeExecution(
        id="e1", code="print('ok')", output="100 cells",
        execution_status="succeeded", evidence_schema_version=2,
        plan_id="plan-1", dispatch_id=record.dispatch_id,
        round_number=1, analysis_generation=1, cohort_generation=1,
        cohort_digest="cohort-digest", lineage_id="main",
    )]
    inherited = Claim(
        id="claim_inherited", text="Inherited conclusion.",
        scope="annotation", status="supported", created_round=1,
        lineage_id="source", source_kind="synthesis", source_id="s",
    )
    state.claims = [inherited]
    state.round_results = [RoundResult(
        round_number=1, lineage_id="main", inherited_from_lineage_id="source",
        pi_summary="source",
    )]
    pi = _ClaimPI([{
        "claim_id": inherited.id, "text": "Rewritten text",
        "status": "refuted",
    }])
    handler = SimpleNamespace(pi_agent=pi, session_id="s")

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    await text_plan_batch._run_text_plan_batch_review(
        handler, state, {"findings": [], "finding_records": [], "figures": []},
        "stage1", graph_state={},
    )
    assert inherited.status == "supported"
    assert inherited.text == "Inherited conclusion."
    warnings = state.round_loop.pending_execution_review.review.get("ledger_warnings")
    assert "inherited_claim_read_only" in warnings or "claim_id_not_visible" in warnings


def test_literature_reference_identity_and_claim_resolution():
    state = _state()
    report = SimpleNamespace(
        id="r1", line=None,
    )
    # Use the durable model shape at the real storage boundary.
    from backend.models.schemas import LiteratureReport
    report = LiteratureReport(
        id="r1", topic="t", report="text",
        references=[
            {"title": "A title", "url": "https://Example.org/a#:~:text=x"},
            {"pmid": "12345", "title": "B"},
        ],
    )
    ids = literature_ledger.sync_report_references(state, report)
    assert len(ids) == 2
    assert report.lineage_id == "main"
    assert report.round_number == 1
    assert all(item.get("reference_id") for item in report.references)
    assert state.literature_references[0].identity_kind in {"url", "pmid"}

    context = claim_ledger.LedgerContext(
        lineage_id="main", round_number=1, stage="stage1",
        scope="annotation", dispatch_ids=[], finding_records=[],
        assessment_by="co_pi", assessed_in="review",
        source_kind="batch_review", source_id="review",
    )
    valid, _, note = claim_ledger.resolve_evidence(
        state, "literature", {"reference_id": ids[0]}, context=context,
    )
    assert (valid, note) == (True, "")

    legacy = LiteratureReport(
        id="legacy", topic="t", report="text",
        references=[{"pmid": "999"}],
    )
    state.literature_reports.append(legacy)
    valid, _, note = claim_ledger.resolve_evidence(
        state, "literature", {"pmid": "999"}, context=context,
    )
    assert valid is False
    assert note == "legacy_unscoped"


def test_consultation_attempt_lifecycle_is_durable_and_bounded():
    state = _state()
    row, status = literature_ledger.allocate_consultation(
        state, review_id="review", review_attempt_id="dispatch",
        dispatch_id="dispatch", plan_id="plan-1", round_number=1,
        stage="stage1", lineage_id="main", proposal_revision=1,
        query="focused query",
    )
    assert status == "allocated" and row.attempt_index == 1
    assert row.status == "pending"
    assert literature_ledger.next_attempt_index(state, "dispatch") == 2
    literature_ledger.finish_consultation(state, row, {
        "status": "completed", "summary": "one paper",
        "references": [{"pmid": "12345", "title": "B"}],
    })
    assert row.status == "completed"
    assert len(row.reference_ids) == 1
    projection = literature_ledger.consultation_projection(state)
    assert projection[0]["status"] == "completed"
    # A matching revision is reused, never allocated a second provider call.
    reused, reused_status = literature_ledger.allocate_consultation(
        state, review_id="review", review_attempt_id="dispatch",
        dispatch_id="dispatch", plan_id="plan-1", round_number=1,
        stage="stage1", lineage_id="main", proposal_revision=1,
        query="focused query",
    )
    assert reused.id == row.id and reused_status == "existing"
    # A newly saved proposal revision may consume the second attempt.
    second, second_status = literature_ledger.allocate_consultation(
        state, review_id="review", review_attempt_id="dispatch",
        dispatch_id="dispatch", plan_id="plan-1", round_number=1,
        stage="stage1", lineage_id="main", proposal_revision=2,
        query="another query",
    )
    assert second_status == "allocated"
    assert second.attempt_index == 2
    # The durable limit counts every completed/failed/uncertain attempt.
    blocked, blocked_status = literature_ledger.allocate_consultation(
        state, review_id="review", review_attempt_id="dispatch",
        dispatch_id="dispatch", plan_id="plan-1", round_number=1,
        stage="stage1", lineage_id="main", proposal_revision=3,
        query="third query",
    )
    assert blocked is None and blocked_status == "consultation_limit"


class _ConsultPI:
    def __init__(self, readiness_retry=False):
        self.readiness_retry = readiness_retry
        self.calls = 0
        self.contexts = []

    async def review_execution_batch(self, state, **kwargs):
        self.calls += 1
        self.contexts.append(kwargs.get("consultation_context"))
        if self.readiness_retry and self.calls == 1:
            return {
                "control_action": "close_review", "reasoning": "Initial close",
                "continuation": "stage2_planning", "reviewed_plan_version": "plan-1",
                "work_done": [],
            }
        if self.calls == (2 if self.readiness_retry else 1):
            return {
                "control_action": "consult_literature",
                "reasoning": "Need an exact source.",
                "literature_query": "focused exact query",
                "reviewed_plan_version": "plan-1",
            }
        return {
            "control_action": "close_review",
            "reasoning": "The consultation returned a stored source.",
            "continuation": "stage2_planning",
            "requested_change": "",
            "proposed_claims": [{"claim_key": "consulted", "text": "Limited evidence", "status": "inconclusive"}],
            "reviewed_plan_version": "plan-1",
            "work_done": [
                {"kind": "qc", "text": "QC completed", "execution_ids": ["e1"]},
                {"kind": "clustering", "text": "Clustering completed", "execution_ids": ["e1"]},
            ],
        }


class _Literature:
    model = "test-model"
    literature_mode = "pubmed_llm"

    def __init__(self):
        self.calls = 0

    async def consult_evidence(self, query, state, **kwargs):
        self.calls += 1
        return {
            "status": "completed",
            "summary": "A stored source supports context.",
            "references": [{
                "pmid": "12345", "title": "Stored paper",
                "url": "https://pubmed.ncbi.nlm.nih.gov/12345/",
            }],
            "search_mode": "pubmed",
            "error": "",
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("readiness_retry", [False, True])
async def test_consultation_runs_once_and_reenters_review(monkeypatch, readiness_retry):
    state = _state()
    record = _dispatch(state)
    state.code_history = [CodeExecution(
        id="e1", code="print('ok')", output="100 cells",
        execution_status="succeeded", evidence_schema_version=2,
        plan_id="plan-1", dispatch_id=record.dispatch_id,
        round_number=1, analysis_generation=1, cohort_generation=1,
        cohort_digest="cohort-digest", lineage_id="main",
    )]
    pi = _ConsultPI(readiness_retry)
    literature = _Literature()
    handler = SimpleNamespace(
        pi_agent=pi, literature_agent=literature, session_id="s",
    )

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    reviewed = await text_plan_batch._run_text_plan_batch_review(
        handler, state, {"findings": [], "finding_records": [], "figures": []},
        "stage1", graph_state={},
    )
    assert reviewed["control_action"] == "close_review"
    assert pi.calls == 2 + int(readiness_retry)
    assert literature.calls == 1
    assert pi.contexts[-1][0]["status"] == "completed"
    assert len(state.literature_consultations) == 1
    assert state.literature_consultations[0].proposal_revision == 1 + int(readiness_retry)
    consult_audit = next(
        item for item in state.batch_reviews
        if item.control_action == "consult_literature"
    )
    assert consult_audit.literature_consultation_id == (
        state.literature_consultations[0].id
    )
    assert state.batch_reviews[-1].id.endswith(":close_review")

    assert len(state.claims) == 1
    restored = AnalysisState.model_validate_json(state.model_dump_json())
    before = restored.model_dump(mode="json")
    await text_plan_batch._run_text_plan_batch_review(
        handler, restored, {"findings": [], "finding_records": [], "figures": []},
        "stage1", graph_state={},
    )
    assert pi.calls == 2 + int(readiness_retry)
    assert literature.calls == 1
    assert restored.model_dump(mode="json") == before


@pytest.mark.asyncio
async def test_score_registration_binds_exact_receipt_and_archives_replaced(monkeypatch):
    import datetime as _dt
    from backend.models.schemas import AnalysisStep, ScoringPlan
    from backend.agents.bioinformatics import executor_registration

    state = _state()
    record = _dispatch(state)
    now = _dt.datetime.now()
    state.scoring_plans = [ScoringPlan(
        id="sp1", score_name="panel", method="aucell",
        panel_genes=["CD3D"], round_number=1,
        timestamp=now - _dt.timedelta(minutes=1),
    )]
    state.code_history = [CodeExecution(
        id="e1", code="score()", output="0.9", execution_status="succeeded",
        evidence_schema_version=2, plan_id="plan-1",
        dispatch_id=record.dispatch_id, round_number=1,
        analysis_generation=1, cohort_generation=1,
        cohort_digest="cohort-digest", lineage_id="main",
    )]
    context = SimpleNamespace(
        agent=SimpleNamespace(_notify=AsyncMock()),
        state=state, messages=[], analysis_log=[], step_count=1,
        agent_reasoning="", evidence_gate_findings=[],
        executor_run_kind="ordinary",
    )
    monkeypatch.setattr(executor_registration, "logger", SimpleNamespace(
        warning=lambda *a, **k: None, info=lambda *a, **k: None,
    ), raising=False)
    monkeypatch.setattr(
        executor_registration, "_method_rule_text", lambda _rule_id: "",
        raising=False,
    )
    monkeypatch.setattr(
        executor_registration, "_evidence_gate_record",
        lambda **kwargs: dict(kwargs), raising=False,
    )
    monkeypatch.setattr(
        executor_registration, "AnalysisStep", AnalysisStep, raising=False,
    )
    tool_call = SimpleNamespace(
        id="call-1",
        arguments={
            "execution_id": "e1", "score_name": "panel",
            "method": "aucell", "description": "panel score",
            "gene_list": ["CD3D"], "definition_kind": "gene_panel",
            "gene_list_source": "database:test:1", "plan_id": "sp1",
        },
    )
    await executor_registration.handle_register_score(context, tool_call)
    first = state.score_definitions[0]
    assert first.execution_binding_status == "bound"
    assert first.execution_id == "e1"
    assert first.analysis_plan_id == "plan-1"
    assert first.lineage_id == "main"
    valid, note, receipt = __import__(
        "backend.services.score_provenance", fromlist=["validate_score_execution"],
    ).validate_score_execution(state, first)
    assert valid is True and note == "" and receipt.id == "e1"

    second_call = SimpleNamespace(
        id="call-2",
        arguments={
            "execution_id": "e1", "score_name": "panel",
            "method": "aucell", "description": "panel score revised",
            "gene_list": ["CD3D", "CD8A"], "definition_kind": "gene_panel",
            "gene_list_source": "database:test:1", "plan_id": "sp1",
        },
    )
    await executor_registration.handle_register_score(context, second_call)
    assert len(state.score_definitions) == 1
    assert state.score_definitions[0].id != first.id
    assert state.score_definition_history[0].id == first.id
    assert state.score_definition_history[0].is_current is False
    assert state.score_definition_history[0].superseded_by_id == (
        state.score_definitions[0].id
    )
    # A historical exact citation remains resolvable after replacement.
    from backend.services.score_provenance import (
        score_definition_by_id, validate_score_execution,
    )
    old = score_definition_by_id(state, first.id)
    assert old is not None
    assert validate_score_execution(state, old)[0] is True


def _register_score_state(*, plan_after_execution=False, definition_kind="gene_panel"):
    import datetime as _dt
    from backend.models.schemas import ScoringPlan

    state = _state()
    record = _dispatch(state)
    now = _dt.datetime.now()
    execution = CodeExecution(
        id="e1", code="score()", output="0.9", execution_status="succeeded",
        evidence_schema_version=2, plan_id="plan-1",
        dispatch_id=record.dispatch_id, round_number=1,
        analysis_generation=1, cohort_generation=1,
        cohort_digest="cohort-digest", lineage_id="main",
        timestamp=now - _dt.timedelta(minutes=10),
    )
    state.code_history = [execution]
    state.scoring_plans = [ScoringPlan(
        id="sp1", score_name="score", method="aucell",
        panel_genes=["CD3D"], round_number=1,
        timestamp=(
            now - _dt.timedelta(minutes=5)
            if plan_after_execution else now - _dt.timedelta(minutes=20)
        ),
    )]
    context = SimpleNamespace(
        agent=SimpleNamespace(_notify=AsyncMock()),
        state=state, messages=[], analysis_log=[], step_count=1,
        agent_reasoning="", evidence_gate_findings=[],
        executor_run_kind="ordinary",
    )
    args = {
        "execution_id": "e1", "score_name": "score",
        "method": "aucell", "description": "score",
        "gene_list_source": "database:test:1", "plan_id": "sp1",
        "definition_kind": definition_kind,
    }
    if definition_kind == "gene_panel":
        args["gene_list"] = ["CD3D"]
    return state, context, args


@pytest.mark.asyncio
async def test_score_preregistration_must_precede_cited_execution(monkeypatch):
    from backend.agents.bioinformatics import executor_registration
    from backend.services.score_provenance import validate_score_execution

    state, context, args = _register_score_state(plan_after_execution=True)
    monkeypatch.setattr(executor_registration, "logger", SimpleNamespace(
        warning=lambda *a, **k: None, info=lambda *a, **k: None,
    ), raising=False)
    monkeypatch.setattr(
        executor_registration, "_method_rule_text", lambda _rule_id: "",
        raising=False,
    )
    monkeypatch.setattr(
        executor_registration, "_evidence_gate_record",
        lambda **kwargs: dict(kwargs), raising=False,
    )
    from backend.models.schemas import AnalysisStep
    monkeypatch.setattr(
        executor_registration, "AnalysisStep", AnalysisStep, raising=False,
    )
    await executor_registration.handle_register_score(
        context, SimpleNamespace(id="call", arguments=args),
    )
    score = state.score_definitions[0]
    assert score.execution_binding_status == "bound"
    valid, note, _receipt = validate_score_execution(state, score)
    assert valid is False
    assert note == "preregistration_missing"


@pytest.mark.asyncio
async def test_structured_score_keeps_matching_frozen_plan(monkeypatch):
    from backend.agents.bioinformatics import executor_registration
    from backend.services.score_provenance import validate_score_execution

    state, context, args = _register_score_state(
        definition_kind="gene_set_collection",
    )
    monkeypatch.setattr(executor_registration, "logger", SimpleNamespace(
        warning=lambda *a, **k: None, info=lambda *a, **k: None,
    ), raising=False)
    monkeypatch.setattr(
        executor_registration, "_method_rule_text", lambda _rule_id: "",
        raising=False,
    )
    monkeypatch.setattr(
        executor_registration, "_evidence_gate_record",
        lambda **kwargs: dict(kwargs), raising=False,
    )
    from backend.models.schemas import AnalysisStep
    monkeypatch.setattr(
        executor_registration, "AnalysisStep", AnalysisStep, raising=False,
    )
    await executor_registration.handle_register_score(
        context, SimpleNamespace(id="call", arguments=args),
    )
    score = state.score_definitions[0]
    assert score.plan_id == "sp1"
    valid, note, _receipt = validate_score_execution(state, score)
    assert valid is True, note


def _context(**overrides):
    values = {
        "lineage_id": "main", "round_number": 1, "stage": "stage1",
        "scope": "annotation", "dispatch_ids": ["d1"],
        "finding_records": [], "assessment_by": "co_pi",
        "assessed_in": "review", "source_kind": "batch_review",
        "source_id": "review",
    }
    values.update(overrides)
    return claim_ledger.LedgerContext(**values)


def test_existing_claim_reassessment_unions_exact_dispatch_ids():
    state = _state()
    first = _context(dispatch_ids=["d1"])
    claim_ledger._apply_proposals(
        state,
        [{"claim_key": "c1", "text": "Claim", "status": "candidate"}],
        [], context=first,
    )
    claim = state.claims[0]
    claim_ledger._apply_proposals(
        state,
        [{"claim_key": "c1", "text": "Claim", "status": "supported"}],
        [], context=_context(dispatch_ids=["d2"]),
    )
    assert claim.status == "supported"
    assert claim.dispatch_ids == ["d1", "d2"]


def test_core_reassessment_and_same_key_inherited_invariants():
    state = _state()
    claim_ledger._apply_proposals(
        state,
        [{"claim_key": "c1", "text": "Claim", "status": "candidate",
          "core": True}],
        [], context=_context(),
    )
    claim = state.claims[0]
    claim_ledger._apply_proposals(
        state,
        [{"claim_key": "c1", "text": "Claim", "status": "supported"}],
        [], context=_context(),
    )
    assert claim.core is True
    claim_ledger._apply_proposals(
        state,
        [{"claim_key": "c1", "text": "Claim", "status": "supported",
          "core": False}],
        [], context=_context(),
    )
    assert claim.core is False

    state.restore_branch_id = "child"
    inherited = Claim(
        id="inherited", text="Inherited", scope="annotation",
        created_round=1, lineage_id="source", stage="stage1",
    )
    state.claims.append(inherited)
    before = inherited.model_dump(mode="json")
    state.literature_consultations = []
    claim_ledger._apply_proposals(
        state,
        [{"claim_key": "c1", "text": "Inherited", "status": "refuted"}],
        [], context=_context(
            lineage_id="child", source_id="child-review",
            assessed_in="child-review",
        ),
    )
    # The derived source id differs from the inherited id, so the attempt
    # creates a child-local claim rather than mutating source data.
    assert inherited.model_dump(mode="json") == before
    assert any(
        item.text == "Inherited" and item.lineage_id == "child"
        for item in state.claims
    )
    state = _state()
    state.restore_branch_id = "child"
    state.round_results = [RoundResult(
        round_number=1, lineage_id="child",
        inherited_from_lineage_id="source", pi_summary="inherited",
    )]
    state.analysis_log = [AnalysisStep(
        step_number=1, step_type="report_findings", dispatch_id="sibling-d",
        finding_records=[{
            "id": "f_sibling", "text": "sibling finding",
            "evidence_status": "verified", "evidence_execution_ids": ["e1"],
            "round_number": 1, "lineage_id": "sibling",
            "plan_id": "plan-1",
        }],
    )]
    valid, _ref, note = claim_ledger.resolve_evidence(
        state, "finding", {"finding_id": "f_sibling"},
        context=_context(lineage_id="child"),
    )
    assert valid is False
    assert note == "finding_missing"


@pytest.mark.asyncio
async def test_auxiliary_score_registration_keeps_unbound_compatibility(monkeypatch):
    from backend.agents.bioinformatics import executor_registration

    state, context, args = _register_score_state()
    context.executor_run_kind = "chat"
    args.pop("execution_id")
    monkeypatch.setattr(executor_registration, "logger", SimpleNamespace(
        warning=lambda *a, **k: None, info=lambda *a, **k: None,
    ), raising=False)
    monkeypatch.setattr(
        executor_registration, "_method_rule_text", lambda _rule_id: "",
        raising=False,
    )
    monkeypatch.setattr(
        executor_registration, "_evidence_gate_record",
        lambda **kwargs: dict(kwargs), raising=False,
    )
    from backend.models.schemas import AnalysisStep
    monkeypatch.setattr(
        executor_registration, "AnalysisStep", AnalysisStep, raising=False,
    )
    await executor_registration.handle_register_score(
        context, SimpleNamespace(id="call", arguments=args),
    )
    score = state.score_definitions[0]
    assert score.execution_binding_status == "unbound"
    assert score.execution_id == ""
    valid, note, _ = __import__(
        "backend.services.score_provenance", fromlist=["validate_score_execution"],
    ).validate_score_execution(state, score)
    assert valid is False
    assert note == "unbound_score_provenance"


@pytest.mark.asyncio
async def test_ordinary_score_registration_rejects_unknown_execution(monkeypatch):
    from backend.agents.bioinformatics import executor_registration

    state, context, args = _register_score_state()
    args["execution_id"] = "missing-execution"
    monkeypatch.setattr(executor_registration, "logger", SimpleNamespace(
        warning=lambda *a, **k: None, info=lambda *a, **k: None,
    ), raising=False)
    result = await executor_registration.handle_register_score(
        context, SimpleNamespace(id="call", arguments=args),
    )
    assert result is not None
    assert state.score_definitions == []
    assert context.messages[-1]["content"].startswith("[REJECTED]")


def test_direction_pmid_scope_is_exact_and_rejects_sibling_checkpoint():
    state = _state()
    state.restore_branch_id = "child"
    state.current_round = 1
    state.round_results = [RoundResult(
        round_number=1, lineage_id="child",
        inherited_from_lineage_id="source", pi_summary="inherited",
    )]
    state.direction_literature_in_progress = {
        "gate-source": {
            "gate_id": "gate-source", "lineage_id": "source",
            "round_number": 1,
            "article_inventory": [{"pmid": "111", "title": "source"}],
        },
        "gate-sibling": {
            "gate_id": "gate-sibling", "lineage_id": "sibling",
            "round_number": 1,
            "article_inventory": [{"pmid": "222", "title": "sibling"}],
        },
    }
    context = _context(lineage_id="child")
    valid, _ref, note = claim_ledger.resolve_evidence(
        state, "literature", {"pmid": "111"}, context=context,
    )
    assert valid is True and note == ""
    valid, _ref, note = claim_ledger.resolve_evidence(
        state, "literature", {"pmid": "222"}, context=context,
    )
    assert valid is False
    assert note == "legacy_unscoped"


def test_consultation_citation_is_review_scoped():
    state = _state()
    row = LiteratureConsultation(
        id="consult-1", review_id="other-review",
        review_attempt_id="dispatch-1", dispatch_id="dispatch-1",
        plan_id="plan-1", round_number=1, stage="stage1",
        attempt_index=1, proposal_revision=1, query="q",
        status="completed", reference_ids=["ref-1"],
    )
    state.literature_consultations = [row]
    state.literature_references = [LiteratureReference(
        id="ref-1", source_kind="consultation", source_id=row.id,
        pmid="123", title="paper", lineage_id="main",
    )]
    valid, _ref, note = claim_ledger.resolve_evidence(
        state, "literature",
        {"consultation_id": row.id, "reference_id": "ref-1"},
        context=_context(review_id="review-1", review_attempt_id="dispatch-1"),
    )
    assert valid is False
    assert note == "consultation_out_of_scope"


@pytest.mark.asyncio
@pytest.mark.parametrize("revision", [1, 2])
async def test_completed_revision_reuse_precedes_consultation_limit(revision):
    state = _state()
    state.literature_consultations = [
        LiteratureConsultation(
            id="c1", review_id="review", review_attempt_id="dispatch-1",
            dispatch_id="dispatch-1", plan_id="plan-1", round_number=1,
            stage="stage1", attempt_index=1, proposal_revision=1,
            query="q1", status="completed",
        ),
        LiteratureConsultation(
            id="c2", review_id="review", review_attempt_id="dispatch-1",
            dispatch_id="dispatch-1", plan_id="plan-1", round_number=1,
            stage="stage1", attempt_index=2, proposal_revision=2,
            query="q2", status="completed",
        ),
    ]
    pending = PendingBatchReview(
        batch_id="dispatch-1", dispatch_id="dispatch-1", round_number=1,
        budget_scope="r1:stage1", plan_id="plan-1", review_id="review",
        proposal_revision=revision,
    )
    state = AnalysisState.model_validate_json(state.model_dump_json())
    pending = PendingBatchReview.model_validate_json(pending.model_dump_json())

    class _Provider:
        def get_model(self, name):
            return ""

    class _Agent:
        literature_mode = "pubmed_llm"
        _provider = _Provider()

    handler = SimpleNamespace(literature_agent=_Agent())
    context = await text_plan_batch._execute_or_reuse_review_consultation(
        handler, state, pending, plan=state.current_plan,
        dispatch=None, review={"control_action": "consult_literature"},
    )
    assert context is not None
    assert any(item["consultation_id"] == f"c{revision}" for item in context)


def test_direction_reference_sync_does_not_relabel_legacy_checkpoint():
    from backend.models.schema_parts.session import (
        DirectionArticleInventory, DirectionLiteratureInProgress,
    )

    state = _state()
    state.restore_branch_id = "child"
    article = DirectionArticleInventory(pmid="123", title="Paper")
    checkpoint = DirectionLiteratureInProgress(
        gate_id="gate-1", round_number=1, lineage_id=None,
        article_inventory=[article],
    )
    assert literature_ledger.sync_direction_references(
        state, checkpoint.gate_id, checkpoint,
    ) == []
    article.reference_id = None
    checkpoint.lineage_id = "source"
    ids = literature_ledger.sync_direction_references(
        state, checkpoint.gate_id, checkpoint,
    )
    assert ids
    assert state.literature_references[0].lineage_id == "source"


def test_consultation_availability_uses_settings_provider_model():
    from backend.services import literature_ledger

    class _Provider:
        def __init__(self, model):
            self.model = model

        def get_model(self, name):
            return self.model

    class _Agent:
        literature_mode = "pubmed_llm"
        model = "stale-agent-model"

        def __init__(self, model):
            self._provider = _Provider(model)

    workflow = SimpleNamespace(literature_agent=_Agent(""))
    assert literature_ledger.consultation_available(workflow, _state()) is False
    workflow.literature_agent = _Agent("configured-literature")
    assert literature_ledger.consultation_available(workflow, _state()) is True


def test_report_appendix_read_time_validity_does_not_reuse_stale_true():
    from backend.services.report.claim_section import build_claim_appendix_data

    state = _state()
    state.claims = [Claim(
        id="claim-1", text="Claim", scope="annotation",
        created_round=1, lineage_id="main", status="supported",
        last_assessed_by="user", last_assessed_in="review-1",
    )]
    state.evidence_links = [EvidenceLink(
        id="link-1", claim_id="claim-1", kind="finding",
        ref={"finding_id": "f_missing"}, source_valid=True,
        validation_note="", stance="supports", strength="strong",
        assessed_by="co_pi", assessed_in="review-1", lineage_id="main",
    )]
    data = build_claim_appendix_data(state, "main")
    evidence = data["claims"][0]["evidence"][0]
    assert evidence["source_valid"] is True
    assert evidence["resolved_source_validity"] is False
    assert data["claims"][0]["last_assessed_by"] == "user"


def test_report_claim_projection_uses_exact_target_lineage_not_active_branch():
    from backend.services.report.claim_section import (
        claim_projection, report_target_lineage,
    )

    state = _state()
    state.restore_branch_id = "active-c"
    state.sandbox_state = {"_report_target_lineage_id": "target-b"}
    state.claims = [
        Claim(
            id="claim-b", text="B", scope="annotation",
            created_round=1, lineage_id="target-b",
        ),
        Claim(
            id="claim-c", text="C", scope="annotation",
            created_round=1, lineage_id="active-c",
        ),
    ]
    assert report_target_lineage(state) == "target-b"
    projection = claim_projection(state, "target-b")
    assert [claim.id for claim in projection["claims"]] == ["claim-b"]


def test_saved_chapter_renderer_uses_exact_target_claim_anchor():
    from backend.services.report.variants_parts.detailed import (
        _render_saved_chapter,
    )

    state = _state()
    state.restore_branch_id = "active-c"
    state.sandbox_state = {"_report_target_lineage_id": "target-b"}
    state.claims = [Claim(
        id="claim-b", text="B", scope="annotation",
        created_round=1, lineage_id="target-b",
    )]
    chapter = RoundReportChapter(
        title="Chapter",
        blocks=[RoundReportBlock(
            text="A block", claim_ids=["claim-b"],
        )],
        conclusion_claim_ids=["claim-b"],
    )
    rendered = _render_saved_chapter(state, chapter)
    assert 'href="#claim-claim-b"' in rendered
    assert "[claim:claim-b]" in rendered


def _pending_consult_state():
    state = _state()
    record = _dispatch(state)
    pending = PendingBatchReview(
        batch_id=record.dispatch_id, dispatch_id=record.dispatch_id,
        round_number=1, budget_scope="r1:stage1", plan_id="plan-1",
        review_id="review-1", proposal_revision=1,
        review={
            "control_action": "consult_literature",
            "literature_query": "focused query",
        },
    )
    state.round_loop.pending_execution_review = pending
    return state, pending


class _BlockingLiterature:
    literature_mode = "pubmed_llm"

    class _Provider:
        def get_model(self, name):
            return "configured"

    _provider = _Provider()

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def consult_evidence(self, query, state, **kwargs):
        self.calls += 1
        self.started.set()
        await self.release.wait()
        return {
            "status": "completed", "summary": "source",
            "references": [{"pmid": "123", "title": "paper"}],
        }


@pytest.mark.asyncio
async def test_busy_consultation_exits_without_mutating_live_review(monkeypatch):
    state, pending = _pending_consult_state()
    literature = _BlockingLiterature()
    handler = SimpleNamespace(
        literature_agent=literature, session_id="s",
        _pause_event=asyncio.Event(),
    )
    handler._pause_event.set()

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    review_before = dict(pending.review)
    first = asyncio.create_task(
        text_plan_batch._execute_or_reuse_review_consultation(
            handler, state, pending, plan=state.current_plan,
            dispatch=None, review=review_before,
        )
    )
    await asyncio.wait_for(literature.started.wait(), timeout=2)
    with pytest.raises(text_plan_batch.ReviewConsultationBusy):
        await text_plan_batch._execute_or_reuse_review_consultation(
            handler, state, pending, plan=state.current_plan,
            dispatch=None, review=review_before,
        )
    assert literature.calls == 1
    assert pending.review == review_before
    # The duplicate entry neither settled nor overwrote the live attempt.
    assert state.literature_consultations[0].status == "pending"
    literature.release.set()
    context = await asyncio.wait_for(first, timeout=2)
    assert context[0]["status"] == "completed"
    assert state.literature_consultations[0].status == "completed"
    assert pending.review == review_before


@pytest.mark.asyncio
async def test_stop_during_consultation_settles_exact_attempt(monkeypatch):
    from backend.workflow.helpers import WorkflowTerminatedError
    from backend import state as state_module

    state, pending = _pending_consult_state()
    literature = _BlockingLiterature()
    handler = SimpleNamespace(
        literature_agent=literature, session_id="s",
        _pause_event=asyncio.Event(),
    )
    handler._pause_event.set()

    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    monkeypatch.setitem(state_module.sessions, state.id, state)
    monkeypatch.setattr(
        "backend.services.session_store.async_save_session", AsyncMock(return_value=True),
    )
    task = asyncio.create_task(
        text_plan_batch._execute_or_reuse_review_consultation(
            handler, state, pending, plan=state.current_plan,
            dispatch=None,
            review=dict(pending.review),
        )
    )
    await asyncio.wait_for(literature.started.wait(), timeout=2)
    state.round_loop.user_summary_requested = True
    literature.release.set()
    with pytest.raises(WorkflowTerminatedError):
        await asyncio.wait_for(task, timeout=2)
    row = state.literature_consultations[0]
    assert row.status == "cancelled"
    assert "review owner changed" in row.error.lower()


def test_chapter_claim_markdown_drops_unknown_ids():
    from backend.services.report.round_chapters import chapter_markdown
    chapter = RoundReportChapter(
        title="T",
        blocks=[RoundReportBlock(text="A block", claim_ids=["claim_a", "missing"])],
        conclusions="Conclusion",
        conclusion_claim_ids=["claim_a"],
    )
    rendered = chapter_markdown(chapter, {}, claims={"claims": [{"id": "claim_a"}]})
    assert "[claim:claim_a]" in rendered
    assert 'href="#claim-claim_a"' in rendered
    assert "missing" not in rendered


@pytest.mark.asyncio
async def test_chat_pure_text_answers_open_escalation_through_canonical_owner(
    monkeypatch,
):
    from backend.models.schema_parts.escalations import EscalationQuestion
    from backend.models.schema_parts.escalations import EscalationRequest
    from backend.routes.chat_parts import endpoint_flow

    state = _state()
    state.escalations = [EscalationRequest(
        id="esc1", context="batch_review",
        question=EscalationQuestion(
            text="Proceed?",
            options=[
                {"label": "Yes", "action": {"control_action": "close_review"}},
                {"label": "No", "action": {"control_action": "request_changes"}},
            ],
        ),
        status="open",
    )]
    calls = []

    async def ownership(*, session_id, user_id):
        return state

    async def save(*args, **kwargs):
        return True

    async def answer(session_id, escalation_id, request, body):
        calls.append((session_id, escalation_id, body.text))
        state.escalations[0].status = "answered"
        state.escalations[0].last_free_text_digest = __import__(
            "backend.routes.interaction", fromlist=["answer_digest"],
        ).answer_digest(body.text)
        return SimpleNamespace(
            success=True, data={"status": "applied"}, message="",
        )

    monkeypatch.setattr(
        "backend.utils.auth.require_session_ownership", ownership,
    )
    monkeypatch.setattr(
        "backend.services.session_store.async_save_session", save,
    )
    monkeypatch.setattr(
        "backend.routes.interaction.answer_escalation", answer,
    )
    request = SimpleNamespace(state=SimpleNamespace(user_id="u"))
    result = await endpoint_flow._preflight_chat_escalation(
        request=request, session_id="s", user_id="u",
        message="Yes, proceed", user_message_id="m1",
        target_agents="[]", files_present=False, followup_id="",
    )
    assert calls == [("s", "esc1", "Yes, proceed")]
    assert result["role"] == "assistant"
    assert result["answer_status"] == "applied"
    user = next(item for item in state.chat_messages if item["id"] == "m1")
    assert user["escalation_id"] == "esc1"
    assert user["answer_status"] == "applied"

    # Same chat message id is idempotent and does not create a second echo.
    before = len(state.chat_messages)
    result2 = await endpoint_flow._preflight_chat_escalation(
        request=request, session_id="s", user_id="u",
        message="Yes, proceed", user_message_id="m1",
        target_agents="[]", files_present=False, followup_id="",
    )
    assert result2["id"] == result["id"]
    assert len(state.chat_messages) == before
    with pytest.raises(Exception) as conflict:
        await endpoint_flow._preflight_chat_escalation(
            request=request, session_id="s", user_id="u",
            message="Yes, proceed", user_message_id="m1",
            target_agents='["bioinformatics"]', files_present=False,
            followup_id="",
        )
    assert getattr(conflict.value, "status_code", None) == 409


@pytest.mark.asyncio
async def test_chat_attachment_intent_is_not_an_answer(monkeypatch):
    from backend.models.schema_parts.escalations import (
        EscalationQuestion, EscalationRequest,
    )
    from backend.routes.chat_parts import endpoint_flow

    state = _state()
    state.escalations = [EscalationRequest(
        id="esc-open", context="batch_review",
        question=EscalationQuestion(
            text="Proceed?",
            options=[
                {"label": "Yes", "action": {"control_action": "close_review"}},
                {"label": "No", "action": {"control_action": "request_changes"}},
            ],
        ),
        status="open",
    )]
    answer_calls = []

    async def ownership(*, session_id, user_id):
        return state

    async def answer(*args, **kwargs):
        answer_calls.append(args)
        return SimpleNamespace(success=True, data={"status": "applied"})

    monkeypatch.setattr(
        "backend.utils.auth.require_session_ownership", ownership,
    )
    monkeypatch.setattr(
        "backend.routes.interaction.answer_escalation", answer,
    )
    request = SimpleNamespace(state=SimpleNamespace(user_id="u"))
    notice = await endpoint_flow._preflight_chat_escalation(
        request=request, session_id="s", user_id="u", message="",
        user_message_id="m-file", target_agents="[]",
        files_present=True, followup_id="",
    )
    assert notice["_chat_notice_only"] is True
    assert notice["answer_status"] == "notice_only"
    assert answer_calls == []
    assert state.chat_messages == []


@pytest.mark.asyncio
async def test_final_review_save_failure_rolls_back_claims_and_action(monkeypatch):
    state = _state()
    record = _dispatch(state)
    state.code_history = [CodeExecution(
        id="e1", code="print('ok')", output="100 cells",
        execution_status="succeeded", evidence_schema_version=2,
        plan_id="plan-1", dispatch_id=record.dispatch_id,
        round_number=1, analysis_generation=1, cohort_generation=1,
        cohort_digest="cohort-digest", lineage_id="main",
    )]
    pi = _ClaimPI([{
        "claim_key": "c1", "text": "A claim.",
        "status": "supported",
        "evidence": [{
            "kind": "finding", "ref": {"finding_id": "f1"},
            "stance": "supports", "strength": "moderate",
        }],
    }])
    handler = SimpleNamespace(pi_agent=pi, session_id="s")

    async def persist(owner, st):
        pending = getattr(st.round_loop, "pending_execution_review", None)
        if pending is not None and pending.decision_finalized:
            return False
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    with pytest.raises(RuntimeError):
        await text_plan_batch._run_text_plan_batch_review(
            handler, state,
            {"findings": [], "finding_records": [_finding()], "figures": []},
            "stage1", graph_state={},
        )
    assert state.claims == []
    assert state.evidence_links == []
    assert state.evidence_links == []
    assert all(
        item.control_action != "close_review" for item in state.batch_reviews
    )
    pending = state.round_loop.pending_execution_review
    assert pending is not None
    assert pending.decision_finalized is False


def test_claim_visibility_is_exact_round_and_dispatch_binding():
    from backend.models.schemas import RoundResult
    from backend.services.lineage_visibility import record_visible_for_state

    state = _state()
    state.restore_branch_id = "child"
    state.round_results = [RoundResult(
        round_number=1, lineage_id="child",
        inherited_from_lineage_id="source", pi_summary="inherited",
    )]
    source_round1 = Claim(
        id="c1", text="source r1", scope="annotation", created_round=1,
        lineage_id="source", dispatch_ids=["source-d1"],
    )
    source_round2 = Claim(
        id="c2", text="source r2", scope="annotation", created_round=2,
        lineage_id="source",
    )
    sibling = Claim(
        id="c3", text="sibling", scope="annotation", created_round=1,
        lineage_id="sibling",
    )
    bound = Claim(
        id="c4", text="bound", scope="annotation", created_round=0,
        lineage_id="source", dispatch_ids=["source-d2"],
    )
    state.claims = [source_round1, source_round2, sibling, bound]
    state.inherited_record_bindings = [{
        "dispatch_id": "source-d2", "lineage_id": "source",
        "round_number": 0,
    }]
    assert claim_ledger.claim_visible_for_state(source_round1, state) is True
    assert claim_ledger.claim_visible_for_state(source_round2, state) is False
    assert claim_ledger.claim_visible_for_state(sibling, state) is False
    assert claim_ledger.claim_visible_for_state(bound, state) is True
    assert record_visible_for_state(source_round2, state) is False


def test_snapshot_model_reload_preserves_ledger_and_consultation_identity():
    state = _state()
    state.claims = [Claim(
        id="c1", text="claim", scope="annotation", created_round=1,
    )]
    row, _ = literature_ledger.allocate_consultation(
        state, review_id="review", review_attempt_id="dispatch",
        dispatch_id="dispatch", plan_id="plan-1", round_number=1,
        stage="stage1", lineage_id="main", proposal_revision=1,
        query="query",
    )
    literature_ledger.finish_consultation(state, row, {
        "status": "completed", "summary": "s",
        "references": [{"pmid": "123", "title": "paper"}],
    })
    reloaded = AnalysisState.model_validate(state.model_dump(mode="json"))
    assert reloaded.claims[0].id == "c1"
    assert reloaded.literature_consultations[0].status == "completed"
    assert reloaded.literature_references[0].pmid == "123"
    assert reloaded.literature_consultations[0].reference_ids == (
        state.literature_consultations[0].reference_ids
    )


def test_results_only_scrub_keeps_ledger_and_marks_pending_consult_uncertain():
    from backend.services.adata_checkpoints.reconcile import (
        scrub_runtime_dependent_state,
    )

    state = _state()
    literature_ledger.allocate_consultation(
        state, review_id="review", review_attempt_id="dispatch",
        dispatch_id="dispatch", plan_id="plan-1", round_number=1,
        stage="stage1", lineage_id="main", proposal_revision=1,
        query="query",
    )
    state.claims = [Claim(
        id="c1", text="claim", scope="annotation", created_round=1,
    )]
    payload = scrub_runtime_dependent_state(state.model_dump(mode="json"))
    assert payload["claims"][0]["id"] == "c1"
    assert payload["literature_consultations"][0]["status"] == "uncertain"
    assert "results-only" in payload["literature_consultations"][0]["error"].lower()


def test_report_fingerprints_include_material_claim_changes(monkeypatch):
    from backend.services.report.input_identity import report_input_fingerprint
    from backend.services.report.integrated_report import (
        integrated_report_source_fingerprint,
    )

    state = _state()
    before = report_input_fingerprint(state, "main")
    integrated_before = integrated_report_source_fingerprint(state, "main")
    claim = Claim(
        id="claim-1", text="A conclusion.", scope="annotation",
        status="candidate", created_round=1, lineage_id="main",
    )
    state.claims = [claim]
    after = report_input_fingerprint(state, "main")
    integrated_after = integrated_report_source_fingerprint(state, "main")
    assert before != after
    assert integrated_before != integrated_after

    claim.status = "supported"
    changed_status = report_input_fingerprint(state, "main")
    integrated_status = integrated_report_source_fingerprint(state, "main")
    assert changed_status != after
    assert integrated_status != integrated_after

    claim.core = True
    claim.last_assessed_by = "user"
    claim.last_assessed_in = "review-u"
    core_changed = report_input_fingerprint(state, "main")
    integrated_core = integrated_report_source_fingerprint(state, "main")
    assert core_changed != changed_status
    assert integrated_core != integrated_status

    state.evidence_links = [EvidenceLink(
        id="link-1", claim_id="claim-1", kind="finding",
        ref={"finding_id": "f1"}, source_valid=True,
        stance="supports", strength="strong", assessed_by="co_pi",
        assessed_in="review-1", rationale="first",
        validation_note="", lineage_id="main",
    )]
    rationale_one = report_input_fingerprint(state, "main")
    integrated_one = integrated_report_source_fingerprint(state, "main")
    state.evidence_links[0].rationale = "second"
    state.evidence_links[0].validation_note = "exact receipt"
    assert report_input_fingerprint(state, "main") != rationale_one
    assert integrated_report_source_fingerprint(state, "main") != integrated_one


def test_claim_marker_sanitizer_keeps_only_exact_ids():
    from backend.services.report.claim_section import sanitize_claim_markers
    text, kept, warnings = sanitize_claim_markers(
        "A [claim:c1] and [claim:missing] result.", {"c1"},
    )
    assert "[claim:c1]" in text
    assert "missing" not in text
    assert kept == ["c1"]
    assert warnings == ["claim_marker_unavailable:missing"]


@pytest.mark.asyncio
async def test_synthesis_persists_claims_and_resolves_chapter_keys(monkeypatch):
    from backend.workflow.synthesis_parts import phases

    state = _state()
    state.analysis_phase = "exploration"
    round_result = RoundResult(
        round_number=1, pi_summary="Synthesized.",
        report_chapter=RoundReportChapter(
            title="Chapter",
            blocks=[RoundReportBlock(
                text="A block", claim_ids=["c1", "invented"],
            )],
            conclusions="Conclusion",
            conclusion_claim_ids=["c1"],
        ),
    )
    saves = []

    async def state_callback(st):
        saves.append(True)
        return True

    class _Capture:
        available = False
        disclosure = ""

    async def capture(*args, **kwargs):
        return _Capture()

    async def no_segment(*args, **kwargs):
        return None

    async def no_compact(**kwargs):
        return None

    monkeypatch.setattr(
        "backend.workflow.adata_checkpoint_hooks.capture_and_persist_boundary",
        capture,
    )
    handler = SimpleNamespace(
        state_callback=state_callback, session_id="s",
        _build_and_save_detailed_segment=no_segment,
        _compact_checkpoints=no_compact,
    )
    ctx = {
        "state": {}, "analysis_state": state,
        "round_result": round_result,
        "bioinformatics_result": {},
        "claim_proposals": [{
            "claim_key": "c1", "text": "A synthesized conclusion.",
            "status": "supported", "core": True,
            "evidence": [{
                "kind": "cross_modal", "ref": {"source": "cross_modal"},
                "stance": "context", "strength": "moderate",
                "rationale": "Cross-modal context only.",
            }],
        }],
        "claim_relations": [],
    }
    import backend.workflow.synthesis as synthesis_facade
    phases.bind_facade(synthesis_facade)
    await phases.persist_round_result(handler, ctx, raise_on_save_error=True)
    assert len(saves) == 1
    assert len(state.claims) == 1
    claim = state.claims[0]
    assert claim.lifecycle == "active"
    assert claim.scope == "annotation"
    persisted = ctx["round_result"]
    assert persisted.claim_ids == [claim.id]
    assert persisted.report_chapter.blocks[0].claim_ids == [claim.id]
    assert persisted.report_chapter.conclusion_claim_ids == [claim.id]
    assert any(
        "unavailable claim reference" in note.casefold()
        for note in persisted.report_chapter.assembly_notes
    )
    assert state.claims[0].source_id.startswith("synthesis:1:main:stage1")


@pytest.mark.asyncio
async def test_real_capture_helper_does_not_add_second_state_commit(monkeypatch):
    from backend.workflow.synthesis_parts import phases

    state = _state()
    round_result = RoundResult(
        round_number=1, pi_summary="Synthesized.",
        report_chapter=RoundReportChapter(title="Chapter", blocks=[
            RoundReportBlock(text="block"),
        ]),
    )
    saves = []

    async def state_callback(st):
        saves.append(True)
        return True

    handler = SimpleNamespace(
        state_callback=state_callback, session_id="s",
        sandbox=None,
        _build_and_save_detailed_segment=AsyncMock(),
        _compact_checkpoints=AsyncMock(),
    )
    ctx = {
        "state": {}, "analysis_state": state, "round_result": round_result,
        "bioinformatics_result": {},
        "claim_proposals": [{
            "claim_key": "c1", "text": "A claim.", "status": "supported",
        }],
        "claim_relations": [],
    }
    import backend.workflow.synthesis as synthesis_facade
    phases.bind_facade(synthesis_facade)
    await phases.persist_round_result(handler, ctx, raise_on_save_error=True)
    assert len(saves) == 1
    assert len(state.claims) == 1
    # The real capture helper disclosed no live kernel but did not write state.
    assert any(
        "No canonical AnnData checkpoint was captured" in note
        for note in ctx["round_result"].evidence_notes
    )


@pytest.mark.asyncio
async def test_capture_failure_rolls_back_before_state_save(monkeypatch):
    from backend.workflow.synthesis_parts import phases
    from backend.services.adata_checkpoints import capture as capture_service

    state = _state()
    round_result = RoundResult(
        round_number=1, pi_summary="Synthesized.",
        report_chapter=RoundReportChapter(title="Chapter", blocks=[
            RoundReportBlock(text="block"),
        ]),
    )
    saves = []

    async def state_callback(st):
        saves.append(True)
        return True

    class _Sandbox:
        km = object()
        _exec_lock = None
        state_dir = "/tmp"

        async def query_adata_registry_locked(self, **kwargs):
            raise RuntimeError("capture failed")

    handler = SimpleNamespace(
        state_callback=state_callback, session_id="s", sandbox=_Sandbox(),
        _build_and_save_detailed_segment=AsyncMock(),
        _compact_checkpoints=AsyncMock(),
    )
    ctx = {
        "state": {}, "analysis_state": state, "round_result": round_result,
        "bioinformatics_result": {},
        "claim_proposals": [{
            "claim_key": "c1", "text": "A claim.", "status": "supported",
        }],
        "claim_relations": [],
    }
    import backend.workflow.synthesis as synthesis_facade
    phases.bind_facade(synthesis_facade)
    with pytest.raises(RuntimeError):
        await phases.persist_round_result(
            handler, ctx, raise_on_save_error=True,
        )
    assert saves == []
    assert state.claims == []
    assert state.round_results == []


@pytest.mark.asyncio
async def test_synthesis_save_failure_rolls_back_claims_and_round_result(
    monkeypatch,
):
    from backend.workflow.synthesis_parts import phases

    state = _state()
    round_result = RoundResult(
        round_number=1, pi_summary="Synthesized.",
        report_chapter=RoundReportChapter(title="Chapter", blocks=[
            RoundReportBlock(text="block"),
        ]),
    )

    async def state_callback(st):
        return False

    class _Capture:
        available = False
        disclosure = ""

    async def capture(*args, **kwargs):
        return _Capture()

    async def no_compact(**kwargs):
        return None

    monkeypatch.setattr(
        "backend.workflow.adata_checkpoint_hooks.capture_and_persist_boundary",
        capture,
    )
    handler = SimpleNamespace(
        state_callback=state_callback, session_id="s",
        _build_and_save_detailed_segment=AsyncMock(),
        _compact_checkpoints=no_compact,
    )
    ctx = {
        "state": {}, "analysis_state": state, "round_result": round_result,
        "bioinformatics_result": {},
        "claim_proposals": [{
            "claim_key": "c1", "text": "A claim.", "status": "supported",
        }],
        "claim_relations": [],
    }
    import backend.workflow.synthesis as synthesis_facade
    phases.bind_facade(synthesis_facade)
    with pytest.raises(RuntimeError):
        await phases.persist_round_result(
            handler, ctx, raise_on_save_error=True,
        )
    assert state.claims == []
    assert state.evidence_links == []
    assert state.round_results == []


@pytest.mark.asyncio
async def test_stage2_supersedes_only_the_exact_provisional_result(monkeypatch):
    from backend.workflow.synthesis_parts import phases

    state = _state(stage="stage2")
    state.analysis_phase = "exploration"
    provisional = RoundResult(
        round_number=1, lineage_id="main", pi_summary="provisional",
        pi_stop_recommendation={
            "action": "end_analysis", "resume_stage": "stage2",
        },
        result_identity_key="prov-key",
    )
    state.round_results = [provisional]
    state.claims = [Claim(
        id="claim_prov", text="Provisional conclusion.", scope="annotation",
        status="candidate", created_round=1, lineage_id="main",
        stage="stage1", source_kind="synthesis",
        source_id="synthesis:1:main:stage1",
        source_result_identity_key="prov-key", lifecycle="provisional",
    )]
    final = RoundResult(
        round_number=1, pi_summary="final",
        pi_stop_recommendation={
            "action": "end_analysis", "resume_stage": None,
        },
        report_chapter=RoundReportChapter(
            title="Final",
            blocks=[RoundReportBlock(
                text="final block",
                claim_ids=["final", "claim_prov"],
            )],
            conclusion_claim_ids=["claim_prov"],
        ),
    )

    async def state_callback(st):
        return True

    class _Capture:
        available = False
        disclosure = ""

    async def capture(*args, **kwargs):
        return _Capture()

    async def no_segment(*args, **kwargs):
        return None

    async def no_compact(**kwargs):
        return None

    monkeypatch.setattr(
        "backend.workflow.adata_checkpoint_hooks.capture_and_persist_boundary",
        capture,
    )
    handler = SimpleNamespace(
        state_callback=state_callback, session_id="s",
        _build_and_save_detailed_segment=no_segment,
        _compact_checkpoints=no_compact,
    )
    ctx = {
        "state": {}, "analysis_state": state, "round_result": final,
        "bioinformatics_result": {},
        "claim_proposals": [{
            "claim_key": "final", "text": "Final conclusion.",
            "status": "supported",
        }],
        "claim_relations": [],
    }
    import backend.workflow.synthesis as synthesis_facade
    phases.bind_facade(synthesis_facade)
    await phases.persist_round_result(handler, ctx, raise_on_save_error=True)
    assert state.claims[0].lifecycle == "superseded"
    assert state.claims[0].text == "Provisional conclusion."
    final_claim = next(
        item for item in state.claims if item.text == "Final conclusion."
    )
    assert final_claim.lifecycle == "active"
    persisted = ctx["round_result"]
    assert final_claim.id in persisted.claim_ids
    assert state.claims[0].id not in persisted.claim_ids
    assert persisted.report_chapter.blocks[0].claim_ids == [final_claim.id]
    assert persisted.report_chapter.conclusion_claim_ids == []
    assert any(
        "unavailable claim reference" in note.casefold()
        for note in persisted.report_chapter.assembly_notes
    )
