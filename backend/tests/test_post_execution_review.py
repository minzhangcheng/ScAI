"""Tests for Host evidence identity and PI-owned plan review."""
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    CodeExecution,
    PlanStep,
    RoundResult,
)
from backend.services.report.lineage import build_lineage_report_state
from backend.services.report.quality import build_quality_disclosures
from backend.workflow.post_execution_review import audit_plan_execution
from backend.workflow.post_execution_review_parts.reconciliation import (
    _apply_links,
    _build_catalog,
    _collect_current_evidence,
    _identity_context,
    reconcile_plan_evidence,
)
from backend.workflow.synthesis_parts.phases import (
    _apply_bioinformatics_evidence_fields,
)


_ARTIFACT_ROOT: Path | None = None
_ARTIFACT_SEQUENCE = itertools.count()


@pytest.fixture(scope="module", autouse=True)
def _frozen_figure_artifact_root(tmp_path_factory):
    global _ARTIFACT_ROOT
    _ARTIFACT_ROOT = tmp_path_factory.mktemp("post-execution-review-artifacts")
    yield
    _ARTIFACT_ROOT = None


def _receipt(plan: AnalysisPlan, **overrides) -> CodeExecution:
    values = {
        "id": "receipt-1",
        "code": "run_current_plan_step()",
        "round_number": 2,
        "evidence_schema_version": 2,
        "plan_id": plan.id,
        "plan_step_ids": [1],
        "execution_purpose": "planned",
        "plan_binding_status": "bound",
        "execution_status": "succeeded",
        "lineage_id": "main",
        "cohort_digest": "a" * 64,
    }
    values.update(overrides)
    return CodeExecution(**values)


def _semantic_reconciliation(plan: AnalysisPlan, links):
    return {
        "plan_id": plan.id,
        "round_number": 2,
        "lineage_id": "main",
        "cohort_digest": "a" * 64,
        "links": links,
    }


def test_supervisor_confirmation_completes_only_its_semantic_plan_step():
    plan = AnalysisPlan(
        id="receipt-plan",
        phase="innovation",
        steps=[
            PlanStep(id=1, title="First", method="Run custom method"),
            PlanStep(id=2, title="Second", method="Run another method"),
        ],
    )

    audit = audit_plan_execution(
        plan,
        [_receipt(plan)],
        round_number=2,
        target_cohort_digest="a" * 64,
        semantic_reconciliation=_semantic_reconciliation(plan, [{
            "plan_step_id": 1,
            "status": "evidenced",
            "execution_ids": ["receipt-1"],
        }]),
    )

    assert audit.evidence_mode == "supervisor_semantic"
    assert [step.status for step in audit.steps] == ["completed", "pending"]
    assert "receipt-1" in audit.steps[0].reason
    observations = audit.summary()["step_observations"]
    assert observations[0]["plan_step_id"] == 1
    assert observations[0]["technical_linkage"] == "evidenced"
    assert observations[1]["technical_linkage"] == "unverified"


def test_agent_nominated_linkage_is_not_host_verified_plan_completion():
    plan = AnalysisPlan(
        id="receipt-plan",
        phase="innovation",
        steps=[
            PlanStep(id=1, title="First", method="Run custom method"),
            PlanStep(id=2, title="Second", method="Run another method"),
        ],
    )

    audit = audit_plan_execution(
        plan,
        [_receipt(plan)],
        round_number=2,
        target_cohort_digest="a" * 64,
    )

    assert audit.evidence_mode == "agent_nominated_linkage"
    assert [step.status for step in audit.steps] == ["pending", "pending"]
    assert all(step.verifiable is False for step in audit.steps)
    observations = audit.summary()["step_observations"]
    assert observations[0]["technical_linkage"] == "agent_nominated"
    assert observations[1]["technical_linkage"] == "not_nominated"
    assert "receipt-1" in observations[0]["reason"]
    assert "Host verified receipt identity only" in observations[0]["reason"]
    assert "Host verified current successful" not in observations[0]["reason"]


def test_agent_nomination_does_not_hide_missing_planned_method_family():
    plan = AnalysisPlan(
        id="trajectory-plan",
        phase="innovation",
        steps=[PlanStep(
            id=11,
            title="PAGA and DPT ordering",
            method="Run sc.tl.paga, sc.tl.diffmap, and sc.tl.dpt",
        )],
    )

    audit = audit_plan_execution(
        plan,
        [_receipt(
            plan,
            id="unrelated-execution",
            code="summarize_isr_and_er_upr()",
            plan_step_ids=[11],
        )],
        round_number=2,
        target_cohort_digest="a" * 64,
    )

    observation = audit.summary()["step_observations"][0]
    assert observation["technical_linkage"] == "agent_nominated"
    assert audit.summary()["unmet_families"] == ["trajectory"]
    assert "did not contain" in observation["reason"]
    assert "trajectory" in observation["reason"]


def test_semantic_reconciliation_preserves_links_across_cohort_generations():
    plan = AnalysisPlan(
        id="generation-plan",
        phase="innovation",
        steps=[PlanStep(id=1, title="Current", method="Run current analysis")],
    )
    reconciliation = _semantic_reconciliation(plan, [{
        "plan_step_id": 1,
        "status": "evidenced",
        "execution_ids": ["receipt-1"],
    }])
    reconciliation["cohort_generation"] = 1

    audit = audit_plan_execution(
        plan,
        [_receipt(plan, cohort_generation=1)],
        round_number=2,
        target_cohort_digest="a" * 64,
        target_cohort_generation=2,
        semantic_reconciliation=reconciliation,
    )

    assert audit.steps[0].status == "completed"
    assert audit.evidence_mode == "supervisor_semantic"


@pytest.mark.asyncio
async def test_runtime_linkage_does_not_pass_a_missing_execution_receipt():
    plan = AnalysisPlan(
        id="runtime-missing-plan",
        phase="innovation",
        steps=[PlanStep(id=1, title="Current", method="Run current analysis")],
    )
    finding = {
        "id": "finding-missing",
        "text": "An observation with a nonexistent receipt.",
        "round_number": 2,
        "lineage_id": "main",
        "plan_id": plan.id,
        "cohort_digest": "a" * 64,
        "cohort_generation": 1,
        "candidate_evidence_execution_ids": ["missing-execution"],
    }
    state = AnalysisState(
        id="runtime-missing-state",
        user_id="u",
        current_round=2,
        current_plan=plan,
        sandbox_state={
            "cohort_identity_v1": {
                "cohort_digest": "a" * 64,
                "cohort_generation": 1,
            }
        },
    )
    result = {
        "finding_records": [finding],
        "evidence_gate_degraded": False,
        "evidence_gate_findings": [],
    }

    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        result,
    )

    assert result["evidence_verified"] is False
    assert result["evidence_execution_ids"] == []
    assert finding["evidence_status"] == "unverified"
    assert result["evidence_gate_degraded"] is False
    assert [item["gate"] for item in result["evidence_gate_findings"]] == [
        "execution-evidence-linkage"
    ]


def _count_state(plan: AnalysisPlan) -> AnalysisState:
    state = AnalysisState(
        id="receipt-count-state",
        user_id="u",
        current_round=2,
        current_plan=plan,
    )
    state.code_history.append(_receipt(plan))
    return state


def _count_finding(plan: AnalysisPlan, index: int, *, candidate: str = "receipt-1"):
    return {
        "text": f"Structured observation {index}.",
        "modality": "single_cell",
        "round_number": 2,
        "lineage_id": "main",
        "plan_id": plan.id,
        "candidate_evidence_execution_ids": [candidate],
    }


@pytest.mark.asyncio
async def test_all_findings_are_counted_and_an_early_missing_receipt_is_not_truncated():
    plan = AnalysisPlan(
        id="receipt-count-plan",
        phase="innovation",
        steps=[PlanStep(id=1, title="Current", method="Run current analysis")],
    )
    state = _count_state(plan)
    findings = [
        _count_finding(plan, index, candidate=(
            "missing-execution" if index == 0 else "receipt-1"
        ))
        for index in range(41)
    ]
    result = {"finding_records": findings, "evidence_gate_findings": []}

    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        result,
    )

    assert result["evidence_linked_count"] == 40
    assert result["evidence_total_count"] == 41
    assert result["evidence_verified"] is False
    assert len(result["finding_records"]) == 41
    assert findings[0]["evidence_status"] == "unverified"
    assert "missing-execution" in findings[0]["evidence_link_reason"]
    assert findings[0]["id"].startswith("finding-")
    # The producer nomination survives reconciliation; it is the only thing a
    # later replay can use to bind the receipt once it exists.
    assert findings[0]["candidate_evidence_execution_ids"] == ["missing-execution"]
    stable_ids = [record["id"] for record in findings]

    # Replaying the same round updates the same records in place. The stable
    # ids must not change and no finding may be duplicated.
    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        result,
    )
    assert [record["id"] for record in findings] == stable_ids
    assert len(result["finding_records"]) == 41
    assert result["evidence_linked_count"] == 40
    assert result["evidence_total_count"] == 41
    assert result["evidence_verified"] is False

    # Recovery: the missing receipt now exists for the same round/plan/
    # lineage. Replaying the same records links it without duplicating a
    # finding or changing its stable id.
    state.code_history.append(_receipt(plan, id="missing-execution"))
    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        result,
    )
    assert [record["id"] for record in findings] == stable_ids
    assert len(result["finding_records"]) == 41
    assert result["evidence_linked_count"] == 41
    assert result["evidence_total_count"] == 41
    assert result["evidence_verified"] is True
    assert findings[0]["evidence_status"] == "verified"
    assert findings[0]["evidence_execution_ids"] == ["missing-execution"]
    assert "evidence_link_reason" not in findings[0]


@pytest.mark.asyncio
async def test_receipt_counts_keep_unknown_distinct_from_measured_zero():
    plan = AnalysisPlan(
        id="receipt-zero-plan",
        phase="innovation",
        steps=[PlanStep(id=1, title="Current", method="Run current analysis")],
    )
    state = _count_state(plan)

    all_linked = {
        "finding_records": [_count_finding(plan, index) for index in range(2)],
        "evidence_gate_findings": [],
    }
    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        all_linked,
    )
    assert all_linked["evidence_linked_count"] == 2
    assert all_linked["evidence_total_count"] == 2
    assert all_linked["evidence_verified"] is True

    explicit_empty = {"finding_records": [], "evidence_gate_findings": []}
    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        explicit_empty,
    )
    assert explicit_empty["evidence_linked_count"] == 0
    assert explicit_empty["evidence_total_count"] == 0
    assert explicit_empty["evidence_verified"] is None

    legacy_absent = {"evidence_gate_findings": []}
    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        legacy_absent,
    )
    assert legacy_absent["evidence_linked_count"] is None
    assert legacy_absent["evidence_total_count"] is None
    assert legacy_absent["evidence_verified"] is None


@pytest.mark.asyncio
async def test_identity_conflict_stays_in_the_denominator_and_foreign_round_does_not():
    plan = AnalysisPlan(
        id="receipt-identity-plan",
        phase="innovation",
        steps=[PlanStep(id=1, title="Current", method="Run current analysis")],
    )
    state = _count_state(plan)
    conflicted = _count_finding(plan, 1)
    conflicted["plan_id"] = "another-plan"
    foreign_round = _count_finding(plan, 2)
    foreign_round["round_number"] = 1
    current = _count_finding(plan, 3)
    result = {
        "finding_records": [conflicted, foreign_round, current],
        "evidence_gate_findings": [],
    }

    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        result,
    )

    # The identity conflict remains in this round's denominator and is marked;
    # the explicit older-round row is not folded into this round's statistics.
    assert result["evidence_total_count"] == 2
    assert result["evidence_linked_count"] == 1
    assert result["evidence_verified"] is False
    assert conflicted["identity_status"] == "mismatch"
    assert "another-plan" in conflicted["identity_reason"]
    assert conflicted["evidence_status"] == "unverified"
    assert foreign_round["identity_status"] == "foreign_round"


@pytest.mark.asyncio
async def test_no_current_plan_clears_inherited_receipt_statistics():
    state = AnalysisState(
        id="no-plan-state", user_id="u", current_round=2, current_plan=None
    )
    result = {
        "finding_records": [{"text": "Carried from a cached pass."}],
        "evidence_verified": True,
        "evidence_linked_count": 1,
        "evidence_total_count": 1,
        "linked_finding_count": 1,
        "valid_finding_count": 1,
        "evidence_gate_findings": [{
            "gate": "execution-evidence-linkage",
            "detail": "stale linkage gate from a cached pass",
        }],
    }

    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        result,
    )

    assert result["evidence_verified"] is None
    assert result["evidence_linked_count"] is None
    assert result["evidence_total_count"] is None
    assert "linked_finding_count" not in result
    assert "valid_finding_count" not in result
    assert result["evidence_gate_findings"] == []


def _persisted_round(result: dict) -> RoundResult:
    round_result = RoundResult(
        round_number=2,
        phase="innovation",
        lineage_id="main",
        evidence_schema_version=1,
    )
    _apply_bioinformatics_evidence_fields(round_result, result)
    round_result.bioinformatics_finding_records = list(
        result.get("finding_records") or []
    )
    return round_result


@pytest.mark.asyncio
async def test_reconciliation_counts_survive_round_result_cold_read_and_report():
    from backend.services.report.variants_parts.detailed import (
        _technical_evidence_observations_html,
    )

    plan = AnalysisPlan(
        id="cold-read-plan",
        phase="innovation",
        steps=[PlanStep(id=1, title="Current", method="Run current analysis")],
    )
    state = _count_state(plan)
    findings = [
        _count_finding(plan, index, candidate=(
            "missing-execution" if index == 0 else "receipt-1"
        ))
        for index in range(41)
    ]
    result = {"finding_records": findings, "evidence_gate_findings": []}
    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        result,
    )

    round_result = _persisted_round(result)
    assert round_result.bioinformatics_evidence_linked_count == 40
    assert round_result.bioinformatics_evidence_total_count == 41
    assert round_result.bioinformatics_evidence_verified is False
    assert not hasattr(round_result, "linked_finding_count")
    assert not hasattr(round_result, "valid_finding_count")

    report_state = AnalysisState(
        id="cold-read-state", user_id="u", current_round=2
    )
    report_state.round_results = [round_result]
    report_state.code_history = list(state.code_history)
    report_state.sandbox_state = {
        "analysis_generation": 1,
        "cohort_identity_v1": {"cohort_generation": 1, "cohort_digest": "a" * 64},
    }
    cold = build_lineage_report_state(report_state, "main")
    cold_round = cold.round_results[0]
    assert cold_round.bioinformatics_evidence_linked_count == 40
    assert cold_round.bioinformatics_evidence_total_count == 41
    assert cold_round.bioinformatics_evidence_verified is False

    rendered = _technical_evidence_observations_html(None, cold_round)
    assert "40/41" in rendered
    assert "one or more findings lack a current successful execution receipt" in rendered

    quality = build_quality_disclosures(cold)
    entry = quality["rounds"][0]
    assert entry["bioinformatics_evidence_linked_count"] == 40
    assert entry["bioinformatics_evidence_total_count"] == 41
    assert entry["bioinformatics_evidence_verified"] is False
    assert "linked_finding_count" not in entry
    assert "valid_finding_count" not in entry

    from backend.services.report.analysis_log import build_round_summaries
    summary = build_round_summaries(SimpleNamespace(round_results=[cold_round]))[0]
    assert summary["bioinformatics_evidence_linked_count"] == 40
    assert summary["bioinformatics_evidence_total_count"] == 41
    assert "linked_finding_count" not in summary
    assert "valid_finding_count" not in summary

    from backend.workflow.synthesis_parts.support import (
        build_round_summary_payload,
    )
    payload = build_round_summary_payload(
        cold_round, SimpleNamespace(), 3
    )
    assert payload["bioinformatics_evidence_linked_count"] == 40
    assert payload["bioinformatics_evidence_total_count"] == 41
    assert "linked_finding_count" not in payload
    assert "valid_finding_count" not in payload


@pytest.mark.asyncio
async def test_zero_of_zero_and_legacy_rounds_stay_unknown_through_the_report():
    from backend.services.report.variants_parts.detailed import (
        _technical_evidence_observations_html,
    )

    plan = AnalysisPlan(
        id="unknown-plan",
        phase="innovation",
        steps=[PlanStep(id=1, title="Current", method="Run current analysis")],
    )
    state = _count_state(plan)

    explicit_empty = {"finding_records": [], "evidence_gate_findings": []}
    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        explicit_empty,
    )
    assert explicit_empty["evidence_linked_count"] == 0
    assert explicit_empty["evidence_total_count"] == 0
    assert explicit_empty["evidence_verified"] is None
    empty_round = _persisted_round(explicit_empty)
    assert empty_round.bioinformatics_evidence_linked_count == 0
    assert empty_round.bioinformatics_evidence_total_count == 0
    assert empty_round.bioinformatics_evidence_verified is None
    empty_rendered = _technical_evidence_observations_html(None, empty_round)
    assert "0/0 (no findings to check)" in empty_rendered
    assert "unknown" in empty_rendered

    legacy = {"evidence_gate_findings": []}
    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        legacy,
    )
    assert legacy["evidence_linked_count"] is None
    assert legacy["evidence_total_count"] is None
    assert legacy["evidence_verified"] is None
    legacy_round = _persisted_round(legacy)
    assert legacy_round.bioinformatics_evidence_linked_count is None
    assert legacy_round.bioinformatics_evidence_total_count is None
    assert legacy_round.bioinformatics_evidence_verified is None
    legacy_rendered = _technical_evidence_observations_html(None, legacy_round)
    assert "unknown (not recorded for this historical round)" in legacy_rendered


@pytest.mark.asyncio
async def test_catalog_display_limit_does_not_change_the_denominator():
    plan = AnalysisPlan(
        id="catalog-limit-plan",
        phase="innovation",
        steps=[PlanStep(id=1, title="Current", method="Run current analysis")],
    )
    state = _count_state(plan)
    findings = [_count_finding(plan, index) for index in range(41)]
    result = {"finding_records": findings, "evidence_gate_findings": []}
    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        result,
    )

    identity = _identity_context(state, plan)
    evidence = _collect_current_evidence(state, result, identity)
    catalog = _build_catalog(state, plan, identity, evidence)

    assert result["evidence_total_count"] == 41
    assert result["evidence_linked_count"] == 41
    # The model-facing catalog is bounded independently of the technical
    # denominator: all 41 findings were counted even though only 40 are shown.
    assert len(catalog["findings"]) == 40
    assert len(evidence["finding_records"]) == 41


@pytest.mark.asyncio
async def test_identity_conflicts_and_multiple_sources_share_one_denominator():
    plan = AnalysisPlan(
        id="identity-multi-source-plan",
        phase="innovation",
        adata_source_preparation_id="prep-a",
        steps=[PlanStep(id=1, title="Current", method="Run current analysis")],
    )
    state = AnalysisState(
        id="identity-multi-source-state",
        user_id="u",
        current_round=2,
        current_plan=plan,
    )
    state.code_history.extend([
        _receipt(plan, id="receipt-a", adata_source_preparation_id="prep-a"),
        _receipt(plan, id="receipt-b", adata_source_preparation_id="prep-b"),
    ])

    def finding(index, **overrides):
        record = {
            "text": f"Observation {index}.",
            "modality": "single_cell",
            "round_number": 2,
            "lineage_id": "main",
            "plan_id": plan.id,
            "candidate_evidence_execution_ids": ["receipt-a"],
        }
        record.update(overrides)
        return record

    findings = [
        finding(1),
        finding(2, lineage_id="branch-x"),
        finding(3, plan_id="other-plan"),
        finding(4, round_number=1),
        finding(5, round_number=""),
        finding(
            6,
            candidate_evidence_execution_ids=["receipt-b"],
            adata_source_preparation_id="prep-b",
        ),
        finding(7, round_number=None),
        finding(8, round_number=0),
    ]
    findings[6].pop("round_number")
    result = {"finding_records": findings, "evidence_gate_findings": []}

    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        result,
    )

    # The explicit older round is not part of this round's denominator. Every
    # other identity conflict, including a malformed round and a finding from
    # another source preparation, remains counted.
    assert result["evidence_total_count"] == 7
    assert result["evidence_linked_count"] == 2
    assert result["evidence_verified"] is False
    assert findings[3]["identity_status"] == "foreign_round"
    assert findings[1]["identity_status"] == "mismatch"
    assert findings[2]["identity_status"] == "mismatch"
    assert findings[4]["identity_status"] == "mismatch"
    assert findings[5]["identity_status"] == "mismatch"
    assert findings[7]["identity_status"] == "mismatch"
    assert findings[0]["evidence_status"] == "verified"
    assert findings[6]["evidence_status"] == "verified"
    # Replaying does not duplicate or drop any conflict record.
    stable_ids = [record["id"] for record in findings]
    await reconcile_plan_evidence(
        SimpleNamespace(supervisor_agent=None, session_id="s"),
        state,
        result,
    )
    assert [record["id"] for record in findings] == stable_ids
    assert len(result["finding_records"]) == 8
    assert result["evidence_total_count"] == 7
    assert result["evidence_linked_count"] == 2


def test_api_round_serialization_exposes_one_canonical_count_pair():
    round_result = RoundResult(
        round_number=2,
        phase="innovation",
        lineage_id="main",
        bioinformatics_evidence_linked_count=40,
        bioinformatics_evidence_total_count=41,
        bioinformatics_evidence_verified=False,
    )

    payload = AnalysisState._serialize_round_results([
        round_result.model_dump(mode="json")
    ])[0]

    assert payload["bioinformatics_evidence_linked_count"] == 40
    assert payload["bioinformatics_evidence_total_count"] == 41
    assert payload["bioinformatics_evidence_verified"] is False
    assert "linked_finding_count" not in payload
    assert "valid_finding_count" not in payload


def test_cold_read_does_not_turn_legacy_missing_statistics_into_failures():
    legacy_round = RoundResult(
        round_number=2,
        phase="innovation",
        lineage_id="main",
        bioinformatics_finding_records=[{
            "text": "A historical observation without receipt statistics.",
            "round_number": 2,
            "lineage_id": "main",
        }],
    )
    state = AnalysisState(id="legacy-cold-read", user_id="u", current_round=2)
    state.round_results = [legacy_round]
    state.sandbox_state = {
        "analysis_generation": 1,
        "cohort_identity_v1": {"cohort_generation": 1, "cohort_digest": "d"},
    }

    cold = build_lineage_report_state(state, "main")
    cold_round = cold.round_results[0]
    assert cold_round.bioinformatics_evidence_verified is None
    assert cold_round.bioinformatics_evidence_linked_count is None
    assert cold_round.bioinformatics_evidence_total_count is None


def test_cold_read_keeps_foreign_round_records_out_of_the_denominator():
    linked_record = {
        "text": "Current round observation.",
        "round_number": 2,
        "lineage_id": "main",
        "plan_id": "cold-branch-plan",
        "evidence_status": "verified",
        "evidence_execution_ids": ["cold-receipt"],
    }
    foreign_record = {
        "text": "An older round observation.",
        "round_number": 1,
        "lineage_id": "main",
        "plan_id": "cold-branch-plan",
        "identity_status": "foreign_round",
        "identity_reason": "finding belongs to round 1, not 2",
        "evidence_status": "verified",
        "evidence_execution_ids": ["cold-receipt"],
    }
    legacy_foreign_record = {
        # A persisted record may predate the live reconciliation marker; the
        # report projection still has to keep its round out of the denominator.
        "text": "An unmarked older round observation.",
        "round_number": 1,
        "lineage_id": "main",
        "plan_id": "cold-branch-plan",
        "evidence_status": "verified",
        "evidence_execution_ids": ["cold-receipt"],
    }
    mismatched_record = dict(
        linked_record, text="Other lineage details.", lineage_id="other",
        identity_status="mismatch", evidence_status="unverified",
    )
    round_result = RoundResult(
        round_number=2,
        phase="innovation",
        lineage_id="main",
        bioinformatics_finding_records=[
            linked_record, foreign_record, legacy_foreign_record, mismatched_record,
        ],
        bioinformatics_evidence_linked_count=3,
        bioinformatics_evidence_total_count=3,
        bioinformatics_evidence_verified=True,
    )
    state = AnalysisState(id="foreign-cold-read", user_id="u", current_round=2)
    state.round_results = [round_result]
    state.code_history.append(_receipt(
        AnalysisPlan(id="cold-branch-plan", phase="innovation"),
        id="cold-receipt",
        plan_step_ids=[1],
    ))
    state.sandbox_state = {
        "analysis_generation": 1,
        "cohort_identity_v1": {"cohort_generation": 1, "cohort_digest": "a" * 64},
    }

    cold = build_lineage_report_state(state, "main")
    cold_round = cold.round_results[0]
    assert len(cold_round.bioinformatics_finding_records) == 1
    assert cold_round.bioinformatics_evidence_linked_count == 1
    assert cold_round.bioinformatics_evidence_total_count == 2
    assert cold_round.bioinformatics_evidence_verified is False
    assert "Other lineage details." not in cold_round.bioinformatics_findings
    assert any(
        "different round" in note for note in cold_round.evidence_notes
    )


def test_detailed_report_renders_the_receipt_denominator():
    from backend.services.report.variants_parts.detailed import (
        _technical_evidence_observations_html,
    )

    rendered = _technical_evidence_observations_html(None, {
        "round_number": 2,
        "bioinformatics_evidence_verified": False,
        "bioinformatics_evidence_linked_count": 40,
        "bioinformatics_evidence_total_count": 41,
        "evidence_execution_ids": ["receipt-1"],
        "evidence_notes": [],
    })

    assert "40/41" in rendered
    assert "one or more findings lack a current successful execution receipt" in rendered


def test_unverified_reconciliation_is_advisory_not_degraded():
    state = type("State", (), {"analysis_log": []})()
    finding = {
        "id": "finding-1",
        "text": "A retained scientific observation.",
        "candidate_evidence_execution_ids": [],
    }
    result = {
        "finding_records": [finding],
        "evidence_gate_degraded": False,
        "evidence_gate_findings": [],
    }

    _apply_links(
        state,
        result,
        {
            "executions": [],
            "figures": [],
            "tables": [],
            "finding_records": [finding],
        },
        [{
            "plan_step_id": 1,
            "status": "unverified",
            "execution_ids": [],
            "finding_ids": ["finding-1"],
            "figure_ids": [],
            "table_ids": [],
            "reason": "Supervisor reconciliation was unavailable.",
        }],
        "plan-1",
    )

    assert result["evidence_verified"] is False
    assert result["evidence_gate_degraded"] is False
    assert result["evidence_gate_findings"] == [{
        "gate": "supervisor-plan-evidence",
        "rule_id": "scai-native/supervisor-plan-evidence",
        "detail": (
            "One or more findings could not be semantically reconciled "
            "to current execution evidence. They remain retained as "
            "unverified observations for PI and report disclosure."
        ),
        "subject": "plan-1",
        "severity": "advise",
        "rejection_count": 0,
        "rejection_limit": 0,
        "forced_release": False,
    }]
