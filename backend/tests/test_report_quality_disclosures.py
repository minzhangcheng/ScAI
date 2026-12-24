"""Contracts for deterministic report completeness and quality disclosures."""
from backend.models.schemas import (
    AnalysisState,
    RoundResult,
)
from backend.services.report.quality import (
    build_quality_disclosures,
    render_technical_review_notice_html,
)


def _round(**overrides):
    values = {
        "round_number": 1,
        "evidence_schema_version": 1,
        "round_status": "completed",
        "evidence_status": "substantive",
        "direction_coverage_eligible": True,
        "bioinformatics_evidence_verified": True,
        "evidence_execution_ids": ["exec-1"],
    }
    values.update(overrides)
    return RoundResult(**values)


def test_legacy_and_current_evidence_limits_are_nonblocking_cautions():
    legacy = AnalysisState(
        user_id="u",
        round_results=[RoundResult(round_number=1, pi_summary="Historical report")],
    )
    current = AnalysisState(
        user_id="u",
        round_results=[_round(
            evidence_status="empty",
            direction_coverage_eligible=False,
            bioinformatics_evidence_verified=False,
        )],
    )

    legacy_quality = build_quality_disclosures(legacy)
    current_quality = build_quality_disclosures(current)

    assert legacy_quality["status"] == "qualified"
    assert legacy_quality["blocking_issues"] == []
    assert any("predates" in item for item in legacy_quality["cautions"])
    assert current_quality["status"] == "qualified"
    assert current_quality["blocking_issues"] == []
    assert any("empty evidence" in item for item in current_quality["cautions"])

    future = AnalysisState(
        user_id="u",
        round_results=[_round(evidence_schema_version=2, evidence_status="empty")],
    )
    assert build_quality_disclosures(future)["status"] == "incomplete"


def test_technical_review_notice_ignores_retired_review_metadata():
    report = {
        "figures": [{
            "id": "f1",
            "filename": "f1.png",
            "reservation_notice": {"summary": "axis labels small"},
        }],
        "quality_disclosures": {
            "post_execution_reviews": [{
                "review_status": "failed",
                "review_reason": "unit-test reason",
            }],
        },
    }

    html = render_technical_review_notice_html(report)

    assert "axis labels small" in html
    assert "unit-test reason" not in html


def test_annotation_confirmation_states_cover_pending_confirmed_and_recorded():
    from backend.models.schemas import AnalysisState, ClusterAnnotation

    from backend.models.schemas import AnnotationConfirmationState
    from backend.services.interaction_record_capture import build_annotation_record

    pending_ann = AnnotationConfirmationState(
        confirmed=False,
        annotation_source={"partition_digest": "a", "adata_var": "ctrl"},
        cluster_annotations=[ClusterAnnotation(cluster_id="0", cell_type="T",
                                               key_markers=["M"], confidence="high")],
    )
    pending_state = AnalysisState(user_id="u", annotation_state=pending_ann)
    pending = build_quality_disclosures(pending_state)["annotation"]["confirmation"]
    assert pending["status"] == "pending"

    confirmed_ann = pending_ann.model_copy(deep=True)
    confirmed_ann.confirmed = True
    confirmed_state = AnalysisState(user_id="u", annotation_state=confirmed_ann)
    assert build_quality_disclosures(confirmed_state)["annotation"]["confirmation"]["status"] == "confirmed_without_record"

    recorded = confirmed_state.model_copy(deep=True)
    recorded.annotation_record = build_annotation_record(recorded, auto_confirmed=True)
    assert build_quality_disclosures(recorded)["annotation"]["confirmation"] == {
        "status": "auto_confirmed", "auto_confirmed": True,
    }
    assert build_quality_disclosures(AnalysisState(user_id="u"))["annotation"]["confirmation"]["status"] == "not_applicable"
