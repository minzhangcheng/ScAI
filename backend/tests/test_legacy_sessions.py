"""Legacy-session read-only detection and run gating tests."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

from backend.models.schemas import AnalysisState
from backend.services import plan_book, plan_runtime
from backend.services.legacy_sessions import (
    LEGACY_READ_ONLY_MESSAGE,
    TEXT_PLAN_MIN_VERSION,
    LegacySessionReadOnlyError,
    assert_session_runnable,
    is_legacy_session,
    parse_version,
)
from backend.services.legacy_state_sanitizer import RecoveryBlockedError
from backend.tests.figure_image_helpers import valid_image_bytes
from backend.workflow.state import make_initial_workflow_state


def _legacy_session_payload() -> dict:
    """A 0.66.19-style session payload, as an older version would persist it."""
    return {
        "user_id": "legacy-user",
        "name": "Legacy analysis",
        "scai_version": "0.66.19",
        "current_plan": {
            "phase": "exploration",
            "stage": "full",
            "overview": "Legacy plan overview",
            "steps": [
                {"id": 1, "title": "Quality control", "method": "scanpy.pp.quality_control"},
                {"id": 2, "title": "Clustering", "method": "scanpy.tl.leiden"},
            ],
            "status": "approved",
        },
        "round_results": [
            {
                "round_number": 1,
                "pi_summary": "Legacy PI summary",
                "pathology_findings": [],
                "bioinformatics_findings": ["Quality control passed"],
                "biochemistry_findings": [],
                "literature_findings": [],
                "next_steps": [],
                "conflicts": [],
            },
        ],
        "publication_figures": [
            {
                "name": "umap_clusters",
                "description": "Legacy UMAP",
                "figure_type": "umap",
                "png_path": "/tmp/legacy/umap.png",
                "pdf_path": "/tmp/legacy/umap.pdf",
            },
        ],
        "publication_tables": [
            {
                "name": "qc_metrics",
                "description": "Legacy QC table",
                "csv_path": "/tmp/legacy/qc.csv",
            },
        ],
    }


def _retired_state_fields() -> dict:
    """Keys older versions persisted that 0.69.8 no longer models."""
    return {
        "scoring_plans": [{"id": "sp-1", "score_name": "IFN", "method": "mean",
                           "panel_genes": ["ISG15"], "panel_hash": "h"}],
        "method_decisions": [{"claim_level": "inferential", "method": "DESeq2",
                              "rationale": "r", "execution_id": "e-1"}],
        "score_definitions": [{"score_name": "IFN", "method": "mean",
                               "description": "Legacy score definition",
                               "plan_id": "sp-1", "plan_drift": {"x": 1}}],
        "post_execution_reviews": [
            {"round_number": 1, "followups": [{"followup_id": "f-1"}]},
        ],
        "plan_evidence_reconciliations": [{"round_number": 1}],
        "realtime_messages": [{"type": "post_execution_review", "content": {}}],
        "accepted_foundation_inventories": [{"inventory_id": "i", "round_number": 1,
                                             "plan_id": "p", "planning_stage": "stage1"}],
        "foundation_evidence_pending": {"reason": "x"},
        "plan_scope_correction_attempts": {"k": 1},
        "plan_scope_approval_records": [{"k": 1}],
        "figure_attempt_execution_ids": {"scope-1": ["e-1"]},
    }


def test_retired_fields_in_stored_sessions_are_ignored():
    payload = {**_legacy_session_payload(), **_retired_state_fields()}
    state = AnalysisState(**payload)
    dumped = state.model_dump(mode="json")
    for key in _retired_state_fields():
        if key not in {"score_definitions", "realtime_messages"}:
            assert key not in dumped
    assert "plan_id" not in dumped["score_definitions"][0]
    assert "plan_drift" not in dumped["score_definitions"][0]
    assert dumped["realtime_messages"][0]["type"] == "post_execution_review"
    assert state.to_api_dict()["legacy_read_only"] is True


@pytest.mark.parametrize("drift,stored,expected", [
    ({"pi_review_observations": ["Check ISG15 coverage"]}, None, ["Check ISG15 coverage"]),
    ({"pi_review_observations": "Single note"}, None, ["Single note"]),
    ({"pi_review_observations": ["", None, " kept "]}, None, ["kept"]),
    ({"pi_review_observations": ["stale"]}, ["current"], ["current"]),
    ({"x": 1}, None, []),
    ("not-a-dict", None, []),
])
def test_legacy_score_review_observations_are_lifted(drift, stored, expected):
    raw = {"score_name": "IFN", "method": "mean", "description": "d", "plan_drift": drift}
    if stored is not None:
        raw["review_observations"] = stored
    state = AnalysisState(user_id="u", scai_version="0.69.7", score_definitions=[raw])
    score = state.score_definitions[0]
    assert score.review_observations == expected
    assert "plan_drift" not in score.model_dump()


@pytest.mark.parametrize("version,source,legacy", [
    (None, None, True), ("0.66.19", None, True), ("0.69.1", None, True),
    ("0.69.2", None, False), ("1.0.0", None, False), ("garbage", None, True),
    ("0.69.5", "0.66.19", True), ("0.69.5", "0.69.3", False),
])
def test_legacy_detection_prefers_restore_source_version(version, source, legacy):
    state = AnalysisState(user_id="u", scai_version=version,
                          restore_source_scai_version=source)
    assert is_legacy_session(state) is legacy


def test_assert_session_runnable_raises_recovery_blocked_subclass():
    assert issubclass(LegacySessionReadOnlyError, RecoveryBlockedError)

    legacy_state = AnalysisState(user_id="u", scai_version="0.69.1")
    with pytest.raises(LegacySessionReadOnlyError) as excinfo:
        assert_session_runnable(legacy_state)
    assert str(excinfo.value) == LEGACY_READ_ONLY_MESSAGE

    assert_session_runnable(
        AnalysisState(user_id="u", scai_version="0.69.2")
    )


def test_legacy_fixture_session_is_viewable_but_not_runnable(tmp_path):
    payload = _legacy_session_payload()
    # A real legacy figure record carries a usable archival render; give the
    # payload one so the view payload keeps its figures after serialization.
    render = tmp_path / "umap.png"
    render_payload = valid_image_bytes("PNG", min_bytes=4096)
    render.write_bytes(render_payload)
    figure = payload["publication_figures"][0]
    figure["png_path"] = str(render)
    figure["render_sha256"] = hashlib.sha256(render_payload).hexdigest()

    state = AnalysisState(**payload)
    # A pre-0.69.2 carrier names no plan document, so it is dropped on load.
    assert state.execution_plan_key is None
    assert state.scai_version == "0.66.19"
    assert len(state.publication_figures) == 1

    api = state.to_api_dict()
    assert len(api["round_results"]) == 1
    assert len(api["publication_figures"]) == 1
    assert len(api["publication_tables"]) == 1
    assert api["legacy_read_only"] is True

    with pytest.raises(LegacySessionReadOnlyError):
        assert_session_runnable(state)


@pytest.mark.parametrize("value,expected", [
    ("0.69.2", (0, 69, 2)),
    ("1.0.0", (1, 0, 0)),
    ("0.69", None),
    ("0.69.2.1", None),
    ("v0.69.2", None),
    ("garbage", None),
    ("", None),
    (None, None),
])
def test_parse_version_accepts_only_strict_xyz(value, expected):
    assert parse_version(value) == expected


def test_current_session_api_dict_is_not_read_only():
    state = AnalysisState(user_id="u", scai_version="0.69.2")
    assert state.to_api_dict()["legacy_read_only"] is False
    assert TEXT_PLAN_MIN_VERSION == (0, 69, 2)


@pytest.mark.parametrize("load", ["json", "dict"])
def test_0_69_13_carrier_migrates_to_execution_plan(load):
    state = AnalysisState(user_id="u", current_round=2, scai_version="0.69.13")
    doc = plan_book.create_plan_doc(
        state, round_number=2, stage="full",
        markdown="# P\n\n## Steps\n1. A", direction="CD8",
    )
    plan_book.approve(doc, by=["pi"])
    payload = json.loads(state.model_dump_json())
    payload.pop("execution_plan_key", None)
    for item in payload["plan_docs"]:
        for field in (
            "adata_source_preparation_id",
            "bioinformatics_run_scope_id",
            "bioinformatics_settlement_scope_id",
            "bound_adata_source",
        ):
            item.pop(field, None)
    payload["current_plan"] = {
        "id": doc.key, "phase": "exploration", "stage": "full", "status": "approved",
        "adata_source": {"mode": "current"}, "adata_source_preparation_id": "prep-1",
        "bioinformatics_run_scope_id": "run_scope_x",
        "bioinformatics_settlement_scope_id": "settle_scope_y", "steps": [],
    }

    restored = (
        AnalysisState.model_validate_json(json.dumps(payload))
        if load == "json" else AnalysisState(**payload)
    )

    migrated = plan_runtime.execution_plan(restored)
    assert restored.execution_plan_key == doc.key and migrated is not None
    assert (
        migrated.adata_source_preparation_id,
        migrated.bioinformatics_run_scope_id,
        migrated.bioinformatics_settlement_scope_id,
    ) == ("prep-1", "run_scope_x", "settle_scope_y")
    assert migrated.bound_adata_source == migrated.adata_source
    initial = make_initial_workflow_state(restored, current_round=2)
    assert initial["plan_approved"] is True and initial["planning_stage"] == "full"


def test_pre_0_69_2_carrier_without_plan_doc_is_dropped():
    payload = json.loads(AnalysisState(user_id="u").model_dump_json())
    payload["current_plan"] = {"id": "4b0c7f6e-uuid", "phase": "exploration", "steps": []}
    restored = AnalysisState(**payload)
    assert restored.execution_plan_key is None
    assert plan_runtime.execution_plan(restored) is None
