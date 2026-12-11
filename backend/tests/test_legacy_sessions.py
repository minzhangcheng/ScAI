"""Legacy-session read-only detection and run gating tests."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

from backend.models.schemas import AnalysisState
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
    assert state.current_plan is not None
    assert state.current_plan.steps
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
