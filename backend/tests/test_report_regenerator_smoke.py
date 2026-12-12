"""
Smoke tests for report HTML regenerator.
"""
import pytest
import json
import sys
from pathlib import Path

# Ensure backend is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def test_report_regenerator_smoke(tmp_path):
    """
    Construct minimal report.json (single section, no figures) in tmp_path;
    call generate_html_report; assert report.html exists, contains title,
    placeholder replacements, and HTML length > 1000.
    """
    # Import here to avoid side-effects at module load
    try:
        from backend.services.report.regenerator import generate_html_report
    except ImportError as e:
        pytest.skip(f"Cannot import generate_html_report: {e}")

    # Create minimal report.json
    report_data = {
        "title": "Test Analysis Report",
        "abstract": "This is a test abstract with **bold** content.",
        "conclusions": "Test conclusions here.",
        "generated_at": "2024-01-01T00:00:00",
        "status": "partial",
        "partial_reason": "figure_coverage",
        "partial_reasons": ["figure_coverage"],
        "figureless_sections": ["overview"],
        "quality_disclosures": {
            "schema_version": 1,
            "status": "qualified",
            "rounds": [],
            "post_execution_reviews": [],
            "annotation": {
                "confirmation": {"status": "not_applicable"},
                "validation": {"status": "not_run"},
                "cell_counts": {"known_clusters": 0, "unknown_clusters": 0},
            },
            "blocking_issues": [],
            "cautions": ["Evidence is qualified."],
        },
        "score_definitions": [{
            "score_name": "test_score",
            "method": "sc.tl.score_genes",
            "description": "Test score",
            "gene_list": ["G1", "G2"],
        }],
        "appendix": {
            "project_name": "Test Project",
            "related_reports": {},
        },
        "sections": [
            {
                "id": "overview",
                "title": "Overview",
                "analysis_type": "general",
                "content": "This is the overview section with some content.",
                "figures": [],
                "tables": []
            }
        ]
    }

    report_json_path = tmp_path / "report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f)

    # Create empty figures directory (regenerator expects it)
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir()

    # Call generate_html_report
    html_path = generate_html_report(tmp_path)

    # Assert report.html exists
    assert html_path.exists(), f"Expected {html_path} to exist"

    # Read HTML content
    html_content = html_path.read_text(encoding="utf-8")

    # Assert HTML length > 1000
    assert len(html_content) > 1000, f"HTML content too short: {len(html_content)} bytes"

    # Assert title appears in HTML
    assert "Test Analysis Report" in html_content, "Title not found in HTML"

    # Assert some placeholder replacements occurred (structural HTML present)
    assert "<html" in html_content.lower(), "HTML structure missing"
    assert "<div" in html_content, "HTML div elements missing"
    assert "<h1" in html_content, "HTML h1 element missing"
    assert "Detailed evidence qualifications" not in html_content
    assert '<div class="report-status-line' not in html_content
    assert '<details class="report-limitations-details"' not in html_content
    assert "overview" in html_content
    assert "Evidence is qualified" not in html_content
    assert (
        '<details class="section score-definitions report-collapsible" '
        'id="score-definitions">'
    ) in html_content
    assert (
        '<details class="appendix report-collapsible" id="appendix">'
    ) in html_content
    assert '<details class="section score-definitions report-collapsible" open' not in html_content
    assert '<details class="appendix report-collapsible" open' not in html_content
    retained = json.loads(report_json_path.read_text(encoding="utf-8"))
    assert retained["quality_disclosures"]["cautions"] == ["Evidence is qualified."]


def test_legacy_post_execution_reviews_do_not_appear_in_regenerated_html(tmp_path):
    """A pre-0.69.5 report.json may still carry post-execution review entries.

    The offline regenerator must accept that legacy payload and re-render the
    ordinary report - keeping figure reservation notices - without resurrecting
    the removed "Post-execution technical review" block.
    """
    from backend.services.report.regenerator import generate_html_report

    legacy_review = {
        "round_number": 1,
        "review_status": "failed",
        "review_reason": "legacy review reason",
        "review_plan": {
            "verdict": "revise",
            "step_decisions": [{"plan_step_id": 1, "status": "completed"}],
        },
        "plan_audit": {"n_steps": 1, "n_unmet": 0},
        "assessment": {"remaining_gaps": []},
    }
    report_data = {
        "title": "Legacy Review Report",
        "abstract": "Legacy abstract.",
        "conclusions": "Legacy conclusions.",
        "generated_at": "2024-01-01T00:00:00",
        "status": "qualified",
        "partial_reason": "",
        "partial_reasons": [],
        "figureless_sections": [],
        "quality_disclosures": {
            "schema_version": 1,
            "status": "qualified",
            "rounds": [],
            "post_execution_reviews": [legacy_review],
            "annotation": {
                "confirmation": {"status": "not_applicable"},
                "validation": {"status": "not_run"},
                "cell_counts": {"known_clusters": 0, "unknown_clusters": 0},
            },
            "blocking_issues": [],
            "cautions": [],
        },
        "score_definitions": [],
        "appendix": {
            "project_name": "Legacy Project",
            "related_reports": {},
        },
        "sections": [
            {
                "id": "overview",
                "title": "Overview",
                "analysis_type": "general",
                "content": "Legacy overview section.",
                "figures": [
                    {
                        "id": "f1",
                        "name": "Reserved Figure",
                        "filename": "f1.png",
                        "png_path": "",
                        "caption": "",
                        "reservation_notice": {"summary": "axis labels small"},
                    }
                ],
                "tables": [],
            }
        ],
    }

    report_json_path = tmp_path / "report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f)
    (tmp_path / "figures").mkdir()

    html_path = generate_html_report(tmp_path)

    assert html_path.exists(), f"Expected {html_path} to exist"
    html_content = html_path.read_text(encoding="utf-8")
    assert "axis labels small" in html_content, "figure reservation notice was lost"
    assert "figure-reservation-notice" in html_content
    assert "Post-execution technical review" not in html_content
