"""Gate-decision report builders, legacy row fallbacks, and all consumer paths."""
from types import SimpleNamespace

from backend.models.schemas import (
    AnalysisState,
    AnnotationClusterEntry,
    AnnotationConfirmationState,
    AnnotationRecord,
    ClusterAnnotation,
    DirectionSelectionRecord,
    SelectionEntry,
)
from backend.services.gate_decisions import (
    begin_gate_context,
    gate_decision_id,
    record_gate_decision,
)
from backend.services.report import regenerator
from backend.services.report.interaction_records import (
    build_annotation_decision_history,
    build_direction_selection_history,
    build_gate_decision_history,
    render_annotation_decision_history_html,
    render_annotation_record_html,
    render_direction_selection_history_html,
    render_gate_decision_history_html,
)
from backend.services.report.sections import SectionsMixin


def _state():
    state = AnalysisState(user_id="owner", current_round=2)
    state.annotation_state = AnnotationConfirmationState(
        cluster_annotations=[
            ClusterAnnotation(
                cluster_id="0", cell_type="T cell", confidence="high",
                user_confirmed=True,
            ),
            ClusterAnnotation(cluster_id="1", cell_type="B cell", confidence="low"),
        ],
    )
    user = record_gate_decision(
        state, gate="annotation", actor="user",
        action={"overrides": ["0"]}, decision_id="ann-user",
    )
    state.annotation_record = AnnotationRecord(
        clusters=[
            AnnotationClusterEntry(
                cluster_id="0", original_cell_type="T cell",
                final_cell_type="T cell", user_override=True,
            ),
            AnnotationClusterEntry(
                cluster_id="1", original_cell_type="B cell",
                final_cell_type="B cell",
            ),
        ],
        auto_confirmed=False,
        decision_id=user.id,
    )
    direction_user = record_gate_decision(
        state, gate="direction", actor="user",
        action={"selections": [{"direction": "A", "notes": ""}]},
        round_number=1, stage="exploration", decision_id="dir-user",
    )
    co_pi = record_gate_decision(
        state, gate="direction", actor="co_pi", delegated_by="user",
        action={"pi_selected": [{"direction": "B", "notes": ""}]},
        round_number=3, stage="exploration", decision_id="dir-co-pi",
    )
    timeout = record_gate_decision(
        state, gate="round_acceptance", actor="timer",
        action={"action": "continue"}, round_number=2, stage="innovation",
        decision_id="round-timer",
    )
    state.direction_selection_records = [
        DirectionSelectionRecord(
            round_number=1, phase="exploration", event_type="select",
            selections=[SelectionEntry(direction="A")],
            decision_id=direction_user.id,
        ),
        DirectionSelectionRecord(
            round_number=3, phase="exploration", event_type="pi_decide",
            pi_selected=[{"direction": "B", "notes": ""}],
            decision_id=co_pi.id,
        ),
    ]
    assert timeout.id
    return state


def test_shared_builders_include_decided_by_and_summaries():
    state = _state()
    annotation_rows = build_annotation_decision_history(state)
    assert annotation_rows[0]["decided_by"] == "User"
    assert "Decided by" in render_annotation_decision_history_html(annotation_rows)

    direction_rows = build_direction_selection_history(state)
    assert [row["decided_by"] for row in direction_rows] == [
        "User", "co-PI (delegated by user)",
    ]
    assert "Decided by" in render_direction_selection_history_html(direction_rows)

    gate_rows = build_gate_decision_history(state)
    assert [row["gate"] for row in gate_rows] == [
        "Annotation", "Direction selection", "Direction selection",
        "Round acceptance",
    ]
    assert gate_rows[1]["action"] == "Selected: A"
    assert "Gate Decisions" in render_gate_decision_history_html(gate_rows)
    assert "Decided by" in render_annotation_record_html(
        state.annotation_record, decided_by="User",
    )


def test_decided_by_labels_cover_all_actors():
    state = AnalysisState(user_id="owner")
    record_gate_decision(
        state, gate="annotation", actor="timer",
        action={"accepted": "pi_labels"},
    )
    record_gate_decision(
        state, gate="direction", actor="co_pi",
        action={"pi_selected": []},
    )
    record_gate_decision(
        state, gate="integration", actor="co_pi", delegated_by="timer",
        action={"pi_selected": []},
    )
    labels = [row["decided_by"] for row in build_gate_decision_history(state)]
    assert labels == ["Timer", "co-PI", "co-PI (on timeout)"]


def test_gate_action_summaries_cover_stop_supplement_and_failed_apply():
    state = AnalysisState(user_id="owner")
    for gate, action in [
        ("annotation", {"reason": "stop_and_summarize"}),
        ("direction", {"action": "stop"}),
        ("integration", {"action": "stop"}),
        ("round_acceptance", {"action": "continue", "has_input": False}),
        ("round_acceptance", {"action": "supplementary"}),
        ("plan_review", {"action": "approve", "applied": False}),
        ("plan_review", {"action": "skip", "reason": "stop_and_summarize"}),
        ("integration", {"action": "finalize"}),
    ]:
        record_gate_decision(
            state, gate=gate, actor="user", action=action,
        )
    rows = build_gate_decision_history(state)
    assert [row["action"] for row in rows] == [
        "Stop & Summarize",
        "Stop & Summarize",
        "Stop & Summarize",
        "Continue",
        "Supplementary analysis",
        "Approve (not applied)",
        "Stop & Summarize",
        "Finalize",
    ]


def test_legacy_report_rows_infer_attribution():
    old_rows = [
        {"selection_event": "Round 1", "decision_mode": "PI-selected",
         "direction": "A", "notes": ""},
        {"selection_event": "Round 2", "decision_mode": "User-selected",
         "direction": "B", "notes": ""},
        {"selection_event": "Current selection", "decision_mode": "Legacy state",
         "direction": "C", "notes": ""},
    ]
    html = render_direction_selection_history_html(old_rows)
    assert "co-PI" in html
    assert html.count(">User<") == 2

    report = {
        "title": "Legacy",
        "appendix": {
            "project_name": "Legacy",
            "user_interactions": {"direction_selection": old_rows},
        },
    }
    rebuilt = regenerator._build_appendix_from_report(report, "en")
    assert "co-PI" in rebuilt
    assert rebuilt.count(">User<") == 2


def test_old_report_annotation_rows_keep_cells_and_show_unknown():
    rows = [{
        "cluster_id": "0", "cell_type": "T cell", "user_override": "",
        "confirmed": True, "confidence": "high",
    }]
    html = render_annotation_decision_history_html(rows)
    assert "Cluster" in html and "T cell" in html and "✓" in html
    assert "Decided by" in html
    assert "<td>-</td>" in html

    report = {
        "appendix": {"user_interactions": {"cluster_annotations": rows}},
    }
    rebuilt = regenerator._build_appendix_from_report(report, "en")
    assert "T cell" in rebuilt and "Decided by" in rebuilt
    assert "<td>-</td>" in rebuilt


def test_regenerator_renders_gate_table_and_record_file_has_label(tmp_path):
    state = _state()
    report = {
        "appendix": {
            "user_interactions": {
                "gate_decisions": build_gate_decision_history(state),
            },
        },
    }
    rebuilt = regenerator._build_appendix_from_report(report, "en")
    assert "Gate Decisions" in rebuilt
    assert "Selected: A" in rebuilt

    from backend.services.report.interaction_records import (
        write_interaction_record_files,
    )

    write_interaction_record_files(state, reports_dir=tmp_path)
    annotation_record = (tmp_path / "annotation_record.html").read_text(
        encoding="utf-8",
    )
    assert "Decided by User" in annotation_record


def test_supervisor_appendix_renders_shared_interaction_markup():
    from backend.agents.supervisor.report_html import ReportHtmlMixin

    state = _state()
    report = {
        "appendix": {
            "user_interactions": {
                "cluster_annotations": build_annotation_decision_history(state),
                "direction_selection": build_direction_selection_history(state),
                "gate_decisions": build_gate_decision_history(state),
            },
            "related_reports": {},
        },
    }
    html = ReportHtmlMixin._build_appendix_html_section(
        SimpleNamespace(session_id=None), report,
    )
    assert "Cell Annotation Decisions" in html
    assert "Gate Decisions" in html
    assert "co-PI (delegated by user)" in html


def test_generator_facade_exposes_staged_interaction_builders():
    from backend.services.report import generator

    assert generator.build_annotation_decision_history is build_annotation_decision_history
    assert generator.build_gate_decision_history is build_gate_decision_history


def test_live_sections_appendix_renders_gate_table():
    state = _state()

    class _Sections(SectionsMixin):
        def _build_reproducibility_section_html(self, state):
            return ""

    html = _Sections()._build_appendix_html(
        state, {"generated_at": "now"}, "en",
    )
    assert "Gate Decisions" in html
    assert "Decided by" in html
    assert "Round acceptance" in html
