"""Confirmed annotations from every AnnData partition stay available."""
from types import SimpleNamespace

import pytest

from backend.agents.pi.annotation import AnnotationMixin as PIAnnotationMixin
from backend.models.schemas import (
    AnalysisState,
    AnnotationConfirmationState,
    ClusterAnnotation,
    RoundResult,
)
from backend.services.annotation_history import annotation_states, prepare_annotation_partition
from backend.services.interaction_record_capture import build_annotation_record
from backend.services.report.figures import FiguresMixin
from backend.services.report.interaction_records import render_annotation_record_html
from backend.services.report.quality import build_quality_disclosures


def _ann(digest, label, cluster_id="0"):
    return AnnotationConfirmationState(
        confirmed=True,
        annotation_source={"partition_digest": digest, "adata_var": label},
        cluster_annotations=[
            ClusterAnnotation(
                cluster_id=cluster_id,
                cell_type=f"Type-{label}",
                key_markers=["M1"],
                confidence="high",
                n_cells=12,
                n_cells_known=True,
                n_cells_source="test",
            )
        ],
    )


def _two_partitions():
    first = _ann("a", "ctrl")
    second = _ann("b", "ko")
    return AnalysisState(
        user_id="u",
        annotation_history=[first],
        annotation_state=second,
    )


def test_legacy_annotation_state_without_history_loads():
    state = AnalysisState.model_validate({
        "user_id": "u",
        "annotation_state": _ann("a", "ctrl").model_dump(mode="json"),
    })

    assert state.annotation_history == []
    assert annotation_states(state) == [state.annotation_state]


def test_labeled_partitions_filters_skips_and_falls_back_to_index_labels():
    from backend.services.annotation_history import labeled_partitions

    empty = AnnotationConfirmationState(confirmed=True)
    labelled = _ann("a", "ctrl")
    unconfirmed = AnnotationConfirmationState(
        confirmed=False,
        annotation_source={"partition_digest": "b", "adata_var": "ko"},
        cluster_annotations=[ClusterAnnotation(cluster_id="1", cell_type="Type-ko",
                                               key_markers=[], confidence="high")],
    )
    unlabeled_active = AnnotationConfirmationState(
        confirmed=True,
        cluster_annotations=[ClusterAnnotation(cluster_id="2", cell_type="Type-x",
                                               key_markers=[], confidence="high")],
    )
    state = AnalysisState(
        user_id="u",
        annotation_history=[empty, labelled, unconfirmed],
        annotation_state=unlabeled_active,
    )

    entries = labeled_partitions(state)

    assert [(label, ann) for label, ann in entries] == [
        ("ctrl", labelled), ("ko", unconfirmed), ("partition 3", unlabeled_active),
    ]
    confirmed_entries = labeled_partitions(state, confirmed_only=True)
    assert [(label, ann) for label, ann in confirmed_entries] == [
        ("ctrl", labelled), ("partition 2", unlabeled_active),
    ]
    assert len(confirmed_entries) > 1
    assert labeled_partitions(AnalysisState(user_id="u")) == []


def test_build_annotation_record_falls_back_to_unconfirmed_active_partition():
    from backend.services.annotation_history import labeled_partitions

    active = _ann("a", "ctrl")
    active.confirmed = False
    state = AnalysisState(user_id="u", annotation_state=active)

    assert labeled_partitions(state, confirmed_only=True) == []
    record = build_annotation_record(state, auto_confirmed=False)
    assert [cluster.cluster_id for cluster in record.clusters] == ["0"]


def test_annotation_record_counts_confirmed_partition_without_clusters():
    """A confirmed partition with no cluster rows still changes the labels."""
    with_clusters = _ann("a", "ctrl")
    without_clusters = AnnotationConfirmationState(
        confirmed=True,
        annotation_source={"partition_digest": "b", "adata_var": "ko"},
    )
    state = AnalysisState(
        user_id="u",
        annotation_history=[with_clusters],
        annotation_state=without_clusters,
    )

    record = build_annotation_record(state, auto_confirmed=False)

    assert [cluster.cluster_id for cluster in record.clusters] == ["0"]
    assert [cluster.partition for cluster in record.clusters] == ["ctrl"]


def test_prepare_annotation_partition_archives_previous_confirmation():
    first = _ann("a", "ctrl")
    second = _ann("b", "ko")
    state = AnalysisState(user_id="u", annotation_state=first)

    assert prepare_annotation_partition(state, {"partition_digest": "a"}) is first
    assert prepare_annotation_partition(state, {"partition_digest": "b"}) is None
    assert state.annotation_state is None
    assert state.annotation_history == [first]

    state.annotation_state = second
    assert prepare_annotation_partition(state, {"partition_digest": "a"}) is first
    assert state.annotation_state is second


@pytest.mark.asyncio
async def test_begin_annotation_opens_new_gate_for_a_new_partition():
    from backend.workflow.annotation import AnnotationMixin

    class StopAtNewGate(Exception):
        pass

    host = AnnotationMixin()
    host.session_id = "source-test"
    host._current_analysis_state = AnalysisState(
        user_id="u", annotation_state=_ann("a", "ctrl"),
    )

    def stop_at_new_gate(**kwargs):
        raise StopAtNewGate

    host.literature_agent = SimpleNamespace(effective_mode=stop_at_new_gate)
    with pytest.raises(StopAtNewGate):
        await host._annotate_clusters_callback(
            {"0": ["GeneA"]}, "Tissue", "human",
            annotation_source={"partition_digest": "b"},
        )
    state = host._current_analysis_state
    assert state.annotation_state is None
    assert len(state.annotation_history) == 1

    cached = await host._annotate_clusters_callback(
        {"0": ["GeneA"]}, "Tissue", "human",
        annotation_source={"partition_digest": "a"},
    )
    assert cached["already_confirmed"] is True
    assert cached["annotations"]["0"]["cell_type"] == "Type-ctrl"


def test_figure_extraction_keeps_same_cluster_id_from_both_partitions():
    figures = FiguresMixin()
    figures.cluster_annotations = {}

    figures._extract_cluster_annotations_from_state(_two_partitions())

    assert set(figures.cluster_annotations) == {"ctrl:0", "ko:0"}
    assert figures.cluster_annotations["ctrl:0"]["cell_type"] == "Type-ctrl"
    assert figures.cluster_annotations["ko:0"]["cell_type"] == "Type-ko"


def test_annotation_record_and_quality_cover_every_confirmed_partition():
    state = _two_partitions()

    record = build_annotation_record(state, auto_confirmed=False)
    assert [cluster.partition for cluster in record.clusters] == ["ctrl", "ko"]
    html = render_annotation_record_html(record)
    assert "ctrl" in html and "ko" in html
    assert "Type-ctrl" in html and "Type-ko" in html

    quality = build_quality_disclosures(state)["annotation"]
    assert [entry["final_cell_type"]
            for entry in quality["cell_counts"]["clusters"]] == ["Type-ctrl", "Type-ko"]
    assert quality["cell_counts"]["known_clusters"] == 2
    assert quality["cell_counts"]["known_cell_total"] == 24


def test_pi_annotation_summary_includes_all_partitions():
    text = PIAnnotationMixin()._format_cluster_annotation_summary(_two_partitions())

    assert "ctrl" in text and "ko" in text
    assert "Type-ctrl" in text and "Type-ko" in text


@pytest.mark.asyncio
async def test_stage_review_context_includes_both_annotation_partitions(tmp_path, monkeypatch):
    from backend.services.report import stage_reviews
    from backend.tests.test_round_report_chapters import _chapter, _state
    from backend.tests.test_stage_review_reports import _pi

    monkeypatch.setattr("backend.config.get_session_workspace", lambda _: tmp_path)
    state = _state(tmp_path)
    state.annotation_history = [_ann("a", "ctrl")]
    state.annotation_state = _ann("b", "ko")
    result = RoundResult(round_number=1, report_chapter=_chapter(state))
    pi = _pi(["baseline"])

    await stage_reviews.build_stage_review(state, pi, "stage2", round_result=result)

    context = pi.generate_stage_review_chapter.call_args.args[3]
    assert [
        item["annotation_source"]["partition_digest"]
        for item in context["annotation_confirmation"]
    ] == ["a", "b"]


@pytest.mark.asyncio
async def test_stage1_review_does_not_serialize_annotation_confirmations(tmp_path, monkeypatch):
    from backend.services.report import stage_reviews
    from backend.tests.test_round_report_chapters import _chapter, _state
    from backend.tests.test_stage_review_reports import _pi

    monkeypatch.setattr("backend.config.get_session_workspace", lambda _: tmp_path)
    state = _state(tmp_path)
    state.annotation_state = _ann("b", "ko")

    def fail_on_stage1(_state):
        raise AssertionError("stage1 review must not read annotation confirmations")

    monkeypatch.setattr(stage_reviews, "annotation_states", fail_on_stage1)
    result = RoundResult(round_number=1, report_chapter=_chapter(state))
    pi = _pi(["baseline"])

    await stage_reviews.build_stage_review(state, pi, "stage1", round_result=result)

    context = pi.generate_stage_review_chapter.call_args.args[3]
    assert context["annotation_confirmation"] is None
