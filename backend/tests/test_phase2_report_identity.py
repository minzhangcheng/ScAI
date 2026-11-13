"""Detailed-report input identity: material inputs change, generated state does not."""
from __future__ import annotations

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    BatchReview,
    PublicationFigure,
    ResearchMandate,
    RoundResult,
)
from backend.services.report.input_identity import report_input_fingerprint


def _state() -> AnalysisState:
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=1,
        research_mandate=ResearchMandate(),
    )
    state.current_plan = AnalysisPlan(
        id="p1", phase="exploration", stage="full",
        body="# Plan", status="approved",
    )
    state.round_results = [RoundResult(
        round_number=1, lineage_id="main", pi_summary="settled",
        bioinformatics_findings=["finding A"],
    )]
    return state


def _review() -> BatchReview:
    return BatchReview(
        id="review-1", review_attempt_id="attempt-1", dispatch_id="d1",
        round_number=1, budget_scope="r1:full", plan_id="p1",
        plan_version="p1", actor="co_pi", control_action="close_review",
        reasoning="closed", mandate_snapshot=ResearchMandate(),
        mandate_version=1,
    )


def test_review_plan_artifact_and_decision_content_change_the_fingerprint():
    state = _state()
    base = report_input_fingerprint(state, "main")

    state.batch_reviews = [_review()]
    with_review = report_input_fingerprint(state, "main")
    assert with_review != base

    state.current_plan.body = "# Plan\n\nChanged."
    with_plan = report_input_fingerprint(state, "main")
    assert with_plan != with_review

    state.publication_figures = [PublicationFigure(
        id="f1", name="F", description="d", figure_type="umap",
        png_path="f.png", pdf_path="f.pdf", render_sha256="abc",
    )]
    with_artifact = report_input_fingerprint(state, "main")
    assert with_artifact != with_plan

    from backend.models.schemas import GateDecisionRecord

    state.gate_decision_records = [GateDecisionRecord(
        id="decision-1", gate="plan_review", round_number=1,
        actor="user", action={"action": "approve"},
    )]
    with_decision = report_input_fingerprint(state, "main")
    assert with_decision != with_artifact


def test_saved_round_chapter_and_receipt_log_are_material_inputs():
    from backend.models.schemas import AnalysisStep
    from backend.models.schema_parts.round_report import RoundReportChapter

    state = _state()
    state.round_results[0].report_chapter = RoundReportChapter(title="one")
    chapter_one = report_input_fingerprint(state, "main")
    state.round_results[0].report_chapter = RoundReportChapter(title="two")
    assert report_input_fingerprint(state, "main") != chapter_one

    # Segment ownership is this generator's output, not an input.
    before_segment = report_input_fingerprint(state, "main")
    state.round_results[0].report_segment_id = "segment-1"
    state.round_results[0].report_supplement_ids = ["supp-1"]
    assert report_input_fingerprint(state, "main") == before_segment

    state.analysis_log = [AnalysisStep(
        step_number=1, step_type="execute_code", code="print(1)",
        execution_id="e1",
    )]
    log_one = report_input_fingerprint(state, "main")
    state.analysis_log[0].code = "print(2)"
    assert report_input_fingerprint(state, "main") != log_one


def test_inherited_decisions_without_dispatch_are_round_scoped():
    from backend.models.schemas import GateDecisionRecord

    state = _state()
    state.restore_branch_id = "child"
    state.restore_source_lineage_id = "main"
    state.round_results = [
        RoundResult(
            round_number=1, lineage_id="child",
            inherited_from_lineage_id="main",
        ),
    ]
    base = report_input_fingerprint(state, "child")
    state.gate_decision_records = [GateDecisionRecord(
        id="unrelated", gate="plan_review", round_number=9,
        actor="user", action={"action": "approve"},
    )]
    assert report_input_fingerprint(state, "child") == base
    state.gate_decision_records.append(GateDecisionRecord(
        id="inherited", gate="plan_review", round_number=1,
        actor="user", action={"action": "approve"},
    ))
    assert report_input_fingerprint(state, "child") != base


def test_unchanged_inputs_and_unrelated_state_versions_are_stable():
    state = _state()
    first = report_input_fingerprint(state, "main")
    state.state_version = 999
    assert report_input_fingerprint(state, "main") == first


def test_lineage_filtered_review_does_not_change_main_fingerprint():
    state = _state()
    base = report_input_fingerprint(state, "main")
    review = _review()
    review.lineage_id = "branch-a"
    state.batch_reviews = [review]
    assert report_input_fingerprint(state, "main") == base
    assert report_input_fingerprint(state, "branch-a") != base


import pytest


@pytest.mark.asyncio
async def test_staged_report_reuses_unchanged_checkpoint_invalidates_changed_inputs_and_keeps_publication(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock
    from backend import config
    from backend.services.report import generator as report_module
    from backend.services.report.generator import DetailedReportGenerator
    from backend.services.report.output_generation import ReportGenerationTransaction
    from backend.tests.test_report_generation_transaction import _fill_generation, _published_snapshot
    from backend.utils.checkpoint import CheckpointManager

    output = tmp_path / "published"
    old = ReportGenerationTransaction(output)
    old.commit_report(_fill_generation(old, "previous"))
    published = _published_snapshot(output)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    states = tmp_path / "states"
    states.mkdir()
    monkeypatch.setattr(config, "get_session_states", lambda _: states)
    monkeypatch.setattr(report_module, "get_session_states", lambda _: states)
    state = _state()
    generator = DetailedReportGenerator(None, "pi", "bio", str(output), workspace_dir=str(workspace))
    review = AsyncMock(return_value={"methodology_overview": "retained evidence"})
    monkeypatch.setattr(generator, "_pi_review_analysis", review)
    monkeypatch.setattr(generator, "_plan_report_from_analysis", AsyncMock(side_effect=RuntimeError("model interrupted")))
    checkpoint = CheckpointManager(state.id, str(states), prefix="report")

    async def interrupted():
        with pytest.raises(RuntimeError, match="model interrupted"):
            await generator.generate_report(state)
        assert _published_snapshot(output) == published
        saved = await checkpoint.load()
        assert saved["last_step"] == 4
        return saved["input_fingerprint"]

    first = await interrupted()
    assert review.await_count == 1
    assert await interrupted() == first
    assert review.await_count == 1
    state.current_plan.body += "\nChanged batch plan."
    changed = await interrupted()
    assert changed != first
    assert review.await_count == 2
    assert await interrupted() == changed
    assert review.await_count == 2
    state.initial_instruction = "Changed scientific objective"
    assert await interrupted() != changed
    assert review.await_count == 3
