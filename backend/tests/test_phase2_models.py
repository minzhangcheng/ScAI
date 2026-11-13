"""Phase 2 S1 model and projection contracts."""
from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from backend.models.plan_text import (
    derive_overview, plan_body, plan_text, structured_payload_as_text,
)
from backend.models.schemas import (
    AnalysisPlan, AnalysisState, BatchReview, CodeExecution, CohortDeclaration,
    CohortDeclarationDraft, DesignObservation, DispatchRecord, PendingBatchReview,
    PublicationTable, ResearchMandate, RoundLoopState, RoundStopRecommendation,
)
from backend.services.session_factory import new_session_state


def test_text_plan_body_is_canonical_and_empty_is_not_executable():
    plan = AnalysisPlan(
        phase="exploration", stage="stage1",
        body="# Plan\n\n## QC\nFilter low-quality cells.",
        steps=[],
    )
    assert plan_body(plan).startswith("# Plan")
    assert plan_text(plan, max_chars=12).endswith("…")
    assert derive_overview(plan.body) == "Plan"
    assert AnalysisPlan(phase="exploration", body="", steps=[]).body == ""


def test_tolerated_structured_payload_renders_once():
    rendered = structured_payload_as_text({
        "overview": "A plan",
        "steps": [{"id": 1, "title": "QC", "method": "scanpy.pp.filter"}],
        "key_decision_points": ["threshold"],
    })
    assert "## Overview" in rendered
    assert "Step 1: QC" in rendered
    assert "threshold" in rendered


def test_plan_versions_keep_full_bodies_in_persistence_but_not_api():
    state = new_session_state(user_id="u", name="n")
    plan = AnalysisPlan(
        phase="exploration", stage="stage1", body="# Full body\n" + "x" * 300,
        status="approved", approved_by="user",
    )
    state.current_plan = plan
    state.plan_versions = [plan]
    persisted = state.model_dump(mode="json")
    assert persisted["plan_versions"][0]["body"].startswith("# Full body")
    api = state.to_api_dict()
    assert api["plan_format"] == "text"
    assert api["plan_versions"][0]["body_length"] == len(plan.body)
    assert "body" not in api["plan_versions"][0]
    assert api["plan_read_only"] is False


def test_tampered_text_marker_over_structured_artifacts_is_read_only():
    state = AnalysisState(
        user_id="u", plan_format="text",
        current_plan=AnalysisPlan(
            phase="exploration", status="approved",
            steps=[],
        ),
    )
    # No body and an approved structured plan is actual structured evidence.
    assert state.public_loop_projection()["read_only"] is True


def test_round_loop_records_round_trip():
    state = new_session_state(user_id="u")
    state.round_loop = RoundLoopState(
        phase="executing",
        pending_execution_review=PendingBatchReview(
            batch_id="b", dispatch_id="d", round_number=1,
            budget_scope="r1:stage1", plan_id="p",
            mandate_snapshot=ResearchMandate(version=2),
        ),
        additional_execution_dispatches=[DispatchRecord(
            dispatch_id="d", round_number=1, budget_scope="r1:stage1",
            stage="stage1", plan_id="p", plan_version="p",
            mandate_snapshot=ResearchMandate(version=2),
        )],
    )
    loaded = AnalysisState.model_validate(state.model_dump(mode="json"))
    assert loaded.round_loop.phase == "executing"
    assert loaded.round_loop.additional_execution_dispatches[0].dispatch_id == "d"
    assert loaded.round_loop.pending_execution_review.review == {}


def test_round_stop_recommendation_and_batch_review_identity():
    review = BatchReview(
        id="review-a", review_attempt_id="b", dispatch_id="d",
        round_number=2, budget_scope="r2:full", plan_id="p",
        plan_version="p", actor="user", control_action="close_review",
        continuation="continue_workflow", accepted_design={"x": 1},
        mandate_snapshot=ResearchMandate(),
    )
    stop = RoundStopRecommendation(
        round_number=2, lineage_id="branch-a", review_id="r",
        dispatch_id="d", resume_stage="stage2",
    )
    assert review.accepted_design == {"x": 1}
    assert stop.action == "end_analysis"


def test_design_observation_list_does_not_collapse_objects():
    receipt = CodeExecution(
        code="x=1", design_observations=[
            DesignObservation(map_id="m1", object_name="a", measurable=True),
            DesignObservation(map_id="m1", object_name="b", measurable=False),
        ],
    )
    assert len(receipt.design_observations) == 2
    assert receipt.design_observations[1].measurable is False


def test_publication_table_bound_literal_is_supported():
    table = PublicationTable(
        name="t", description="d", csv_path="/tmp/x.csv",
        plan_binding_status="bound",
    )
    assert table.plan_binding_status == "bound"


def test_new_session_factory_explicitly_writes_text():
    state = new_session_state(user_id="u")
    assert state.plan_format == "text"
    assert state.round_loop.phase == "stopped"
    assert state.cohort_declarations == []
