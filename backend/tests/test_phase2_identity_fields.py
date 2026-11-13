"""Text-plan identity fields and the body-first executor instruction."""
from __future__ import annotations

from types import SimpleNamespace

from backend.agents.bioinformatics.shared import build_approved_plan_context
from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    AnalysisStep,
    CodeExecution,
    MethodDecision,
    PublicationFigure,
    PublicationTable,
    ResearchMandate,
    TaskStatus,
)


def _plan() -> AnalysisPlan:
    return AnalysisPlan(
        id="plan-v2",
        phase="innovation",
        stage="stage2",
        body="# Stage 2\n\nScore the response program and compare groups.",
        change_explanation="Added the response-program contrast.",
        approved_by="co_pi",
        cohort_declaration_id="cohort-1",
        steps=[],
        status="approved",
    )


def test_identity_fields_round_trip_on_receipts_steps_and_artifacts():
    execution = CodeExecution(
        id="e1", code="print(1)", plan_id="plan-v2", dispatch_id="dispatch-1",
        round_number=2, evidence_schema_version=2,
    )
    step = AnalysisStep(
        id="s1", step_number=1, step_type="execute_code",
        plan_id="plan-v2", dispatch_id="dispatch-1",
    )
    decision = MethodDecision(
        id="m1", claim_level="descriptive", method="score_genes",
        rationale="plan", execution_id="e1", dispatch_id="dispatch-1",
    )
    figure = PublicationFigure(
        id="f1", name="Figure", description="d", figure_type="umap",
        png_path="f.png", pdf_path="f.pdf", plan_id="plan-v2",
        dispatch_id="dispatch-1",
    )
    table = PublicationTable(
        id="t1", name="Table", description="d", csv_path="t.csv",
        plan_id="plan-v2", dispatch_id="dispatch-1",
        plan_binding_status="bound",
    )
    assert execution.dispatch_id == "dispatch-1"
    assert step.dispatch_id == "dispatch-1"
    assert decision.dispatch_id == "dispatch-1"
    assert figure.dispatch_id == "dispatch-1"
    assert table.dispatch_id == "dispatch-1"
    assert table.plan_binding_status == "bound"


def test_api_projection_carries_artifact_dispatch_and_bounded_versions(monkeypatch):
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=1,
        current_plan=_plan(),
        research_mandate=ResearchMandate(),
    )
    state.plan_versions = [_plan()]
    state.publication_figures = [PublicationFigure(
        id="f1", name="Figure", description="d", figure_type="umap",
        png_path="f.png", pdf_path="f.pdf", plan_id="plan-v2",
        dispatch_id="dispatch-1",
    )]
    state.publication_tables = [PublicationTable(
        id="t1", name="Table", description="d", csv_path="t.csv",
        plan_id="plan-v2", dispatch_id="dispatch-1",
        plan_binding_status="bound",
    )]
    monkeypatch.setattr(
        "backend.services.report.artifacts.gallery_artifacts",
        lambda figures: figures,
    )
    monkeypatch.setattr(
        "backend.services.report.artifacts.archival_render_available",
        lambda figure: True,
    )
    payload = state.to_api_dict(include_messages=False)
    assert payload["plan_format"] == "text"
    assert payload["plan_versions"][0]["body_length"] > 0
    assert "body" not in payload["plan_versions"][0]
    assert payload["publication_figures"][0]["dispatch_id"] == "dispatch-1"
    assert payload["publication_tables"][0]["dispatch_id"] == "dispatch-1"
    assert payload["current_plan"]["body"].startswith("# Stage 2")


def test_body_first_executor_context_never_uses_legacy_steps():
    plan = _plan()
    context = build_approved_plan_context(plan)
    assert "Score the response program" in context
    assert "No executable steps" not in context
    assert "APPROVED ANALYSIS PLAN" in context

    revised = build_approved_plan_context(
        plan, resumed_from_plan_id="plan-v1",
    )
    assert "APPROVED PLAN REVISION" in revised
    assert "Added the response-program contrast." in revised


def test_text_batch_instruction_has_no_legacy_task_pipeline(monkeypatch):
    from backend.workflow.agent_nodes import bioinformatics_node

    monkeypatch.setattr(
        bioinformatics_node, "build_phase_instruction",
        lambda **kwargs: "PHASE", raising=False,
    )
    monkeypatch.setattr(
        bioinformatics_node, "sequencing_design_instruction",
        lambda state: "DESIGN", raising=False,
    )
    _text_batch_instruction = bioinformatics_node._text_batch_instruction

    state = AnalysisState(
        user_id="u", plan_format="text", current_round=2,
        current_plan=_plan(),
        initial_instruction="Study the response.",
        analysis_phase="innovation",
        research_mandate=ResearchMandate(),
    )
    instruction = _text_batch_instruction(
        SimpleNamespace(), {}, state, state.current_plan, "stage2",
    )
    assert "Score the response program" in instruction
    assert "separate task list" in instruction
    assert "plan_agent_tasks" not in instruction
    assert "Step 1" not in instruction


def test_workflow_state_has_no_dispatch_id_channel():
    from backend.workflow.state import WorkflowState

    assert "dispatch_id" not in WorkflowState.__annotations__
