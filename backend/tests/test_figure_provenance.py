"""Legacy figure provenance validation and fail-closed reasons.

Figure follow-up as a producer run kind was retired in 0.69.2, but supported
legacy sessions can still carry persisted follow-up scopes, figures and executor
checkpoints. The read-only scope getter and the provenance validators must keep
working for those old records, and a resumed figure-follow-up executor run must
be refused with an explicit error instead of running as an ordinary analysis.
"""

import pytest

from backend.models.schemas import (
    AnalysisState,
    CodeExecution,
    FigureReviewStatus,
    PublicationFigure,
)
from backend.services.figure_provenance import (
    SCOPE_KEY,
    get_figure_followup_scope,
    validate_publication_figure_provenance,
)


def test_scope_getter_reads_persisted_legacy_scope():
    scope = {
        "run_scope_id": "scope-1",
        "plan_id": "plan-1",
        "round_number": 1,
        "lineage_id": "main",
        "tasks": [],
    }
    state = AnalysisState(
        user_id="legacy-followup",
        sandbox_state={SCOPE_KEY: {"scope-1": scope}},
    )

    assert get_figure_followup_scope(state, "scope-1") == scope
    assert get_figure_followup_scope(state, "scope-1") is not scope
    assert get_figure_followup_scope(state, "unknown-scope") is None
    assert get_figure_followup_scope(state, None) is None


def test_scope_getter_tolerates_missing_state_container():
    state = AnalysisState(user_id="legacy-followup", sandbox_state=None)

    assert get_figure_followup_scope(state, "scope-1") is None


def test_followup_provenance_without_scope_fails_closed_with_reason():
    figure = PublicationFigure(
        name="legacy-followup-figure",
        description="Legacy figure-follow-up render",
        figure_type="other",
        png_path="legacy-followup.jpg",
        pdf_path="legacy-followup.pdf",
        review_status=FigureReviewStatus.APPROVED,
        plan_id="plan-1",
        plan_step_id=4,
        round_number=1,
        lineage_id="main",
        provenance_schema_version=2,
        producer_run_kind="figure_followup",
        producer_run_scope_id="missing-scope",
        figure_followup_task_id="task-1",
        plan_requirement_key="plan.4.1",
        source_execution_id="exec-1",
        source_execution_run_kind="ordinary",
        source_execution_validated=True,
        render_sha256="1" * 64,
        pdf_sha256="2" * 64,
    )
    receipt = CodeExecution(
        id="exec-1",
        code="compute_qc()",
        output="qc computed",
        round_number=1,
        plan_id="plan-1",
        plan_step_ids=[4],
        plan_binding_status="confirmed",
        evidence_schema_version=2,
        executor_run_kind="ordinary",
        execution_status="succeeded",
    )
    state = AnalysisState(
        id="legacy-followup-provenance",
        user_id="user",
        current_round=1,
        code_history=[receipt],
    )

    reason = validate_publication_figure_provenance(state, figure)

    assert isinstance(reason, str)
    assert "follow-up scope is missing from durable state" in reason


def _provenance_receipt(**overrides) -> CodeExecution:
    values = dict(
        id="exec-1",
        code="compute_qc()",
        output="qc computed",
        round_number=1,
        plan_id="r01-plan",
        plan_step_ids=[],
        plan_binding_status="bound",
        evidence_schema_version=2,
        executor_run_kind="ordinary",
        execution_status="succeeded",
    )
    values.update(overrides)
    return CodeExecution(**values)


def _provenance_figure(**overrides) -> PublicationFigure:
    values = dict(
        name="receipt-bound-figure",
        description="Receipt-bound result figure",
        figure_type="other",
        png_path="receipt-bound.jpg",
        pdf_path="receipt-bound.pdf",
        review_status=FigureReviewStatus.APPROVED,
        plan_id="r01-plan",
        plan_step_id=None,
        purpose="result",
        round_number=1,
        lineage_id="main",
        provenance_schema_version=3,
        producer_run_kind="ordinary",
        source_execution_id="exec-1",
        source_execution_run_kind="ordinary",
        source_execution_validated=True,
        render_sha256="1" * 64,
        pdf_sha256="2" * 64,
    )
    values.update(overrides)
    return PublicationFigure(**values)


def _provenance_state() -> AnalysisState:
    return AnalysisState(
        id="receipt-bound-provenance",
        user_id="user",
        current_round=1,
        code_history=[_provenance_receipt()],
    )


def test_v3_figure_passes_provenance_without_plan_step():
    reason = validate_publication_figure_provenance(
        _provenance_state(), _provenance_figure()
    )

    assert reason is None


def test_v3_figure_still_rejects_stale_receipt():
    state = AnalysisState(
        id="stale-receipt-provenance",
        user_id="user",
        current_round=1,
        code_history=[_provenance_receipt(round_number=2)],
    )

    reason = validate_publication_figure_provenance(state, _provenance_figure())

    assert isinstance(reason, str)
    assert "no longer current" in reason


def test_v2_figure_keeps_plan_step_rules():
    reason = validate_publication_figure_provenance(
        _provenance_state(),
        _provenance_figure(provenance_schema_version=2, plan_step_id=4),
    )

    assert isinstance(reason, str)
    assert "plan step is not linked" in reason


def test_legacy_v2_figure_still_validates():
    state = AnalysisState(
        id="legacy-v2-provenance",
        user_id="user",
        current_round=1,
        code_history=[_provenance_receipt(plan_step_ids=[2])],
    )
    figure = _provenance_figure(provenance_schema_version=2, plan_step_id=2)

    assert validate_publication_figure_provenance(state, figure) is None

    figure.plan_step_id = 3
    reason = validate_publication_figure_provenance(state, figure)

    assert isinstance(reason, str)
    assert "plan step" in reason.lower()


@pytest.mark.asyncio
async def test_figure_followup_resume_is_refused():
    from backend.agents.bioinformatics.executor_controller import (
        run_autonomous_analysis,
    )

    with pytest.raises(ValueError, match="retired in 0.69.2"):
        await run_autonomous_analysis(
            None,
            None,
            "resume legacy figure follow-up",
            run_kind="figure_followup",
            bindings=None,
        )
