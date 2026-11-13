"""Report/export readers tolerate text plans and unified batch reviews."""
from __future__ import annotations

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    BatchReview,
    ResearchMandate,
)
from backend.services.report.input_identity import report_input_fingerprint
from backend.services.report.quality import build_quality_disclosures
from backend.services.report.round_chapters import (
    _chapter_analysis_context,
    _chapter_plan_context,
    chapter_prompt,
)


def _review(
    review_id: str,
    action: str,
    *,
    origin: str = "co_pi",
    review_status: str = "completed",
    round_number: int = 1,
) -> BatchReview:
    return BatchReview(
        id=review_id,
        review_attempt_id=f"attempt-{review_id}",
        dispatch_id=f"dispatch-{review_id}",
        round_number=round_number,
        budget_scope=f"r{round_number}:stage1",
        plan_id="plan-1",
        plan_version="plan-1",
        actor="co_pi",
        control_action=action,
        reasoning=f"{action} reasoning",
        requested_changes="change it" if action == "request_changes" else None,
        continuation="continue_workflow" if action == "close_review" else None,
        mandate_snapshot=ResearchMandate(),
        mandate_version=1,
        review_status=review_status,
        review_available=origin != "runtime_unavailable",
        origin=origin,
    )


def _state() -> AnalysisState:
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=1,
        research_mandate=ResearchMandate(),
    )
    state.current_plan = AnalysisPlan(
        id="plan-1", phase="exploration", stage="full",
        body="# Text plan\n\nQC and cluster.", status="approved",
        change_explanation="Added annotation.", approved_by="user",
        cohort_declaration_id="cohort-1",
    )
    return state


def test_round_chapter_renders_text_body_and_legacy_steps():
    text = _chapter_plan_context(_state().current_plan)
    assert text["body"].startswith("# Text plan")
    assert text["plan_format"] == "text"
    assert text["change_explanation"] == "Added annotation."
    assert text["steps"] == []

    from backend.models.schemas import PlanStep

    legacy = AnalysisPlan(
        id="old", phase="innovation", stage="full",
        steps=[PlanStep(id=1, title="Legacy", method="scanpy")],
        status="approved",
    )
    payload = _chapter_plan_context(legacy)
    assert payload["plan_format"] == "structured"
    assert payload["steps"][0]["title"] == "Legacy"


def test_chapter_context_includes_per_round_batches_and_prompt_forbids_fake_work():
    state = _state()
    context = _chapter_analysis_context(state, [])
    assert "batches" in context
    prompt = chapter_prompt([], state=state)
    assert "Batches lists the round's execution dispatches" in prompt
    assert "not evidence of completion" in prompt


def test_quality_disclosures_use_unified_review_actions():
    state = _state()
    request = _review("review-request", "request_changes")
    close = _review("review-close", "close_review")
    runtime = _review(
        "review-runtime", "review_failed",
        origin="runtime_unavailable", review_status="technical_failure",
    )
    state.batch_reviews = [request, close, runtime]
    quality = build_quality_disclosures(state)
    disclosures = {
        item["id"]: item["disclosure"]
        for item in quality["post_execution_reviews"]
    }
    assert disclosures["review-close"] == "pi_closed"
    assert disclosures["review-request"] == "superseded"
    assert disclosures["review-runtime"] == "unavailable_runtime"
    assert any("superseded" in item for item in quality["cautions"])
    assert any("runtime-less import" in item for item in quality["cautions"])
    # The retired automatic-review wording is not reused for text reviews.
    assert not any("supplementary" in item.casefold() for item in quality["cautions"])


def test_integrated_report_fingerprint_changes_with_review_content():
    state = _state()
    first = report_input_fingerprint(state, "main")
    state.batch_reviews = [_review("review-1", "close_review")]
    second = report_input_fingerprint(state, "main")
    assert first != second
    state.batch_reviews[0].reasoning = "changed reasoning"
    third = report_input_fingerprint(state, "main")
    assert third != second
    state.gate_decision_records = []
    # Unchanged inputs remain stable across calls.
    assert third == report_input_fingerprint(state, "main")
