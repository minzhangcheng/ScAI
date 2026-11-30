"""Mixed branch archives retain only inherited or current working memory."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from backend.models.schemas import AnalysisState
from backend.models.schema_parts.analysis import AnalysisStep, CodeExecution, MethodDecision, ScoreDefinition
from backend.models.schema_parts.enums import FigureReviewStatus
from backend.models.schema_parts.outputs import PublicationFigure, RoundResult
from backend.models.schema_parts.round_loop import BatchReview
from backend.models.schema_parts.working_memory import (
    AnalysisJournal, HandoffItem, HandoffRecord, KernelWriteEvent, ObjectLineage,
)
from backend.services.lineage_visibility import record_visible_for_state
from backend.services.working_memory.context import (
    render_findings_lines, render_handoff_lines, render_lineage_lines,
)
from backend.services.working_memory.handoff import maybe_record_handoff
from backend.services.working_memory.recall import recall_text


def _state() -> AnalysisState:
    state = AnalysisState(user_id="u", plan_format="text")
    state.restore_branch_id = "child"
    state.restore_source_lineage_id = "main"
    state.code_history = [
        CodeExecution(id="e-parent", code="parent_code", output="parent_output", round_number=1, lineage_id="main"),
        CodeExecution(id="e-sibling", code="sib_secret_code", output="sib_secret_output", round_number=2, lineage_id="sibling"),
    ]
    state.method_decisions = [
        MethodDecision(id="m-sib", method="sib_secret_method", rationale="r", claim_level="descriptive",
                       execution_id="e-sibling"),
    ]
    state.score_definitions = [ScoreDefinition(
        id="score-sib", score_name="sib_secret_score", description="d", method="m",
        execution_id="e-sibling", lineage_id="sibling",
    )]
    state.analysis_log = [
        AnalysisStep(step_number=i, step_type="execute_code", id="step-"+rid,
                     execution_id=rid, code_description=description)
        for i, (rid, description) in enumerate([
            ("e-parent", "parent_step"), ("e-sibling", "sib_secret_step"),
        ])
    ]
    state.publication_figures = [
        PublicationFigure(id="f-sib", name="sib_secret_figure", description="d",
                          figure_type="umap", png_path="", pdf_path="",
                          lineage_id="sibling",
                          review_status=FigureReviewStatus.APPROVED),
    ]
    state.round_results = [
        RoundResult(round_number=1, lineage_id="child",
                    inherited_from_lineage_id="main",
                    bioinformatics_finding_records=[{"id": "fd-parent", "text": "parent_secret_finding"}]),
        RoundResult(round_number=2, lineage_id="sibling",
                    bioinformatics_finding_records=[{"id": "fd-sib", "text": "sib_secret_finding"}]),
    ]
    state.analysis_journal = AnalysisJournal(
        objects={"adata": ObjectLineage(events=[
            KernelWriteEvent(execution_id="e-parent", object_name="adata", changes=["parent_event"],
                             targets=["adata.obs"], round_number=1),
            KernelWriteEvent(execution_id="e-sibling", object_name="adata", changes=["sib_secret_event"],
                             targets=["adata.obs"], round_number=2),
        ])},
        handoffs=[
            HandoffRecord(id="h-sib", run_key="r", round_number=2,
                          items=[HandoffItem(kind="done", text="sib_secret_handoff",
                                             execution_ids=["e-sibling"])]),
        ],
        rejected_attempts=[{
            "review_id": "rv-sib", "dispatch_id": "d-sib", "round_number": 2,
            "requested_change": "sib_secret_rejected",
        }],
    )
    state.batch_reviews = [BatchReview(
        id="rv-sib", review_attempt_id="a", dispatch_id="d-sib", round_number=2,
        budget_scope="r2", plan_id="p", plan_version="v", actor="co_pi",
        control_action="close_review", lineage_id="sibling",
    )]
    return state


@pytest.mark.parametrize(("kind", "identifier"), [
    ("receipt", "e-sibling"), ("method_decision", "m-sib"), ("finding", "fd-sib"),
    ("score", "score-sib"), ("figure", "f-sib"), ("journal", "rv-sib"),
    ("journal", "e-sibling"), ("journal", "h-sib"),
])
def test_recall_hides_known_sibling(kind, identifier):
    state = _state()
    assert record_visible_for_state(state.code_history[0], state)
    assert not record_visible_for_state(state.code_history[1], state)
    for lookup in ({"identifier": identifier}, {"query": "sib_secret"}):
        assert "no " + kind + " record matched" in recall_text(state, kind=kind, **lookup)


def test_context_filters_before_latest_write_and_handoff_caps():
    state = _state()
    state.analysis_journal.handoffs.insert(0, HandoffRecord(
        id="h-parent", run_key="parent", items=[HandoffItem(
            kind="done", text="parent_handoff", execution_ids=["e-parent"],
        )],
    ))
    text = "\n".join(render_findings_lines(state) + render_handoff_lines(state) + render_lineage_lines(state))
    assert "parent_secret_finding" in text and "parent_event" in text and "parent_handoff" in text
    assert "sib_secret" not in text and "e-sibling" not in text and "h-sib" not in text


def test_filter_precedes_receipt_and_finding_deduplication():
    state = _state()
    foreign = state.code_history[1].model_copy(update={"id": "e-parent"})
    state.analysis_log.insert(0, AnalysisStep(
        id="step-ambiguous", step_number=4, step_type="execute_code", execution_id="e-parent",
        code_description="sib_secret_description",
    ))
    receipt = recall_text(state, kind="receipt", identifier="e-parent", current_receipts=[foreign])
    assert "parent_output" in receipt and "sib_secret" not in receipt
    state.round_results[1].bioinformatics_finding_records[0]["id"] = "fd-parent"
    state.round_results.reverse()
    finding = recall_text(state, kind="finding", identifier="fd-parent")
    assert "parent_secret_finding" in finding and "sib_secret" not in finding


def test_legacy_record_without_known_owner_remains_readable():
    state = _state()
    state.method_decisions[0].execution_id = "old-id-without-receipt"
    assert "sib_secret_method" in recall_text(state, kind="method_decision", identifier="m-sib")


@pytest.mark.asyncio
async def test_outbound_handoff_and_returned_citations_share_visibility():
    state = _state()
    captured = {}

    async def callback(request):
        captured.update(request)
        return {"items": [
            {"kind": "done", "text": rid, "execution_ids": [rid]}
            for rid in ("e-sibling", "e-parent")
        ]}

    context = SimpleNamespace(
        analysis_state=state, handoff_attempt_id="new", analysis_log=state.analysis_log,
        agent=SimpleNamespace(code_history=[]), supervisor_handoff_callback=callback,
        accepted_finding_records=[
            {"text": "sib_secret_finding", "evidence_execution_ids": ["e-sibling"]},
            {"text": "parent_finding", "evidence_execution_ids": ["e-parent"]},
        ],
    )
    result = await maybe_record_handoff(context)
    assert result is not None and [item.text for item in result.items] == ["e-parent"]
    assert captured["step_ids"] == ["step-e-parent"]
    assert [r["id"] for r in captured["receipts"]] == ["e-parent"]
    assert [r["text"] for r in captured["findings"]] == ["parent_finding"]
    assert "sib_secret" not in json.dumps(captured)
