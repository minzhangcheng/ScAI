"""Approved plan checklists, branch-scoped sources and close/readiness reporting."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from backend.agents.pi.execution_review_batch import build_batch_review_payload, normalize_batch_review_result
from backend.models.api_requests import PlanReviewRequest
from backend.models.schemas import CodeExecution, DispatchRecord, PendingBatchReview, PublicationFigure, PublicationTable
from backend.services.deliverable_coverage import build_deliverable_coverage, coverage_report
from backend.services.plan_versions import record_approved_version
from backend.services.report.integrated_report import sanitize_integrated_report
from backend.tests.test_phase2_plan_lifecycle import _PlanAgent, _plan, _state
from backend.workflow.agent_nodes import text_plan_batch as batch
from backend.workflow.planning_parts.review import _interpret_plan_feedback


ITEMS = [
    {"id": "visual", "kind": "figure", "text": "Differential-expression volcano plot"},
    {"id": "results", "kind": "table", "text": "Result table"},
    {"id": "fit", "kind": "method", "text": "Fit model"},
    {"id": "promised", "kind": "figure", "text": "Supplementary plot"},
]


def _dispatch(state, did, *, plan="p", version=None, lineage="main", number=2):
    row = DispatchRecord(dispatch_id=did, plan_id=plan, plan_version=version or plan,
                         round_number=number, stage="full", budget_scope=f"r{number}:full",
                         lineage_id=lineage)
    state.round_loop.additional_execution_dispatches.append(row)


def _fixture():
    state = _state()
    plan = _plan(id="p", status="approved", deliverables=ITEMS)
    state.current_plan = plan
    record_approved_version(state, plan)
    _dispatch(state, "d")
    fields = dict(plan_id="p", dispatch_id="d", round_number=2, lineage_id="main")
    state.publication_figures = [PublicationFigure(
        id="fig", name="QC", description="QC panel", figure_type="qc", png_path="q.png", pdf_path="q.pdf", **fields)]
    state.publication_tables = [PublicationTable(id="tab", name="counts", description="Results", csv_path="t.csv", **fields)]
    state.code_history = [CodeExecution(id="ok", code="print(1)", output="1", evidence_schema_version=2, **fields)]
    pending = PendingBatchReview(batch_id="b", review_id="review", dispatch_id="d", plan_id="p",
                                 round_number=2, budget_scope="r2:full")
    state.round_loop.pending_execution_review = pending
    return state, plan, pending


def _claim(did, rid, kind, **kwargs):
    return {"deliverable_id": did, "status": "done",
            "refs": [{"id": rid, "type": kind, "origin": "current_batch", **kwargs}]}


def _normalize(plan, claims):
    return normalize_batch_review_result(
        {"control_action": "close_review", "continuation": "continue_workflow", "deliverable_coverage": claims},
        plan=plan, batch={"batch_id": "b", "dispatch_id": "d"}, plan_stage="full", projected_round_status="completed",
        additional_cycles_remaining=0, inspection_rounds_used=0, inspection_ids=[], inspection_evidence=[],
        inspected_figure_ids=[],
    )


@pytest.mark.asyncio
async def test_generated_revised_and_user_requested_checklists():
    state = _state()
    agent = _PlanAgent()
    payload = {"body": "Detailed body", "cohort_declaration": {"scope": "full"}, "deliverables": ITEMS}
    agent._call_text_plan_json = AsyncMock(return_value=payload)
    plan = await agent._generate_text_analysis_plan(state, pi_tasks=["QC"], overview="", phase="exploration",
                                                    planning_stage="full", previous_results=None, existing_plan=None)
    assert [item.id for item in plan.deliverables] == [item["id"] for item in ITEMS]
    revision = {"body": "Revised analysis with a complete quality-control procedure.", "cohort_declaration": {"scope": "full"}, "change_explanation": "Edit"}
    agent._call_text_plan_json = AsyncMock(return_value=revision)
    revised = await agent._revise_text_analysis_plan(state, current_plan=plan, pi_feedback="Edit", pi_tasks=[],
                                                     overview="", pi_modifications=[])
    # A revision of a not-yet-approved draft has no committed ancestor, so the
    # A1 lineage contract leaves the pointer empty while marking new-code data.
    assert revised.id != plan.id and revised.revision_of is None
    assert revised.lineage_contract == 1 and revised.deliverables == plan.deliverables
    agent._call_text_plan_json.return_value = {**revision, "deliverables": []}
    cleared = await agent._revise_text_analysis_plan(state, current_plan=plan, pi_feedback="clear", pi_tasks=[],
                                                     overview="", pi_modifications=[])
    assert cleared.deliverables == []
    edit = json.dumps({"type": "edit_plan_deliverables", "plan_id": plan.id, "deliverables": [], "feedback": "Clear"})
    request = PlanReviewRequest(action="modify", user_input=edit)
    outcome = await _interpret_plan_feedback(None, state, plan, request.user_input)
    assert outcome["action"] == "modify" and outcome["guidance_for_bioinfo"] == edit
    assert (await _interpret_plan_feedback(None, state, revised, edit))["action"] == "clarify_with_user"
    with pytest.raises(ValidationError):
        PlanReviewRequest(action="modify", user_input="x" * 5001)
    with pytest.raises(ValidationError):
        _plan(deliverables=[ITEMS[0], ITEMS[0]])
    with pytest.raises(ValidationError):
        _plan(deliverables=[{"id":"a","kind":"figure","text":"  "}])


def test_actual_close_records_and_report_separate_judgement_from_traceability():
    state, plan, pending = _fixture()
    assert build_batch_review_payload(plan, {}, "", "completed")["deliverables"] == ITEMS
    claims = [_claim("visual", "fig", "figure"), _claim("fit", "ok", "execution_receipt"),
              {"deliverable_id": "results", "status": "not_applicable", "refs": []}]
    review = _normalize(plan, claims)
    record = batch.append_batch_review(state, pending=pending, review=review, actor="co_pi", control_action="close_review")
    result = record.deliverable_coverage
    assert result["counts"] == {"done": 2, "missing": 1, "not_applicable": 1, "unlisted": 1}
    assert result["rows"][0]["judged_by"] == "Co-PI" and result["rows"][0]["refs_verified"]
    assert result["rows"][3]["copi_status"] == "absent"
    text = sanitize_integrated_report("Study", [], deliverables=coverage_report(state))
    assert "references verified; completion judged by Co-PI" in text
    for phrase in ("Supplementary plot: missing", "done: 2", "unlisted: 1", "not_applicable: 1"):
        assert phrase in text


@pytest.mark.parametrize("case", ["wrong_plan", "wrong_version", "previous_dispatch", "sibling", "failed", "unknown",
                                  "fabricated_inheritance", "wrong_type", "duplicate"])
def test_foreign_or_invalid_method_cannot_complete_an_item(case):
    state, plan, _ = _fixture()
    receipt = state.code_history[0]
    claim = _claim("fit", receipt.id, "execution_receipt")
    if case == "wrong_plan":
        receipt.plan_id = "another"
    elif case == "wrong_version":
        state.round_loop.additional_execution_dispatches[0].plan_version = "wrong"
    elif case in ("previous_dispatch", "fabricated_inheritance"):
        _dispatch(state, "before", number=1)
        receipt.dispatch_id, receipt.round_number = "before", 1
        if case == "fabricated_inheritance":
            claim["refs"][0].update(origin="inherited", inherited_from_batch_id="before")
    elif case == "sibling":
        receipt.lineage_id = "sibling"
    elif case == "failed":
        receipt.execution_status = "failed"
    elif case == "unknown":
        claim["refs"][0]["id"] = "missing"
    elif case == "wrong_type":
        claim["refs"][0].update(id="fig", type="figure")
    else:
        claim["refs"] *= 2
    assert build_deliverable_coverage(state, plan, "d", [claim])["counts"]["done"] == 0


def test_explicit_snapshot_dispatch_binding_can_supply_method():
    state, plan, _ = _fixture()
    state.restore_branch_id, state.restore_source_lineage_id = "child", "main"
    state.round_loop.additional_execution_dispatches[0].lineage_id = "child"
    _dispatch(state, "old", number=1)
    receipt = state.code_history[0]
    receipt.dispatch_id, receipt.round_number = "old", 1
    claim = _claim("fit", "ok", "execution_receipt", origin="inherited", inherited_from_batch_id="old")
    assert build_deliverable_coverage(state, plan, "d", [claim])["counts"]["done"] == 0
    state.inherited_record_bindings = [dict(kind="dispatch", dispatch_id="old", round_number=1,
                                            lineage_id="main", plan_id=plan.id)]
    assert build_deliverable_coverage(state, plan, "d", [claim])["counts"]["done"] == 1


@pytest.mark.asyncio
async def test_missing_promised_figure_has_one_readiness_review_and_can_close(monkeypatch):
    state, plan, pending = _fixture()
    review = _normalize(plan, [])
    state.round_loop.pending_execution_review = pending
    monkeypatch.setattr(batch, "assess_batch_close_readiness", lambda *a, **kw: SimpleNamespace(missing=[]))
    monkeypatch.setattr(batch, "_check_review_owner", AsyncMock())
    monkeypatch.setattr(batch, "_commit_review_state", AsyncMock())
    monkeypatch.setattr(batch, "additional_cycles_remaining", lambda *a, **kw: 0)
    ask = AsyncMock(side_effect=AssertionError("checklist gaps alone do not force a second question"))
    monkeypatch.setattr(batch, "ask_batch_review_question", ask)
    agent = SimpleNamespace(pi_agent=SimpleNamespace(review_execution_batch=AsyncMock(return_value=review.copy())))
    kwargs = dict(result={}, mandate=state.research_mandate, proposed_continuation="continue_workflow",
                  projected_round_status="completed", graph_state={})
    closed = await batch._maybe_review_readiness(agent, state, pending, review, **kwargs)
    assert closed["control_action"] == "close_review"
    assert any("[promised]" in note for note in closed["remaining_limitations"])
    restored = type(state).model_validate_json(state.model_dump_json())
    recovered = await batch._maybe_review_readiness(agent, restored, restored.round_loop.pending_execution_review,
                                                   closed, **kwargs)
    assert recovered["remaining_limitations"] == closed["remaining_limitations"]
    agent.pi_agent.review_execution_batch.assert_awaited_once()
    assert not ask.called

    # A crash after reserving the re-review but before receiving an answer
    # must route the unresolved close to the existing user readiness question.
    resumed = type(state).model_validate_json(state.model_dump_json())
    interrupted = resumed.round_loop.pending_execution_review
    assert interrupted.deliverable_rereview_key
    human = AsyncMock(return_value={"control_action": "close_review"})
    monkeypatch.setattr(batch, "ask_batch_review_question", human)
    result = await batch._maybe_review_readiness(agent, resumed, interrupted, _normalize(plan, []), **kwargs)
    assert result["_received_answer"]["control_action"] == "close_review"
    human.assert_awaited_once()
    agent.pi_agent.review_execution_batch.assert_awaited_once()


def test_explicit_inheritance_from_reviewed_parent_version_is_item_specific():
    state, parent, pending = _fixture()
    verified = _normalize(parent, [_claim("visual", "fig", "figure")])
    batch.append_batch_review(state, pending=pending, review=verified, actor="co_pi", control_action="close_review")
    plan = _plan(id="revision", revision_of=parent.id, status="approved", deliverables=ITEMS)
    state.current_plan = plan
    record_approved_version(state, plan)
    _dispatch(state, "new-batch", plan=plan.id)
    for item, expected in (("visual", "done"), ("promised", "missing")):
        claims = [_claim(item, "fig", "figure", origin="inherited", inherited_from_batch_id="d")]
        coverage = build_deliverable_coverage(state, plan, "new-batch", claims)
        assert next(row["status"] for row in coverage["rows"] if row["deliverable_id"] == item) == expected
