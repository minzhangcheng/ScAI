"""PI end-of-run check, continuation merging, and plan finalization.

The execution node finishes one pass, then asks the PI whether pending work
remains. These tests drive that check and the node's two finalize decisions
without a model or kernel: a synthetic PI response, a fake workflow, and real
Markdown plan documents.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AgentType, AnalysisState, MessageRole
from backend.services.plan_book import (
    approve,
    create_plan_doc,
    parse_steps,
    replace_pending,
    tick,
)
from backend.workflow.agent_nodes import bioinformatics_node as node
from backend.workflow.agent_nodes.plan_end_check import (
    merge_executor_results,
    run_end_of_run_check,
)


@pytest.fixture(autouse=True)
def _bind_module_globals(monkeypatch):
    from backend.workflow import agents

    node.bind_facade(agents)
    monkeypatch.setattr(
        node, "cache_hit", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        node, "cache_invalidate", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        node, "cache_store", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        node, "logger", logging.getLogger("b6-plan-end-check"), raising=False
    )
    monkeypatch.setattr(node, "AgentType", AgentType, raising=False)
    monkeypatch.setattr(node, "MessageRole", MessageRole, raising=False)
    monkeypatch.setattr(
        node, "count_saved_figures", lambda _log: 0, raising=False
    )


def _state(*, round_number: int = 1) -> AnalysisState:
    state = AnalysisState(user_id="b6-plan-end-check")
    state.current_round = round_number
    return state


def _approved_doc(state: AnalysisState, markdown: str):
    doc = create_plan_doc(
        state, round_number=1, stage="full", markdown=markdown
    )
    approve(doc, by=["pi"])
    return doc


def _workflow(*, end_check=None, summary="summary", config=None):
    return SimpleNamespace(
        session_id="b6-plan-end-check",
        config=config
        or SimpleNamespace(
            plan_max_revisions=5,
            plan_end_check_max_continues=1,
            bioinfo_max_steps=5,
        ),
        pi_agent=SimpleNamespace(
            end_of_run_check=AsyncMock(
                return_value=end_check or {"decision": "accept"}
            ),
            summarize_bioinformatics_analysis=AsyncMock(return_value=summary),
        ),
        _send_message=AsyncMock(),
        _publish_plan_update=AsyncMock(),
        _collect_agent_suggestions=lambda _result: [],
        _current_graph_state=None,
    )


@pytest.mark.asyncio
async def test_accept_returns_none_and_leaves_plan():
    state = _state()
    doc = _approved_doc(state, "- [ ] Step A\n- [ ] Step B\n")
    before = doc.markdown
    workflow = _workflow(end_check={"decision": "accept"})

    instruction = await run_end_of_run_check(
        workflow,
        state,
        doc,
        {
            "findings": ["Marker X is enriched"],
            "evidence_gate_findings": [
                {"gate": "execution-evidence-linkage", "detail": "one unlinked"}
            ],
        },
    )

    assert instruction is None
    assert doc.markdown == before
    assert doc.revisions == []
    workflow._publish_plan_update.assert_not_awaited()


@pytest.mark.asyncio
async def test_continue_appends_steps_and_returns_instruction():
    state = _state()
    doc = _approved_doc(state, "- [ ] Step A\n- [ ] Step B\n")
    tick(doc, 1, "done", "first pass")
    workflow = _workflow(
        end_check={
            "decision": "continue",
            "new_steps": "- [ ] Run enrichment on the top programme",
            "note": "the top programme needs a pathway check",
        }
    )

    instruction = await run_end_of_run_check(
        workflow,
        state,
        doc,
        {"findings": ["Marker X is enriched"]},
    )

    steps = parse_steps(doc.markdown)
    assert [(step.number, step.checked) for step in steps] == [
        (1, True),
        (2, False),
        (3, False),
    ]
    assert steps[-1].title == "Run enrichment on the top programme"
    revision = doc.revisions[-1]
    assert revision.proposed_by == "pi"
    assert revision.decided_by == "pi"
    assert revision.decision == "accepted"
    assert "the top programme needs a pathway check" in revision.reason
    workflow._publish_plan_update.assert_awaited_once()
    publish_args = workflow._publish_plan_update.await_args
    assert publish_args.args[1] is doc
    assert publish_args.args[2] == "revised"

    assert instruction is not None
    assert "the top programme needs a pathway check" in instruction
    assert "Marker X is enriched" in instruction
    assert "Run only the pending steps" in instruction


@pytest.mark.asyncio
async def test_continue_without_pending_or_new_steps_is_accept():
    state = _state()
    doc = _approved_doc(state, "- [ ] Step A\n")
    tick(doc, 1, "done", "finished")
    before = doc.markdown
    workflow = _workflow(
        end_check={"decision": "continue", "new_steps": "", "note": "nothing left"}
    )

    instruction = await run_end_of_run_check(
        workflow, state, doc, {"findings": []}
    )

    assert instruction is None
    assert doc.markdown == before
    assert doc.revisions == []
    workflow._publish_plan_update.assert_not_awaited()


@pytest.mark.asyncio
async def test_continue_with_unparseable_new_steps_and_nothing_pending_accepts():
    state = _state()
    doc = _approved_doc(state, "- [ ] Step A\n")
    tick(doc, 1, "done", "ok")
    workflow = _workflow(
        end_check={
            "decision": "continue",
            "new_steps": "Please also run GSEA.",
            "note": "n",
        }
    )

    assert (
        await run_end_of_run_check(workflow, state, doc, {"findings": []})
        is None
    )
    assert doc.revisions == []


@pytest.mark.asyncio
async def test_continue_with_unparseable_new_steps_still_runs_pending():
    state = _state()
    doc = _approved_doc(state, "- [ ] Step A\n- [ ] Step B\n")
    tick(doc, 1, "done", "ok")
    workflow = _workflow(
        end_check={
            "decision": "continue",
            "new_steps": "Please also run GSEA.",
            "note": "n",
        }
    )

    instruction = await run_end_of_run_check(workflow, state, doc, {"findings": []})

    assert instruction is not None and "n" in instruction
    assert doc.revisions == []


def test_merge_executor_results_dedups_and_sums():
    first = {
        "findings": ["finding a", "finding b"],
        "finding_records": [{"id": "f1", "text": "finding a"}],
        "figures": ["figure a"],
        "mechanism_programs": [{"id": "m1"}],
        "analysis_log": [{"step": 1}],
        "agent_suggestions": ["suggestion a"],
        "code_history": [SimpleNamespace(id="exec-1")],
        "steps_executed": 2,
        "status": "completed",
        "executor_checkpoint_name": "cp-1",
        "executor_checkpoint_names": ["cp-1"],
    }
    second = {
        "findings": ["finding b", "finding c"],
        "finding_records": [{"id": "f2", "text": "finding c"}],
        "figures": ["figure b"],
        "mechanism_programs": [],
        "analysis_log": [{"step": 2}],
        "agent_suggestions": ["suggestion b"],
        "code_history": [
            SimpleNamespace(id="exec-1"),
            SimpleNamespace(id="exec-2"),
        ],
        "steps_executed": 3,
        "status": "partial",
        "plan_revision_needed": False,
        "executor_checkpoint_name": "cp-2",
    }

    merged = merge_executor_results(first, second)

    assert merged["findings"] == ["finding a", "finding b", "finding c"]
    assert [record["id"] for record in merged["finding_records"]] == ["f1", "f2"]
    assert merged["figures"] == ["figure a", "figure b"]
    assert merged["mechanism_programs"] == [{"id": "m1"}]
    assert [entry["step"] for entry in merged["analysis_log"]] == [1, 2]
    assert merged["agent_suggestions"] == ["suggestion a", "suggestion b"]
    assert [execution.id for execution in merged["code_history"]] == [
        "exec-1",
        "exec-2",
    ]
    assert merged["steps_executed"] == 5
    # Scalar keys describe how the run ended: the continuation pass wins.
    assert merged["status"] == "partial"
    assert merged["plan_revision_needed"] is False
    assert merged["executor_checkpoint_names"] == ["cp-1", "cp-2"]


def test_merge_replaces_restated_finding_records():
    first = {
        "finding_records": [
            {"text": "A", "modality": "single_cell", "evidence_execution_ids": ["x"]},
            {"text": "B"},
        ]
    }
    second = {
        "finding_records": [
            {"text": " A ", "modality": "single_cell", "evidence_execution_ids": ["y"]},
            {"text": "C"},
        ]
    }
    merged = merge_executor_results(first, second)
    assert [
        (r["text"].strip(), r.get("evidence_execution_ids"))
        for r in merged["finding_records"]
    ] == [("A", ["y"]), ("B", None), ("C", None)]


def test_merge_keeps_same_text_with_different_modality():
    first = {"finding_records": [{"text": "A", "modality": "single_cell"}]}
    second = {"finding_records": [{"text": "A", "modality": "bulk_rna_seq"}]}
    merged = merge_executor_results(first, second)
    assert len(merged["finding_records"]) == 2


def test_merge_keeps_gate_findings_from_both_passes():
    a = {"gate": "statistical-gate", "detail": "first"}
    b = {"gate": "statistical-gate", "detail": "second"}
    merged = merge_executor_results(
        {"evidence_gate_findings": [a], "evidence_gate_degraded": True},
        {"evidence_gate_findings": [dict(a), b], "evidence_gate_degraded": False},
    )
    assert merged["evidence_gate_findings"] == [a, b]
    assert merged["evidence_gate_degraded"] is True


def test_merge_unions_gate_findings_in_order():
    first_gate = {"gate": "statistical-gate", "detail": "first"}
    second_gate = {"gate": "statistical-gate", "detail": "second"}
    merged = merge_executor_results(
        {"evidence_gate_findings": [first_gate, "legacy-observation"]},
        {"evidence_gate_findings": [dict(first_gate), "fresh-observation", second_gate]},
    )

    # Both passes' gates survive in order; the repeated dict is de-duplicated
    # while non-dict entries are appended verbatim.
    assert merged["evidence_gate_findings"] == [
        first_gate,
        "legacy-observation",
        "fresh-observation",
        second_gate,
    ]


@pytest.mark.asyncio
async def test_continuation_relinks_evidence_over_merged_result(monkeypatch):
    state = _state()
    doc = _approved_doc(state, "- [ ] Step A\n- [ ] Step B\n")
    linked = []
    monkeypatch.setattr(node, "collect_bioinformatics_results", AsyncMock())
    monkeypatch.setattr(node, "run_end_of_run_check", AsyncMock(return_value="continue"))
    monkeypatch.setattr(node, "link_finding_evidence",
                        lambda st, res, *, plan_key: linked.append((list(res["findings"]), plan_key)))
    workflow = _workflow()
    workflow.bioinformatics_agent = SimpleNamespace(run_autonomous_analysis=AsyncMock(
        return_value={"findings": ["F2"], "finding_records": [{"text": "F2"}], "evidence_verified": True}))
    workflow._figure_review_callback = None
    workflow._supervisor_callback = None
    ctx = {"analysis_state": state, "planning_stage": "full"}
    first = {"findings": ["F1"], "finding_records": [{"text": "F1"}], "evidence_verified": False}

    result = await node._collect_with_end_check(workflow, ctx, first)

    assert linked == [(["F1", "F2"], doc.key)]
    assert ctx["all_findings"] == ["F1", "F2"]
    assert result["findings"] == ["F1", "F2"]


@pytest.mark.asyncio
async def test_applied_revisions_at_cap_stop_further_escalations():
    state = _state()
    doc = _approved_doc(state, "- [ ] Step A\n")
    for index in range(2):
        replace_pending(
            doc,
            f"- [ ] Adjusted step {index}\n",
            reason=f"earlier applied change {index}",
            proposed_by="bioinformatics",
            decided_by="pi",
        )
    workflow = _workflow(
        config=SimpleNamespace(
            plan_max_revisions=2,
            plan_end_check_max_continues=1,
            bioinfo_max_steps=5,
        )
    )

    result_state = await node.finalize_bioinformatics_analysis(
        workflow,
        {
            "state": {"analysis_state": state},
            "analysis_state": state,
            "planning_stage": "full",
            "all_findings": [],
            "all_figures": [],
        },
        {
            "status": "adata_source_error",
            "error": "checkpoint is gone",
            "plan_revision_context": {
                "adata_source_error": {
                    "failed_source": "checkpoint:cp-old",
                    "available_sources": ["checkpoint:cp-new"],
                }
            },
            "findings": [],
            "figures": [],
            "steps_executed": 0,
        },
    )

    assert result_state["should_continue"] is False
    assert result_state["failed_node"] == "bioinformatics_analysis"
    assert result_state["plan_revision_needed"] is False
    assert result_state["bioinformatics_result"]["status"] == "failed"
    # The escalation was recorded and published before the applied-change
    # budget stopped the run.
    assert doc.revisions[-1].decision == "escalated"
    workflow._publish_plan_update.assert_awaited()
    workflow.pi_agent.summarize_bioinformatics_analysis.assert_not_awaited()


@pytest.mark.asyncio
async def test_completed_run_finishes_plan_and_carries_record():
    state = _state()
    doc = _approved_doc(state, "- [ ] Step A\n- [ ] Step B\n")
    tick(doc, 1, "done", "first step finished")
    workflow = _workflow(summary="PI summary of the round")

    result_state = await node.finalize_bioinformatics_analysis(
        workflow,
        {
            "state": {"analysis_state": state},
            "analysis_state": state,
            "planning_stage": "full",
            "all_findings": ["finding a"],
            "all_figures": [],
        },
        {
            "status": "completed",
            "findings": ["finding a"],
            "figures": [],
            "steps_executed": 2,
            "evidence_verified": True,
            "evidence_linked_count": 1,
            "evidence_total_count": 1,
            "evidence_execution_ids": ["exec-1"],
        },
    )

    final_result = result_state["bioinformatics_result"]
    assert doc.status == "finished"
    assert "Not run — execution ended" in doc.markdown
    assert final_result["plan_key"] == doc.key
    assert final_result["plan_record"] == doc.markdown
    assert final_result["status"] == "completed"
    assert final_result["summary"] == "PI summary of the round"
    assert "plan_audit" not in final_result
    assert "post_execution_review" not in final_result
    assert "figure_contract" not in final_result
    assert "figure_followup" not in final_result
    publish_args = workflow._publish_plan_update.await_args
    assert publish_args.args[2] == "finished"
    assert doc.status == "finished"
