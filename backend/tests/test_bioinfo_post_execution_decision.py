"""Finalize decisions for the bioinformatics execution node (0.69.x).

A finished execution pass either asks for a plan revision (bounded by the
living plan's revision count) or settles the plan and hands its record to the
PI. There is no per-attempt revision budget any more, so these tests pin the
plan-level escalation and cap instead.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AgentType, AnalysisState, MessageRole
from backend.services.plan_book import approve, create_plan_doc, record_change_decision
from backend.workflow.agent_nodes import bioinformatics_node as node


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
        node,
        "logger",
        logging.getLogger("b6-post-execution-decision"),
        raising=False,
    )
    monkeypatch.setattr(node, "AgentType", AgentType, raising=False)
    monkeypatch.setattr(node, "MessageRole", MessageRole, raising=False)
    monkeypatch.setattr(
        node, "count_saved_figures", lambda _log: 0, raising=False
    )


def _state(*, round_number: int = 1) -> AnalysisState:
    state = AnalysisState(user_id="b6-post-execution-decision")
    state.current_round = round_number
    return state


def _approved_doc(state: AnalysisState):
    doc = create_plan_doc(
        state, round_number=1, stage="full", markdown="- [ ] Step A\n"
    )
    approve(doc, by=["pi"])
    return doc


def _workflow(*, plan_max_revisions: int = 5):
    return SimpleNamespace(
        session_id="b6-post-execution-decision",
        config=SimpleNamespace(
            plan_max_revisions=plan_max_revisions,
            plan_end_check_max_continues=1,
            bioinfo_max_steps=5,
        ),
        pi_agent=SimpleNamespace(
            summarize_bioinformatics_analysis=AsyncMock(return_value="summary")
        ),
        _send_message=AsyncMock(),
        _publish_plan_update=AsyncMock(),
        _collect_agent_suggestions=lambda _result: [],
        _current_graph_state=None,
    )


def _ctx(state: AnalysisState) -> dict:
    return {
        "state": {"analysis_state": state},
        "analysis_state": state,
        "planning_stage": "full",
        "all_findings": [],
        "all_figures": [],
    }


@pytest.mark.asyncio
async def test_adata_source_error_escalates_plan_and_returns_revision_context():
    state = _state()
    doc = _approved_doc(state)
    workflow = _workflow()

    result_state = await node.finalize_bioinformatics_analysis(
        workflow,
        _ctx(state),
        {
            "status": "adata_source_error",
            "error": "checkpoint has no AnnData",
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

    assert result_state["plan_revision_needed"] is True
    assert result_state["bioinformatics_early_return"] == "adata_source_error"
    assert result_state["bioinformatics_failed_source"] == "checkpoint:cp-old"
    assert result_state["bioinformatics_available_sources"] == [
        "checkpoint:cp-new"
    ]
    context = result_state["plan_revision_context"]
    assert context["technical_invariant"] == "adata_source_preparation"
    assert context["failed_source"] == "checkpoint:cp-old"
    assert context["available_sources"] == ["checkpoint:cp-new"]
    assert context["next_action"] == "plan_revision"
    # One escalation is recorded on the living plan and published; below the
    # cap the node asks for a revision instead of stopping.
    assert doc.revisions[-1].decision == "escalated"
    workflow._publish_plan_update.assert_awaited_once()
    assert workflow._publish_plan_update.await_args.args[2] == "escalated"
    workflow.pi_agent.summarize_bioinformatics_analysis.assert_not_awaited()
    assert result_state.get("should_continue") is not False


@pytest.mark.asyncio
async def test_in_execution_revision_returns_context_without_settling_plan():
    state = _state()
    doc = _approved_doc(state)
    workflow = _workflow()

    result_state = await node.finalize_bioinformatics_analysis(
        workflow,
        _ctx(state),
        {
            "status": "partial",
            "plan_revision_needed": True,
            "plan_revision_context": {
                "reason": "the invalidated cohort needs a rerun step",
                "source": "bioinformatics",
            },
            "findings": ["partial finding"],
            "figures": [],
            "steps_executed": 1,
        },
    )

    assert result_state["plan_revision_needed"] is True
    assert result_state["plan_revision_context"] == {
        "reason": "the invalidated cohort needs a rerun step",
        "source": "bioinformatics",
    }
    # The stage did not complete: the plan stays executable for the revision.
    assert doc.status == "approved"
    workflow.pi_agent.summarize_bioinformatics_analysis.assert_not_awaited()
    workflow._publish_plan_update.assert_not_awaited()


@pytest.mark.asyncio
async def test_in_execution_revision_over_the_plan_cap_stops_for_a_person():
    state = _state()
    doc = _approved_doc(state)
    # The mid-execution branch records no new revision row here: the plan-change
    # callback already did. The cap stops the run once the plan holds more
    # recorded revisions than the configured maximum.
    for index in range(3):
        record_change_decision(
            doc,
            reason=f"earlier escalation {index}",
            proposed_by="bioinformatics",
            decided_by="pi",
            decision="escalated",
        )
    workflow = _workflow(plan_max_revisions=2)

    result_state = await node.finalize_bioinformatics_analysis(
        workflow,
        _ctx(state),
        {
            "status": "partial",
            "plan_revision_needed": True,
            "plan_revision_context": {"reason": "needs another step"},
            "findings": [],
            "figures": [],
            "steps_executed": 0,
        },
    )

    assert result_state["should_continue"] is False
    assert result_state["failed_node"] == "bioinformatics_analysis"
    assert result_state["plan_revision_needed"] is False
    assert result_state["bioinformatics_result"]["status"] == "failed"
    assert result_state["bioinformatics_result"]["next_action"] == "wait_for_input"
    workflow.pi_agent.summarize_bioinformatics_analysis.assert_not_awaited()
