"""Publication figures take their purpose from the source receipt, not the plan.

A figure is a result figure only when its cited execute_code receipt is a
current, ordinary analysis execution. Text plans no longer carry per-figure step
credit, so a result figure neither requires nor records a plan step.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents import bioinformatics_agent as bioinformatics_facade
from backend.agents.bioinformatics import executor_collaboration
from backend.agents.bioinformatics.executor_collaboration import (
    handle_publication_figure,
)
from backend.models.schemas import AnalysisState, CodeExecution
from backend.services import plan_book, plan_runtime
from backend.utils.llm_client import ToolCall

PLAN_MARKDOWN = "# Round 1 plan\n\nGoal: QC.\n\n## Steps\n- [ ] 1. QC\n"


def _carrier_state() -> AnalysisState:
    """An approved round-1 text plan projected onto an empty-step carrier."""
    state = AnalysisState(user_id="figure-purpose", current_round=1)
    doc = plan_book.create_plan_doc(
        state, round_number=1, stage="full", markdown=PLAN_MARKDOWN,
    )
    plan_book.approve(doc, by=["pi", "user"])
    plan_runtime.sync_carrier_plan(state, doc, phase="innovation")
    assert state.current_plan is not None
    assert state.current_plan.steps == []
    return state


def _receipt(plan_id: str, **overrides) -> CodeExecution:
    values = dict(
        id="exec-1",
        code="compute_contrast()",
        output="contrast computed",
        round_number=1,
        plan_id=plan_id,
        plan_step_ids=[],
        evidence_schema_version=2,
        executor_run_kind="ordinary",
        execution_status="succeeded",
    )
    values.update(overrides)
    return CodeExecution(**values)


def _context(state: AnalysisState, *, executor_run_kind: str = "ordinary"):
    agent = SimpleNamespace(
        _notify=AsyncMock(),
        _handle_generate_publication_figure=AsyncMock(
            return_value="Figure render requested."
        ),
        code_history=[],
    )
    return SimpleNamespace(
        agent=agent,
        state=state,
        executor_run_kind=executor_run_kind,
        executor_run_scope_id="run-1",
        executor_settlement_scope_id="settle-1",
        review_callback=None,
        messages=[],
        analysis_log=[],
        step_count=2,
        agent_reasoning="Render a result figure",
        has_figure_work=False,
        figures_rendered=0,
        step_figures=[],
    )


def _figure_call(**arguments) -> ToolCall:
    return ToolCall(
        id="figure-call",
        name="generate_publication_figure",
        arguments={
            "code": "plot_contrast()",
            "figure_name": "declared-contrast",
            "figure_type": "volcano",
            "description": "Declared contrast volcano",
            **arguments,
        },
    )


@pytest.mark.asyncio
async def test_receipt_bound_figure_is_result_under_text_plan_carrier():
    executor_collaboration.bind_facade(bioinformatics_facade)
    state = _carrier_state()
    state.code_history = [_receipt(state.current_plan.id)]
    context = _context(state)

    await handle_publication_figure(
        context, _figure_call(evidence_execution_id="exec-1")
    )

    kwargs = context.agent._handle_generate_publication_figure.await_args.kwargs
    assert kwargs["purpose"] == "result"
    assert kwargs["plan_step_id"] is None
    assert kwargs["submitted_plan_step_id"] is None
    assert kwargs["source_execution_id"] == "exec-1"
    assert kwargs["supervisor_binding_decision"] == "accept"
    assert "exec-1" in kwargs["supervisor_binding_reason"]


@pytest.mark.parametrize("case, expected_reason, expected_source", [
    ("no_receipt", "No source execution receipt was provided", None),
    ("unknown_receipt", "execution_id is unknown", None),
    ("other_round", "execution_id belongs to another round", None),
    ("supplementary_source", "is not an ordinary analysis execution", "exec-1"),
    ("chat_run", "Chat figures are supplementary", None),
])
@pytest.mark.asyncio
async def test_figure_without_current_ordinary_receipt_is_supplementary(
    case, expected_reason, expected_source,
):
    executor_collaboration.bind_facade(bioinformatics_facade)
    state = _carrier_state()
    context = _context(state)
    arguments = {}
    if case == "unknown_receipt":
        arguments["evidence_execution_id"] = "missing"
    elif case == "other_round":
        state.code_history = [_receipt(state.current_plan.id, round_number=2)]
        arguments["evidence_execution_id"] = "exec-1"
    elif case == "supplementary_source":
        state.code_history = [
            _receipt(state.current_plan.id, executor_run_kind="figure_followup")
        ]
        arguments["evidence_execution_id"] = "exec-1"
    elif case == "chat_run":
        context.executor_run_kind = "chat"

    await handle_publication_figure(context, _figure_call(**arguments))

    kwargs = context.agent._handle_generate_publication_figure.await_args.kwargs
    assert kwargs["purpose"] == "supplementary"
    assert kwargs["plan_step_id"] is None
    assert kwargs["supervisor_binding_decision"] == "supplementary"
    assert kwargs["source_execution_id"] == expected_source
    assert expected_reason in kwargs["supervisor_binding_reason"]


@pytest.mark.asyncio
async def test_legacy_plan_step_argument_is_ignored():
    executor_collaboration.bind_facade(bioinformatics_facade)
    state = _carrier_state()
    state.code_history = [_receipt(state.current_plan.id)]
    context = _context(state)

    await handle_publication_figure(
        context,
        _figure_call(plan_step_id=4, evidence_execution_id="exec-1"),
    )

    kwargs = context.agent._handle_generate_publication_figure.await_args.kwargs
    assert kwargs["purpose"] == "result"
    assert kwargs["plan_step_id"] is None
    assert kwargs["submitted_plan_step_id"] is None
