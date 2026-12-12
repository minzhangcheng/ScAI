"""Plan credit for publication figures requires a current plan-linked receipt.

Supervisor semantic binding was retired with the figure-contract machinery in
C1/P2b. A figure may still receive plan credit when the tool call names an
approved plan step and supplies a current, plan-linked source execution receipt
that covers that step; every other call is rendered as supplementary.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents import bioinformatics_agent as bioinformatics_facade
from backend.agents.bioinformatics import executor_collaboration
from backend.agents.bioinformatics.executor_collaboration import (
    _publication_figure_plan_credit,
    _supplementary_binding_reason,
    handle_publication_figure,
)
from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    CodeExecution,
    PlanStep,
)
from backend.utils.llm_client import ToolCall


def _plan() -> AnalysisPlan:
    return AnalysisPlan(
        id="plan-1",
        phase="innovation",
        stage="full",
        status="approved",
        steps=[
            PlanStep(
                id=4,
                title="Render the declared contrast",
                method="scanpy.pl.rank_genes_groups",
                status="completed",
            ),
        ],
    )


def _receipt(**overrides) -> CodeExecution:
    values = dict(
        id="exec-1",
        code="compute_contrast()",
        output="contrast computed",
        round_number=1,
        plan_id="plan-1",
        plan_step_ids=[4],
        plan_binding_status="confirmed",
        evidence_schema_version=2,
        executor_run_kind="ordinary",
        execution_status="succeeded",
    )
    values.update(overrides)
    return CodeExecution(**values)


def _context(state: AnalysisState):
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
        executor_run_kind="ordinary",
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
async def test_plan_step_without_source_receipt_gets_no_plan_credit():
    executor_collaboration.bind_facade(bioinformatics_facade)
    state = AnalysisState(user_id="figure-credit", current_round=1)
    state.current_plan = _plan()
    context = _context(state)

    await handle_publication_figure(context, _figure_call(plan_step_id=4))

    kwargs = context.agent._handle_generate_publication_figure.await_args.kwargs
    assert kwargs["purpose"] == "supplementary"
    assert kwargs["plan_step_id"] is None
    assert kwargs["submitted_plan_step_id"] == 4
    assert kwargs["supervisor_binding_decision"] == "supplementary"
    assert kwargs["source_execution_id"] is None
    assert kwargs["supervisor_binding_reason"] == "execution_id is unknown"


@pytest.mark.asyncio
async def test_unlinked_source_receipt_gets_no_plan_credit():
    executor_collaboration.bind_facade(bioinformatics_facade)
    state = AnalysisState(user_id="figure-credit", current_round=1)
    state.current_plan = _plan()
    state.code_history = [_receipt(plan_binding_status="supplementary")]
    context = _context(state)

    await handle_publication_figure(
        context, _figure_call(plan_step_id=4, evidence_execution_id="exec-1")
    )

    kwargs = context.agent._handle_generate_publication_figure.await_args.kwargs
    assert kwargs["purpose"] == "supplementary"
    assert kwargs["plan_step_id"] is None
    assert kwargs["supervisor_binding_decision"] == "supplementary"


@pytest.mark.asyncio
async def test_current_plan_linked_receipt_grants_plan_credit():
    executor_collaboration.bind_facade(bioinformatics_facade)
    state = AnalysisState(user_id="figure-credit", current_round=1)
    state.current_plan = _plan()
    state.code_history = [_receipt()]
    context = _context(state)

    await handle_publication_figure(
        context, _figure_call(plan_step_id=4, evidence_execution_id="exec-1")
    )

    kwargs = context.agent._handle_generate_publication_figure.await_args.kwargs
    assert kwargs["purpose"] == "result"
    assert kwargs["plan_step_id"] == 4
    assert kwargs["submitted_plan_step_id"] == 4
    assert kwargs["supervisor_binding_decision"] == "accept"
    assert kwargs["source_execution_id"] == "exec-1"
    assert "current plan-linked source execution receipt" in (
        kwargs["supervisor_binding_reason"]
    )


def test_plan_credit_helper_rejects_unlinked_and_stale_receipts():
    state = AnalysisState(user_id="figure-credit", current_round=1)
    plan = _plan()

    def credit(receipt, step_id=4, source_error=None):
        return _publication_figure_plan_credit(
            state,
            plan,
            receipt,
            plan_step_id=step_id,
            source_error=source_error,
            lineage_id="main",
        )

    assert credit(_receipt()) is True
    assert credit(_receipt(plan_binding_status="supplementary")) is False
    assert credit(_receipt(plan_step_ids=[5])) is False
    assert credit(_receipt(round_number=2)) is False
    assert credit(_receipt(plan_id="other-plan")) is False
    assert credit(_receipt(), source_error="execution_id is unknown") is False
    assert credit(None) is False


@pytest.mark.parametrize("kwargs, expected", [
    (dict(source_execution_id="", plan_step_id=None, source_error=None, nomination_note=""),
     "No source execution receipt was provided"),
    (dict(source_execution_id="e1", plan_step_id=None, source_error=None, nomination_note=""),
     "e1 was provided without a plan step"),
    (dict(source_execution_id="e1", plan_step_id=2, source_error=None, nomination_note=""),
     "e1 is not linked to plan step 2"),
    (dict(source_execution_id="e1", plan_step_id=2, source_error="stale receipt", nomination_note="n"),
     "stale receipt"),
])
def test_supplementary_binding_reason_distinguishes_causes(kwargs, expected):
    assert expected in _supplementary_binding_reason(**kwargs)
