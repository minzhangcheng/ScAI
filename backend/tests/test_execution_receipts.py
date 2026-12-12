"""Focused contracts for host-validated execution receipts."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.agents import bioinformatics_agent as bioinformatics_facade
from backend.agents.bioinformatics import executor_execute
from backend.agents.bioinformatics.executor_prompt import _executor_prompt_methods
from backend.agents.bioinformatics.shared import current_execution_identity_error
from backend.models.schemas import AnalysisPlan, AnalysisState, CodeExecution, PlanStep

# The receipt builder resolves host helpers from the agent facade at runtime.
executor_execute.bind_facade(bioinformatics_facade)


def _state_with_plan() -> AnalysisState:
    return AnalysisState(
        id="receipt-session",
        user_id="user",
        current_plan=AnalysisPlan(
            id="plan-current",
            phase="exploration",
            status="approved",
            steps=[
                PlanStep(id=1, title="Load", method="Load input"),
                PlanStep(id=2, title="QC", method="Assess quality"),
            ],
        ),
    )


def _ok_result():
    return SimpleNamespace(output="ran", error=None, figures=[], execution_count=1)


def _ordinary_context(**values):
    from types import SimpleNamespace

    defaults = dict(
        executor_run_kind="ordinary",
        executor_run_scope_id=None,
        executor_settlement_scope_id=None,
        supplementary_request_id=None,
        resolved_adata_source_context={},
        adata_source=None,
    )
    defaults.update(values)
    return SimpleNamespace(**defaults)


def test_ordinary_receipt_is_bound_to_plan_key_without_steps():
    state = _state_with_plan()

    receipt = executor_execute.build_code_execution_receipt(
        state,
        "x = 1",
        _ok_result(),
        0.1,
        {},
        [],
        None,
        [],
        executor_context=_ordinary_context(),
    )

    assert (
        receipt.plan_id,
        receipt.plan_step_ids,
        receipt.execution_purpose,
        receipt.plan_binding_status,
    ) == ("plan-current", [], "planned", "bound")


def test_execution_input_binding_ignores_legacy_plan_arguments():
    state = _state_with_plan()

    profile_ids, warning = executor_execute.execution_input_binding(
        state,
        {
            "plan_step_ids": [1],
            "execution_purpose": "planned",
            "input_profile_ids": ["missing-profile"],
        },
    )

    assert profile_ids == []
    assert warning == "unknown input_profile_ids ['missing-profile'] were ignored"


def test_execution_tool_result_has_no_plan_binding_text():
    state = _state_with_plan()
    receipt = executor_execute.build_code_execution_receipt(
        state, "x = 1", _ok_result(), 0.1, {}, [], None, [],
        executor_context=_ordinary_context(),
    )

    text = executor_execute.build_execution_tool_result(receipt, _ok_result())

    assert "Plan binding" not in text
    assert "plan_step" not in text
    assert "Execution successful." in text
    assert f"Evidence execution ID: {receipt.id}" in text


@pytest.mark.asyncio
async def test_execute_code_ignores_legacy_plan_arguments(monkeypatch, tmp_path):
    from backend.tests.test_bioinfo_context_scopes import _bare_agent

    agent = _bare_agent(monkeypatch, tmp_path)
    agent.sandbox.execute = AsyncMock(return_value=_ok_result())
    agent.sandbox._last_execution_reached_kernel = True
    agent._validate_code = MagicMock(return_value=(True, ""))
    agent._detect_and_lookup_swallowed_error = AsyncMock(return_value=(None, ""))
    agent._current_analysis_state = None
    agent._notify = AsyncMock()
    state = _state_with_plan()
    context = SimpleNamespace(
        agent=agent,
        state=state,
        messages=[],
        analysis_log=[],
        step_count=1,
        agent_reasoning="run it",
        has_substantive_work=False,
        annotation_completed=True,
        consecutive_errors=0,
        total_errors=0,
        max_consecutive_errors=10,
        max_total_errors=100,
        attempt_execution_ids=[],
        pending_dispatch={},
        save_checkpoint=None,
        executor_run_kind="ordinary",
    )
    for name, value in {
        "probe_canonical_cohort": AsyncMock(return_value=None),
        "probe_binding_cohort": AsyncMock(return_value=None),
        "record_cohort_transition": MagicMock(return_value={}),
        "active_cohort_identity": MagicMock(return_value={}),
        "record_executed_representation_change": MagicMock(return_value=(0, [], "")),
        "record_expression_contract": MagicMock(),
        "parse_expression_contracts": MagicMock(return_value=[]),
        "strip_expression_contract_markers": MagicMock(side_effect=lambda text: text),
        "truncate_for_llm": MagicMock(side_effect=lambda text: text),
        "instrument_expression_contract_calls": MagicMock(side_effect=lambda code: (code, 0)),
        "has_direct_expression_contract_call": MagicMock(return_value=False),
        "_build_exec_autosave_wrapper": MagicMock(side_effect=lambda code, _dir, _ts: code),
        "_resolved_input_binding_name": MagicMock(return_value=None),
    }.items():
        monkeypatch.setattr(executor_execute, name, value)
    tool_call = SimpleNamespace(
        id="call-legacy-plan",
        arguments={
            "code": "x = 1",
            "description": "run",
            "step_type": "technical",
            "plan_step_ids": [1],
            "execution_purpose": "planned",
            "plan_id": "plan-current",
        },
    )

    action = await executor_execute.handle_execute_code(context, tool_call)

    assert action is executor_execute.ToolAction.CONTINUE
    assert len(agent.code_history) == 1
    receipt = agent.code_history[0]
    assert receipt.plan_step_ids == []
    assert receipt.execution_purpose == "planned"
    content = context.messages[-1]["content"]
    assert "plan_step_ids" not in content
    assert "execution_purpose" not in content
    assert "Plan binding" not in content


def test_executor_prompt_no_longer_nominates_plan_steps():
    prompt = _executor_prompt_methods()

    assert "nominate execution_purpose and plan_step_ids" not in prompt
    assert "Nominate only current plan steps" not in prompt


def test_current_derived_record_rejects_foreign_plan_and_source_preparation():
    state = _state_with_plan()
    state.current_round = 2
    state.sandbox_state = {
        "analysis_generation": 4,
        "cohort_identity_v1": {
            "cohort_generation": 2,
            "cohort_digest": "a" * 64,
        },
    }
    receipt = CodeExecution(
        id="current-execution",
        code="compute_result()",
        round_number=2,
        evidence_schema_version=2,
        plan_id=state.current_plan.id,
        plan_step_ids=[1],
        execution_purpose="planned",
        plan_binding_status="candidate",
        execution_status="succeeded",
        analysis_generation=4,
        cohort_generation=2,
        cohort_digest="a" * 64,
    )

    assert current_execution_identity_error(state, receipt) is None

    stale_plan = receipt.model_copy(update={"plan_id": "plan-old"})
    assert "another approved plan" in current_execution_identity_error(
        state, stale_plan
    )

    # Generation/cohort values are provenance observations, not active-value
    # equality gates; a prior generation remains a valid current-plan receipt.
    stale_generation = receipt.model_copy(update={"analysis_generation": 3})
    assert current_execution_identity_error(state, stale_generation) is None

    state.current_plan.adata_source_preparation_id = "prep-current"
    other_source = receipt.model_copy(
        update={"adata_source_preparation_id": "prep-other"}
    )
    assert "another AnnData source preparation" in current_execution_identity_error(
        state, other_source
    )
