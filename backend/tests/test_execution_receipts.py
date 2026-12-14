"""Focused contracts for host-validated execution receipts."""

from types import SimpleNamespace

from backend.agents import bioinformatics_agent as bioinformatics_facade
from backend.agents.bioinformatics import executor_execute
from backend.agents.bioinformatics.shared import current_execution_identity_error
from backend.models.schemas import AnalysisState, CodeExecution
from backend.services import plan_runtime
from backend.tests.plan_support import bind_test_plan

# The receipt builder resolves host helpers from the agent facade at runtime.
executor_execute.bind_facade(bioinformatics_facade)


def _state_with_plan() -> AnalysisState:
    state = AnalysisState(id="receipt-session", user_id="user")
    bind_test_plan(
        state,
        key="plan-current",
        markdown="# Receipt plan\n\n## Steps\n1. Load input\n2. Assess quality\n",
    )
    return state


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
        plan_id=plan_runtime.execution_plan_id(state),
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

    plan_runtime.execution_plan(state).adata_source_preparation_id = "prep-current"
    other_source = receipt.model_copy(
        update={"adata_source_preparation_id": "prep-other"}
    )
    assert "another AnnData source preparation" in current_execution_identity_error(
        state, other_source
    )
