"""A gate and its supplementary request keep the admission policy after edits."""
import pytest

from backend.models.schemas import AnalysisPlan, AnalysisState, ResearchMandate
from backend.services.gate_actions import apply_gate_action
from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate
from backend.services.supplementary_budget import SupplementaryBudgetError, ensure_request_admission
from backend.tests.test_phase2_review_fixes import _dispatch
from backend.tests.test_supplementary_budget_charges import _PolicyHarness, _state
from backend.workflow.gate_protocol import decision_gate_context


@pytest.mark.asyncio
async def test_annotation_prompt_admission_and_reloaded_budget_share_policy(tmp_path):
    state = _state(research_mandate=ResearchMandate(version=4))
    state.current_plan = AnalysisPlan(id="p", phase="exploration", stage="stage1", body="inspect the loaded data")
    dispatch = _dispatch(state, "batch", state_value="dispatched")
    state.research_mandate = ResearchMandate(
        version=5, autonomy="tiered", budget={"max_additional_cycles": 1, "max_wall_clock_minutes": 2},
    )
    begin_gate_context(state, "annotation", round_number=2, stage="exploration")
    bind_gate_mandate(state, "annotation")
    state.research_mandate = ResearchMandate(
        version=6, autonomy="tiered", budget={"max_additional_cycles": 0, "max_wall_clock_minutes": 60},
    )
    pi = _PolicyHarness({})
    await pi._gate_policy_decision(
        state, "annotation", "pending labels", gate_context=decision_gate_context(state, "annotation"),
    )
    assert "1 cycle(s) remaining of 1" in pi.prompts[0]
    result = apply_gate_action(
        state, "annotation", {"action": "supplementary", "request_text": "inspect the existing summary"},
        actor="co_pi", decision_id=None, rationale="check the pending labels",
    )
    request_id = result.supplementary_request_id
    file = tmp_path / "session.json"
    file.write_text(state.model_dump_json())
    restored = AnalysisState.model_validate_json(file.read_bytes())
    request = restored.sandbox_state["supplementary_requests_v1"][request_id]
    charge = ensure_request_admission(restored, request)
    assert charge.mandate_snapshot.version == 5
    source = (dispatch.plan_id, dispatch.plan_version, dispatch.dispatch_id)
    assert (charge.plan_id, charge.plan_version, charge.dispatch_id) == source
    assert (request["plan_id"], request["plan_version"], request["dispatch_id"]) == source
    assert request["budget_scope"] == charge.budget_scope == "r2:stage1"
    restored.budget_usage.accumulated_active_seconds = 121
    projection = restored.public_loop_projection()
    assert projection["budget_mandate_version"] == 5 and projection["budget_scope"] == charge.budget_scope
    assert projection["additional_execution_cycles_used"] == projection["additional_execution_cycles_limit"] == 1
    assert projection["wall_clock_exhausted"]
    with pytest.raises(SupplementaryBudgetError, match="wall-clock"):
        ensure_request_admission(restored, request)
    assert len(restored.round_loop.supplementary_charges) == 1
