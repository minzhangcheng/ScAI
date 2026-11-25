"""A gate and its supplementary request keep the admission policy after edits."""
import pytest

from backend.models.schemas import AnalysisPlan, AnalysisState, ResearchMandate
from backend.services.gate_actions import apply_gate_action
from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate
from backend.services.supplementary_budget import SupplementaryBudgetError, ensure_request_admission
from backend.tests.test_phase2_review_fixes import _dispatch
from backend.tests.test_supplementary_budget_charges import _PolicyHarness, _state
from backend.workflow.gate_protocol import decision_gate_context


def test_direction_after_stage_two_uses_the_reviewed_plan_over_archived_stage_one():
    from backend.services.supplementary_budget import gate_supplementary_scope

    state = _state()
    first = AnalysisPlan(id="first", phase="exploration", stage="stage1", status="approved")
    second = AnalysisPlan(id="second", phase="exploration", stage="stage2", status="approved")
    state.current_plan = first
    _dispatch(state, "initial-stage1")
    state.current_plan = second
    _dispatch(state, "initial-stage2")
    state.plan_versions = [first]
    begin_gate_context(state, "direction", round_number=2, stage="exploration")
    bind_gate_mandate(state, "direction")
    assert gate_supplementary_scope(state, "direction")[1] == "r2:stage2"


def test_gate_without_a_matching_dispatch_keeps_its_own_plan_identity():
    from backend.services.supplementary_budget import gate_supplementary_source

    state = _state()
    state.current_plan = AnalysisPlan(id="older", phase="exploration", stage="stage1")
    old_dispatch = _dispatch(state, "older-dispatch")
    state.current_plan = AnalysisPlan(id="reviewed", phase="exploration", stage="stage2")
    ctx = begin_gate_context(state, "direction", round_number=2, stage="exploration", plan_id="reviewed")
    ctx["dispatch_id"] = old_dispatch.dispatch_id
    source = gate_supplementary_source(state, "direction")
    assert (source["plan_id"], source["plan_version"], source["budget_scope"]) == ("reviewed", "reviewed", "r2:stage2")
    assert source["dispatch"] is None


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
    display = state.public_loop_projection()
    assert (display["budget_mandate_version"], display["budget_scope"]) == (5, "r2:stage1")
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
    assert not projection["gate_supplementary_blocked"]
    with pytest.raises(SupplementaryBudgetError, match="wall-clock"):
        ensure_request_admission(restored, request)
    assert len(restored.round_loop.supplementary_charges) == 1


def test_wall_clock_interruption_stays_visible_only_on_its_own_gate():
    state = _state()
    ctx = begin_gate_context(state, "annotation", round_number=2, stage="stage1")
    bind_gate_mandate(state, "annotation")
    ctx["supplementary_budget_blocked"] = True
    restored = AnalysisState.model_validate_json(state.model_dump_json())
    assert restored.public_loop_projection()["wall_clock_exhausted"]
    assert restored.public_loop_projection()["gate_supplementary_blocked"]
    begin_gate_context(restored, "direction", round_number=2, stage="exploration")
    bind_gate_mandate(restored, "direction")
    assert not restored.public_loop_projection()["wall_clock_exhausted"]
    assert not restored.public_loop_projection()["gate_supplementary_blocked"]


@pytest.mark.asyncio
async def test_interrupted_legacy_round_waits_for_a_user_even_at_zero_seconds():
    import asyncio
    from backend.services.gate_decisions import gate_context
    from backend.tests.test_gate_decisions_round import _Harness, _state as round_state, record_round_click

    workflow = _Harness()
    state = round_state(round_wait_seconds=0)
    gate = "round_acceptance"
    ctx = begin_gate_context(state, gate, round_number=2, stage="innovation")
    ctx["supplementary_budget_blocked"] = True
    task = asyncio.create_task(workflow._wait_for_user_input({"analysis_state": state}))
    try:
        for _ in range(100):
            if task.done() or gate_context(state, gate).get("presentation_revision"):
                break
            await asyncio.sleep(0.001)
        assert not task.done() and not state.gate_decision_records
        assert gate_context(state, gate)["wait_seconds"] == -1
        state.pending_human_input = "Continue with the existing evidence"
        record_round_click(state)
        workflow._continue_event.set()
        await asyncio.wait_for(task, 2)
        assert [row.actor for row in state.gate_decision_records] == ["user"]
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
