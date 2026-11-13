"""Stage 1 provisional synthesis and same-round Stage 2 through real owners."""
import asyncio
from collections import deque
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisState, ExplorationReport, RoundResult
from backend.routes import interaction
from backend.services.plan_versions import bind_cohort_declaration, record_approved_version
from backend.tests.test_phase2_graph_acceptance import _graph_state, _text_plan, _GraphHarness, _add_stage1_annotation
from backend.workflow.core import SingleCellAnalysisWorkflow


@pytest.mark.asyncio
async def test_real_stage1_synthesis_user_continue_and_stage2_settlement(monkeypatch):
    state = _graph_state()
    state.current_round = 1
    state.research_mandate.autonomy = "manual"
    state.current_plan = _text_plan("stage1")
    state.current_plan.stage = "stage1"
    state.current_plan.body = "# Stage 1\nQC, cluster and annotate."
    bind_cohort_declaration(state, state.current_plan, {"scope": "full"}, actor="user", decision_id="stage1-approval")
    record_approved_version(state, state.current_plan)
    _add_stage1_annotation(state)
    harness = _GraphHarness(state, ["close_review", "close_review"])
    from backend.state import sessions
    from backend.services import session_store
    monkeypatch.setitem(sessions, state.id, state)
    async def save_owner(session_id, current, *, force=False):
        assert session_id == state.id
        return await harness._persist(current, force=force)
    monkeypatch.setattr(session_store, "async_save_session", save_owner)
    async def publish_owner(current, *, force=False):
        # Match the application state callback: graph checkpoints may produce
        # a new state object, which becomes current before review starts.
        monkeypatch.setitem(sessions, current.id, current)
        return await harness._persist(current, force=force)
    harness.wf.state_callback = publish_owner
    wf = harness.wf
    wf._continue_event = asyncio.Event()
    wf._plan_review_event = asyncio.Event()
    wf._plan_review_action = None
    wf._annotation_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._supplementary_queue = deque()
    async def no_literature(gs):
        gs["literature_result"] = {"status": "disabled", "findings": []}
        return gs
    wf._literature_research = no_literature
    wf.sandbox = None
    wf.literature_agent = None
    wf._compact_checkpoints = AsyncMock()
    # These three owners and all routing remain production implementations.
    for name in ("_pi_synthesis", "_wait_for_user_input", "_planning_dialogue"):
        setattr(wf, name, getattr(SingleCellAnalysisWorkflow, name).__get__(wf))

    async def synthesize(st, **kwargs):
        return RoundResult(round_number=st.current_round, pi_summary=f"Settled {st.current_plan.stage}", bioinformatics_findings=["measured result"])

    async def generate_plan(**kwargs):
        assert kwargs["planning_stage"] == "stage2"
        plan = _text_plan("stage2")
        plan.stage = "stage2"
        plan.status = "draft"
        plan.approved_by = None
        return plan

    original_plan_review = wf.pi_agent.review_bioinfo_plan
    async def review_plan(*args, **kwargs):
        if "gate_context" in kwargs:
            return None  # unavailable model opens the real manual fallback question
        return await original_plan_review(*args, **kwargs)
    wf.pi_agent.review_bioinfo_plan = review_plan
    wf.pi_agent.review_round_acceptance = AsyncMock(return_value=None)
    wf.pi_agent.select_best_directions = AsyncMock(return_value=None)
    wf.pi_agent.synthesize_round = synthesize
    wf.pi_agent.identify_data_needs = AsyncMock(return_value=[])
    wf.pi_agent.generate_raw_direction_candidates = AsyncMock(return_value=[])
    wf.pi_agent.score_directions_with_evidence = AsyncMock(return_value=ExplorationReport())
    wf.bioinformatics_agent.generate_analysis_plan = generate_plan
    monkeypatch.setattr(interaction, "workflows", {state.id: wf})
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    monkeypatch.setattr(interaction, "send_analysis_json", AsyncMock())
    monkeypatch.setattr(interaction, "mark_gate_action_received", AsyncMock())
    wf._build_graph()
    task = asyncio.create_task(harness.run(state, timeout=15))
    answered = []
    provisional = []
    try:
        for _ in range(2000):
            if task.done():
                result = await task
                break
            current = getattr(wf, "_current_analysis_state", state)
            protocol = current.public_gate_protocol() or {}
            if protocol.get("ready"):
                row = next((r for r in current.escalations if r.status == "open" and r.id not in answered), None)
                if row is not None:
                    if row.gate == "round_acceptance" and not provisional:
                        saved = AnalysisState.model_validate_json(harness.snapshots[-1])
                        assert len(saved.round_results) == 1
                        assert saved.round_results[0].round_status == "partial"
                        assert saved.exploration_report is None
                        assert saved.round_loop.round_stop_recommendation.resume_stage == "stage2"
                        provisional.append(saved)
                        action = {"action": "continue"}
                    elif row.gate == "plan_review":
                        action = {"action": "approve"}
                    elif row.gate == "direction":
                        action = {"action": "select", "selections": []}
                    else:
                        action = {"action": "stop"}
                    await interaction._answer_escalation_locked(current.id, current, row, action=action)
                    answered.append(row.id)
            await asyncio.sleep(.005)
        else:
            raise AssertionError(f"Graph did not settle; gates={[(r.gate, r.status) for r in state.escalations]}")
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    final = result["analysis_state"]
    assert len(provisional) == 1
    assert final.current_round == 1
    assert wf.bioinformatics_agent.execution_count == 2, {"plan": final.current_plan, "stop": final.round_loop.round_stop_recommendation, "flags": {k: result.get(k) for k in ("failed_node", "should_continue", "human_stop_requested", "resume_stage2_same_round", "planning_stage", "planning_result")}, "decisions": [(r.gate, r.action) for r in final.gate_decision_records]}
    assert len(final.round_results) == 1
    assert final.round_results[0].pi_summary == "Settled stage2"
    assert final.round_results[0].pi_stop_recommendation is None
    assert final.exploration_report is not None
    assert [r.budget_scope for r in final.round_loop.additional_execution_dispatches] == ["r1:stage1", "r1:stage2"]
    assert wf.pi_agent.generate_raw_direction_candidates.await_count == 1
    durable = AnalysisState.model_validate_json(harness.snapshots[-1])
    assert len(durable.round_results) == 1
    assert durable.round_results[0].pi_summary == "Settled stage2"
