"""Exercise the paused model gates under an independent process watchdog."""
import asyncio
from unittest.mock import patch

import pytest

from backend.constants import GATE_ROUND_WAIT
from backend.models.schemas import AnalysisState, GateDecision, ResearchMandate, TaskStatus
from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate, gate_context
from backend.tests.test_phase1_nonlegacy_gate_flow import _gate_workflow, _plan, _plan_workflow
from backend.tests.test_r1_pause_wait_loop import _run_with_watchdog


async def _exercise(gate):
    is_plan = gate == "plan_review"
    state = AnalysisState(user_id="owner", current_round=1, plan_format="text",
                          status=TaskStatus.PAUSED, research_mandate=ResearchMandate(objective="x", autonomy="tiered"))
    decision = GateDecision(gate=gate, outcome="decide", action={"action": "approve" if is_plan else "continue"},
                            rationale="ok")
    state.current_plan = _plan()
    stage = "stage1" if is_plan else "round"
    begin_gate_context(state, gate, round_number=1, stage=stage, plan_id=state.current_plan.id if is_plan else None)
    bind_gate_mandate(state, gate)
    graph = {"analysis_state": state, "planning_stage": stage}
    wf = _plan_workflow(decision) if is_plan else _gate_workflow(decision, "review_round_acceptance")
    wf._pause_event.set()
    model = wf.pi_agent.review_bioinfo_plan if is_plan else wf.pi_agent.review_round_acceptance
    if is_plan:
        async_call = wf._nonlegacy_plan_review_gate(graph, state.current_plan, state, allow_legacy_approved=False)
    else:
        async_call = wf._nonlegacy_wait_gate(graph, state, GATE_ROUND_WAIT, gate,
                                              context=gate_context(state, gate), active_resolved=False)
    with patch("backend.workflow.synthesis_parts.phases.capture_decision_snapshot"):
        task = asyncio.create_task(async_call)
        for _ in range(4):
            await asyncio.sleep(0.02)
            assert not task.done() and model.await_count == 0
        state.status = TaskStatus.RUNNING
        await asyncio.wait_for(task, 2)
        assert model.await_count == 1


def _child(gate):
    asyncio.run(_exercise(gate))


@pytest.mark.parametrize("gate", ["plan_review", "round_acceptance"])
def test_pause_gates_model_until_the_persisted_status_changes(gate):
    _run_with_watchdog(_child, gate)
