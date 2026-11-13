"""Text batch instruction and one-time revision injection."""
from __future__ import annotations

from types import SimpleNamespace

from backend.agents.bioinformatics.shared import inject_revised_plan_context
from backend.models.schemas import AnalysisPlan, AnalysisState, ResearchMandate


def _plan(plan_id="p2", body="# Plan\n\nRun the contrast."):
    return AnalysisPlan(
        id=plan_id, phase="innovation", stage="stage2",
        body=body, steps=[], status="approved",
        change_explanation="revised",
    )


def test_revision_body_is_injected_once_per_checkpoint_identity():
    plan = _plan()
    messages = []
    assert inject_revised_plan_context(messages, plan, "p1") is True
    assert inject_revised_plan_context(messages, plan, "p1") is False
    assert len(messages) == 1
    assert inject_revised_plan_context(messages, plan, "p2") is False
    assert len(messages) == 1


def test_text_batch_instruction_is_body_based_and_not_a_task_pipeline(
    monkeypatch,
):
    from backend.workflow.agent_nodes import bioinformatics_node

    monkeypatch.setattr(
        bioinformatics_node, "build_phase_instruction",
        lambda **kwargs: "PHASE", raising=False,
    )
    monkeypatch.setattr(
        bioinformatics_node, "sequencing_design_instruction",
        lambda state: "DESIGN", raising=False,
    )
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=2,
        current_plan=_plan(), initial_instruction="Study",
        analysis_phase="innovation", research_mandate=ResearchMandate(),
    )
    text = bioinformatics_node._text_batch_instruction(
        SimpleNamespace(), {}, state, state.current_plan, "stage2",
    )
    assert "Run the contrast." in text
    assert "plan_agent_tasks" not in text
    assert "legacy step pipeline" in text
    assert "Step 1" not in text
