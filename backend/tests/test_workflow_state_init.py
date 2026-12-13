"""Tests for make_initial_workflow_state planning_stage seeding."""
from backend.models.schemas import AnalysisState
from backend.tests.plan_support import bind_test_plan
from backend.workflow.state import make_initial_workflow_state


def _make_state_with_plan(stage: str) -> AnalysisState:
    s = AnalysisState(session_id="t", user_id="u", initial_instruction="x")
    bind_test_plan(s, stage=stage)
    return s


def test_planning_stage_seeded_from_approved_stage1_plan():
    s = _make_state_with_plan("stage1")
    ws = make_initial_workflow_state(s)
    assert ws["planning_stage"] == "stage1"
    assert ws["plan_approved"] is True


def test_planning_stage_seeded_from_approved_stage2_plan():
    s = _make_state_with_plan("stage2")
    ws = make_initial_workflow_state(s)
    assert ws["planning_stage"] == "stage2"
    assert ws["plan_approved"] is True


def test_planning_stage_defaults_to_full_when_no_plan():
    s = AnalysisState(session_id="t", user_id="u", initial_instruction="x")
    ws = make_initial_workflow_state(s)
    assert ws["planning_stage"] == "full"
    assert ws["plan_approved"] is False
