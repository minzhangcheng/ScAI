"""The integration gate has its own PI direction budget."""

import pytest

from backend.constants import PI_DECIDE_SIGNAL
from backend.models.schemas import AnalysisPhase, AnalysisState
from backend.workflow import planning as planning_facade
from backend.workflow.planning_parts import pi as planning_pi
from backend.workflow.planning_parts import shared as planning_shared


def _directions(count: int = 5) -> list[dict]:
    return [{"direction": f"Direction {index}"} for index in range(1, count + 1)]


def _state() -> AnalysisState:
    state = AnalysisState(user_id="cap", initial_instruction="objective")
    state.current_round = 3
    state.max_rounds = 6
    state.analysis_phase = AnalysisPhase.INNOVATION
    state.user_chosen_direction = PI_DECIDE_SIGNAL
    state.integration_cycle = 1
    state.pending_integration = True
    state.integration_gate_candidates = _directions()
    return state


class _PI:
    async def select_integration_directions(self, analysis_state, candidates, correlation):
        return {
            "selected_directions": _directions(),
            "selection_rationale": "Five directions were considered.",
            "decision_outcome": "selected",
        }

    async def innovation_instruction(self, analysis_state, direction, notes=None):
        return {
            "pathology_tasks": [],
            "bioinformatics_tasks": [direction],
            "biochemistry_tasks": [],
            "literature_topics": [],
        }


class _Node:
    session_id = "integration-cap"
    pi_agent = _PI()


def test_integration_direction_cap_defaults_to_two_for_new_and_old_sessions():
    state = AnalysisState(user_id="cap")

    assert state.max_directions_per_integration == 2
    assert state.to_api_dict()["max_directions_per_integration"] == 2

    legacy_payload = AnalysisState(user_id="cap").model_dump(mode="json")
    legacy_payload.pop("max_directions_per_integration", None)
    restored = AnalysisState.model_validate(legacy_payload)
    assert restored.max_directions_per_integration == 2


def test_round_one_and_integration_budgets_are_independent():
    state = AnalysisState(user_id="cap")
    state.max_directions_per_gate = 1
    state.max_directions_per_integration = 3
    decision = {"selected_directions": _directions()}

    round_one, _ = planning_shared._selected_directions_within_budget(decision, state)
    integration, _ = planning_shared._selected_directions_within_budget(
        decision,
        state,
        limit=planning_shared._integration_direction_budget(state),
    )

    assert [item["direction"] for item in round_one] == ["Direction 1"]
    assert [item["direction"] for item in integration] == [
        "Direction 1",
        "Direction 2",
        "Direction 3",
    ]


def test_direction_budget_helpers_merge_defaults_and_explicit_overrides():
    from types import SimpleNamespace

    from backend.models.schemas import DEFAULT_MAX_DIRECTIONS_PER_INTEGRATION

    state = AnalysisState(user_id="cap")
    assert DEFAULT_MAX_DIRECTIONS_PER_INTEGRATION == 2
    assert planning_shared._direction_budget(state) == 0
    assert planning_shared._integration_direction_budget(state) == 2

    state.max_directions_per_gate = 0
    state.max_directions_per_integration = 0
    assert planning_shared._direction_budget(state) == 0
    assert planning_shared._integration_direction_budget(state) == 0

    state.max_directions_per_gate = 4
    state.max_directions_per_integration = 5
    assert planning_shared._direction_budget(state) == 4
    assert planning_shared._integration_direction_budget(state) == 5

    missing = SimpleNamespace()
    assert planning_shared._direction_budget(missing) == 0
    assert planning_shared._integration_direction_budget(missing) == 2
    assert planning_shared._direction_budget(
        SimpleNamespace(max_directions_per_integration=3),
        "max_directions_per_integration", 2,
    ) == 3
    assert planning_shared._direction_budget(
        SimpleNamespace(max_directions_per_integration=None),
        "max_directions_per_integration", 2,
    ) == 2
    assert planning_shared._direction_budget(
        SimpleNamespace(max_directions_per_integration="bad"),
        "max_directions_per_integration", 2,
    ) == 2
    assert planning_shared._direction_budget(
        SimpleNamespace(max_directions_per_integration=-3),
        "max_directions_per_integration", 2,
    ) == 0


@pytest.mark.asyncio
async def test_pi_selecting_five_integration_directions_enqueues_only_two():
    planning_pi.bind_facade(planning_facade)
    state = _state()
    ctx = {
        "analysis_state": state,
        "adjusted_instructions": None,
        "human_guidance": None,
    }

    await planning_pi.build_pi_instructions(_Node(), ctx, {"new_data_files": []})

    assert [item["direction"] for item in state.user_chosen_directions] == [
        "Direction 1",
        "Direction 2",
    ]
    assert state.directions_queue == [{"direction": "Direction 2"}]
    assert state.current_round_direction == "Direction 1"
    assert state.max_rounds == 5
    record = state.direction_selection_records[-1]
    assert record.phase == "integration"
    assert [item["direction"] for item in record.pi_selected] == [
        "Direction 1",
        "Direction 2",
    ]
    assert "Direction 3" in record.selection_rationale
    assert "cap of 2" in record.selection_rationale


@pytest.mark.asyncio
async def test_zero_integration_cap_enqueues_all_five_directions():
    planning_pi.bind_facade(planning_facade)
    state = _state()
    state.max_directions_per_integration = 0
    ctx = {
        "analysis_state": state,
        "adjusted_instructions": None,
        "human_guidance": None,
    }

    await planning_pi.build_pi_instructions(_Node(), ctx, {"new_data_files": []})

    directions = [item["direction"] for item in state.user_chosen_directions]
    assert directions == [
        "Direction 1",
        "Direction 2",
        "Direction 3",
        "Direction 4",
        "Direction 5",
    ]
    assert state.directions_queue == [
        {"direction": "Direction 2"},
        {"direction": "Direction 3"},
        {"direction": "Direction 4"},
        {"direction": "Direction 5"},
    ]
    assert state.current_round_direction == "Direction 1"
    assert state.max_rounds == 8
    record = state.direction_selection_records[-1]
    assert [item["direction"] for item in record.pi_selected] == directions
    assert state.integration_gate_candidates == []
