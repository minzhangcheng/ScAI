"""Tests for species inference integration in _pi_planning."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from backend.models.schemas import AnalysisState, TaskStatus
from backend.tests.split_facade import patch_facade
from backend.workflow.planning import PlanningMixin


def _build_mixin(inference_result):
    """Construct a minimal PlanningMixin instance with stubbed collaborators."""
    inst = PlanningMixin.__new__(PlanningMixin)
    inst.session_id = "s1"
    inst._species_event = asyncio.Event()
    inst._species_user_response = None
    inst._species_user_action = "submit"
    inst._species_prompt_id = None
    inst.pi_agent = SimpleNamespace(
        infer_species=AsyncMock(return_value=inference_result),
        infer_species_from_hint=AsyncMock(return_value=inference_result),
        reset_history=MagicMock(),
    )
    inst._send_message = AsyncMock()
    inst._send_state_sync = AsyncMock()
    inst._set_status = MagicMock(side_effect=lambda s, st: setattr(s, "status", st))
    inst._require_core_agent = AsyncMock(return_value=None)
    return inst


@pytest.mark.asyncio
@pytest.mark.parametrize("round_wait", [0, 30, -1])
async def test_species_state_restored_on_cancellation(monkeypatch, round_wait):
    """If wait_with_skip_time raises CancelledError, the saved species question must remain available after restart."""
    inst = _build_mixin({"confidence": "low", "suggestions": ["Mus musculus"]})
    state = AnalysisState(user_id="u", current_round=1)
    state.status = TaskStatus.RUNNING
    state.round_wait_seconds = round_wait

    async def _raise(event, wait_seconds, *a, **k):
        assert wait_seconds == -1
        raise asyncio.CancelledError()
    wstate = {"analysis_state": state}
    monkeypatch.setattr(
        "backend.workflow.planning_parts.pi.persist_species_prompt",
        AsyncMock(return_value=None),
    )
    with patch_facade("backend.workflow.planning", "wait_with_skip_time", _raise):
        with pytest.raises(asyncio.CancelledError):
            await PlanningMixin._pi_planning.__wrapped__(inst, wstate)
    assert state.species_input_info["source"] == "pi_inference"
    assert state.wait_input_reason and state.status == TaskStatus.WAITING_SPECIES_INPUT


@pytest.mark.asyncio
async def test_restored_pi_prompt_reasks_without_reinference(monkeypatch):
    """A frozen same-round prompt is re-published, not replaced by a new inference."""
    inst = _build_mixin({"confidence": "low", "suggestions": ["Mus musculus"]})
    state = AnalysisState(user_id="u", current_round=1)
    state.status = TaskStatus.RUNNING
    state.species_input_info = {
        "prompt_id": "prompt-1",
        "source": "pi_inference",
        "suggestions": ["Mus musculus"],
        "context": "original question",
        "round": 1,
        "attempt": 1,
    }
    seen = {}

    async def _hold(event, wait_seconds, *a, **k):
        seen.update(state.species_input_info or {})
        return False

    monkeypatch.setattr(
        "backend.workflow.planning_parts.pi.persist_species_prompt",
        AsyncMock(return_value=None),
    )
    with patch_facade("backend.workflow.planning", "wait_with_skip_time", _hold):
        from backend.workflow.planning_parts.pi import start_pi_planning
        await start_pi_planning(inst, {"analysis_state": state})

    inst.pi_agent.infer_species.assert_not_awaited()
    assert seen["prompt_id"] == "prompt-1"
    assert seen["source"] == "pi_inference"
    assert seen["context"] == "original question"
    assert state.species == "Mus musculus"


@pytest.mark.asyncio
async def test_explicit_skip_uses_default_candidate_without_model(monkeypatch):
    inst = _build_mixin({"confidence": "low", "suggestions": ["Mus musculus"]})
    state = AnalysisState(user_id="u", current_round=1)
    state.status = TaskStatus.RUNNING

    async def _skip(event, wait_seconds, *a, **k):
        assert state.species_input_info["source"] == "pi_inference"
        inst._species_user_action = "skip"
        inst._species_user_response = ""
        return True

    monkeypatch.setattr(
        "backend.workflow.planning_parts.pi.persist_species_prompt",
        AsyncMock(return_value=None),
    )
    with patch_facade("backend.workflow.planning", "wait_with_skip_time", _skip):
        from backend.workflow.planning_parts.pi import start_pi_planning
        await start_pi_planning(inst, {"analysis_state": state})

    assert state.species == "Mus musculus"
    assert state.species_resolved is True
    inst.pi_agent.infer_species_from_hint.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [asyncio.CancelledError, RuntimeError])
async def test_interrupted_hint_keeps_the_accepted_prompt(failure):
    from backend.workflow import planning
    from backend.workflow.planning_parts import pi
    pi.bind_facade(planning)
    owner = _build_mixin({})
    owner.pi_agent.infer_species_from_hint = AsyncMock(side_effect=failure)
    prompt = {"prompt_id": "p", "source": "pi_inference", "round": 1, "attempt": 1,
              "suggestions": [], "answered": True, "answer_action": "submit", "answer_input": "mouse"}
    state = AnalysisState(user_id="u", current_round=1, status=TaskStatus.RUNNING, species_input_info=prompt)
    with pytest.raises(failure):
        await pi.start_pi_planning(owner, {"analysis_state": state})
    assert state.species_input_info == prompt
    owner.pi_agent.infer_species.assert_not_awaited()
