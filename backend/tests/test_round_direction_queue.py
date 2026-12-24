"""Round initialization must not consume directions that already ran.

O16: after integration-cycle direction selection, a direction completed in an
earlier batch could still sit in ``directions_queue``.  The next
``initialize_round`` matched and popped that stale entry as if it were the
pending direction, logging a misleading "consumed at round entry" transition.
"""
from __future__ import annotations

import logging

import pytest

from backend.models.schemas import AnalysisState, RoundResult, TaskStatus


def _state(
    *,
    round_results=None,
    queue=None,
    current_round_direction="",
    current_round=8,
):
    state = AnalysisState(user_id="owner-1")
    state.round_results = list(round_results or [])
    state.directions_queue = list(queue or [])
    state.current_round_direction = current_round_direction
    state.current_round = current_round
    return state


class _Harness:
    def __init__(self):
        from backend.workflow.core import SingleCellAnalysisWorkflow

        self.wf = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
        self.wf.session_id = "round-direction-queue"

        async def _noop(*args, **kwargs):
            return None

        def _set_status(state, status):
            state.status = status

        self.wf._send_message = _noop
        self.wf._send_state_sync = _noop
        self.wf._set_status = _set_status

    async def initialize(self, state, *, preserve_restore=False):
        return await self.wf._initialize_round({
            "analysis_state": state,
            "_preserve_round_on_initialize": preserve_restore,
        })


@pytest.mark.asyncio
async def test_initialize_round_drops_already_executed_direction_anywhere_in_queue():
    executed = "Does the metallothionein response drive DKO injury?"
    fresh = "What drives Kupffer cell expansion?"
    state = _state(
        round_results=[RoundResult(round_number=8, direction=executed)],
        queue=[
            {"direction": fresh},
            {"direction": f"  {executed.upper()}  "},
        ],
        current_round_direction=executed,
    )

    result = await _Harness().initialize(state)

    assert state.directions_queue == [{"direction": fresh}]
    assert state.current_round_direction == ""
    assert state.current_round == 9
    assert state.status == TaskStatus.RUNNING
    assert result["analysis_state"] is state
    assert result["current_round"] == 9


@pytest.mark.asyncio
async def test_executed_queue_head_is_discarded_not_consumed(caplog):
    executed = "Does the metallothionein response drive DKO injury?"
    fresh = "What drives Kupffer cell expansion?"
    state = _state(
        round_results=[RoundResult(round_number=8, direction=executed)],
        queue=[{"direction": executed}, {"direction": fresh}],
        current_round_direction=executed,
    )

    with caplog.at_level(logging.INFO):
        await _Harness().initialize(state)

    assert state.directions_queue == [{"direction": fresh}]
    assert "Direction consumed at round entry" not in caplog.text


@pytest.mark.asyncio
async def test_preserve_restore_leaves_queue_and_round_untouched():
    executed = "Does the metallothionein response drive DKO injury?"
    fresh = "What drives Kupffer cell expansion?"
    queue = [{"direction": executed}, {"direction": fresh}]
    state = _state(
        round_results=[RoundResult(round_number=8, direction=executed)],
        queue=[dict(item) for item in queue],
        current_round_direction=executed,
    )

    await _Harness().initialize(state, preserve_restore=True)

    assert state.directions_queue == queue
    assert state.current_round_direction == executed
    assert state.current_round == 8


@pytest.mark.asyncio
async def test_unexecuted_current_direction_is_still_consumed_at_round_entry():
    current = "Finish the pending mitochondrial audit"
    following = "Next direction"
    state = _state(
        queue=[{"direction": current}, {"direction": following}],
        current_round_direction=current,
    )

    await _Harness().initialize(state)

    assert state.directions_queue == [{"direction": following}]
    assert state.current_round_direction == ""
    assert state.current_round == 9

@pytest.mark.asyncio
async def test_executed_direction_match_shares_canonical_direction_key():
    # A11: queue cleanup must use normalize_direction_key (lower) rather than
    # the old casefold() copy. Non-ASCII case pairs such as "Straße" and
    # "STRASSE" are therefore distinct directions.
    executed = "Straße"
    variant = "STRASSE"
    fresh = "What drives Kupffer cell expansion?"
    state = _state(
        round_results=[RoundResult(round_number=8, direction=executed)],
        queue=[{"direction": variant}, {"direction": fresh}],
        current_round_direction=executed,
    )

    await _Harness().initialize(state)

    assert state.directions_queue == [{"direction": variant}, {"direction": fresh}]
