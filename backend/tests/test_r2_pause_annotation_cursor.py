"""A Pause at annotation saves the current tool cursor with the committed runtime."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.agents.bioinformatics.executor_checkpoint import PendingToolCheckpoint
from backend.models.schemas import AnalysisState, TaskStatus
from backend.tests.test_r1_pause_wait_loop import _landing_workflow


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [TaskStatus.WAITING_ANNOTATION, TaskStatus.RUNNING])
async def test_pause_pairs_annotation_cursor_with_progress_since_initial_review(tmp_path, status):
    state = AnalysisState(user_id="owner", status=status)
    workflow = _landing_workflow(state)
    sandbox = SimpleNamespace(
        runtime_revision=1, save_session=AsyncMock(return_value=True),
        sync_runtime_persistence_state=lambda _: {"status": "current"},
        notebook_state=SimpleNamespace(save=MagicMock()),
    )
    workflow.sandbox = sandbox
    cursor = tmp_path / "cursor.json"

    async def save(name, *, extra_messages, pending_tool_calls, **kwargs):
        cursor.write_text(json.dumps({
            "generation": sandbox.runtime_revision,
            "call": extra_messages[-1]["tool_call_id"],
            "remaining": [call["id"] for call in pending_tool_calls],
        }))

    pending = PendingToolCheckpoint(
        tool_call_id="labels", tool_name="annotate_clusters", save=save,
        pending_tool_calls=[{"id": "labels"}, {"id": "inspect"}],
    )
    workflow.bioinformatics_agent = SimpleNamespace(
        _pause_turn_lock=asyncio.Lock(), pending_tool_checkpoint=pending,
    )
    await pending.checkpoint_now("review", result_text="waiting for review")
    # A nested supplementary turn changed the live runtime while the review
    # was open. The initial checkpoint now describes the previous generation.
    sandbox.runtime_revision += 1
    result = await workflow.pause(state.id, analysis_state=state)
    assert result["success"] and state.status == TaskStatus.PAUSED
    sandbox.save_session.assert_awaited_once()
    assert json.loads(cursor.read_bytes()) == {
        "generation": 2, "call": "labels", "remaining": ["labels", "inspect"],
    }
