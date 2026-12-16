"""Recover must keep the decisions a user already made (0.69.23 D2).

The e2e run showed Recover restoring the runtime revision written at 17:46 but
losing the annotation confirmation (15:42), the finished r01-stage1 plan, and
the approved r01-stage2 plan.  The paired analysis state is read from the
checkpoint database, which only moves at graph-node boundaries, so a long
bioinformatics turn hides every decision made inside it.  Recovery then copies
that older state over the session and saves it.

The test drives the same path ``run_resume`` uses for a blocked forward resume:
read the paired state as the baseline, reopen the plan steps the runtime never
saw, keep every decision the user made, save, and restore the pair.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import uuid

import pytest

from backend.config import ensure_session_dirs, get_session_states
from backend.models.schema_parts.session import AnnotationConfirmationState
from backend.models.schemas import AnalysisState, TaskStatus
from backend.services import plan_book
from backend.services.generation_pair_state import (
    read_generation_pair_state,
    roll_back_unexecuted_steps,
)
from backend.services.session_store import async_save_session, ensure_session_loaded
from backend.state import sessions, workflows
from backend.utils.checkpoint import DurableJsonPlusSerializer
from backend.utils.runtime_apply import restore_generation_pair


def _write_checkpoint(session_id: str, state: AnalysisState, round_number: int) -> None:
    """Write the graph checkpoint captured when the node was entered."""
    states = get_session_states(session_id)
    states.mkdir(parents=True, exist_ok=True)
    serde = DurableJsonPlusSerializer(allowed_json_modules=[
        ("backend.models.schemas", name)
        for name in (
            "AgentType", "AnalysisState", "AnalysisPhase", "RoundResult",
            "TaskStatus", "MessageRole",
        )
    ])
    values = {
        "analysis_state": state,
        "current_round": round_number,
        "planning_stage": "full",
        "plan_approved": True,
        "should_continue": True,
    }
    kind, blob = serde.dumps_typed({
        "v": 1,
        "id": "checkpoint-1",
        "channel_values": values,
        "channel_versions": {},
        "versions_seen": {},
    })
    with sqlite3.connect(states / "checkpoints.sqlite") as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS checkpoints ("
            "thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
            "type TEXT, checkpoint BLOB)"
        )
        connection.execute("DELETE FROM checkpoints")
        connection.execute(
            "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?)",
            (session_id, "", "checkpoint-1", kind, blob),
        )


def _capture_pair(session_id: str, revision: int) -> None:
    """Write the generation pair the runtime save would commit."""
    states = get_session_states(session_id)
    pair = states / "generation" / str(revision)
    pair.mkdir(parents=True)
    shutil.copyfile(states / "checkpoints.sqlite", pair / "checkpoints.sqlite")
    (pair / "state.json").write_text(
        json.dumps({"session_id": session_id, "state_version": 12})
    )


@pytest.fixture(autouse=True)
def _isolate_registries():
    sessions.clear()
    workflows.clear()
    yield
    sessions.clear()
    workflows.clear()


@pytest.mark.asyncio
async def test_recover_keeps_decisions_and_rolls_back_later_progress():
    session_id = f"recover-{uuid.uuid4().hex[:8]}"
    ensure_session_dirs(session_id)

    state = AnalysisState(id=session_id, user_id="owner")
    state.current_round = 1
    state.status = TaskStatus.RUNNING
    state.annotation_state = AnnotationConfirmationState(
        pending=True, confirmed=False, tissue="liver",
    )
    stale = state.model_copy(deep=True)
    # The graph checkpoint froze here, when the node started.  Every decision
    # below happens inside the turn and therefore never reaches the checkpoint.
    _write_checkpoint(session_id, stale, 1)

    state.annotation_state.pending = False
    state.annotation_state.confirmed = True
    stage1 = plan_book.create_plan_doc(
        state, round_number=1, stage="stage1",
        markdown="# Stage 1\n\n## Steps\n1. Annotate the clusters\n",
    )
    plan_book.approve(stage1, by=["pi", "user"])
    plan_book.finish(stage1)
    stage2 = plan_book.create_plan_doc(
        state, round_number=1, stage="stage2",
        markdown="# Stage 2\n\n## Steps\n1. Score the cells\n",
    )
    plan_book.approve(stage2, by=["pi", "user"])
    await async_save_session(session_id, state, force=True)

    # Runtime save revision 57 captured the checkpoint as it stood above.
    _capture_pair(session_id, 57)

    # Progress made after that save must be rolled back by Recover.
    plan_book.tick(stage2, 1, "done", "Scored every cell")
    await async_save_session(session_id, state, force=True)
    assert plan_book.get_plan_doc(state, stage2.key).status == "executing"

    sessions.pop(session_id, None)
    workflows.pop(session_id, None)
    live = await ensure_session_loaded(session_id)
    assert live is not None

    # Exactly what run_resume does when forward resume is blocked.
    paired = await read_generation_pair_state(live, revision=57)
    assert paired is not None
    assert paired.annotation_state is not None
    # The checkpoint still says the annotation is pending: it only moves at
    # node boundaries.  The user's confirmation lives in the session and wins.
    assert paired.annotation_state.confirmed is False
    rolled_back = roll_back_unexecuted_steps(live, paired, revision=57)
    assert rolled_back == [
        {"plan_key": stage2.key, "step": 1, "text": "Score the cells"},
    ]
    assert live.annotation_state.confirmed is True
    await async_save_session(session_id, live, force=True)
    assert restore_generation_pair(
        session_id, revision=57, rolled_back_steps=rolled_back,
    ) is True

    sessions.pop(session_id, None)
    restored = await ensure_session_loaded(session_id)
    assert restored is not None
    assert restored.annotation_state is not None
    assert restored.annotation_state.confirmed is True
    restored_stage1 = plan_book.get_plan_doc(restored, stage1.key)
    assert restored_stage1 is not None
    assert restored_stage1.status == "finished"
    restored_stage2 = plan_book.get_plan_doc(restored, stage2.key)
    assert restored_stage2 is not None
    assert restored_stage2.status == "approved"
    assert "Rolled back on recover (runtime revision 57)" in restored_stage2.markdown
    assert "- [ ] 1. Score the cells" in restored_stage2.markdown
    pair_restore = restored.runtime_persistence["pair_restore"]
    assert pair_restore["rolled_back_steps"] == rolled_back


@pytest.mark.asyncio
async def test_recover_keeps_work_inside_a_finished_plan():
    """Finishing a plan is a user decision, so its ticked steps are not reopened."""
    session_id = f"recover-{uuid.uuid4().hex[:8]}"
    ensure_session_dirs(session_id)

    state = AnalysisState(id=session_id, user_id="owner")
    state.current_round = 1
    state.status = TaskStatus.RUNNING
    stale = state.model_copy(deep=True)
    _write_checkpoint(session_id, stale, 1)
    doc = plan_book.create_plan_doc(
        state, round_number=1, stage="stage1",
        markdown="# Stage 1\n\n## Steps\n1. Annotate the clusters\n",
    )
    plan_book.approve(doc, by=["pi", "user"])
    plan_book.tick(doc, 1, "done", "Annotated every cluster")
    plan_book.finish(doc)
    await async_save_session(session_id, state, force=True)
    _capture_pair(session_id, 58)

    sessions.pop(session_id, None)
    workflows.pop(session_id, None)
    live = await ensure_session_loaded(session_id)
    assert live is not None
    paired = await read_generation_pair_state(live, revision=58)
    assert paired is not None

    assert roll_back_unexecuted_steps(live, paired, revision=58) == []
    kept = plan_book.get_plan_doc(live, doc.key)
    assert kept is not None
    assert kept.status == "finished"
    assert "- [x] 1. Annotate the clusters" in kept.markdown
