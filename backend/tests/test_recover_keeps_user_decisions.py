"""Recover restores the paired runtime and keeps only explicit user choices.

Recover puts the kernel, the executor checkpoint, the graph position and the
workspace back to an earlier runtime revision.  Analysis progress therefore
belongs to the paired state, not to the newer session: leaving the newer
``current_round``, ``code_history``, ``analysis_log`` or figures beside a
restored kernel lets a later node run with a round the old kernel never saw.

Only two groups come from the live session:

* user input (chat and realtime history, chat review records, uploaded files,
  and recorded human interventions) never lives in the kernel
  namespace, so a rollback cannot delete it;
* decisions (annotation confirmation, plans and their approvals, directions,
  queued human input, report requests, species) made inside a long graph node
  never reached the checkpoint.  They are kept only while the checkpoint and
  the session are in the same round, phase and integration cycle; plan steps
  ticked after the checkpoint are reopened.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from unittest.mock import ANY

import pytest

from backend.config import ensure_session_dirs, get_session_plans, get_session_states
from backend.constants import PI_DECIDE_SIGNAL, VERSION
from backend.models.schema_parts.session import AnnotationConfirmationState
from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    CodeExecution,
    DataFile,
    PublicationFigure,
    TaskStatus,
)
from backend.services import chat_plans, plan_book
from backend.services.generation_pair_state import (
    merge_recover_state,
    read_generation_pair_state,
    same_recover_stage,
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


def _stale_persistence(committed: int, current: int) -> dict:
    return {
        "status": "live_dirty",
        "current_revision": current,
        "saved_revision": committed,
        "committed_revision": committed,
        "committed_source": "regular_save",
        "committed_digest": "a" * 64,
        "last_attempt_status": "succeeded",
        "last_attempt_revision": committed,
    }

@pytest.mark.asyncio
async def test_same_round_recover_keeps_decisions_and_restores_runtime_records():
    """A long node hides decisions; only the steps it ticked still roll back."""
    session_id = f"recover-{uuid.uuid4().hex[:8]}"
    ensure_session_dirs(session_id)

    paired = AnalysisState(id=session_id, user_id="owner", current_round=1)
    paired.status = TaskStatus.RUNNING
    paired.annotation_state = AnnotationConfirmationState(
        pending=True, confirmed=False, tissue="liver",
    )
    paired.code_history = [CodeExecution(code="early")]
    paired.publication_figures = []
    paired.chat_messages = [{"role": "user", "content": "old"}]
    paired_stage1 = plan_book.create_plan_doc(
        paired, round_number=1, stage="stage1",
        markdown="# Stage 1\n\n## Steps\n1. Annotate the clusters\n",
    )
    plan_book.approve(paired_stage1, by=["pi", "user"])
    plan_book.tick(paired_stage1, 1, "done", "Annotated every cluster")

    # Same round: the checkpoint froze at the node entrance, while the user
    # confirmed the annotation and moved the plan forward inside the turn.
    current = paired.model_copy(deep=True)
    current.annotation_state = AnnotationConfirmationState(
        pending=False, confirmed=True, tissue="liver",
    )
    plan_book.finish(plan_book.get_plan_doc(current, paired_stage1.key))
    stage2 = plan_book.create_plan_doc(
        current, round_number=1, stage="stage2",
        markdown="# Stage 2\n\n## Steps\n1. Score the cells\n",
    )
    plan_book.approve(stage2, by=["pi", "user"])
    plan_book.tick(stage2, 1, "done", "Scored every cell")
    current.code_history = [
        CodeExecution(code="early"),
        CodeExecution(code="late"),
    ]
    current.publication_figures = [
        PublicationFigure(
            id="fig-late", name="Late UMAP", description="made after the save",
            figure_type="umap", png_path="figures/late.png",
            pdf_path="figures/late.pdf",
        ),
    ]
    current.chat_messages = [
        {"role": "user", "content": "old"},
        {"role": "user", "content": "new"},
    ]

    merge = merge_recover_state(current, paired, revision=57)
    assert merge.decisions_kept is True
    assert merge.state.annotation_state.confirmed is True
    merged_stage2 = plan_book.get_plan_doc(merge.state, "r01-stage2")
    assert merged_stage2.status == "approved"
    assert "Rolled back on recover (runtime revision 57)" in merged_stage2.markdown
    assert [c.code for c in merge.state.code_history] == ["early"]
    assert merge.state.publication_figures == []
    assert [m["content"] for m in merge.state.chat_messages][-1] == "new"
    assert merge.rolled_back_steps == [
        {"plan_key": "r01-stage2", "step": 1, "text": ANY},
    ]
    # The merge never mutates the states it reads from.
    assert len(current.code_history) == 2
    assert current.annotation_state.confirmed is True
    assert len(current.publication_figures) == 1
    stored_stage2 = plan_book.get_plan_doc(current, "r01-stage2")
    assert "- [x] 1. Score the cells" in stored_stage2.markdown


def test_same_stage_recover_keeps_a_step_ticked_before_the_save():
    paired = AnalysisState(id="recover-before-save", user_id="owner", current_round=1)
    current = paired.model_copy(deep=True)
    current.runtime_persistence = {
        "last_saved_at": "2026-12-17T16:22:00+00:00",
    }
    doc = plan_book.create_plan_doc(
        current, round_number=1, stage="stage2",
        markdown="# Stage 2\n\n## Steps\n1. Score the cells\n",
    )
    plan_book.approve(
        doc, by=["pi"], at=datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc),
    )
    plan_book.tick(
        doc, 1, "done", "Scored before the save",
        at=datetime(2026, 12, 17, 16, 4, tzinfo=timezone.utc),
    )

    merge = merge_recover_state(current, paired, revision=57)

    kept = plan_book.get_plan_doc(merge.state, "r01-stage2")
    assert kept is not None
    assert plan_book.parse_steps(kept.markdown)[0].checked
    assert "Rolled back on recover" not in kept.markdown
    assert merge.rolled_back_steps == []


def test_same_stage_recover_reopens_a_step_ticked_after_the_save():
    paired = AnalysisState(id="recover-after-save", user_id="owner", current_round=1)
    current = paired.model_copy(deep=True)
    current.runtime_persistence = {
        "last_saved_at": "2026-12-17T16:22:00+00:00",
    }
    doc = plan_book.create_plan_doc(
        current, round_number=1, stage="stage2",
        markdown="# Stage 2\n\n## Steps\n1. Score the cells\n",
    )
    plan_book.approve(
        doc, by=["pi"], at=datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc),
    )
    plan_book.tick(
        doc, 1, "done", "Scored after the save",
        at=datetime(2026, 12, 17, 16, 23, tzinfo=timezone.utc),
    )

    merge = merge_recover_state(current, paired, revision=57)

    kept = plan_book.get_plan_doc(merge.state, "r01-stage2")
    assert not plan_book.parse_steps(kept.markdown)[0].checked
    assert "Rolled back on recover (runtime revision 57)" in kept.markdown
    assert merge.rolled_back_steps == [
        {"plan_key": "r01-stage2", "step": 1, "text": "Score the cells"},
    ]


def test_same_stage_recover_rolls_back_a_legacy_plan_without_tick_history():
    paired = AnalysisState(id="recover-legacy", user_id="owner", current_round=1)
    current = paired.model_copy(deep=True)
    current.runtime_persistence = {
        "last_saved_at": "2026-12-17T16:22:00+00:00",
    }
    doc = plan_book.create_plan_doc(
        current, round_number=1, stage="stage2",
        markdown="# Stage 2\n\n## Steps\n1. Score the cells\n",
    )
    plan_book.approve(
        doc, by=["pi"], at=datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc),
    )
    plan_book.tick(
        doc, 1, "done", "Scored",
        at=datetime(2026, 12, 17, 16, 4, tzinfo=timezone.utc),
    )
    # A plan saved before this release has no structured tick history.
    doc.step_ticks = []

    merge = merge_recover_state(current, paired, revision=57)

    kept = plan_book.get_plan_doc(merge.state, "r01-stage2")
    assert not plan_book.parse_steps(kept.markdown)[0].checked
    assert "Rolled back on recover (runtime revision 57)" in kept.markdown


def test_cross_round_recover_restores_paired_progress_and_keeps_history():
    session_id = f"recover-{uuid.uuid4().hex[:8]}"
    paired = AnalysisState(
        id=session_id, user_id="owner", current_round=1,
        execution_plan_key="r01-stage1",
    )
    paired.chat_messages = [{"role": "user", "content": "old"}]
    paired.data_files = [
        DataFile(
            id="file-early", filename="early.csv",
            file_path="/uploads/early.csv", section="sequencing",
            data_type="scrnaseq",
        ),
    ]
    current = paired.model_copy(deep=True)
    current.current_round = 3
    current.execution_plan_key = "r03-x"
    current.final_report_requested = True
    current.data_files = [
        *paired.data_files,
        DataFile(
            id="file-late", filename="late.csv",
            file_path="/uploads/late.csv", section="sequencing",
            data_type="scrnaseq",
        ),
    ]
    current.chat_messages = [
        {"role": "user", "content": "old"},
        {"role": "user", "content": "new"},
    ]

    merge = merge_recover_state(current, paired, revision=57)
    assert merge.decisions_kept is False
    assert merge.rolled_back_steps == []
    # Progress follows the paired runtime: the round, plan and report request
    # made after it were decisions for a stage that is no longer restored.
    assert merge.state.current_round == 1
    assert merge.state.execution_plan_key == "r01-stage1"
    assert merge.state.final_report_requested is False
    # User input is not runtime state and survives the rollback.
    assert [f.id for f in merge.state.data_files] == ["file-early", "file-late"]
    assert [m["content"] for m in merge.state.chat_messages] == ["old", "new"]
    assert paired.current_round == 1
    assert len(paired.data_files) == 1


def test_cross_stage_recover_keeps_chat_plans_and_their_next_key():
    """Chat plans are Chat history: they pair with the kept chat review records."""
    paired = AnalysisState(id="recover-chat", user_id="owner", current_round=1)
    chat_plans.open_chat_plan(
        paired, chat_plans.chat_plan_markdown(["Inspect the clusters"], request="clusters"),
    )  # chat-001, still open at the save point
    current = paired.model_copy(deep=True)
    current.current_round = 3
    workflow_doc = plan_book.create_plan_doc(
        current, round_number=3, stage="stage2", markdown="- Score the cells\n",
    )
    first = plan_book.get_plan_doc(current, "chat-001")
    plan_book.tick(first, 1, "done", "Clusters inspected")
    plan_book.finish(first)
    second = chat_plans.open_chat_plan(
        current, chat_plans.chat_plan_markdown(["Plot the markers"], request="markers"),
    )
    plan_book.tick(second, 1, "done", "Markers plotted")
    plan_book.finish(second)
    current.chat_analysis_reviews = [
        {"id": "chat_review_1", "plan_key": "chat-001"},
        {"id": "chat_review_2", "plan_key": "chat-002"},
    ]

    merge = merge_recover_state(current, paired, revision=57)

    assert merge.decisions_kept is False
    assert [doc.key for doc in merge.state.plan_docs] == ["chat-001", "chat-002"]
    assert plan_book.get_plan_doc(merge.state, workflow_doc.key) is None
    assert plan_book.get_plan_doc(merge.state, "chat-001").status == "finished"
    assert plan_book.get_plan_doc(merge.state, "chat-002").status == "finished"
    assert merge.rolled_back_steps == []
    keys = {doc.key for doc in merge.state.plan_docs}
    assert {r["plan_key"] for r in merge.state.chat_analysis_reviews} <= keys
    assert plan_book.next_plan_key(merge.state, round_number=1, stage="chat") == "chat-003"
    # Neither input changes.
    assert [doc.key for doc in paired.plan_docs] == ["chat-001"]
    assert plan_book.get_plan_doc(paired, "chat-001").status == "approved"


def test_cross_stage_recover_reopens_chat_steps_the_restored_kernel_never_ran():
    paired = AnalysisState(id="recover-chat-open", user_id="owner", current_round=1)
    current = paired.model_copy(deep=True)
    current.current_round = 3
    current.runtime_persistence = {
        "last_saved_at": "2099-01-01T00:00:00+00:00",
    }
    paired.runtime_persistence = dict(current.runtime_persistence)
    doc = chat_plans.open_chat_plan(
        current,
        chat_plans.chat_plan_markdown(["Plot the markers", "Summarise"], request="markers"),
    )
    plan_book.tick(
        doc, 1, "done", "Markers plotted",
        at=datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc),
    )

    merge = merge_recover_state(current, paired, revision=57)

    assert merge.decisions_kept is False
    assert merge.rolled_back_steps == [
        {"plan_key": "chat-001", "step": 1, "text": "Plot the markers"},
    ]
    kept = plan_book.get_plan_doc(merge.state, "chat-001")
    assert not plan_book.parse_steps(kept.markdown)[0].checked
    assert "Rolled back on recover (runtime revision 57)" in kept.markdown
    assert plan_book.parse_steps(doc.markdown)[0].checked  # current untouched


def test_cross_stage_recover_drops_queued_input_with_the_later_decisions():
    """Queued input answers one gate; an earlier stage must not consume it."""
    paired = AnalysisState(id="recover-pending", user_id="owner", current_round=1)
    paired.pending_human_input = PI_DECIDE_SIGNAL
    current = paired.model_copy(deep=True)
    current.current_round = 3
    current.directions_queue = [{"direction": "T-cell exhaustion", "notes": ""}]
    current.pending_human_input = json.dumps(["T-cell exhaustion"])
    current.pending_uploaded_files = [
        {"filename": "notes.txt", "file_path": "/uploads/notes.txt"},
    ]
    current.data_files = [
        DataFile(
            id="file-notes", filename="notes.txt", file_path="/uploads/notes.txt",
            section="sequencing", data_type="scrnaseq",
        ),
    ]
    current.human_messages = [{
        "timestamp": "2026-12-17T10:00:00", "message": "T-cell exhaustion",
        "target_agent": None, "uploaded_files": [],
    }]

    merge = merge_recover_state(current, paired, revision=57)

    assert merge.decisions_kept is False
    # The pending answer follows the save point, together with the directions.
    assert merge.state.pending_human_input == PI_DECIDE_SIGNAL
    assert merge.state.pending_uploaded_files == []
    assert merge.state.directions_queue == []
    # The uploaded file and the visible record stay.
    assert [f.id for f in merge.state.data_files] == ["file-notes"]
    assert merge.state.human_messages == current.human_messages
    assert current.pending_human_input == json.dumps(["T-cell exhaustion"])


def test_same_stage_recover_keeps_recorded_human_interventions_and_chat_reviews():
    """Interventions and chat reviews are user-visible records, not runtime state."""
    session_id = f"recover-{uuid.uuid4().hex[:8]}"
    paired = AnalysisState(id=session_id, user_id="owner", current_round=1)
    paired.human_messages = []
    paired.pending_human_input = None
    paired.pending_uploaded_files = []
    paired.chat_analysis_reviews = []

    current = paired.model_copy(deep=True)
    current.human_messages = [
        {
            "timestamp": "2026-12-16T10:00:00",
            "message": "Focus the next round on the T-cell compartment.",
            "target_agent": "bioinformatics",
            "uploaded_files": [],
        },
    ]
    current.pending_human_input = "Check the exhausted T-cell signature next."
    current.pending_uploaded_files = [
        {"filename": "review-notes.txt", "file_path": "/uploads/review-notes.txt"},
    ]
    current.chat_analysis_reviews = [
        {"id": "chat_review_1", "status": "completed", "request": "review the plot"},
    ]

    merge = merge_recover_state(current, paired, revision=57)

    assert merge.decisions_kept is True
    assert merge.state.human_messages == current.human_messages
    assert merge.state.pending_human_input == "Check the exhausted T-cell signature next."
    assert merge.state.pending_uploaded_files == current.pending_uploaded_files
    assert merge.state.chat_analysis_reviews == current.chat_analysis_reviews


@pytest.mark.parametrize(
    ("round_number", "phase", "cycle", "expected"),
    [
        (1, AnalysisPhase.EXPLORATION, 0, True),
        (2, AnalysisPhase.EXPLORATION, 0, False),
        (1, AnalysisPhase.INNOVATION, 0, False),
        (1, AnalysisPhase.EXPLORATION, 1, False),
    ],
)
def test_same_recover_stage_compares_round_phase_and_cycle(
    round_number, phase, cycle, expected,
):
    paired = AnalysisState(
        id="recover-stage", user_id="owner",
        current_round=1, analysis_phase=AnalysisPhase.EXPLORATION,
        integration_cycle=0,
    )
    current = paired.model_copy(deep=True)
    current.current_round = round_number
    current.analysis_phase = phase
    current.integration_cycle = cycle
    assert same_recover_stage(current, paired) is expected


@pytest.mark.asyncio
async def test_recover_route_applies_merge_and_records_flag(monkeypatch):
    """The forward-resume route saves the merged state before restoring the pair."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from backend.routes import lifecycle
    from backend.utils import runtime_apply

    session_id = f"recover-{uuid.uuid4().hex[:8]}"
    ensure_session_dirs(session_id)
    states = get_session_states(session_id)
    pair = states / "generation" / "44"
    pair.mkdir(parents=True)

    paired = AnalysisState(
        id=session_id, user_id="u1", current_round=1, scai_version=VERSION,
    )
    paired.status = TaskStatus.RUNNING
    paired.annotation_state = AnnotationConfirmationState(
        pending=True, confirmed=False, tissue="liver",
    )
    paired.code_history = [CodeExecution(code="early")]
    _write_checkpoint(session_id, paired, 1)
    shutil.copyfile(states / "checkpoints.sqlite", pair / "checkpoints.sqlite")
    (pair / "state.json").write_text(json.dumps({
        "session_id": session_id,
        "runtime_persistence": _stale_persistence(44, 44) | {"status": "current"},
    }))
    runtime_apply._live_pkl(session_id).write_bytes(b"committed")

    current = paired.model_copy(deep=True)
    current.status = TaskStatus.PAUSED
    current.runtime_persistence = _stale_persistence(44, 61)
    current.annotation_state = AnnotationConfirmationState(
        pending=False, confirmed=True, tissue="liver",
    )
    current.code_history = [
        CodeExecution(code="early"),
        CodeExecution(code="late"),
    ]
    current.chat_messages = [
        {"role": "user", "content": "old"},
        {"role": "user", "content": "new"},
    ]
    current.data_files = [
        DataFile(
            id="file-late", filename="late.csv",
            file_path="/uploads/late.csv", section="sequencing",
            data_type="scrnaseq",
        ),
    ]
    current.publication_figures = [
        PublicationFigure(
            id="fig-late", name="Late UMAP", description="made after the save",
            figure_type="umap", png_path="figures/late.png",
            pdf_path="figures/late.pdf",
        ),
    ]
    stage1 = plan_book.create_plan_doc(
        current, round_number=1, stage="stage1",
        markdown="# Stage 1\n\n## Steps\n1. Annotate the clusters\n",
    )
    plan_book.approve(stage1, by=["pi", "user"])
    plan_book.tick(stage1, 1, "done", "Annotated every cluster")
    plan_book.finish(stage1)
    stage2 = plan_book.create_plan_doc(
        current, round_number=1, stage="stage2",
        markdown="# Stage 2\n\n## Steps\n1. Score the cells\n",
    )
    plan_book.approve(stage2, by=["pi", "user"])
    plan_book.tick(stage2, 1, "done", "Scored every cell")
    monkeypatch.setitem(sessions, session_id, current)
    monkeypatch.setattr(
        lifecycle, "require_session_ownership", AsyncMock(return_value=current),
    )
    monkeypatch.setattr(lifecycle, "assert_recovery_clear", lambda *a, **k: None)
    sent = AsyncMock(return_value=True)
    monkeypatch.setattr(lifecycle, "send_analysis_json", sent)

    await lifecycle.run_analysis(
        session_id, SimpleNamespace(state=SimpleNamespace(user_id="u1")),
    )

    assert sessions[session_id] is current
    assert current.annotation_state.confirmed is True
    assert [c.code for c in current.code_history] == ["early"]
    assert current.publication_figures == []
    assert current.current_round == 1
    assert [m["content"] for m in current.chat_messages][-1] == "new"
    assert [f.id for f in current.data_files] == ["file-late"]
    persisted = json.loads(
        (states / f"{session_id}_state.json").read_text(encoding="utf-8")
    )
    pair_restore = persisted["runtime_persistence"]["pair_restore"]
    assert pair_restore["decisions_kept"] is True
    assert pair_restore["restored_revision"] == 44
    assert pair_restore["rolled_back_steps"] == [
        {"plan_key": "r01-stage2", "step": 1, "text": "Score the cells"},
    ]
    rendered = (get_session_plans(session_id) / "r01-stage2.md").read_text(
        encoding="utf-8",
    )
    assert "Rolled back on recover (runtime revision 44)" in rendered
    plan_events = [
        call.args[1]
        for call in sent.await_args_list
        if len(call.args) > 1 and call.args[1].get("type") == "plan_updated"
    ]
    assert len(plan_events) == 1
    assert plan_events[0]["content"]["key"] == "r01-stage2"
    assert plan_events[0]["content"]["change"] == "rolled_back"
    assert plan_events[0]["content"]["done"] == 0


@pytest.mark.asyncio
async def test_announce_recovered_plans_dedupes_plan_keys(monkeypatch):
    from unittest.mock import AsyncMock

    from backend.routes.lifecycle_parts import run_resume
    from backend.services import plan_book

    state = AnalysisState(user_id="u")
    doc = plan_book.create_plan_doc(
        state, round_number=1, stage="stage2",
        markdown="1. Score the cells",
    )
    plan_book.approve(doc, by=["pi", "user"])
    plan_book.tick(doc, 1, "done", "Scored every cell")
    sent = AsyncMock(return_value=True)
    monkeypatch.setattr(
        run_resume, "send_analysis_json", sent, raising=False,
    )

    await run_resume._announce_recovered_plans("recover-dedupe", state, [
        {"plan_key": doc.key, "step": 1, "text": "Score the cells"},
        {"plan_key": "", "step": 2, "text": "ignored"},
        {"plan_key": doc.key, "step": 1, "text": "Score the cells"},
    ])

    assert sent.await_count == 1
    payload = sent.await_args.args[1]
    assert payload["type"] == "plan_updated"
    assert payload["content"]["key"] == doc.key
    assert payload["content"]["change"] == "rolled_back"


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

    merge = merge_recover_state(live, paired, revision=58)
    assert merge.decisions_kept is True
    assert merge.rolled_back_steps == []
    kept = plan_book.get_plan_doc(merge.state, doc.key)
    assert kept is not None
    assert kept.status == "finished"
    assert "- [x] 1. Annotate the clusters" in kept.markdown


@pytest.mark.asyncio
async def test_generation_pair_read_round_trips_step_ticks():
    session_id = f"recover-{uuid.uuid4().hex[:8]}"
    ensure_session_dirs(session_id)

    state = AnalysisState(id=session_id, user_id="owner", current_round=1)
    state.status = TaskStatus.RUNNING
    doc = plan_book.create_plan_doc(
        state, round_number=1, stage="stage2",
        markdown="# Stage 2\n\n## Steps\n1. Score the cells\n",
    )
    plan_book.approve(
        doc, by=["pi"], at=datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc),
    )
    plan_book.tick(
        doc, 1, "done", "Scored",
        at=datetime(2026, 12, 17, 16, 4, tzinfo=timezone.utc),
    )
    _write_checkpoint(session_id, state, 1)
    await async_save_session(session_id, state, force=True)
    _capture_pair(session_id, 57)
    sessions.pop(session_id, None)
    workflows.pop(session_id, None)
    live = await ensure_session_loaded(session_id)
    assert live is not None

    paired = await read_generation_pair_state(live, revision=57)

    assert paired is not None
    assert paired.plan_docs[0].step_ticks == state.plan_docs[0].step_ticks
