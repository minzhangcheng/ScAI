"""Read the analysis progress belonging to a captured graph checkpoint."""
from __future__ import annotations

import asyncio
import logging
import sqlite3
from copy import deepcopy
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone

from backend.models.schemas import AnalysisState, PlanDoc
from backend.utils.checkpoint import DurableJsonPlusSerializer

logger = logging.getLogger(__name__)

# These are session controls, not analysis progress. A rollback must not restore
# old credentials or undo settings the user changed while the run was stopped.
_CURRENT_CONTROLS = (
    "name", "lifecycle_generation", "state_version", "last_sync_timestamp",
    "max_rounds", "original_max_rounds", "round_wait_seconds",
    "max_directions_per_gate", "max_directions_per_integration",
    "plan_review_wait_seconds", "auto_approve_plans",
    "max_integration_cycles", "custom_prompts", "custom_models",
    "custom_temperatures", "agent_server_configs", "agent_vision_settings",
    "literature_config",
)

#: Choices the user made. A checkpoint only moves at graph-node boundaries, so
#: decisions taken inside a long node are newer than it. They stay with the
#: live session while the checkpoint and the session are in the same stage.
#: Pending human input and its uploads answer one gate, so across stages they
#: roll back with the paired state; uploaded files still live in ``data_files``.
_RECOVER_DECISION_FIELDS = (
    "annotation_state", "annotation_history", "annotation_record",
    "plan_docs", "active_plan_key", "execution_plan_key",
    "user_chosen_direction", "user_chosen_directions",
    "current_round_direction", "directions_queue",
    "active_direction_batch", "direction_selection_records",
    "final_report_requested",
    "species", "species_resolved", "species_input_info",
    "pending_human_input", "pending_uploaded_files",
)

#: User input and its visible history never live in the kernel namespace, so
#: rolling the runtime back cannot delete them. They always come from the live
#: session. Chat plan documents are kept with them: they pair with
#: ``chat_analysis_reviews``, so
#: ``_carry_chat_plans`` brings them back regardless of the recover stage.
_RECOVER_USER_INPUT_FIELDS = (
    "chat_messages", "chat_analysis_reviews",
    "realtime_messages", "data_files",
    "human_messages",
)


@dataclass(frozen=True)
class RecoverMerge:
    """The state Recover should save, and what it reopened and disclosed."""

    state: AnalysisState
    rolled_back_steps: list[dict]
    decisions_kept: bool


def same_recover_stage(current: AnalysisState, paired: AnalysisState) -> bool:
    """Whether the session is still in the stage its checkpoint captured."""
    return (
        current.current_round == paired.current_round
        and current.analysis_phase == paired.analysis_phase
        and current.integration_cycle == paired.integration_cycle
    )


def merge_recover_state(
    current: AnalysisState, paired: AnalysisState, *, revision: int,
) -> RecoverMerge:
    """Build the state to save when recovering to ``revision``'s pair.

    Progress follows the paired checkpoint: the restored kernel, executor and
    graph position never ran the newer round, code history or figures, so the
    session must not keep them. User input always comes from the live session,
    and so do Chat plan documents because they pair with the kept Chat review
    records. Decisions do too, but only while both states are in the same
    stage; plan steps ticked after the checkpoint return to pending. Neither
    argument is modified.
    """
    merged = paired.model_copy(deep=True)
    for name in _RECOVER_USER_INPUT_FIELDS:
        setattr(merged, name, deepcopy(getattr(current, name)))
    _carry_chat_plans(merged, current)
    decisions_kept = same_recover_stage(current, paired)
    if decisions_kept:
        for name in _RECOVER_DECISION_FIELDS:
            setattr(merged, name, deepcopy(getattr(current, name)))
    rolled_back_steps = roll_back_unexecuted_steps(
        merged, paired, revision=revision,
        # Across stages the restored kernel belongs to an earlier round: the
        # later work is reopened even when its tick preceded the last save.
        saved_at=(
            _last_saved_at(current.runtime_persistence)
            if decisions_kept else None
        ),
    )
    return RecoverMerge(
        state=merged,
        rolled_back_steps=rolled_back_steps,
        decisions_kept=decisions_kept,
    )


def _carry_chat_plans(merged: AnalysisState, current: AnalysisState) -> None:
    """Bring the live session's Chat plan documents into ``merged``.

    Chat plans pair with the Chat review records kept from the live session, so
    they follow them regardless of the recover stage. A paired plan with the
    same key is replaced in place, a plan absent from the pairing is appended
    in live-session order, and a paired plan the live session no longer has is
    left alone.
    """
    current_chat = {
        doc.key: doc for doc in current.plan_docs if doc.stage == "chat"
    }
    carried: set[str] = set()
    for index, doc in enumerate(merged.plan_docs):
        if doc.stage == "chat" and doc.key in current_chat:
            merged.plan_docs[index] = deepcopy(current_chat[doc.key])
            carried.add(doc.key)
    for doc in current.plan_docs:
        if doc.stage == "chat" and doc.key not in carried:
            merged.plan_docs.append(deepcopy(doc))
            carried.add(doc.key)


def _read_pair_state(current: AnalysisState, revision: int) -> AnalysisState | None:
    from backend.config import get_session_states
    from backend.utils.sandbox_parts.regular_save import GENERATION_PAIR_DIRNAME

    pair = get_session_states(current.id) / GENERATION_PAIR_DIRNAME / str(revision)
    path = pair / "checkpoints.sqlite"
    if not (path.is_file() and (pair / "state.json").is_file()):
        return None
    try:
        # Read the same root checkpoint selected by workflow.resume(), without
        # opening a workflow or allowing SQLite setup to modify the saved pair.
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            row = conn.execute(
                "SELECT type, checkpoint FROM checkpoints WHERE thread_id=? "
                "AND checkpoint_ns='' ORDER BY checkpoint_id DESC LIMIT 1",
                (current.id,),
            ).fetchone()
        if row is None:
            return None
        serde = DurableJsonPlusSerializer(allowed_json_modules=[
            ("backend.models.schemas", name)
            for name in ("AgentType", "AnalysisState", "AnalysisPhase",
                         "RoundResult", "TaskStatus", "MessageRole")
        ])
        checkpoint = serde.loads_typed(row)
        restored = checkpoint["channel_values"]["analysis_state"]
        if not isinstance(restored, AnalysisState):
            restored = AnalysisState.model_validate(restored)
        if restored.id != current.id or restored.user_id != current.user_id:
            raise ValueError("paired analysis identity does not match the session")
        if restored.lifecycle_generation not in (0, current.lifecycle_generation):
            raise ValueError("paired analysis belongs to a different lifecycle")
        restored = restored.model_copy(deep=True)
        controls = current.model_copy(deep=True)
        for name in _CURRENT_CONTROLS:
            setattr(restored, name, getattr(controls, name))
        # Until the pair's final declaration is published, retain the stale
        # projection so interruption before publication still requires recovery.
        restored.runtime_persistence = dict(current.runtime_persistence)
        return restored
    except Exception:
        logger.warning("[%s] Unusable paired analysis state", current.id, exc_info=True)
        return None


async def read_generation_pair_state(
    current: AnalysisState, *, revision: int,
) -> AnalysisState | None:
    return await asyncio.to_thread(_read_pair_state, current, revision)


def _last_saved_at(runtime_persistence: dict | None) -> datetime | None:
    raw = (runtime_persistence or {}).get("last_saved_at")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def _utc(value: datetime) -> datetime:
    """Normalize a tick or save timestamp for comparison.

    Today's records carry an offset; older naive records were written in the
    process's local zone, so interpret them there instead of assuming UTC.
    """
    if value.tzinfo is None:
        value = value.astimezone()
    return value.astimezone(timezone.utc)


def _ticked_before_save(
    doc: PlanDoc, step_number: int, saved_at: datetime | None,
) -> bool:
    if saved_at is None:
        return False
    tick_times = [
        tick.at for tick in doc.step_ticks if tick.step == step_number
    ]
    if not tick_times:
        return False
    # The earliest tick is the one that first checked this step. A later
    # re-tick adds detail but must not make pre-save execution look new.
    return min(_utc(value) for value in tick_times) <= _utc(saved_at)


def roll_back_unexecuted_steps(
    current: AnalysisState, paired: AnalysisState, *, revision: int,
    saved_at: datetime | None = None,
) -> list[dict]:
    """Reopen plan steps that the paired runtime revision never executed.

    Recover restores the kernel and graph position of an earlier revision but
    keeps the analysis state on disk, because the user's decisions -- the
    annotation confirmation, plan approvals and plan finishes -- are newer
    than that revision.  A step ticked after the revision, however, records
    work the restored kernel never did, so it returns to pending and the plan
    explains why.  A step whose full tick timestamp is at or before the
    runtime's ``last_saved_at`` was already executed before the saved kernel
    snapshot; it stays checked even when the paired graph checkpoint never saw
    the tick.  Older records without tick history keep the paired comparison.
    Finished plans are left alone: finishing is itself a decision, and
    reopening its steps would contradict the plan's own record.

    Returns the steps that were reopened, in document order, for the
    disclosure banner.
    """
    from backend.services import plan_book

    paired_checked: dict[str, set[int]] = {}
    for doc in paired.plan_docs:
        paired_checked[doc.key] = {
            view.number for view in plan_book.parse_steps(doc.markdown) if view.checked
        }

    rolled_back: list[dict] = []
    for doc in current.plan_docs:
        if doc.status not in ("approved", "executing"):
            continue
        seen = paired_checked.get(doc.key, set())
        reopened_any = False
        for view in plan_book.parse_steps(doc.markdown):
            if not view.checked or view.number in seen:
                continue
            if _ticked_before_save(doc, view.number, saved_at):
                continue
            reopened = plan_book.reopen(doc, view.number, revision=revision)
            rolled_back.append({
                "plan_key": doc.key,
                "step": reopened.number,
                "text": reopened.title,
            })
            reopened_any = True
        if (
            reopened_any
            and doc.status == "executing"
            and not any(view.checked for view in plan_book.parse_steps(doc.markdown))
        ):
            doc.status = "approved"
    return rolled_back
