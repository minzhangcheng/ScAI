"""Read the analysis progress belonging to a captured graph checkpoint."""
from __future__ import annotations

import asyncio
import logging
import sqlite3
from contextlib import closing

from backend.models.schemas import AnalysisState
from backend.utils.checkpoint import DurableJsonPlusSerializer

logger = logging.getLogger(__name__)

# These are session controls, not analysis progress. A rollback must not restore
# old credentials or undo settings the user changed while the run was stopped.
_CURRENT_CONTROLS = (
    "name", "lifecycle_generation", "state_version", "last_sync_timestamp",
    "max_rounds", "original_max_rounds", "round_wait_seconds",
    "max_directions_per_gate", "plan_review_wait_seconds", "auto_approve_plans",
    "max_integration_cycles", "custom_prompts", "custom_models",
    "custom_temperatures", "agent_server_configs", "agent_vision_settings",
    "literature_config",
)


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


def roll_back_unexecuted_steps(
    current: AnalysisState, paired: AnalysisState, *, revision: int,
) -> list[dict]:
    """Reopen plan steps that the paired runtime revision never executed.

    Recover restores the kernel and graph position of an earlier revision but
    keeps the analysis state on disk, because the user's decisions -- the
    annotation confirmation, plan approvals and plan finishes -- are newer
    than that revision.  A step ticked after the revision, however, records
    work the restored kernel never did, so it returns to pending and the plan
    explains why.  Finished plans are left alone: finishing is itself a
    decision, and reopening its steps would contradict the plan's own record.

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
