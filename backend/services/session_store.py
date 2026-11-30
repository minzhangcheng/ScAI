"""Session persistence: memory cache + atomic disk writes.

Extracted from backend/main.py. Public API:
  - save_session_to_disk(session_id, state)   # sync write, event-loop thread
  - async_save_session(session_id, state, force=False)  # throttled async write
  - load_session_from_disk(session_id) -> AnalysisState | None
  - ensure_session_loaded(session_id) -> AnalysisState | None
  - list_saved_sessions() -> list[dict]
  - update_session_cache(session_id, state)
  - touch_session(session_id)
  - notify_reconnect(session_id)       # close the socket after a commit only
  - pause_and_restart_ws(session_id, state)  # compatibility shell
"""
import asyncio
import json
import logging
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import (
    SESSION_DIR,
    get_session_states,
    get_session_metadata_path,
    resolve_session_metadata_path,
)
from backend.constants import WaitInputReason
from backend.models.schemas import AnalysisState, TaskStatus, DEFAULT_ROUND_WAIT_SECONDS
from backend.utils.blob_store import externalize_blobs, inline_blobs
from backend.utils.files import validate_session_id
from backend.utils.asyncio_tasks import (
    await_with_deferred_cancellation,
    run_in_owned_thread,
    submit_owned_thread,
)
from backend.services.state_transaction import (
    durable_state_commit_confirmed,
    mark_state_commit_confirmed,
)
from backend.utils.websocket_delivery import (
    json_safe_payload,
    strip_realtime_media_blob_references,
    strip_nested_binary_payload,
)
from backend.services.runtime_persistence_projection import (
    apply_runtime_persistence_projection,
    project_runtime_persistence,
)
from backend.state import (
    sessions, state_lock, session_access_times, last_save_times,
)

logger = logging.getLogger(__name__)

_MIN_SAVE_INTERVAL = 5.0
_FORCE_SAVE_STATUSES = frozenset({
    TaskStatus.COMPLETED, TaskStatus.FAILED,
    TaskStatus.WAITING_INPUT, TaskStatus.WAITING_ANNOTATION,
    TaskStatus.GENERATING_REPORT, TaskStatus.PAUSED,
})

# Session-level recovery block when AnalysisState cannot be loaded for display.
# Checked by assert_recovery_clear(session_id=...) as a fail-closed fallback.
_recovery_blocked_sessions: set[str] = set()
_TERMINAL_STATUSES = frozenset({
    TaskStatus.FAILED,
    TaskStatus.COMPLETED,
})

_PUBLICATION_RECOVERY_FIELDS = frozenset({
    "png_path",
    "pdf_path",
    "png_base64",
    "render_sha256",
    "preview_sha256",
    "pdf_sha256",
    "producer_status",
    "is_published_head",
    "supersedes_id",
    "revision_of_id",
})


def _merge_publication_recovery(
    live_state: AnalysisState,
    before_recovery: AnalysisState,
    recovered_state: AnalysisState,
) -> None:
    """Apply only transaction-owned changes to an existing live state.

    The disk copy is the authority for crash journals, but not for unrelated
    in-memory edits made since its last throttled save. In particular,
    ``is_current`` and invalidation metadata must never be rolled back here.
    """
    before_by_id = {
        str(item.id): item for item in before_recovery.publication_figures
    }
    live_by_id = {str(item.id): item for item in live_state.publication_figures}
    for recovered in recovered_state.publication_figures:
        record_id = str(recovered.id)
        live = live_by_id.get(record_id)
        before = before_by_id.get(record_id)
        if live is None:
            # Only a record reconstructed by recovery is itself part of the
            # transaction delta.  An unchanged disk-only record must not
            # repopulate a live list that deliberately no longer contains it.
            if before is not None:
                continue
            copied = recovered.model_copy(deep=True)
            live_state.publication_figures.append(copied)
            live_by_id[record_id] = copied
            continue
        for field in _PUBLICATION_RECOVERY_FIELDS:
            recovered_value = getattr(recovered, field, None)
            if before is not None and getattr(before, field, None) == recovered_value:
                continue
            setattr(live, field, recovered_value)

    live_legacy_ids = {
        str(item.id) for item in (live_state.legacy_artifacts or [])
    }
    for recovered in recovered_state.legacy_artifacts or []:
        if str(recovered.id) in live_legacy_ids:
            continue
        live_state.legacy_artifacts.append(recovered.model_copy(deep=True))
        live_legacy_ids.add(str(recovered.id))
    recovered_version = recovered_state.artifact_registry_version
    if recovered_version is not None:
        live_version = live_state.artifact_registry_version
        live_state.artifact_registry_version = max(
            int(live_version or 0), int(recovered_version)
        )



def clear_recovery_blocked(
    session_id: str,
    state: AnalysisState | None = None,
) -> bool:
    """Clear recovery block after a clean successful recovery.

    Discards the session-level marker and, when state is available, clears
    ``recovery_blocked`` plus ``snapshot_transaction.recovery_error`` without
    removing other restore/capture fields. Returns True if state was mutated
    (caller should persist).
    """
    _recovery_blocked_sessions.discard(session_id)
    if state is None:
        return False
    mutated = False
    if getattr(state, "recovery_blocked", False):
        state.recovery_blocked = False
        mutated = True
    tx = state.snapshot_transaction
    if isinstance(tx, dict) and "recovery_error" in tx:
        cleaned = {k: v for k, v in tx.items() if k != "recovery_error"}
        state.snapshot_transaction = cleaned or None
        mutated = True
    return mutated


async def _persist_recovery_marker(session_id: str, state: AnalysisState) -> None:
    """Persist recovery_blocked / cleared marker to session.json (best-effort)."""
    try:
        await _persist_dump_under_lifecycle(session_id, state)
    except Exception:
        logger.exception(
            "Session %s: failed to persist recovery marker",
            session_id,
        )


def _reconcile_checkpoint_continuation_state(state: AnalysisState) -> bool:
    """Lightweight no-kernel catalog/live-state reconciliation.

    Missing/corrupt blobs are truthfully unavailable.  Durable/registered live
    state is downgraded to pending until the first kernel start verifies the
    committed runtime token, scope, signature, aliases, and object identity.
    """
    try:
        from backend.services.adata_checkpoints import (
            mark_runtime_reconciliation_pending,
            reconcile_catalog_availability,
        )
        from backend.utils.runtime_apply import _live_pkl

        runtime_available = bool(_live_pkl(state.id).exists())
        changed = reconcile_catalog_availability(
            state,
            verify_digests=False,
            runtime_available=runtime_available,
        )
        changed = (
            mark_runtime_reconciliation_pending(
                state, runtime_available=runtime_available,
            )
            or changed
        )
        return changed
    except Exception:
        logger.exception(
            "Session %s: checkpoint continuation reconciliation failed",
            getattr(state, "id", "?"),
        )
        return False


def assert_recovery_clear(state: AnalysisState | None = None, *, session_id: str | None = None) -> None:
    """Raise if snapshot recovery left mutations blocked.

    Call before workflow construction, lifecycle start/resume, WebSocket resume,
    or kernel start. An unresolved/tampered APPLYING journal or unexpected
    recovery exception sets ``recovery_blocked`` and must prevent forward
    execution.
    """
    from backend.services.legacy_state_sanitizer import RecoveryBlockedError

    sid = session_id
    if state is None and sid:
        state = sessions.get(sid)
    if state is not None:
        sid = sid or getattr(state, "id", None) or getattr(state, "session_id", None)
    if sid:
        # A crash can occur after the legacy restore journal reaches APPLYING
        # but before recovery_blocked is projected into session.json. Consult
        # the journal directly so kernel-only and pre-load entry points cannot
        # advance through that window.
        from backend.services.legacy_state_sanitizer import (
            has_unfinished_restore_journal,
        )

        if has_unfinished_restore_journal(str(sid)):
            raise RecoveryBlockedError(
                "RECOVERY_BLOCKED: Unresolved restore journal blocks forward "
                "execution; the previous version must finish or roll it back."
            )
    if sid and sid in _recovery_blocked_sessions:
        raise RecoveryBlockedError(
            "RECOVERY_BLOCKED: Unresolved restore journal blocks forward "
            "execution; the previous version must finish or roll it back."
        )
    if state is not None and getattr(state, "recovery_blocked", False):
        raise RecoveryBlockedError(
            "RECOVERY_BLOCKED: Unresolved restore journal blocks forward "
            "execution; the previous version must finish or roll it back."
        )


def _write_session_json(session_id: str, json_str: str) -> None:
    try:
        session_file = get_session_metadata_path(session_id)
        session_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(session_file.parent, 0o700)
        fd, tmp_path = tempfile.mkstemp(
            suffix=".json.tmp", prefix=f"{session_id}_", dir=session_file.parent,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json_str)
                f.flush()
                os.fsync(f.fileno())
            # Session metadata can contain encrypted credentials and private
            # analysis content.  App-layer ownership checks do not protect it
            # from other local OS users, so preserve mkstemp's owner-only mode.
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, session_file)
            os.chmod(session_file, 0o600)
            try:
                directory_fd = os.open(
                    str(session_file.parent),
                    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
                )
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                # Some non-POSIX filesystems do not expose directory fsync. The
                # file itself is already fsynced; retain compatibility there.
                pass
            logger.info(f"Session {session_id} saved to disk")
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
    except Exception:
        logger.exception(f"Failed to save session {session_id}")
        raise


def _blob_dir_for(session_id: str) -> Path:
    return get_session_metadata_path(session_id).parent / "blobs"


def _preserve_legacy_preview_digests(
    source_state: AnalysisState, durable_dump: dict
) -> None:
    """Carry a verifiable legacy preview identity across binary stripping."""
    if source_state.artifact_registry_version is not None:
        return
    source_figures = source_state.publication_figures
    durable_figures = durable_dump.get("publication_figures")
    if not isinstance(source_figures, list) or not isinstance(durable_figures, list):
        return
    from backend.services.report.artifacts import preview_render_sha256

    for source_figure, durable_figure in zip(source_figures, durable_figures):
        if not isinstance(durable_figure, dict):
            continue
        if str(durable_figure.get("preview_sha256") or "").strip():
            continue
        source_preview = (
            source_figure.get("png_base64")
            if isinstance(source_figure, dict)
            else getattr(source_figure, "png_base64", None)
        )
        digest = preview_render_sha256(source_preview)
        if digest:
            durable_figure["preview_sha256"] = digest


def _strip_legacy_blob_references(value: Any, *, realtime: bool = False) -> Any:
    """Replace legacy media handles only inside durable realtime history."""
    if realtime:
        if isinstance(value, list):
            return [strip_realtime_media_blob_references(item) for item in value]
        return strip_realtime_media_blob_references(value)
    if isinstance(value, list):
        return [_strip_legacy_blob_references(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _strip_legacy_blob_references(
                item,
                realtime=(key == "realtime_messages"),
            )
            for key, item in value.items()
        }
    return value


def _runtime_persistence_projection(
    session_id: str,
    state: AnalysisState,
) -> Optional[tuple[Dict[str, Any], Dict[str, Any]]]:
    return project_runtime_persistence(
        get_session_states(session_id) / f"{session_id}_state.json",
        session_id,
        state,
    )


def refresh_runtime_persistence_projection(
    session_id: str,
    state: AnalysisState,
) -> Dict[str, Any]:
    """Refresh the mutable live projection without creating a second authority."""
    return apply_runtime_persistence_projection(
        get_session_states(session_id) / f"{session_id}_state.json",
        session_id,
        state,
    )


def _durable_state_dump(
    state: AnalysisState,
    *,
    session_id: Optional[str] = None,
) -> dict:
    """Create a detached, sanitized JSON dump without mutating live state."""
    # Totalize arbitrary realtime ``Any`` content before Pydantic serialization
    # while retaining the AnalysisState serializer that seals persisted secrets.
    safe_messages = []
    for message in state.realtime_messages:
        safe_content = json_safe_payload(
            getattr(message, "content", None),
            strip_binary=True,
        )
        if hasattr(message, "model_copy"):
            safe_messages.append(message.model_copy(
                deep=False,
                update={"content": safe_content},
            ))
        elif isinstance(message, dict):
            safe_messages.append({**message, "content": safe_content})
        else:
            safe_messages.append(json_safe_payload(message, strip_binary=True))

    updates: Dict[str, Any] = {"realtime_messages": safe_messages}
    if session_id:
        projection = _runtime_persistence_projection(session_id, state)
        if projection is not None:
            updates["runtime_persistence"], updates["sandbox_state"] = projection
    prepared_state = state.model_copy(
        deep=False,
        update=updates,
    )
    sanitized_state = strip_nested_binary_payload(prepared_state)
    if not isinstance(sanitized_state, AnalysisState):
        raise TypeError("durable state copier returned an unexpected model")
    durable_dump = sanitized_state.model_dump(mode="json")
    _preserve_legacy_preview_digests(state, durable_dump)
    return _strip_legacy_blob_references(durable_dump)


def _externalize_and_write(session_id: str, dumped: dict) -> None:
    """Externalize blobs to disk and write the session JSON. Blocking I/O —
    async callers must invoke this via ``run_in_owned_thread`` so large base64
    blob writes do not stall the event loop."""
    from backend.services.session_lifecycle import (
        assert_dump_writable,
        lifecycle_file_lock,
    )

    with lifecycle_file_lock(session_id):
        assert_dump_writable(session_id, dumped)
        externalized = externalize_blobs(dumped, _blob_dir_for(session_id))
        _write_session_json(session_id, json.dumps(externalized, ensure_ascii=False))


async def _drain_durable_write(session_id: str, dumped: dict) -> None:
    """Drain one prepared dump, recording the durable outcome on cancellation.

    The write is submitted synchronously, so a cancellation delivered after
    that (queued or already running) is *not* "not started": wait for the
    executor's final result.  A successful write marks the propagated
    ``CancelledError`` as commit-confirmed so every caller's ``rollback(exc)``
    leaves the memory copy exactly as it was written to disk; a failed write
    leaves it unmarked and therefore rolled back.
    """
    # Deliver a pending cancellation before handing work to the disk writer.
    await asyncio.sleep(0)
    write = submit_owned_thread(_externalize_and_write, session_id, dumped)
    try:
        await await_with_deferred_cancellation(write)
    except asyncio.CancelledError as exc:
        if write.done() and not write.cancelled() and write.exception() is None:
            mark_state_commit_confirmed(exc)
        raise


async def _persist_dump_under_lifecycle(
    session_id: str, state: AnalysisState
) -> None:
    """Unthrottled internal write serialized against delete and stale saves."""
    from backend.services.session_lifecycle import get_lifecycle_lock

    dumped = _durable_state_dump(state, session_id=session_id)
    async with get_lifecycle_lock(session_id):
        await _drain_durable_write(session_id, dumped)


def save_session_to_disk(session_id: str, state: AnalysisState) -> None:
    """Synchronous startup/test entrypoint guarded by the lifecycle file lock."""
    _externalize_and_write(
        session_id,
        _durable_state_dump(state, session_id=session_id),
    )


async def _async_save_session_under_lifecycle(
    session_id: str,
    state: AnalysisState,
    force: bool = False,
) -> bool:
    """Persist while the caller owns ``get_lifecycle_lock(session_id)``.

    Returns True after the disk write completes and False when the save was
    throttled.  Disk failures still raise.  The throttle timestamp is recorded
    only after the write finishes, and a session with no recorded write is
    never throttled.  A caller cancelled after the write reached the executor
    still receives the write's own outcome: a successful write is recorded in
    ``last_save_times`` and marks the propagated cancellation as
    commit-confirmed, a failed one does not.
    """
    from backend.services.session_lifecycle import assert_generation_writable

    assert_generation_writable(session_id, state)
    if not force and hasattr(state, "status") and state.status in _FORCE_SAVE_STATUSES:
        force = True
    now = time.monotonic()
    if not force:
        last = last_save_times.get(session_id)
        if last is not None and now - last < _MIN_SAVE_INTERVAL:
            logger.debug("Throttled save for %s", session_id)
            return False
    # model_dump on the event loop (snapshot the mutable model here to avoid
    # racing with in-place mutation); offload the blob writes + JSON write.
    dumped = _durable_state_dump(state, session_id=session_id)
    try:
        await _drain_durable_write(session_id, dumped)
    except asyncio.CancelledError as exc:
        if durable_state_commit_confirmed(exc):
            # The durable copy is in place; the next save must still be
            # throttled from this completion, not from a lost intent.
            last_save_times[session_id] = time.monotonic()
        raise
    # Record completion, not intent: a failed write must not suppress the next
    # retry, and the interval must start when the durable copy is available.
    last_save_times[session_id] = time.monotonic()
    return True


async def async_save_session(session_id: str, state: AnalysisState, force: bool = False) -> bool:
    from backend.services.session_lifecycle import get_lifecycle_lock

    async with get_lifecycle_lock(session_id):
        return await _async_save_session_under_lifecycle(
            session_id, state, force=force,
        )


def load_session_from_disk(session_id: str) -> Optional[AnalysisState]:
    try:
        session_file = resolve_session_metadata_path(session_id)
        if session_file and session_file.exists():
            with open(session_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            data = _strip_legacy_blob_references(data)
            data = inline_blobs(data, session_file.parent / "blobs")
            if not data.get("user_id"):
                logger.warning(f"Session {session_id} has empty user_id, refusing to load")
                return None
            state = AnalysisState(**data)
            refresh_runtime_persistence_projection(session_id, state)
            logger.info(f"Session {session_id} loaded from disk")
            return state
    except (OSError, json.JSONDecodeError, ValueError, KeyError):
        logger.exception(f"Failed to load session {session_id}")
    return None


async def update_session_cache(session_id: str, state: AnalysisState) -> None:
    from backend.services.session_lifecycle import (
        adopt_persisted_generation,
        get_lifecycle_lock,
    )

    async with get_lifecycle_lock(session_id):
        adopt_persisted_generation(state)
        async with state_lock:
            sessions[session_id] = state
            session_access_times[session_id] = time.time()


async def touch_session(session_id: str) -> None:
    async with state_lock:
        session_access_times[session_id] = time.time()


async def _get_cached_session(session_id: str) -> Optional[AnalysisState]:
    """Quick lock to read from the in-memory cache."""
    async with state_lock:
        cached = sessions.get(session_id)
        if cached is not None:
            session_access_times[session_id] = time.time()
        return cached


def _session_owner_identity_sync(session_id: str) -> Optional[str]:
    """Read only the durable owner identity; never sanitize or persist."""
    from backend.services.session_lifecycle import read_lifecycle_record

    try:
        record = read_lifecycle_record(session_id)
        if record and str(record.get("owner_id") or "").strip():
            return str(record["owner_id"])
    except Exception:
        pass
    cached = sessions.get(session_id)
    if cached is not None:
        return str(getattr(cached, "user_id", "") or "") or None
    try:
        session_file = resolve_session_metadata_path(session_id)
        if not session_file or not session_file.exists():
            return None
        with open(session_file, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return str(payload.get("user_id") or "") or None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


async def load_session_owner_identity(session_id: str) -> Optional[str]:
    """Pure ownership preflight for routes that load before checking auth."""
    validate_session_id(session_id)
    from backend.utils.asyncio_tasks import run_in_owned_thread

    return await run_in_owned_thread(_session_owner_identity_sync, session_id)


async def ensure_session_loaded_for_read(
    session_id: str,
) -> Optional[AnalysisState]:
    """Load a session for read-only endpoints, preferring the canonical cache."""
    validate_session_id(session_id)
    from backend.services.session_lifecycle import (
        SessionGoneError,
        adopt_persisted_generation,
        get_lifecycle_lock,
        read_lifecycle_record,
    )

    async with get_lifecycle_lock(session_id):
        lifecycle = read_lifecycle_record(session_id)
        if lifecycle and lifecycle.get("status") == "deleted":
            raise SessionGoneError(
                session_id,
                str(lifecycle.get("owner_id") or ""),
                int(lifecycle.get("generation") or 0),
            )
        if lifecycle and lifecycle.get("status") == "importing":
            return None
        cached = await _get_cached_session(session_id)
        if cached is not None:
            adopt_persisted_generation(cached)
            refresh_runtime_persistence_projection(session_id, cached)
            return cached

    return await ensure_session_loaded(session_id)


async def _install_loaded_session(
    session_id: str,
    loaded: AnalysisState,
) -> AnalysisState:
    """Atomically install a loaded state if not already cached."""
    async with state_lock:
        existing = sessions.get(session_id)
        if existing is not None:
            session_access_times[session_id] = time.time()
            return existing
        sessions[session_id] = loaded
        session_access_times[session_id] = time.time()
        return loaded




async def _recover_publication_transactions_on_load(
    session_id: str,
    state: AnalysisState,
) -> bool:
    """Recover figure pair/record journals from the latest durable state.

    The asyncio lock serializes callers in this process.  The synchronous helper
    then holds the shared lifecycle flock across latest-state load, transaction-ID
    merge, session fsync, and exact marker/GC.  Two workers therefore cannot each
    save a recovery derived from a stale pre-recovery AnalysisState.
    """
    from backend.services.session_lifecycle import get_lifecycle_lock

    async with get_lifecycle_lock(session_id):
        return await run_in_owned_thread(
            _recover_publication_transactions_under_file_lock,
            session_id,
            state,
        )


def _recover_publication_transactions_under_file_lock(
    session_id: str,
    state: AnalysisState,
) -> bool:
    """Synchronous cross-process publication recovery transaction."""
    from backend.config import get_session_workspace
    from backend.services.report.figure_transactions import (
        mark_figure_record_recovery_durable,
        recover_figure_publish_transactions,
    )
    from backend.services.report.figure_discovery import (
        backfill_legacy_publication_integrity,
        ensure_legacy_artifact_inventory,
    )
    from backend.services.session_lifecycle import (
        SessionGoneError,
        assert_generation_writable,
        lifecycle_file_lock,
        read_lifecycle_record,
    )

    with lifecycle_file_lock(session_id):
        lifecycle = read_lifecycle_record(session_id)
        if lifecycle and lifecycle.get("status") == "deleted":
            raise SessionGoneError(
                session_id,
                str(lifecycle.get("owner_id") or ""),
                int(lifecycle.get("generation") or 0),
            )
        latest = load_session_from_disk(session_id)
        recovery_state = latest if latest is not None else state.model_copy(deep=True)
        before_recovery = recovery_state.model_copy(deep=True)
        assert_generation_writable(session_id, recovery_state)
        applied_transaction_ids: set[str] = set()
        mutated = recover_figure_publish_transactions(
            recovery_state,
            get_session_workspace(session_id) / "figures",
            applied_transaction_ids=applied_transaction_ids,
        )
        registry_before = getattr(
            recovery_state, "artifact_registry_version", None
        )
        legacy_count_before = len(recovery_state.legacy_artifacts or [])
        backfill_legacy_publication_integrity(
            recovery_state, get_session_workspace(session_id)
        )
        ensure_legacy_artifact_inventory(
            recovery_state, get_session_workspace(session_id)
        )
        inventory_migrated = bool(
            registry_before != recovery_state.artifact_registry_version
            or legacy_count_before != len(recovery_state.legacy_artifacts or [])
        )
        if mutated or inventory_migrated:
            _externalize_and_write(session_id, _durable_state_dump(recovery_state))
        if mutated:
            mark_figure_record_recovery_durable(
                get_session_workspace(session_id) / "figures",
                applied_transaction_ids,
            )
        _merge_publication_recovery(state, before_recovery, recovery_state)
        return mutated or inventory_migrated


async def recover_publication_transactions_for_state(
    session_id: str,
    state: AnalysisState,
) -> bool:
    """Public lifecycle-safe entrypoint for an already loaded producer state."""
    return await _recover_publication_transactions_on_load(session_id, state)


async def ensure_session_loaded(session_id: str) -> Optional[AnalysisState]:
    validate_session_id(session_id)

    from backend.services.session_lifecycle import (
        SessionGoneError,
        adopt_persisted_generation,
        get_lifecycle_lock,
        read_lifecycle_record,
    )

    async with get_lifecycle_lock(session_id):
        lifecycle = read_lifecycle_record(session_id)
        if lifecycle and lifecycle.get("status") == "deleted":
            raise SessionGoneError(
                session_id,
                str(lifecycle.get("owner_id") or ""),
                int(lifecycle.get("generation") or 0),
            )
        if lifecycle and lifecycle.get("status") == "importing":
            # The destination directory is claimed before extraction starts.
            # Do not expose a partially extracted state merely because its
            # session.json happened to arrive before the import commit marker.
            return None
    # Check cache before disk load
    cached = await _get_cached_session(session_id)
    if cached is not None:
        await _recover_publication_transactions_on_load(session_id, cached)
        from backend.services.legacy_state_sanitizer import sanitize_legacy_state
        from backend.services.escalations import republish_batch_review_readiness
        from backend.services.gate_decisions import republish_integration_readiness
        from backend.workflow.agent_nodes.mid_batch import (
            republish_mid_batch_readiness,
        )

        _sanitized = sanitize_legacy_state(cached, workflow_active=False)
        republish_batch_review_readiness(cached)
        republish_integration_readiness(cached)
        if republish_mid_batch_readiness(cached):
            _sanitized = True
        if _sanitized:
            await _persist_recovery_marker(session_id, cached)
            # The initial lifecycle check preceded the cache read and any
            # normalization write. Deletion may have committed in between;
            # linearize this cached return against the same generation guard
            # used by disk-loaded returns.
            async with get_lifecycle_lock(session_id):
                adopt_persisted_generation(cached)
                refresh_runtime_persistence_projection(session_id, cached)
            return cached
        async with get_lifecycle_lock(session_id):
            adopt_persisted_generation(cached)
            refresh_runtime_persistence_projection(session_id, cached)
        return cached

    # Load from disk outside state_lock in a joined, cancellation-safe worker.
    state = await run_in_owned_thread(load_session_from_disk, session_id)
    if state is None:
        return None

    from backend.services.run_budget import reconcile_usage_on_load

    # A disk load has no live executor. Freeze the active interval at its last
    # durable heartbeat and keep offline time parked until an explicit resume
    # revalidates the runtime.
    reconcile_usage_on_load(state, has_open_user_wait=True)
    from backend.services.escalations import acknowledge_host_questions

    acknowledge_host_questions(state)
    await _recover_publication_transactions_on_load(session_id, state)

    # A delete may have committed while disk I/O was in flight.  This second
    # generation check prevents the loaded object from reviving the cache.
    async with get_lifecycle_lock(session_id):
        adopt_persisted_generation(state)

    # Clean up a stale workflow-bound gate from a previous process. The
    # llm/agent/marker reasons are resolved only by an endpoint that needs the
    # live workflow object that set them; after a restart there is none, so the
    # dialog the WebSocket re-opens would 404 on every button. Species prompts
    # are workflow-bound too, but their frozen ``species_input_info`` is the
    # recovery evidence and is deliberately kept below.
    _stale_workflow_gate = state.wait_input_reason in (
        WaitInputReason.LLM_FAILURE.value,
        WaitInputReason.AGENT_DISABLED.value,
        WaitInputReason.MARKER_DB_MISSING.value,
        WaitInputReason.SPECIES_INPUT.value,
        WaitInputReason.GENE_SPECIES_MISMATCH.value,
    ) or state.status == TaskStatus.WAITING_SPECIES_INPUT
    if _stale_workflow_gate:
        logger.warning(
            f"Session {session_id}: clearing stale "
            f"{state.wait_input_reason or state.status.value} gate from "
            f"previous process"
        )
        info = state.llm_failure_info
        if info:
            node_name = info.get("node_name", "")
            logger.info(
                f"Session {session_id}: LLM failure for node '{node_name}' "
                f"was not resolved before server restart. Node marked as failed."
            )
        state.wait_input_reason = None
        state.llm_failure_info = None
        # Left behind, this still rides out on every state_sync as an open
        # agent-disabled dialog, which is the gate we just declared unresolvable.
        state.agent_disabled_info = None
        # The species prompt itself is the recovery evidence.  Keep
        # ``species_input_info`` exactly as published (source, prompt id,
        # candidates, attempt count), and hold as an ordinary PAUSED session
        # without a restart intent until the user explicitly resumes.
        state.status = TaskStatus.PAUSED
        logger.info(
            f"Session {session_id}: Analysis paused due to an unresolved "
            f"workflow-bound gate before restart."
        )
        # Save the cleaned-up state so PAUSED status persists
        await _persist_dump_under_lifecycle(session_id, state)

    # Clear the blockers the retired snapshot subsystem left behind. Spec 4.6.
    from backend.services.legacy_state_sanitizer import sanitize_legacy_state
    from backend.services.escalations import republish_batch_review_readiness
    from backend.services.gate_decisions import republish_integration_readiness
    from backend.workflow.agent_nodes.mid_batch import (
        republish_mid_batch_readiness,
    )

    _sanitized = sanitize_legacy_state(state, workflow_active=False)
    republish_batch_review_readiness(state)
    republish_integration_readiness(state)
    if republish_mid_batch_readiness(state):
        _sanitized = True
    _continuation_changed = _reconcile_checkpoint_continuation_state(state)
    if _sanitized or _continuation_changed:
        await _persist_recovery_marker(session_id, state)

    # Install under the same lifecycle lock deletion uses.  Re-check after all
    # post-load work because deletion may have committed while it ran.
    async with get_lifecycle_lock(session_id):
        adopt_persisted_generation(state)
        newer = await _get_cached_session(session_id)
        if newer is not None:
            return newer
        from backend.services.restart_intent import recover_legacy_host_answers
        if await recover_legacy_host_answers(state):
            if not await _async_save_session_under_lifecycle(session_id, state, force=True):
                raise OSError("Could not persist the recovered host answer")
        return await _install_loaded_session(session_id, state)


def list_saved_sessions() -> List[Dict[str, Any]]:
    sessions_list: List[Dict[str, Any]] = []
    seen_ids: set = set()

    def _parse(session_file: Path, fallback_id: str = "") -> None:
        try:
            with open(session_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            sid = data.get("id", fallback_id)
            from backend.services.session_lifecycle import read_lifecycle_record

            lifecycle = read_lifecycle_record(sid)
            if lifecycle and lifecycle.get("status") in ("deleted", "importing"):
                return
            if sid in seen_ids:
                return
            seen_ids.add(sid)
            data_files = data.get("data_files", [])
            has_path = has_seq = has_bio = False
            for f in data_files:
                s = f.get("section")
                if s == "pathology": has_path = True
                elif s == "sequencing": has_seq = True
                elif s == "biochemistry": has_bio = True
            if data.get("biochemistry_indicators"):
                has_bio = True
            sessions_list.append({
                "id": sid,
                "user_id": data.get("user_id", ""),
                "name": data.get("name", "Unknown"),
                "status": data.get("status", "unknown"),
                "created_at": data.get("created_at", ""),
                "updated_at": data.get("updated_at", ""),
                "current_round": data.get("current_round", 0),
                "waiting_input_started_at": data.get("waiting_input_started_at"),
                "round_wait_seconds": data.get("round_wait_seconds", DEFAULT_ROUND_WAIT_SECONDS),
                "has_pathology": has_path,
                "has_sequencing": has_seq,
                "has_biochemistry": has_bio,
                # Part B: which decision snapshot this session was restored
                # from, as "<source id>/<snapshot id>". Read from the summary
                # rather than from each session's full state, because the
                # source session lists its forks by scanning these.
                "last_restored_snapshot_id": data.get("last_restored_snapshot_id"),
            })
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"Failed to read session file {session_file}: {e}")

    try:
        for entry in SESSION_DIR.iterdir():
            if entry.is_dir():
                sf = entry / "session.json"
                if sf.exists():
                    _parse(sf, fallback_id=entry.name)
        for session_file in SESSION_DIR.glob("*.json"):
            if session_file.is_file():
                _parse(session_file, fallback_id=session_file.stem)
    except Exception:
        logger.exception("Failed to list sessions")

    sessions_list.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return sessions_list


async def notify_reconnect(session_id: str) -> None:
    """Close the analysis socket so the client reconnects.

    This is a notification boundary, never a persistence boundary.  It does
    not mutate ``AnalysisState``, does not update the cache and does not save.
    Callers must first commit the state that the reconnect has to observe (and
    must only call this after that save reports success); a save refused or a
    rollback leaves the existing connection untouched.
    """
    from backend.utils.websocket_delivery import close_analysis_websocket

    await close_analysis_websocket(session_id, code=4000)


async def pause_and_restart_ws(
    session_id: str,
    state: AnalysisState,
    _legacy_websockets: Optional[Dict[str, Any]] = None,
) -> None:
    """Compatibility shell: notify only, and only for a committed intent.

    The restart intent is written by the caller in the same forced save as the
    cold decision (PLAN §6.2); this helper must never write a second PAUSED
    projection or revoke/establish authorization on its own.  A caller that
    has not armed an effective intent is rejected instead of silently relying
    on the old status/save behaviour.
    """
    from backend.services.restart_intent import active_restart_intent

    if active_restart_intent(state) is None:
        raise RuntimeError(
            "pause_and_restart_ws requires an effective restart intent; "
            "arm one in the decision transaction and call notify_reconnect "
            "after the save succeeds"
        )
    await notify_reconnect(session_id)
