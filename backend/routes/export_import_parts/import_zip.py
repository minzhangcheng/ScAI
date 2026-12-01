# Import job execution and archive extraction.
# Moved verbatim out of backend/routes/export_import.py.
import asyncio
import io
import json
import logging
import os
import re
import shutil
import tarfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional
import aiofiles
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from backend.config import (
    DATA_BASE_DIR, REPORTS_DIR, SESSION_DIR, STATE_DIR, UPLOAD_DIR, WORKSPACE_DIR,
    UPLOAD_CHUNK_SIZE, UPLOAD_TEMP_DIR,
    get_session_dir, get_session_logs, get_session_metadata_path, get_session_reports,
    get_session_states, get_session_uploads, get_session_workspace, resolve_session_metadata_path,
)
from backend.models.schemas import AnalysisState, APIResponse
from backend.services.reproducibility import REPRODUCIBILITY_DIR_NAME
from backend.services.report.output_generation import (
    validate_and_rebind_imported_reports,
)
from backend.utils.checkpoint_paths import (
    CHECKPOINT_SQLITE_FILENAME,
    checkpoint_sqlite_path,
)
from backend.services.legacy_state_sanitizer import sanitize_legacy_state
from backend.services.session_store import (
    async_save_session, ensure_session_loaded,
    update_session_cache as _update_session_cache,
)
from backend.state import (
    import_jobs as _import_jobs,
    import_jobs_lock as _import_jobs_lock,
    prepared_exports as _prepared_exports,
    prepared_exports_lock as _prepared_exports_lock,
)
from backend.utils.auth import require_session_ownership
from backend.utils.files import slugify_session_name, validate_path_within, validate_session_id, temp_file_on_error
from backend.utils.secret_redaction import (
    prepare_imported_state_payload,
    replace_blob_store,
    sanitize_session_logs,
)
from starlette.background import BackgroundTask
from starlette.responses import FileResponse

from .core import (
    ARCHIVE_FORMAT_VERSION,
    ImportCancelled,
    MAX_ZIP_AGGREGATE_EXPANDED_BYTES,
    MAX_ZIP_MEMBER_EXPANDED_BYTES,
    MAX_ZIP_SESSION_JSON_BYTES,
    MIN_FREE_DISK_BYTES,
    ZIP_STREAM_CHUNK_BYTES,
    _IMPORT_PROGRESS_UPDATE_INTERVAL_S,
    _is_retired_snapshot_member,
    free_disk_bytes,
    import_job_record,
    is_runtime_h5ad_name,
    is_sandbox_pickle,
)


logger = logging.getLogger(__name__)


class _ZipExpandedBudget:
    """Count the bytes actually inflated from one archive.

    One instance is shared by every member read in an import, so the aggregate
    limit cannot be bypassed by splitting content across many small members.
    """

    def __init__(self, aggregate_limit: Optional[int] = None):
        if aggregate_limit is None:
            aggregate_limit = MAX_ZIP_AGGREGATE_EXPANDED_BYTES
        self.aggregate_limit = aggregate_limit
        self.expanded = 0

    def account(self, count: int, member_name: str) -> None:
        if count <= 0:
            return
        self.expanded += count
        if self.expanded > self.aggregate_limit:
            raise HTTPException(
                status_code=413,
                detail=(
                    "Zip archive expands beyond the aggregate limit "
                    f"(max {self.aggregate_limit} bytes) at {member_name!r}"
                ),
            )


def _zip_member_too_large(member_name: str, limit: int) -> HTTPException:
    return HTTPException(
        status_code=413,
        detail=(
            f"Zip member too large: {member_name!r} "
            f"(max {limit} decompressed bytes)"
        ),
    )


def _unique_zip_member_infos(zf) -> Dict[str, zipfile.ZipInfo]:
    """Use the ZIP reader's last entry per name and reject inconsistent metadata."""
    unique: Dict[str, zipfile.ZipInfo] = {}
    for info in zf.infolist():
        name = info.filename
        previous = unique.get(name)
        if previous is not None and (
            info.file_size != previous.file_size
            or info.CRC != previous.CRC
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Zip archive contains ambiguous duplicate member name: "
                    f"{name!r}"
                ),
            )
        # Last entry wins, matching zipfile's own name resolution.
        unique[name] = info
    return unique


def _check_declared_member_size(info, max_bytes: int) -> None:
    """Reject an oversized member from its central-directory size.

    Runs before a destination directory or sink is created, so a declared
    oversize member never allocates anything.
    """
    if info.file_size > max_bytes:
        raise _zip_member_too_large(info.filename, max_bytes)


def _preflight_zip_member_sizes(
    infos: Dict[str, zipfile.ZipInfo],
    state_json_path: str,
    trust: bool = False,
) -> None:
    """Check declared sizes before allocating a session or opening an output."""
    state_info = infos[state_json_path]
    _check_declared_member_size(
        state_info,
        min(MAX_ZIP_SESSION_JSON_BYTES, MAX_ZIP_MEMBER_EXPANDED_BYTES),
    )
    declared_total = 0
    for name, info in infos.items():
        if name.endswith("/"):
            continue
        if not trust and is_sandbox_pickle(name):
            continue
        _check_declared_member_size(info, MAX_ZIP_MEMBER_EXPANDED_BYTES)
        declared_total += info.file_size
    if declared_total > MAX_ZIP_AGGREGATE_EXPANDED_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                "Zip archive expands beyond the aggregate limit "
                f"(max {MAX_ZIP_AGGREGATE_EXPANDED_BYTES} declared bytes)"
            ),
        )


def _bounded_zip_copy(
    src,
    sink,
    member_name: str,
    budget: _ZipExpandedBudget,
    *,
    max_bytes: int,
) -> None:
    """Copy one inflated member into *sink* with actual-byte checks.

    ``sink`` is any writable file-like object (``BytesIO`` or a real file), so
    the in-memory read and the on-disk copy share this one bounded loop. Each
    chunk is accounted and checked *before* it is written, so an over-limit
    member never contributes its overrun to the destination.
    """
    remaining = max_bytes
    with src:
        while True:
            # Ask for one byte past the allowance so a stream that exceeds its
            # declared size is detected rather than truncated silently.
            chunk = src.read(min(ZIP_STREAM_CHUNK_BYTES, remaining + 1,
                                 budget.aggregate_limit - budget.expanded + 1))
            if not chunk:
                return
            budget.account(len(chunk), member_name)
            remaining -= len(chunk)
            if remaining < 0:
                raise _zip_member_too_large(member_name, max_bytes)
            sink.write(chunk)


def _read_zip_member(zf, info, budget: _ZipExpandedBudget, *, max_bytes: int) -> bytes:
    """Read one member into memory with declared and actual byte checks."""
    _check_declared_member_size(info, max_bytes)
    sink = io.BytesIO()
    _bounded_zip_copy(
        zf.open(info), sink, info.filename, budget, max_bytes=max_bytes,
    )
    return sink.getvalue()


def _copy_zip_member(
    zf,
    info,
    dest_path: Path,
    budget: _ZipExpandedBudget,
    *,
    max_bytes: int,
) -> None:
    """Stream one member to *dest_path* with declared and actual byte checks."""
    _check_declared_member_size(info, max_bytes)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dest_path, "wb") as out_f:
        _bounded_zip_copy(
            zf.open(info), out_f, info.filename, budget, max_bytes=max_bytes,
        )

from .import_archive_policy import _remap_paths_in_text, _rebind_session_id_values
from .import_state import _finalize_imported_state, _resign_imported_live_pkl

def import_zip(
    content: bytes,
    user_id: str,
    trust: bool = False,
    *,
    bindings,
) -> AnalysisState:
    """Legacy zip import (backward compatibility).

    See :func:`import_state` for the ``trust`` semantics.
    """
    # The allocator below takes ownership of the destination id by
    # creating sessions/<id>/ with mkdir(exist_ok=False). The tar.gz path
    # releases that claim on every failure (_process_import_job calls
    # _cleanup_partial_session on cancel, HTTPException and generic
    # errors); this one did not, so a truncated or malformed archive left
    # an ownerless directory with no session.json — invisible in the UI,
    # never reclaimed, and holding the archive's own id forever, so a
    # later valid import of the same archive was silently redirected to a
    # fresh uuid.
    session_id: Optional[str] = None
    try:
        zip_buffer = io.BytesIO(content)

        with zipfile.ZipFile(zip_buffer, 'r') as zf:
            namelist = zf.namelist()
            if not namelist:
                raise HTTPException(status_code=400, detail="Empty zip file")
            # One entry per distinct name. Identical duplicates left by an
            # older exporter are tolerated; differing duplicates are ambiguous.
            member_infos = _unique_zip_member_infos(zf)

            # One counter for every member consumed below, including the
            # in-memory state document and the optional trust-gated pickle.
            expanded_budget = _ZipExpandedBudget(MAX_ZIP_AGGREGATE_EXPANDED_BYTES)

            archive_session_id = namelist[0].split('/')[0]
            validate_session_id(archive_session_id)

            # Extract state.json. Every declared size (state, per-member and
            # aggregate) is checked here, before the destination is allocated;
            # the bounded read below still checks the bytes actually inflated.
            state_json_path = f"{archive_session_id}/state.json"
            if state_json_path not in member_infos:
                raise HTTPException(status_code=400, detail="state.json not found in archive")
            _preflight_zip_member_sizes(
                member_infos, state_json_path, trust=trust,
            )
            state_json_info = member_infos[state_json_path]
            state_json_limit = min(
                MAX_ZIP_SESSION_JSON_BYTES,
                MAX_ZIP_MEMBER_EXPANDED_BYTES,
            )

            session_id = bindings._allocate_import_session_id(
                archive_session_id, user_id,
            )

            state_json_str = _remap_paths_in_text(
                _read_zip_member(
                    zf,
                    state_json_info,
                    expanded_budget,
                    max_bytes=state_json_limit,
                ).decode('utf-8'),
                "",
                str(DATA_BASE_DIR),
                archive_session_id,
                session_id,
            )

            state_data = json.loads(state_json_str)
            if not isinstance(state_data, dict):
                raise HTTPException(
                    status_code=400,
                    detail="Session state is not a JSON object and cannot be sanitized",
                )
            state_data = _rebind_session_id_values(state_data, archive_session_id, session_id)
            state_data["id"] = session_id
            state_data["user_id"] = user_id

            session_dir = get_session_dir(session_id)

            def _extract_tree(prefix: str, dest_root: Path) -> None:
                """Copy every member under *prefix* into *dest_root*, traversal-checked."""
                dest_root_resolved = dest_root.resolve()
                for name, info in member_infos.items():
                    if not name.startswith(prefix) or name.endswith('/'):
                        continue
                    relative_path = name[len(prefix):]
                    if is_sandbox_pickle(relative_path) and not trust:
                        logger.warning(f"Skipping sandbox pickle from imported zip (untrusted): {name}")
                        continue
                    dest_path = (dest_root / relative_path).resolve()
                    # Robust traversal check via Path.is_relative_to (3.9+). Reject
                    # rather than silently skip — a malicious archive should fail loudly.
                    if not dest_path.is_relative_to(dest_root_resolved):
                        raise HTTPException(
                            status_code=400,
                            detail=f"Archive entry escapes target directory: {name}",
                        )
                    # Streamed and bounded: these trees carry the uploaded
                    # matrices, which decompress to far more than the 100 MB
                    # the zip itself is capped at. The declared size is checked
                    # before the destination is created; the shared budget
                    # counts the bytes actually inflated.
                    _copy_zip_member(
                        zf,
                        info,
                        dest_path,
                        expanded_budget,
                        max_bytes=MAX_ZIP_MEMBER_EXPANDED_BYTES,
                    )

            # Extract notebook if exists
            states_dir = get_session_states(session_id)
            states_dir.mkdir(parents=True, exist_ok=True)
            notebook_info = member_infos.get(f"{archive_session_id}/notebook.ipynb")
            if notebook_info is not None:
                _copy_zip_member(
                    zf,
                    notebook_info,
                    states_dir / f"{session_id}.ipynb",
                    expanded_budget,
                    max_bytes=MAX_ZIP_MEMBER_EXPANDED_BYTES,
                )

            # SECURITY (S4): sandbox pickles can execute arbitrary code via dill.load.
            # Drop them unless the caller passed trust=true to take responsibility.
            wrote_sandbox_pkl = False
            pkl_path = f"{archive_session_id}/session.pkl"
            pkl_info = member_infos.get(pkl_path)
            if pkl_info is not None:
                if trust:
                    logger.warning(f"Restoring sandbox pickle from zip (trust=true): {pkl_path}")
                    _copy_zip_member(
                        zf,
                        pkl_info,
                        states_dir / f"{session_id}_session.pkl",
                        expanded_budget,
                        max_bytes=MAX_ZIP_MEMBER_EXPANDED_BYTES,
                    )
                    wrote_sandbox_pkl = True
                else:
                    logger.warning(f"Skipping sandbox pickle from imported zip (untrusted): {pkl_path}")

            # Extract metadata if exists
            metadata_info = member_infos.get(f"{archive_session_id}/metadata.json")
            if metadata_info is not None:
                _copy_zip_member(
                    zf,
                    metadata_info,
                    states_dir / f"{session_id}_state.json",
                    expanded_budget,
                    max_bytes=MAX_ZIP_MEMBER_EXPANDED_BYTES,
                )

            # Workspace, uploads, reports and the blob sidecars. Without the last
            # three the restored session points at files that never arrived and
            # renders raw "@scai-blob:<hash>" tokens in its history.
            _extract_tree(f"{archive_session_id}/workspace/", get_session_workspace(session_id))
            _extract_tree(f"{archive_session_id}/uploads/", get_session_uploads(session_id))
            _extract_tree(f"{archive_session_id}/reports/", get_session_reports(session_id))
            _extract_tree(f"{archive_session_id}/blobs/", session_dir / "blobs")
            _extract_tree(f"{archive_session_id}/logs/", get_session_logs(session_id))

        validate_and_rebind_imported_reports(get_session_reports(session_id))
        if wrote_sandbox_pkl:
            _resign_imported_live_pkl(session_id)

        # External input: credentials are removed and reachable blobs rebuilt
        # before the first AnalysisState is constructed.
        try:
            inlined, _redaction_report = prepare_imported_state_payload(
                state_data, get_session_dir(session_id) / "blobs"
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Session state could not be sanitized: {exc}",
            ) from exc
        # The first remap ran before sidecars were expanded.  Remap again now
        # that long strings are inline, then rebuild the final blob set.
        inlined = json.loads(
            _remap_paths_in_text(
                json.dumps(inlined, ensure_ascii=False),
                "",
                str(DATA_BASE_DIR),
                archive_session_id,
                session_id,
            )
        )
        inlined = _rebind_session_id_values(
            inlined, archive_session_id, session_id
        )
        inlined["id"] = session_id
        inlined["user_id"] = user_id
        replace_blob_store(
            inlined, get_session_dir(session_id) / "blobs"
        )
        sanitize_session_logs(get_session_logs(session_id))
        state = AnalysisState(**inlined)
        _finalize_imported_state(state, imported_runtime=wrote_sandbox_pkl)
        return state

    except BaseException:
        bindings._cleanup_partial_session(session_id)
        raise
