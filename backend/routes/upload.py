"""Upload routes for session files (data, generic files, and chunked uploads)."""
import asyncio
import hashlib
import logging
import os
import re
import stat
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field

from backend.services import upload_records
from backend.services.session_save_receipt import require_session_write
from backend.config import (
    UPLOAD_CHUNK_SIZE, MAX_UPLOAD_SIZE, get_session_uploads,
)
from backend.models.schemas import (
    APIResponse, DataFile, GenericUploadReceipt, TaskStatus,
    DATA_TYPE_SCRNASEQ, DATA_TYPE_BULK_RNASEQ,
)
from backend.services.session_store import (
    _async_save_session_under_lifecycle,
)
from backend.services.state_transaction import durable_state_commit_confirmed
from backend.services.session_lifecycle import (
    assert_generation_writable,
    get_lifecycle_lock,
)
from backend.services.upload import read_chunk_with_limit
from backend.utils.auth import require_session_ownership
from backend.utils.files import fsync_directory, safe_filename, validate_path_within
from backend.utils.asyncio_tasks import (
    await_with_deferred_cancellation,
    run_in_owned_thread,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["upload"])
_LEGACY_CHUNK_FILE_TYPES = {
    "snrna_seq",
    "loom",
    "bulk_rna_seq",
    "pathology",
    "biochemistry",
    "file",
}
_LEGACY_CHUNK_GROUPS = {None, "control", "treatment"}
_GENERIC_UPLOAD_MAX_BYTES = MAX_UPLOAD_SIZE


def _open_upload_destination(dest: Path) -> int:
    """Create an operation-owned upload path without following a symlink."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    return os.open(dest, flags, 0o600)


def _write_upload_chunk(fd: int, chunk: bytes) -> None:
    """Write a complete chunk to an unbuffered upload descriptor."""
    remaining = memoryview(chunk)
    while remaining:
        written = os.write(fd, remaining)
        if written <= 0:
            raise OSError("upload write made no progress")
        remaining = remaining[written:]


@asynccontextmanager
async def _upload_generation_barrier(session_id: str, state):
    """Serialize an upload mutation against delete and same-ID reuse."""
    async with get_lifecycle_lock(session_id):
        assert_generation_writable(session_id, state)
        yield


def _safe_upload_log_token(value: str, limit: int = 160) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(value or ""))[:limit]


def _upload_validation_error(
    *,
    request_id: str,
    session_id: str,
    error_code: str,
    detail: str,
    section: str,
    data_type: str,
    sanitized_filename: str = "",
) -> HTTPException:
    """Build a compatible 400 response with safe correlation metadata."""
    logger.warning(
        "Upload validation failed request_id=%s session_id=%s error_code=%s "
        "stage=validation status=400 section=%s data_type=%s filename=%s",
        request_id,
        _safe_upload_log_token(session_id),
        error_code,
        _safe_upload_log_token(section),
        _safe_upload_log_token(data_type),
        _safe_upload_log_token(sanitized_filename) or "<unavailable>",
    )
    return HTTPException(
        status_code=400,
        detail=detail,
        headers={
            "X-Request-ID": request_id,
            "X-ScAI-Error-Code": error_code,
        },
    )


async def _stream_upload_verified(
    upload_file,
    dest: Path,
    max_bytes: int | None = MAX_UPLOAD_SIZE,
    chunk_size: int = 1024 * 1024,
) -> tuple[int, str]:
    """Stream one request body into an operation-owned path and digest it.

    Returns ``(size, sha256_hex)``.  The digest is what makes an upload
    idempotent: it is the only part of "the same file" the client cannot
    restate, so a retry is compared on the bytes actually received.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    created = False
    digest = hashlib.sha256()
    total = 0

    async def _stream() -> None:
        nonlocal created, total
        fd: int | None = None
        try:
            # Keep the descriptor inside this independently drained task.  In
            # particular, do not use aiofiles here: its shared default
            # executor can outlive a cancelled request on CPython 3.13.
            fd = _open_upload_destination(dest)
            created = True
            while True:
                chunk = await upload_file.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if max_bytes is not None and total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "File size exceeds maximum allowed "
                            f"({max_bytes // (1024 * 1024)}MB)"
                        ),
                    )
                digest.update(chunk)
                await run_in_owned_thread(_write_upload_chunk, fd, chunk)
            await run_in_owned_thread(os.fsync, fd)
        finally:
            if fd is not None:
                os.close(fd)

    stream_task = asyncio.create_task(_stream())
    try:
        await await_with_deferred_cancellation(stream_task)
    except BaseException:
        if created:
            try:
                await run_in_owned_thread(dest.unlink, True)
            except OSError:
                logger.exception("Failed to clean upload staging file %s", dest)
        raise
    return total, digest.hexdigest()


async def _stream_generic_upload(
    upload_file,
    dest: Path,
    max_bytes: int | None = MAX_UPLOAD_SIZE,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Stream into one operation-owned path without clobbering a prior file."""
    await _stream_upload_verified(
        upload_file, dest, max_bytes=max_bytes, chunk_size=chunk_size,
    )
    return Path(dest)


def _upload_staging_path(final_path: Path) -> Path:
    return final_path.with_name(
        f".{final_path.name}.{uuid.uuid4().hex}.uploading"
    )


def _same_regular_file(left: Path, right: Path) -> bool:
    try:
        left_stat = left.lstat()
        right_stat = right.lstat()
    except OSError:
        return False
    return bool(
        stat.S_ISREG(left_stat.st_mode)
        and stat.S_ISREG(right_stat.st_mode)
        and left_stat.st_dev == right_stat.st_dev
        and left_stat.st_ino == right_stat.st_ino
    )


def _link_upload_staging(
    staging_path: Path,
    final_path: Path,
    publication: dict[str, bool],
) -> None:
    """Publish by hard link so an existing destination is never replaced."""
    os.link(staging_path, final_path, follow_symlinks=False)
    publication["linked"] = True
    if not _same_regular_file(staging_path, final_path):
        raise OSError("published upload does not match its staging inode")
    fsync_directory(final_path.parent)


def _cleanup_upload_transaction(
    staging_path: Path,
    final_path: Path | None = None,
) -> None:
    """Remove only paths still proven to belong to this upload operation."""
    if final_path is not None and _same_regular_file(staging_path, final_path):
        final_path.unlink(missing_ok=True)
    staging_path.unlink(missing_ok=True)
    try:
        fsync_directory(staging_path.parent)
    except OSError:
        # The unlink is already complete; some filesystems cannot fsync dirs.
        pass


async def _cleanup_upload_transaction_safely(
    staging_path: Path,
    final_path: Path | None = None,
) -> None:
    try:
        await run_in_owned_thread(
            _cleanup_upload_transaction,
            staging_path,
            final_path,
        )
    except OSError:
        logger.exception(
            "Failed to clean upload transaction staging=%s final=%s",
            staging_path,
            final_path,
        )


async def _publish_upload_staging(
    staging_path: Path,
    final_path: Path,
) -> None:
    publication = {"linked": False}
    try:
        await run_in_owned_thread(
            _link_upload_staging,
            staging_path,
            final_path,
            publication,
        )
    except FileExistsError as exc:
        await _cleanup_upload_transaction_safely(staging_path)
        raise HTTPException(
            status_code=409,
            detail="A file with this name already exists",
        ) from exc
    except BaseException:
        await _cleanup_upload_transaction_safely(
            staging_path,
            final_path if publication["linked"] else None,
        )
        raise


# ================= §7.3 upload idempotency contract =================

def _conflict(detail: str) -> HTTPException:
    return HTTPException(status_code=409, detail=detail)


def _metadata_conflict_error(fields) -> HTTPException:
    return _conflict(
        "This client_upload_id was already used with different upload "
        f"metadata: {', '.join(sorted(fields))}"
    )


def _client_upload_id_or_400(value: Optional[str]) -> Optional[str]:
    if value is None or str(value).strip() == "":
        return None
    try:
        return upload_records.normalize_client_upload_id(value)
    except upload_records.UploadRecordError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _check_upload_claim(
    uploads_root: Path, final_path: Path, client_upload_id: Optional[str] = None,
) -> None:
    """Accept a final path only when this id owns (or nobody owns) it.

    The retry of one named upload may reuse its own publication record, but a
    name registered by any other request -- even one that has not published
    its bytes yet -- is never silently taken over (§7.3).
    """
    for claim in upload_records.records_claiming(uploads_root, final_path):
        if claim["client_upload_id"] != client_upload_id:
            raise _conflict("A file with this name already exists")


def _check_session_upload_path(state, final_path: Path, own_receipt=None) -> None:
    """A saved receipt owns its path even if its file is temporarily missing."""
    for receipts in (state.data_files, state.generic_upload_receipts):
        for receipt in receipts:
            if receipt is not own_receipt and upload_records.same_final_path(receipt.file_path, final_path):
                raise _conflict("A file with this name already exists")


def _open_round_presentation(state) -> bool:
    """Whether a round-acceptance display is open and not yet retired.

    While one is, the answer itself carries the attachment references, so an
    analysis input uploaded now is registered as a data file but must not also
    be queued for the next answer.  Without a display (the supplementary /
    compatibility path) the queue is the only way the file reaches the
    workflow, so the old behaviour has to stand.
    """
    if getattr(state, "status", None) != TaskStatus.WAITING_INPUT:
        return False
    from backend.services.gate_decisions import active_gate_context

    gate, context = active_gate_context(state)
    if gate != "round_acceptance" or not isinstance(context, dict) or not context:
        return False
    if context.get("presentation_resolved") or context.get("terminal_recorded") or context.get("retired_for_supplement"):
        return False
    if context.get("presentation_revision") is not None:
        return True
    instance_id = str(context.get("instance_id") or "")
    return any(
        str(getattr(row, "status", "")) == "open"
        and str(getattr(row, "gate", "")) == "round_acceptance"
        and str(getattr(row, "gate_instance_id", "") or "") == instance_id
        for row in (getattr(state, "escalations", None) or [])
    )


def _pending_reference(*, section: str, filename: str, file_id: str) -> dict:
    """The analysis-input reference the answer carries: {type, filename, id}."""
    return {"type": section, "filename": filename, "id": file_id}


def _client_scoped_data_file_id(session_id: str, client_upload_id: str) -> str:
    """Stable DataFile id for one client upload id.

    Derived rather than stored so the id a crashed attempt was about to write
    is still the id the retry writes; the reference a client already saw can
    never point at a different record.
    """
    return str(uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"scai:upload:{session_id}:data:{client_upload_id}",
    ))


def _file_digest_sync(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


async def _stored_bytes_match(path: Path, metadata: dict) -> bool:
    """Whether *path* already holds exactly the bytes this request declares."""
    if not str(path or ""):
        return False
    try:
        info = await run_in_owned_thread(Path(path).stat)
    except OSError:
        return False
    if not stat.S_ISREG(info.st_mode):
        return False
    if int(info.st_size) != int(metadata.get("size") or -1):
        return False
    try:
        digest = await run_in_owned_thread(_file_digest_sync, Path(path))
    except OSError:
        return False
    return digest == str(metadata.get("sha256") or "")


async def _delete_upload_paths(*paths) -> None:
    for path in paths:
        if not path or not str(path):
            continue
        try:
            await run_in_owned_thread(Path(path).unlink, True)
        except OSError:
            logger.exception("Failed to remove upload artifact %s", path)


async def _commit_upload_state(session_id: str, state, *, label: str) -> None:
    """Force one durable session write for an upload receipt.

    Returns only when the disk copy is in place.  A cancellation delivered
    after the write reached the executor is not "not started": the write's own
    outcome decides, and ``durable_state_commit_confirmed`` marks it so the
    caller keeps the in-memory change that is already on disk.
    """
    save_task = asyncio.create_task(
        require_session_write(_async_save_session_under_lifecycle(
            session_id,
            state,
            force=True,
        )),
        name=label,
    )
    await await_with_deferred_cancellation(save_task)


def _data_upload_response(
    *,
    request_id: str,
    data_file: DataFile,
    section: str,
    data_type: str,
    group_id: Optional[str],
    sample_number: Optional[int],
    answer_attachment_required: bool,
    replayed: bool,
) -> APIResponse:
    return APIResponse(
        success=True,
        message=f"{section} {data_type} uploaded: {data_file.filename}",
        data={
            "file_id": data_file.id,
            "filename": data_file.filename,
            "section": section,
            "data_type": data_type,
            "file_path": data_file.file_path,
            "group_id": group_id,
            "sample_number": sample_number,
            "request_id": request_id,
            # The answer must carry this reference; it was deliberately not
            # queued on the session.
            "answer_attachment_required": bool(answer_attachment_required),
            "client_upload_id": data_file.client_upload_id,
            "replayed": bool(replayed),
        },
    )


async def _publish_idempotent_upload(
    *,
    uploads_root: Path,
    upload_file,
    file_path: Path,
    client_upload_id: str,
    endpoint: str,
    build_metadata,
    file_id: str,
    max_bytes: int,
    chunk_size: int,
) -> dict:
    """Take one named upload from request bytes to a published final path.

    Ordering is the contract: the record is written *before* the bytes are
    published and marked published only *after*, so every interruption point
    is distinguishable from "nothing happened" on the next attempt.
    """
    record = upload_records.read_record(uploads_root, client_upload_id)
    if record is not None:
        if str(record.get("endpoint") or "") != endpoint:
            raise _metadata_conflict_error(["endpoint"])
        if not upload_records.same_final_path(record.get("final_path"), file_path):
            # This id's record owns a different destination; a retry may only
            # continue the publication it originally claimed.
            raise _conflict("Upload record conflicts with committed session state")
    # A name is claimed from the moment its record exists, i.e. before its
    # bytes are published.  Another id (or no id at all) can therefore never
    # take the name, even byte-identical content.
    await run_in_owned_thread(_check_upload_claim, uploads_root, file_path, client_upload_id)
    if record is None and os.path.lexists(file_path):
        raise _conflict("A file with this name already exists")

    received = _upload_staging_path(file_path)
    created_record = False
    try:
        size, sha256 = await _stream_upload_verified(
            upload_file,
            received,
            max_bytes=max_bytes,
            chunk_size=chunk_size,
        )
        metadata = build_metadata(size, sha256)

        if record is None:
            written = await run_in_owned_thread(
                upload_records.write_record,
                uploads_root,
                client_upload_id,
                {
                    "endpoint": endpoint,
                    "state": upload_records.STATE_PUBLISHING,
                    "final_path": str(file_path),
                    "staging_path": str(received),
                    "file_id": file_id,
                    "metadata": metadata,
                    "created_at": upload_records.utcnow(),
                },
            )
            created_record = True
            source = received
        else:
            recorded = record.get("metadata")
            recorded = recorded if isinstance(recorded, dict) else {}
            conflicts = upload_records.metadata_conflicts(recorded, metadata)
            if conflicts:
                raise _metadata_conflict_error(conflicts)
            written = record
            if os.path.lexists(file_path):
                # Published before the record could be updated, or already
                # published: claim it only when it holds exactly the bytes this
                # request declares.  Foreign bytes are never claimed.
                if not await _stored_bytes_match(file_path, metadata):
                    raise _conflict(
                        "The destination already holds different content"
                    )
                await _delete_upload_paths(received, record.get("staging_path"))
                return await run_in_owned_thread(
                    upload_records.write_record,
                    uploads_root,
                    client_upload_id,
                    {
                        **record,
                        "state": upload_records.STATE_PUBLISHED,
                        "metadata": metadata,
                        "published_at": upload_records.utcnow(),
                    },
                )
            # Crash before publication: the recorded staging file is this
            # request's own bytes, so continue from step 2 with it.
            source = received
            recorded_staging = record.get("staging_path")
            if await _stored_bytes_match(recorded_staging, metadata):
                source = Path(recorded_staging)

        await _publish_upload_staging(source, file_path)
        # The final path is a hard link, so both temporary names are now
        # redundant: retire them before the record is called published.
        await _delete_upload_paths(received, written.get("staging_path"))
        return await run_in_owned_thread(
            upload_records.write_record,
            uploads_root,
            client_upload_id,
            {
                **written,
                "state": upload_records.STATE_PUBLISHED,
                "metadata": metadata,
                "published_at": upload_records.utcnow(),
            },
        )
    except HTTPException as exc:
        if created_record and exc.status_code == 409:
            # A concurrent request took the name between our claim and our
            # publish. Our own claim must not outlive the attempt, or the name
            # would stay reserved by nobody.
            try:
                await run_in_owned_thread(
                    upload_records.delete_record, uploads_root, client_upload_id,
                )
            except OSError:
                logger.exception(
                    "Failed to release upload claim %s", client_upload_id,
                )
        # Never touch a destination that is somebody else's, but this request's
        # own received copy is always ours to remove.
        await _delete_upload_paths(received)
        raise
    except BaseException:
        # A cancellation or crash leaves the "publishing" record in place on
        # purpose: the retry uses it to finish (or to refuse) deterministically.
        await _delete_upload_paths(received)
        raise


async def _upload_data_with_client_id(
    *,
    session_id: str,
    state,
    upload_file,
    client_upload_id: str,
    sanitized_name: str,
    section: str,
    data_type: str,
    group_id: Optional[str],
    sample_number: Optional[int],
    description: Optional[str],
    uploads_root: Path,
    file_path: Path,
    register_pending: bool,
    answer_attachment_required: bool,
    request_id: str,
) -> APIResponse:
    """Idempotent analysis-input upload: replay, resume or publish once."""
    receipt = next(
        (
            item for item in state.data_files
            if getattr(item, "client_upload_id", None) == client_upload_id
        ),
        None,
    )
    _check_session_upload_path(state, file_path, receipt)
    if receipt is not None:
        requested = upload_records.data_metadata(
            filename=sanitized_name,
            size=0,
            sha256="",
            section=section,
            data_type=data_type,
            group_id=group_id,
            sample_number=sample_number,
        )
        recorded = {
            "endpoint": upload_records.ENDPOINT_DATA,
            "filename": receipt.filename,
            "section": receipt.section,
            "data_type": receipt.data_type,
            "group_id": receipt.group_id,
            "sample_number": receipt.sample_number,
        }
        conflicts = upload_records.structural_conflicts(recorded, requested)
        if conflicts:
            raise _metadata_conflict_error(conflicts)
        # A replay is still a retry of this one id: it may only reuse the name
        # its own record owns, never a name claimed by another request.
        await run_in_owned_thread(_check_upload_claim, uploads_root, file_path, client_upload_id)

        received = _upload_staging_path(file_path)
        try:
            size, sha256 = await _stream_upload_verified(
                upload_file,
                received,
                max_bytes=_GENERIC_UPLOAD_MAX_BYTES,
            )
        except BaseException:
            await _delete_upload_paths(received)
            raise
        metadata = upload_records.data_metadata(
            filename=sanitized_name,
            size=size,
            sha256=sha256,
            section=section,
            data_type=data_type,
            group_id=group_id,
            sample_number=sample_number,
        )
        record = upload_records.read_record(uploads_root, client_upload_id)
        stored = record.get("metadata") if isinstance(record, dict) else None
        if isinstance(stored, dict):
            content_conflict = bool(
                upload_records.metadata_conflicts(stored, metadata)
            )
        else:
            content_conflict = not await _stored_bytes_match(
                Path(receipt.file_path), metadata,
            )
        await _delete_upload_paths(received)
        if content_conflict:
            raise _metadata_conflict_error(["size", "sha256"])
        return _data_upload_response(
            request_id=request_id,
            data_file=receipt,
            section=section,
            data_type=data_type,
            group_id=group_id,
            sample_number=sample_number,
            answer_attachment_required=answer_attachment_required,
            replayed=True,
        )

    record = await _publish_idempotent_upload(
        uploads_root=uploads_root,
        upload_file=upload_file,
        file_path=file_path,
        client_upload_id=client_upload_id,
        endpoint=upload_records.ENDPOINT_DATA,
        build_metadata=lambda size, sha256: upload_records.data_metadata(
            filename=sanitized_name,
            size=size,
            sha256=sha256,
            section=section,
            data_type=data_type,
            group_id=group_id,
            sample_number=sample_number,
        ),
        file_id=_client_scoped_data_file_id(session_id, client_upload_id),
        max_bytes=_GENERIC_UPLOAD_MAX_BYTES,
        chunk_size=1024 * 1024,
    )
    file_id = str(record.get("file_id") or "")
    if not file_id:
        file_id = _client_scoped_data_file_id(session_id, client_upload_id)
    if any(item.id == file_id for item in state.data_files):
        raise _conflict("Upload record conflicts with committed session state")

    data_file = DataFile(
        id=file_id,
        filename=sanitized_name,
        file_path=str(file_path),
        section=section,
        data_type=data_type,
        group_id=group_id,
        sample_number=sample_number,
        description=description,
        client_upload_id=client_upload_id,
    )
    pending_record = (
        _pending_reference(
            section=section, filename=sanitized_name, file_id=file_id,
        )
        if register_pending else None
    )
    state.data_files.append(data_file)
    if pending_record is not None:
        state.pending_uploaded_files.append(pending_record)
    try:
        await _commit_upload_state(
            session_id, state, label=f"upload-state-save:{session_id}:{file_id}",
        )
    except asyncio.CancelledError as exc:
        if not durable_state_commit_confirmed(exc):
            _discard_data_receipt(state, data_file, pending_record)
        # The published file and its record stay: a retry finishes here.
        raise
    except BaseException:
        _discard_data_receipt(state, data_file, pending_record)
        raise

    return _data_upload_response(
        request_id=request_id,
        data_file=data_file,
        section=section,
        data_type=data_type,
        group_id=group_id,
        sample_number=sample_number,
        answer_attachment_required=answer_attachment_required,
        replayed=False,
    )


def _discard_data_receipt(state, data_file, pending_record) -> None:
    """Remove an uncommitted in-memory receipt; never touch the published file."""
    state.data_files[:] = [item for item in state.data_files if item is not data_file]
    if pending_record is not None:
        state.pending_uploaded_files[:] = [
            item for item in state.pending_uploaded_files
            if item is not pending_record
        ]


async def _upload_generic_with_client_id(
    *,
    session_id: str,
    state,
    upload_file,
    client_upload_id: str,
    sanitized_name: str,
    uploads_root: Path,
    file_path: Path,
    request_id: str,
) -> APIResponse:
    """Idempotent generic attachment: stored, never an analysis input."""
    receipt = next(
        (
            item for item in state.generic_upload_receipts
            if item.client_upload_id == client_upload_id
        ),
        None,
    )
    received = _upload_staging_path(file_path)
    _check_session_upload_path(state, file_path, receipt)
    if receipt is not None:
        if receipt.filename != sanitized_name:
            raise _metadata_conflict_error(["filename"])
        # Replaying this id may only reuse its own publication claim.
        await run_in_owned_thread(_check_upload_claim, uploads_root, file_path, client_upload_id)

    if receipt is None:
        record = await _publish_idempotent_upload(
            uploads_root=uploads_root,
            upload_file=upload_file,
            file_path=file_path,
            client_upload_id=client_upload_id,
            endpoint=upload_records.ENDPOINT_GENERIC,
            build_metadata=lambda size, sha256: upload_records.generic_metadata(
                filename=sanitized_name, size=size, sha256=sha256,
            ),
            file_id="",
            max_bytes=_GENERIC_UPLOAD_MAX_BYTES,
            chunk_size=64 * 1024,
        )
        stored_metadata = record.get("metadata")
        stored_metadata = stored_metadata if isinstance(stored_metadata, dict) else {}
        receipt = GenericUploadReceipt(
            client_upload_id=client_upload_id,
            filename=sanitized_name,
            file_path=str(file_path),
            size=int(stored_metadata.get("size") or 0),
            sha256=str(stored_metadata.get("sha256") or ""),
        )
        state.generic_upload_receipts.append(receipt)
        try:
            await _commit_upload_state(
                session_id,
                state,
                label=f"generic-upload-state-save:{session_id}:{client_upload_id}",
            )
        except asyncio.CancelledError as exc:
            if not durable_state_commit_confirmed(exc):
                state.generic_upload_receipts[:] = [
                    item for item in state.generic_upload_receipts
                    if item is not receipt
                ]
            raise
        except BaseException:
            state.generic_upload_receipts[:] = [
                item for item in state.generic_upload_receipts
                if item is not receipt
            ]
            raise
        return APIResponse(
            success=True,
            message=f"File uploaded: {sanitized_name}",
            data={
                "filename": sanitized_name,
                "file_path": str(file_path),
                "client_upload_id": client_upload_id,
                "replayed": False,
            },
        )

    # Already published under this id: the bytes must still be the same file.
    try:
        size, sha256 = await _stream_upload_verified(
            upload_file, received, max_bytes=_GENERIC_UPLOAD_MAX_BYTES,
            chunk_size=64 * 1024,
        )
    except BaseException:
        await _delete_upload_paths(received)
        raise
    requested = upload_records.generic_metadata(
        filename=sanitized_name, size=size, sha256=sha256,
    )
    recorded = upload_records.generic_metadata(
        filename=receipt.filename, size=receipt.size, sha256=receipt.sha256,
    )
    conflicts = upload_records.metadata_conflicts(recorded, requested)
    await _delete_upload_paths(received)
    if conflicts:
        raise _metadata_conflict_error(conflicts)
    return APIResponse(
        success=True,
        message=f"File uploaded: {receipt.filename}",
        data={
            "filename": receipt.filename,
            "file_path": receipt.file_path,
            "client_upload_id": client_upload_id,
            "replayed": True,
        },
    )


def _chunk_upload_record_key(upload_id: str) -> str:
    """Idempotency key for a legacy chunked upload.

    The chunk uploader's own ``upload_id`` is already a server-issued resume
    credential, so it names the publication record; the record still only ever
    claims a name before publishing it, exactly like the other endpoints.
    """
    return f"chunk:{upload_id}"


def _begin_chunked_publication(
    uploads_root: Path,
    final_path: Path,
    record_key: str,
    metadata: dict,
    upload_id: str,
) -> dict:
    """Claim *final_path* for this chunked upload before assembling into it."""
    record = upload_records.read_record(uploads_root, record_key)
    _check_upload_claim(uploads_root, final_path, record_key)
    if record is not None:
        recorded = record.get("metadata")
        recorded = recorded if isinstance(recorded, dict) else {}
        if (
            upload_records.metadata_conflicts(recorded, metadata)
            or not upload_records.same_final_path(record.get("final_path"), final_path)
        ):
            raise _conflict(
                "Upload record conflicts with committed session state"
            )
        return record
    if os.path.lexists(final_path):
        # No record of ours claims this name, so the bytes present belong to
        # another upload. Preserve the legacy chunk endpoint’s collision response.
        raise HTTPException(400, "A file with this name already exists")
    return upload_records.write_record(
        uploads_root,
        record_key,
        {
            "endpoint": metadata["endpoint"],
            "state": upload_records.STATE_PUBLISHING,
            "final_path": str(final_path),
            "staging_path": "",
            "file_id": "",
            "upload_id": upload_id,
            "metadata": metadata,
            "created_at": upload_records.utcnow(),
        },
    )


async def _release_unpublished_chunk_claim(
    uploads_root: Path, record_key: str, final_path: Path,
) -> None:
    """Drop a chunked claim that never reached its destination."""
    if os.path.lexists(final_path):
        return
    await run_in_owned_thread(
        upload_records.delete_record, uploads_root, record_key,
    )


class InitChunkedUploadRequest(BaseModel):
    """Request to initialize a legacy web chunked upload."""
    filename: str
    total_size: int
    total_chunks: int
    file_type: str  # 'snrna_seq', 'loom', 'pathology', 'biochemistry'
    group: Optional[str] = None  # 'control' or 'treatment' for seq data
    expected_sha256: str = Field(
        description=(
            "Required SHA-256 digest of the complete file as 64 hexadecimal "
            "characters. Clients predating ScAI 0.38.11 must compute and send "
            "this field before initializing an upload."
        ),
    )


# ============== Upload Endpoints ==============

@router.post("/session/{session_id}/upload/data")
async def upload_data(
    session_id: str,
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    section: str = Form(...),
    data_type: str = Form(...),
    group_id: Optional[str] = Form(None),
    sample_number: Optional[int] = Form(None),
    description: Optional[str] = Form(None),
    client_upload_id: Annotated[Optional[str], Form()] = None,
):
    """Unified data file upload endpoint"""
    request_id = uuid.uuid4().hex
    response.headers["X-Request-ID"] = request_id
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)
    sanitized_name = safe_filename(file.filename)
    normalized_client_id = _client_upload_id_or_400(client_upload_id)

    # Validate section
    if section not in ("pathology", "sequencing", "biochemistry"):
        raise _upload_validation_error(
            request_id=request_id,
            session_id=session_id,
            error_code="UPLOAD_INVALID_SECTION",
            detail="Section must be 'pathology', 'sequencing', or 'biochemistry'",
            section=section,
            data_type=data_type,
            sanitized_filename=sanitized_name,
        )

    # Validate group_id if provided
    if group_id and group_id != "none":
        group = state.get_group_by_id(group_id)
        if group is None:
            raise _upload_validation_error(
                request_id=request_id,
                session_id=session_id,
                error_code="UPLOAD_GROUP_NOT_FOUND",
                detail="Group not found",
                section=section,
                data_type=data_type,
                sanitized_filename=sanitized_name,
            )
        # Validate sample_number
        if sample_number is not None and not (
            1 <= sample_number <= group.sample_count
        ):
            raise _upload_validation_error(
                request_id=request_id,
                session_id=session_id,
                error_code="UPLOAD_SAMPLE_NUMBER_OUT_OF_RANGE",
                detail=(
                    "Sample number must be between 1 and the group sample "
                    f"count ({group.sample_count})"
                ),
                section=section,
                data_type=data_type,
                sanitized_filename=sanitized_name,
            )
    else:
        group_id = None
        sample_number = None  # No sample distinction when no group

    async with _upload_generation_barrier(session_id, state):
        session_uploads = get_session_uploads(session_id)
        if group_id:
            sample_dir = (
                str(sample_number)
                if sample_number is not None
                else "_unsorted"
            )
            upload_parent = (
                session_uploads
                / section
                / group_id
                / sample_dir
            )
        else:
            upload_parent = (
                session_uploads / section / "_ungrouped"
            )

        if not sanitized_name:
            raise _upload_validation_error(
                request_id=request_id,
                session_id=session_id,
                error_code="UPLOAD_INVALID_FILENAME",
                detail="Invalid filename",
                section=section,
                data_type=data_type,
            )
        file_path = upload_parent / sanitized_name
        # Imported state can carry legacy/non-UUID group IDs. Validate against
        # the session root before mkdir; validating only against the derived
        # parent would bless an already-escaped ``../`` parent.
        validate_path_within(upload_parent, session_uploads)
        validate_path_within(file_path, session_uploads)
        upload_parent.mkdir(parents=True, exist_ok=True)

        # §7.3 rule 1a/1b: an analysis input encountered while a round gate is
        # displaying its report belongs to that answer's uploaded_files. It is
        # registered as a data file but not queued, and the response says so.
        presented_round = _open_round_presentation(state)
        register_pending = (
            state.status in (TaskStatus.WAITING_INPUT, TaskStatus.COMPLETED)
            and not presented_round
        )
        if normalized_client_id is not None:
            return await _upload_data_with_client_id(
                session_id=session_id,
                state=state,
                upload_file=file,
                client_upload_id=normalized_client_id,
                sanitized_name=sanitized_name,
                section=section,
                data_type=data_type,
                group_id=group_id,
                sample_number=sample_number,
                description=description,
                uploads_root=session_uploads,
                file_path=file_path,
                register_pending=register_pending,
                answer_attachment_required=presented_round,
                request_id=request_id,
            )

        data_file = DataFile(
            filename=sanitized_name,
            file_path=str(file_path),
            section=section,
            data_type=data_type,
            group_id=group_id,
            sample_number=sample_number,
            description=description,
        )
        # A no-id request has no record of its own, so any durable claim on
        # this final path, a file already present, or a committed session
        # receipt means the name belongs to somebody else (§7.3).
        _check_session_upload_path(state, file_path)
        await run_in_owned_thread(_check_upload_claim, session_uploads, file_path)
        if os.path.lexists(file_path):
            raise HTTPException(
                status_code=409,
                detail="A file with this name already exists",
            )
        pending_record = None
        if register_pending:
            pending_record = _pending_reference(
                section=section,
                filename=sanitized_name,
                file_id=data_file.id,
            )

        staging_path = _upload_staging_path(file_path)
        published = False
        data_file_appended = False
        pending_record_appended = False
        save_committed = False
        save_task: asyncio.Task | None = None
        try:
            await _stream_generic_upload(
                file,
                staging_path,
                max_bytes=_GENERIC_UPLOAD_MAX_BYTES,
            )
            await _publish_upload_staging(staging_path, file_path)
            published = True

            state.data_files.append(data_file)
            data_file_appended = True
            if pending_record is not None:
                state.pending_uploaded_files.append(pending_record)
                pending_record_appended = True

            save_task = asyncio.create_task(
                require_session_write(_async_save_session_under_lifecycle(
                    session_id,
                    state,
                    force=True,
                )),
                name=f"upload-state-save:{session_id}:{data_file.id}",
            )
            try:
                await await_with_deferred_cancellation(save_task)
                save_committed = True
            except asyncio.CancelledError:
                if save_task.done() and not save_task.cancelled():
                    try:
                        save_task.result()
                    except BaseException:
                        pass
                    else:
                        save_committed = True
                raise

            await _cleanup_upload_transaction_safely(staging_path)
        except BaseException:
            if save_committed:
                # The caller disconnected after the forced state write became
                # durable. Keep the committed record/file and retire only the
                # ownership link before preserving cancellation.
                await _cleanup_upload_transaction_safely(staging_path)
            else:
                if pending_record_appended:
                    for index, item in enumerate(state.pending_uploaded_files):
                        if item is pending_record:
                            state.pending_uploaded_files.pop(index)
                            break
                if data_file_appended:
                    for index, item in enumerate(state.data_files):
                        if item is data_file:
                            state.data_files.pop(index)
                            break
                await _cleanup_upload_transaction_safely(
                    staging_path,
                    file_path if published else None,
                )
            raise

        return _data_upload_response(
            request_id=request_id,
            data_file=data_file,
            section=section,
            data_type=data_type,
            group_id=group_id,
            sample_number=sample_number,
            answer_attachment_required=presented_round,
            replayed=False,
        )


@router.post("/session/{session_id}/upload/file")
async def upload_generic_file(
    session_id: str,
    request: Request,
    file: UploadFile = File(...),
    client_upload_id: Annotated[Optional[str], Form()] = None,
):
    """Upload a generic file (for supplementary data)

    Generic attachments are stored, referenced by their stored filename, and
    are never analysis inputs: they never create a DataFile and never enter
    ``pending_uploaded_files`` (§7.3 rule 1b).
    """
    request_id = uuid.uuid4().hex
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)
    normalized_client_id = _client_upload_id_or_400(client_upload_id)

    # Save file with absolute path (sanitize filename to prevent path traversal)
    sanitized_name = safe_filename(file.filename)
    if not sanitized_name:
        raise HTTPException(status_code=400, detail="Invalid filename")
    async with _upload_generation_barrier(session_id, state):
        session_uploads = get_session_uploads(session_id)
        upload_parent = session_uploads / "files"
        file_path = upload_parent / sanitized_name
        upload_parent.mkdir(parents=True, exist_ok=True)
        validate_path_within(file_path, upload_parent)

        max_generic_file_size = _GENERIC_UPLOAD_MAX_BYTES
        if normalized_client_id is not None:
            return await _upload_generic_with_client_id(
                session_id=session_id,
                state=state,
                upload_file=file,
                client_upload_id=normalized_client_id,
                sanitized_name=sanitized_name,
                uploads_root=session_uploads,
                file_path=file_path,
                request_id=request_id,
            )
        _check_session_upload_path(state, file_path)
        await run_in_owned_thread(_check_upload_claim, session_uploads, file_path)
        if os.path.lexists(file_path):
            raise HTTPException(
                status_code=409,
                detail="A file with this name already exists",
            )
        staging_path = _upload_staging_path(file_path)
        await _stream_generic_upload(
            file,
            staging_path,
            max_bytes=max_generic_file_size,
            chunk_size=64 * 1024,
        )
        await _publish_upload_staging(staging_path, file_path)
        await _cleanup_upload_transaction_safely(staging_path)

        return APIResponse(
            success=True,
            message=f"File uploaded: {sanitized_name}",
            data={"filename": sanitized_name},
        )


# ============== Chunked Upload Endpoints (for large files up to 10GB) ==============


@router.post("/session/{session_id}/upload/init-chunked")
async def init_chunked_upload(session_id: str, request: Request, body: InitChunkedUploadRequest):
    """Initialize a chunked upload whose final bytes must match the required digest."""
    # Import here to avoid circular import
    from backend.services.upload import upload_manager

    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)

    if body.total_size > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File size exceeds maximum allowed ({MAX_UPLOAD_SIZE / (1024**3):.1f}GB)"
        )
    if body.total_size <= 0:
        raise HTTPException(status_code=400, detail="total_size must be positive")
    if body.file_type not in _LEGACY_CHUNK_FILE_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported file_type")
    if body.group not in _LEGACY_CHUNK_GROUPS:
        raise HTTPException(status_code=400, detail="Unsupported upload group")
    expected_sha256 = body.expected_sha256.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise HTTPException(
            status_code=400,
            detail="expected_sha256 must be a 64-character hex digest",
        )
    expected_chunks = (
        body.total_size + UPLOAD_CHUNK_SIZE - 1
    ) // UPLOAD_CHUNK_SIZE
    if body.total_chunks != expected_chunks:
        raise HTTPException(
            status_code=400,
            detail=(
                f"total_chunks must equal {expected_chunks} for the "
                "declared size"
            ),
        )

    async with _upload_generation_barrier(session_id, state):
        try:
            upload_id = await upload_manager.init_upload(
                session_id=session_id,
                filename=body.filename,
                total_size=body.total_size,
                total_chunks=body.total_chunks,
                file_type=body.file_type,
                group=body.group,
                expected_sha256=expected_sha256,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "upload_id": upload_id,
        "chunk_size": UPLOAD_CHUNK_SIZE,
        "total_chunks": body.total_chunks
    }


@router.post("/session/{session_id}/upload/chunk/{upload_id}/{chunk_index}")
async def upload_chunk(
    session_id: str,
    upload_id: str,
    chunk_index: int,
    request: Request,
    file: UploadFile = File(...),
    chunk_hash: Optional[str] = Form(None)
):
    """Upload a single chunk"""
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(
        session_id=session_id, user_id=user_id,
    )

    # Import here to avoid circular import
    from backend.services.upload import upload_manager

    chunk_data = await read_chunk_with_limit(
        file, max_bytes=UPLOAD_CHUNK_SIZE,
    )

    async with _upload_generation_barrier(session_id, state):
        result = await upload_manager.save_chunk(
            upload_id=upload_id,
            chunk_index=chunk_index,
            chunk_data=chunk_data,
            chunk_hash=chunk_hash,
            session_id=session_id,
        )

    if not result["success"]:
        status_code = 404 if result.get("not_found") else (
            413 if result.get("too_large") else 400
        )
        raise HTTPException(status_code=status_code, detail=result["error"])

    return result


@router.post("/session/{session_id}/upload/complete-chunked/{upload_id}")
async def complete_chunked_upload(
    session_id: str,
    upload_id: str,
    request: Request,
    file_type: str = Form(None),
    group: Optional[str] = Form(None)
):
    """Complete chunked upload and assemble file"""
    # Import here to avoid circular import
    from backend.services.upload import upload_manager

    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)

    async with _upload_generation_barrier(session_id, state):
        status = await upload_manager.get_upload_status(
            upload_id, session_id=session_id,
        )
        if status is None:
            raise HTTPException(status_code=404, detail="Upload not found")

        file_type = status.get("file_type") or file_type
        group = status.get("group") or group
        if file_type not in _LEGACY_CHUNK_FILE_TYPES:
            raise HTTPException(status_code=400, detail="Unsupported file_type")
        if group not in _LEGACY_CHUNK_GROUPS:
            raise HTTPException(status_code=400, detail="Unsupported upload group")
        filename = safe_filename(status["filename"])
        if not filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        session_uploads = get_session_uploads(session_id)
        if file_type == "snrna_seq":
            final_path = (
                session_uploads / "snrna_seq" / (group or "control") / filename
            )
        elif file_type == "loom":
            final_path = (
                session_uploads / "loom" / (group or "control") / filename
            )
        elif file_type == "bulk_rna_seq":
            final_path = (
                session_uploads
                / "bulk_rna_seq"
                / (group or "control")
                / filename
            )
        elif file_type == "pathology":
            final_path = session_uploads / "pathology" / filename
        elif file_type == "biochemistry":
            final_path = session_uploads / "biochemistry" / filename
        else:
            final_path = session_uploads / "files" / filename
        final_path = validate_path_within(final_path, session_uploads)

        section_map = {
            "snrna_seq": "sequencing",
            "bulk_rna_seq": "sequencing",
            "loom": "sequencing",
            "pathology": "pathology",
            "biochemistry": "biochemistry",
        }
        type_map = {
            "snrna_seq": DATA_TYPE_SCRNASEQ,
            "bulk_rna_seq": DATA_TYPE_BULK_RNASEQ,
            "loom": "loom",
            "pathology": "uploaded",
            "biochemistry": "file",
        }
        # Generic supplementary files follow /upload/file: they are stored but
        # are not analysis inputs and therefore have no valid DataFile section.
        # Construct every typed record before assembly so schema validation can
        # never consume the upload's resumability artifacts.
        data_file = None
        existing_data_file = None
        if file_type != "file":
            data_file_id = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"scai:legacy-chunk-upload:{session_id}:{upload_id}",
            ))
            data_file = DataFile(
                id=data_file_id,
                filename=filename,
                file_path=str(final_path.resolve()),
                section=section_map[file_type],
                data_type=type_map[file_type],
                group_id=status.get("group_id"),
                sample_number=status.get("sample_number"),
            )
            existing_data_file = next(
                (item for item in state.data_files if item.id == data_file_id),
                None,
            )
            record_fields = (
                "filename",
                "file_path",
                "section",
                "data_type",
                "group_id",
                "sample_number",
            )
            if existing_data_file is not None and any(
                getattr(existing_data_file, field) != getattr(data_file, field)
                for field in record_fields
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Upload record conflicts with committed session state",
                )

        _check_session_upload_path(state, final_path, existing_data_file)

        # §7.3: the name is claimed before the bytes are assembled into it, so
        # a concurrent upload (of any kind) is refused rather than overwritten.
        record_key = _chunk_upload_record_key(upload_id)
        upload_metadata = (
            upload_records.generic_metadata(
                filename=filename,
                size=int(status.get("total_size") or 0),
                sha256=str(status.get("expected_sha256") or ""),
            )
            if file_type == "file"
            else upload_records.data_metadata(
                filename=filename,
                size=int(status.get("total_size") or 0),
                sha256=str(status.get("expected_sha256") or ""),
                section=section_map[file_type],
                data_type=type_map[file_type],
                group_id=status.get("group_id"),
                sample_number=status.get("sample_number"),
            )
        )
        chunk_record = await run_in_owned_thread(
            _begin_chunked_publication,
            session_uploads,
            final_path,
            record_key,
            upload_metadata,
            upload_id,
        )

        try:
            result = await upload_manager.complete_upload(
                upload_id,
                final_path,
                session_id=session_id,
                defer_cleanup=True,
            )
        except BaseException:
            # Nothing reached the final path, so the claim must not outlive the
            # attempt: the retry has to be allowed to claim it again.
            await _release_unpublished_chunk_claim(
                session_uploads, record_key, final_path,
            )
            raise
        if not result["success"]:
            await _release_unpublished_chunk_claim(
                session_uploads, record_key, final_path,
            )
            raise HTTPException(
                status_code=404 if result.get("not_found") else 400,
                detail=result["error"],
            )

        def _remove_uncommitted_record() -> None:
            if data_file is None:
                return
            state.data_files[:] = [
                item for item in state.data_files if item is not data_file
            ]

        async def _rollback_assembly() -> None:
            _remove_uncommitted_record()
            await run_in_owned_thread(
                upload_records.delete_record, session_uploads, record_key,
            )
            rolled_back = await upload_manager.rollback_assembled_upload(
                upload_id,
                final_path,
                session_id=session_id,
            )
            if not rolled_back:
                raise RuntimeError(
                    "Could not roll back an unpublished chunked upload"
                )

        cancellation = None
        save_completed = data_file is None
        if data_file is not None and existing_data_file is None:
            state.data_files.append(data_file)

            async def _persist_record() -> None:
                nonlocal save_completed
                # This is a transaction commit, not a best-effort checkpoint;
                # bypass the normal five-second save throttle.
                await require_session_write(_async_save_session_under_lifecycle(
                    session_id,
                    state,
                    force=True,
                ))
                save_completed = True

            save_task = asyncio.create_task(
                _persist_record(),
                name=f"legacy-upload-state-commit:{session_id}:{upload_id}",
            )
            try:
                await await_with_deferred_cancellation(save_task)
            except asyncio.CancelledError as exc:
                if save_completed:
                    cancellation = exc
                else:
                    rollback = asyncio.create_task(
                        _rollback_assembly(),
                        name=f"legacy-upload-rollback:{session_id}:{upload_id}",
                    )
                    await await_with_deferred_cancellation(rollback)
                    raise
            except BaseException:
                rollback = asyncio.create_task(
                    _rollback_assembly(),
                    name=f"legacy-upload-rollback:{session_id}:{upload_id}",
                )
                await await_with_deferred_cancellation(rollback)
                raise
        elif existing_data_file is not None:
            save_completed = True

        cleanup = asyncio.create_task(
            upload_manager.commit_completed_upload(
                upload_id,
                session_id=session_id,
                data_file_id=data_file.id if data_file is not None else None,
            ),
            name=f"legacy-upload-cleanup:{session_id}:{upload_id}",
        )
        try:
            cleanup_complete = await await_with_deferred_cancellation(cleanup)
        except asyncio.CancelledError as exc:
            cancellation = cancellation or exc
            cleanup_complete = cleanup.result()
        result["cleanup_pending"] = not cleanup_complete

        if save_completed:
            # Only now is the publication a fact: the bytes are at their final
            # path and the session records them. A crash before this point
            # leaves "publishing", which the retry resolves by re-verifying
            # the exact destination size and digest.
            await run_in_owned_thread(
                upload_records.write_record,
                session_uploads,
                record_key,
                {
                    **chunk_record,
                    "state": upload_records.STATE_PUBLISHED,
                    "file_id": data_file.id if data_file is not None else "",
                    "metadata": upload_metadata,
                    "published_at": upload_records.utcnow(),
                },
            )

        if cancellation is not None:
            raise cancellation

        return APIResponse(
            success=True,
            message=f"File uploaded successfully: {filename}",
            data=result,
        )


@router.get("/session/{session_id}/upload/status/{upload_id}")
async def get_chunked_upload_status(session_id: str, upload_id: str, request: Request):
    """Get chunked upload progress"""
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(
        session_id=session_id, user_id=user_id,
    )

    # Import here to avoid circular import
    from backend.services.upload import upload_manager

    status = await upload_manager.get_upload_status(
        upload_id, session_id=session_id,
    )
    if status is None:
        raise HTTPException(status_code=404, detail="Upload not found")
    return status


@router.delete("/session/{session_id}/upload/cancel/{upload_id}")
async def cancel_chunked_upload(session_id: str, upload_id: str, request: Request):
    """Cancel and cleanup a chunked upload"""
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(
        session_id=session_id, user_id=user_id,
    )

    # Import here to avoid circular import
    from backend.services.upload import upload_manager

    async with _upload_generation_barrier(session_id, state):
        result = await upload_manager.cancel_upload(
            upload_id, session_id=session_id,
        )
    if not result.get("success"):
        raise HTTPException(status_code=404, detail=result.get("error", "Upload not found"))
    # A cancelled upload releases its name claim along with its chunks.
    await run_in_owned_thread(
        upload_records.delete_record,
        get_session_uploads(session_id),
        _chunk_upload_record_key(upload_id),
    )
    return {"success": True, "message": "Upload cancelled"}
