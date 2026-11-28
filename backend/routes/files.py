"""File serving routes for filesystem access."""
import os
import secrets
import stat
import threading
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from backend.config import (
    SESSION_DIR, REPORTS_DIR, UPLOAD_DIR, STATE_DIR, WORKSPACE_DIR,
    get_session_dir,
)
from backend.models.user import USER_ACCESSIBLE_STATUSES
from backend.utils.auth import get_db, require_session_ownership
from backend.services.export_lifecycle_parts.responses import PinnedFileResponse
from backend.utils.files import (
    content_disposition_header,
    secure_file_response,
    validate_session_id,
)

router = APIRouter(prefix="/api", tags=["files"])

_ALLOWED_DIRS = [
    Path(SESSION_DIR).resolve(),
    Path(REPORTS_DIR).resolve(),
    Path(UPLOAD_DIR).resolve(),
    Path(STATE_DIR).resolve(),
    Path(WORKSPACE_DIR).resolve(),
]

# Native browser downloads (a plain <a download> navigation) carry no
# Authorization header.  The ticket below is the only file-delivery exception:
# it is minted by an authenticated, ownership-checked request, names exactly one
# regular file inside that session, is bound to the minting user, expires
# quickly, and is consumed by the first delivery.  It never grants a general
# anonymous read path.
_DELIVERY_TICKET_TTL_SECONDS = 120
_DELIVERY_TICKET_MAX_ENTRIES = 128
_DELIVERY_TICKET_PURPOSE = "data-file"

_delivery_tickets: dict[str, dict] = {}
_delivery_tickets_lock = threading.Lock()


def _open_session_file(root: Path, path: Path) -> int:
    """Open the authorized relative name without following replaced path components."""
    if not any(path.is_relative_to(allowed) for allowed in _ALLOWED_DIRS):
        raise HTTPException(status_code=403, detail="Access denied")
    parts = path.relative_to(root).parts
    if not parts:
        raise HTTPException(status_code=400, detail="Not a file")
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        parent_fd = os.open(root, directory_flags)
        try:
            for part in parts[:-1]:
                child_fd = os.open(part, directory_flags, dir_fd=parent_fd)
                os.close(parent_fd)
                parent_fd = child_fd
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)
    except OSError:
        raise HTTPException(status_code=404, detail="File not found") from None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise HTTPException(status_code=400, detail="Not a file")
    return fd


def _prune_delivery_tickets(now: float, *, reserve_slot: bool = False) -> None:
    """Drop expired tickets and keep the in-memory registry bounded."""
    for token in [
        token for token, info in _delivery_tickets.items()
        if float(info.get("expires_at", 0.0)) <= now
    ]:
        _delivery_tickets.pop(token, None)
    while reserve_slot and len(_delivery_tickets) >= _DELIVERY_TICKET_MAX_ENTRIES:
        oldest = min(
            _delivery_tickets,
            key=lambda token: float(_delivery_tickets[token].get("created_at", 0.0)),
        )
        _delivery_tickets.pop(oldest, None)


@router.get("/file")
async def get_file(path: str, request: Request):
    """Serve a file from the filesystem — authenticated and ownership-checked.

    Only plain raster images may be rendered inline.  HTML, SVG, XML and every
    other active or unknown type is forced to a download with nosniff.
    """
    from backend.utils.agent_llm import validate_file_path_ownership as _validate_file_path_ownership
    root, resolved = await _validate_file_path_ownership(path, request)
    fd = _open_session_file(root, resolved)
    try:
        return secure_file_response(resolved, allow_inline=True, file_fd=fd)
    except BaseException:
        os.close(fd)
        raise


@router.get("/download")
async def download_file(path: str, request: Request):
    """Download a file — authenticated and ownership-checked."""
    from backend.utils.agent_llm import validate_file_path_ownership as _validate_file_path_ownership
    root, resolved = await _validate_file_path_ownership(path, request)
    fd = _open_session_file(root, resolved)
    try:
        return secure_file_response(resolved, media_type="application/octet-stream", file_fd=fd)
    except BaseException:
        os.close(fd)
        raise


@router.get("/session/{session_id}/file-delivery/ticket")
async def create_file_delivery_ticket(
    session_id: str,
    path: str,
    request: Request,
):
    """Mint a short-lived one-shot URL for one already-authorized file.

    This exists only so a browser can stream a single large data file natively;
    every mint call still goes through the normal authenticated session and
    path-ownership checks.  The ticket is bound to the exact resolved file,
    session, purpose, and owner, and is never written to the report or session.
    """
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    from backend.utils.agent_llm import validate_file_path_ownership as _validate_file_path_ownership
    root, real_path = await _validate_file_path_ownership(path, request, expected_session_id=session_id)
    fd = _open_session_file(root, real_path)
    try:
        metadata = os.fstat(fd)
    finally:
        os.close(fd)
    token = secrets.token_urlsafe(32)
    now = time.monotonic()
    record = {
        "session_id": session_id,
        "user_id": user_id,
        "path": os.fspath(real_path),
        "filename": real_path.name,
        "identity": (metadata.st_dev, metadata.st_ino, metadata.st_ctime_ns, metadata.st_size),
        "purpose": _DELIVERY_TICKET_PURPOSE,
        "created_at": now,
        "expires_at": now + _DELIVERY_TICKET_TTL_SECONDS,
    }
    with _delivery_tickets_lock:
        _prune_delivery_tickets(now, reserve_slot=True)
        _delivery_tickets[token] = record

    return {
        "download_url": (
            f"/api/session/{session_id}/file-delivery/download?token={token}"
        ),
        "filename": real_path.name,
        "expires_in": _DELIVERY_TICKET_TTL_SECONDS,
    }


@router.get("/session/{session_id}/file-delivery/download")
async def download_delivered_file(
    session_id: str,
    request: Request,
    token: str = "",
):
    """Redeem one file-delivery ticket exactly once.

    No Authorization header reaches this route from a native download, so the
    unguessable ticket is the only credential.  A caller that does present an
    Authorization header is still checked for session ownership, and concurrent
    or repeated redemption finds the ticket already consumed.
    """
    validate_session_id(session_id)

    now = time.monotonic()
    with _delivery_tickets_lock:
        _prune_delivery_tickets(now)
        info = _delivery_tickets.get(token) if token else None
        if (
            info is None
            or info.get("session_id") != session_id
            or float(info.get("expires_at", 0.0)) <= now
            or info.get("purpose") != _DELIVERY_TICKET_PURPOSE
        ):
            raise HTTPException(status_code=404, detail="Download is not available")

    user_id = getattr(request.state, "user_id", None)
    owner = info["user_id"]
    if user_id and user_id != owner:
        raise HTTPException(status_code=404, detail="Download is not available")
    db = await get_db()
    account = await db.get_user_by_id(owner)
    if not account or account.status not in USER_ACCESSIBLE_STATUSES:
        raise HTTPException(status_code=404, detail="Download is not available")
    await require_session_ownership(session_id=session_id, user_id=owner)

    with _delivery_tickets_lock:
        info = _delivery_tickets.pop(token, None)
        if (
            info is None
            or info.get("session_id") != session_id
            or float(info.get("expires_at", 0.0)) <= time.monotonic()
            or info.get("purpose") != _DELIVERY_TICKET_PURPOSE
        ):
            raise HTTPException(status_code=404, detail="Download is not available")

    root = Path(get_session_dir(session_id)).resolve()
    real_path = Path(info["path"])
    if not real_path.is_relative_to(root):
        raise HTTPException(status_code=404, detail="Download is not available")
    fd = _open_session_file(root, real_path)
    try:
        metadata = os.fstat(fd)
        identity = metadata.st_dev, metadata.st_ino, metadata.st_ctime_ns, metadata.st_size
        if identity != info["identity"]:
            raise HTTPException(status_code=404, detail="Download is not available")
        return PinnedFileResponse(
            real_path, file_fd=fd, media_type="application/octet-stream",
            headers={
                "Content-Disposition": content_disposition_header(info["filename"]),
                "Cache-Control": "no-store",
            },
        )
    except BaseException:
        os.close(fd)
        raise
