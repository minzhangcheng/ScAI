"""File path safety, durable I/O, and atomic write utilities — no imports from backend.main."""
import logging
import os
import re
import shutil
import tempfile
from urllib.parse import quote
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse

logger = logging.getLogger(__name__)


# ── Safe delivery of files and generated HTML ───────────────────────────
# Only actual raster image types may be rendered inline.  SVG, XML, HTML and
# every other "active" document type are always delivered as an attachment,
# with an explicit media type and nosniff, so a browser never executes bytes
# that a report or upload happened to name .html/.svg.

SAFE_INLINE_IMAGE_MEDIA_TYPES: Dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".avif": "image/avif",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}

KNOWN_MEDIA_TYPES: Dict[str, str] = {
    **SAFE_INLINE_IMAGE_MEDIA_TYPES,
    ".html": "text/html",
    ".htm": "text/html",
    ".xhtml": "application/xhtml+xml",
    ".svg": "image/svg+xml",
    ".xml": "application/xml",
    ".json": "application/json",
    ".ipynb": "application/json",
    ".csv": "text/csv",
    ".txt": "text/plain",
    ".pdf": "application/pdf",
    ".zip": "application/zip",
    ".tar": "application/x-tar",
    ".gz": "application/gzip",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
}

# Static documents that must be previewed only inside a sandboxed frame.
STATIC_HTML_CSP = (
    "sandbox; default-src 'none'; img-src data:; style-src 'unsafe-inline'; "
    "font-src data:"
)

# Types a browser may interpret as a document or script if it ignores the
# attachment disposition.  They always receive the static sandbox CSP.
ACTIVE_CONTENT_EXTENSIONS = frozenset({
    ".html", ".htm", ".xhtml", ".svg", ".svgz", ".xml", ".xsl",
    ".js", ".mjs", ".css",
})


def _safe_header_filename(filename: str | None, fallback: str = "download") -> str:
    """Return a basename safe to place inside a Content-Disposition header."""
    name = Path(str(filename or fallback)).name
    name = name.replace("\r", "_").replace("\n", "_").replace('"', "_").replace("\\", "_")
    return name or fallback


def content_disposition_header(filename: str | None, *, inline: bool = False) -> str:
    disposition = "inline" if inline else "attachment"
    name = _safe_header_filename(filename)
    if name.isascii() and name.isprintable():
        return f'{disposition}; filename="{name}"'
    return f"{disposition}; filename*=UTF-8''{quote(name, safe='')}"


def secure_file_response(
    path: str | Path,
    *,
    filename: str | None = None,
    media_type: str | None = None,
    allow_inline: bool = False,
    file_fd: int | None = None,
    csp: str | None = None,
    extra_headers: Optional[Dict[str, str]] = None,
) -> FileResponse:
    """Build a file response with an explicit type and attachment policy.

    ``allow_inline=True`` permits only the raster formats in
    ``SAFE_INLINE_IMAGE_MEDIA_TYPES``.  Every other extension (including SVG,
    HTML and unknown types) is forced to an attachment regardless of the
    caller-provided media type.
    """
    path = Path(path)
    extension = path.suffix.lower()
    inline_media_type = (
        SAFE_INLINE_IMAGE_MEDIA_TYPES.get(extension) if allow_inline else None
    )
    headers: Dict[str, str] = {"X-Content-Type-Options": "nosniff"}

    if inline_media_type is not None:
        resolved_media_type = inline_media_type
        headers["Content-Disposition"] = content_disposition_header(
            filename or path.name, inline=True
        )
    else:
        resolved_media_type = (
            media_type
            or KNOWN_MEDIA_TYPES.get(extension)
            or "application/octet-stream"
        )
        headers["Content-Disposition"] = content_disposition_header(
            filename or path.name
        )

    if csp is None and extension in ACTIVE_CONTENT_EXTENSIONS:
        csp = STATIC_HTML_CSP
    if csp:
        headers["Content-Security-Policy"] = csp
    if extra_headers:
        headers.update(extra_headers)

    if file_fd is not None:
        from backend.services.export_lifecycle_parts.responses import PinnedFileResponse
        return PinnedFileResponse(path, file_fd=file_fd, media_type=resolved_media_type, headers=headers)
    return FileResponse(
        str(path),
        media_type=resolved_media_type,
        headers=headers,
    )


def secure_html_response(
    content: str,
    *,
    filename: str,
    csp: str = STATIC_HTML_CSP,
    extra_headers: Optional[Dict[str, str]] = None,
) -> HTMLResponse:
    """Return generated HTML as an attachment that can never execute inline."""
    headers: Dict[str, str] = {
        "X-Content-Type-Options": "nosniff",
        "Content-Disposition": content_disposition_header(filename),
        "Content-Security-Policy": csp,
    }
    if extra_headers:
        headers.update(extra_headers)
    return HTMLResponse(content=content, headers=headers)



# Flat state files written before the session-centric directory migration.
# Keep this exact: session IDs may contain underscores and one valid ID may be
# a prefix of another, so a glob such as ``f"{session_id}*"`` crosses session
# ownership boundaries.
LEGACY_SESSION_STATE_SUFFIXES = (
    ".ipynb",
    "_state.json",
    "_session.pkl",
    "_bioinfo_checkpoint.json",
    "_report_checkpoint.json",
)


def legacy_session_state_paths(
    state_dir: str | Path,
    session_id: str,
) -> tuple[Path, ...]:
    """Return the exact legacy flat-state paths owned by *session_id*."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", session_id or ""):
        return ()
    root = Path(state_dir)
    return tuple(root / f"{session_id}{suffix}" for suffix in LEGACY_SESSION_STATE_SUFFIXES)


def session_notebook_paths(states_dir: Path, legacy_root: Path, session_id: str) -> list[Path]:
    """Select one notebook per archive name, preferring the session directory."""
    by_name = {path.name: path for path in states_dir.glob("*") if path.suffix.lower() == ".ipynb"}
    for path in legacy_session_state_paths(legacy_root, session_id):
        if path.suffix == ".ipynb" and (path.is_file() or path.is_symlink()):
            by_name.setdefault(path.name, path)
    return [by_name[name] for name in sorted(by_name)]


def safe_filename(filename: str) -> str:
    """Extract safe base filename, preventing path traversal.
    Returns empty string for invalid input.
    """
    name = Path(filename).name
    if not name or name.startswith('.'):
        return ""
    return name


def validate_session_id(session_id: str) -> None:
    """Validate session ID to prevent path traversal (whitelist approach)."""
    if not session_id or len(session_id) > 128 or not re.match(r'^[a-zA-Z0-9_-]+$', session_id):
        raise HTTPException(status_code=400, detail="Invalid session ID")


def slugify_session_name(name: str) -> str:
    """Sanitize a session name into a safe filename slug."""
    safe = re.sub(r'\s+', '_', "".join(c if c.isalnum() or c in '-_ ' else '' for c in name).strip())
    return safe if safe else "session"


def validate_path_within(path: Path, parent: Path) -> Path:
    """Validate that resolved path stays within expected parent directory."""
    resolved = path.resolve()
    parent_resolved = parent.resolve()
    if resolved != parent_resolved and not resolved.is_relative_to(parent_resolved):
        raise HTTPException(status_code=400, detail="Invalid path: path traversal detected")
    return resolved


@asynccontextmanager
async def temp_file_on_error(tmp_path: str) -> AsyncIterator[None]:
    """Context manager that deletes *tmp_path* if the body raises an exception.

    Usage::

        async with temp_file_on_error(tmp_path):
            await asyncio.to_thread(_build_tar, ...)
        # If we reach here the file is intact; caller is responsible for
        # scheduling its eventual deletion (e.g. via FileResponse background).
    """
    try:
        yield
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise


def resolve_figure_in_workspace(
    basename: str,
    workspace_dir: Path,
    seen_stems: Optional[Set[str]] = None,
) -> Optional[Path]:
    """Locate a figure file by basename within the workspace directory tree.

    Searches in priority order:
    1. workspace_dir / basename  (root)
    2. workspace_dir / "figures" / basename  (figures subdir)
    3. workspace_dir.rglob(basename)  (deep search — catches results/<dir>/figures/)

    Returns the first existing match, or None.  When multiple deep matches
    exist, the sorted-first is chosen deterministically and a warning is logged.

    If *seen_stems* is provided and the file's stem is already present, returns
    None (caller already collected a figure with that stem).
    """
    stem = os.path.splitext(basename)[0]
    if seen_stems is not None and stem in seen_stems:
        return None

    for candidate in [workspace_dir / basename, workspace_dir / "figures" / basename]:
        if candidate.exists():
            return candidate

    matches = [
        m for m in sorted(workspace_dir.rglob(basename))
        if m.suffix.lower() in (".png", ".jpg", ".jpeg")
    ]
    if not matches:
        return None
    if len(matches) > 1:
        logger.warning("Multiple workspace files named %s; using %s", basename, matches[0])
    return matches[0]


# ── Durable atomic I/O primitives ───────────────────────────────────


def fsync_directory(path: Path) -> None:
    """Fsync *path* (must be a directory) to ensure its metadata is durable."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes, *, mode: int | None = None) -> None:
    """Atomically write *data* to *path* using a unique temp file and fsync(dir).

    On failure the temp file is removed.  Creates parent directories as needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(raw_tmp)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
        fsync_directory(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text to *path*."""
    atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: Path, payload: Any, *, canonical: bool = False) -> None:
    """Atomically write JSON to *path*.

    When *canonical* is True, use sorted keys and compact separators
    (matching the canonical manifest serialisation pattern).
    """
    import json
    if canonical:
        data = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    else:
        data = json.dumps(payload)
    atomic_write_text(path, data)


def atomic_copy_file(src: Path, dst: Path) -> None:
    """Atomically copy *src* to *dst*, fsyncing the destination directory.

    Reads *src*, writes to a unique temp next to *dst*, then renames.
    """
    data = src.read_bytes()
    atomic_write_bytes(dst, data)
