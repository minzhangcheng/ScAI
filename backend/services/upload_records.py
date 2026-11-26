"""Durable upload publication records and their metadata contract (T4 §7.3).

An upload is not one write.  It is: stage the bytes, publish them under a
final name, then record the reference in the session.  A process can die
between any two of those, and the client retries whatever it did not see an
answer for.  A *publication record* is the durable fact that ties the three
together:

    1. stage bytes, compute size + sha256
    2. write the record  state="publishing"   (before anything is published)
    3. publish to the final path, never overwriting an existing name
    4. write the record  state="published"
    5. write the session receipt (DataFile / generic_upload_receipts)

Because the record is written before step 3, a retry can tell "nobody has
published this yet" from "this very request already published it" from "a
different request owns that name".  Because it is only marked published after
step 3, a crash there is recoverable too.  And because step 5 is last, a retry
that finds "published, no receipt" simply finishes step 5 instead of
publishing twice.

Two properties are deliberate:

* the record directory lives inside the session's upload root but in its own
  namespace (``.upload-records/``).  ``backend.utils.files.safe_filename``
  rejects any user name starting with ``.``, so no upload can collide with it;
* the record filename is *derived by the server* from the client's upload id
  (a digest), never taken from it, so a client cannot choose a path and a
  record can never collide with another record.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from backend.utils.files import atomic_write_json, fsync_directory

#: Metadata directory, relative to one session's upload root.
RECORD_DIRNAME = ".upload-records"

ENDPOINT_DATA = "data"
ENDPOINT_GENERIC = "generic"

STATE_PUBLISHING = "publishing"
STATE_PUBLISHED = "published"

#: Everything that changes what an upload *means*.  Idempotency compares all
#: of it: two requests that disagree on any of these produced different
#: results and must not share a reference.
METADATA_KEYS = (
    "endpoint",
    "filename",
    "size",
    "sha256",
    "section",
    "data_type",
    "group_id",
    "sample_number",
)

#: The subset that can be compared before the body has been read.  It is what
#: lets a conflicting retry be refused without consuming the upload.
STRUCTURAL_KEYS = (
    "endpoint",
    "filename",
    "section",
    "data_type",
    "group_id",
    "sample_number",
)

_CLIENT_UPLOAD_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")


class UploadRecordError(ValueError):
    """A client upload id that cannot be used as an idempotency key."""


def normalize_client_upload_id(value: Any) -> str:
    """Return the canonical client id or raise ``UploadRecordError``."""
    text = str(value or "").strip()
    if not _CLIENT_UPLOAD_ID_RE.fullmatch(text):
        raise UploadRecordError(
            "client_upload_id must be 1-128 characters from "
            "[A-Za-z0-9._:-] starting with a letter or digit"
        )
    return text


def record_token(client_upload_id: str) -> str:
    """Server-derived, filesystem-safe token for one client upload id."""
    return hashlib.sha256(
        str(client_upload_id).encode("utf-8", "surrogatepass")
    ).hexdigest()[:40]


def record_dir(upload_root: Path) -> Path:
    return Path(upload_root) / RECORD_DIRNAME


def record_path(upload_root: Path, client_upload_id: str) -> Path:
    return record_dir(upload_root) / f"{record_token(client_upload_id)}.json"


def staging_path(final_path: Path, client_upload_id: str) -> Path:
    """Deterministic staging name for one client upload id.

    Deterministic (not random) so a crashed attempt's residue is still
    recognisably *this* request's, and because ``safe_filename`` forbids a
    leading dot no user file can ever occupy it.
    """
    final_path = Path(final_path)
    return final_path.with_name(
        f".{final_path.name}.{record_token(client_upload_id)}.uploading"
    )


def read_record(
    upload_root: Path, client_upload_id: str,
) -> Optional[Dict[str, Any]]:
    """Read one record, or None when it is absent or unusable."""
    path = record_path(upload_root, client_upload_id)
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        payload = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    if str(payload.get("client_upload_id") or "") != str(client_upload_id):
        return None
    return payload


def write_record(
    upload_root: Path,
    client_upload_id: str,
    payload: Mapping[str, Any],
) -> Dict[str, Any]:
    """Atomically and durably replace this request's record.

    ``atomic_write_json`` fsyncs both the record file and its directory, so a
    record that a later process can read is a record that survived the crash.
    """
    record = dict(payload)
    record["client_upload_id"] = str(client_upload_id)
    atomic_write_json(
        record_path(upload_root, client_upload_id), record, canonical=True,
    )
    return record


def delete_record(upload_root: Path, client_upload_id: str) -> None:
    path = record_path(upload_root, client_upload_id)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return
    try:
        fsync_directory(path.parent)
    except OSError:
        # Some filesystems cannot fsync a directory; the unlink is complete.
        pass


def same_final_path(recorded: Any, target: Path) -> bool:
    """Compare server-derived destination paths without a filesystem lookup."""
    if not isinstance(recorded, (str, Path)) or not recorded:
        return False
    return os.path.abspath(recorded) == os.path.abspath(target)


def records_claiming(
    upload_root: Path, final_path: Path,
) -> List[Dict[str, Any]]:
    """Every record that already claims this final path.

    The lookup is complete: every record is read, so a name claimed after the
    4096th record can never be treated as free.  A name is claimed from the
    moment its record exists, i.e. *before* the bytes are published.  That is
    what lets a competing request be refused even while the owning request is
    still between steps 2 and 3.
    """
    directory = record_dir(upload_root)
    if not directory.is_dir():
        return []
    claimed: List[Dict[str, Any]] = []
    try:
        entries = sorted(directory.glob("*.json"))
    except OSError:
        return []
    for entry in entries:
        try:
            payload = json.loads(entry.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        if not str(payload.get("client_upload_id") or ""):
            continue
        if same_final_path(payload.get("final_path"), final_path):
            claimed.append(payload)
    return claimed


def data_metadata(
    *,
    filename: str,
    size: int,
    sha256: str,
    section: str,
    data_type: str,
    group_id: Optional[str],
    sample_number: Optional[int],
) -> Dict[str, Any]:
    """Canonical metadata for an analysis-input upload."""
    return {
        "endpoint": ENDPOINT_DATA,
        "filename": str(filename),
        "size": int(size),
        "sha256": str(sha256),
        "section": str(section),
        "data_type": str(data_type),
        "group_id": str(group_id) if group_id else None,
        "sample_number": None if sample_number is None else int(sample_number),
    }


def generic_metadata(*, filename: str, size: int, sha256: str) -> Dict[str, Any]:
    """Canonical metadata for a generic (non-input) attachment."""
    return {
        "endpoint": ENDPOINT_GENERIC,
        "filename": str(filename),
        "size": int(size),
        "sha256": str(sha256),
        "section": None,
        "data_type": None,
        "group_id": None,
        "sample_number": None,
    }


def _normalize(key: str, value: Any) -> Any:
    if key == "sample_number":
        if value is None or value == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    if key == "size":
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    if key == "group_id":
        return str(value) if value else None
    if value is None:
        return None
    return str(value)


def metadata_conflicts(
    recorded: Mapping[str, Any], requested: Mapping[str, Any],
) -> List[str]:
    """Field names on which two metadata sets disagree."""
    conflicts: List[str] = []
    for key in METADATA_KEYS:
        if _normalize(key, recorded.get(key)) != _normalize(
            key, requested.get(key)
        ):
            conflicts.append(key)
    return conflicts


def metadata_matches(
    recorded: Mapping[str, Any], requested: Mapping[str, Any],
) -> bool:
    return not metadata_conflicts(recorded, requested)


def structural_conflicts(
    recorded: Mapping[str, Any], requested: Mapping[str, Any],
) -> List[str]:
    """Metadata fields that disagree without looking at the bytes."""
    return [
        key for key in STRUCTURAL_KEYS
        if _normalize(key, recorded.get(key)) != _normalize(
            key, requested.get(key)
        )
    ]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()
