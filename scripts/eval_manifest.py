"""Shared durable-identity, locking, and atomic-publish helpers for the pilot.

The two pilot CLIs live next to this module and import it directly.  Keeping the
canonical encoding, digest, manifest validation, locking, and atomic-write rules
in one place ensures the generator and the blind scorer agree on what an
identity means without duplicating safety-critical code.

Only standard-library modules are used.  Locks are ``flock`` locks on ordinary
files: the lock file may remain on disk after a crash, but the kernel releases
the lock itself, so it can never become a permanent deadlock marker.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit


MANIFEST_VERSION = 1

GENERATION_PRIVATE_KIND = "method-guidance-generation-private"
GENERATION_PUBLIC_KIND = "method-guidance-generation-public"
CASE_RECORD_KIND = "method-guidance-case-record"
CASE_STAGING_KIND = "method-guidance-case-staging"
CASE_COMPLETION_KIND = "method-guidance-case-complete"
SCORING_KIND = "method-guidance-scoring"
SCORE_KIND = "method-guidance-score"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError, RuntimeError):
    """Base class for identity, compatibility, and publication failures.

    Inheriting from both ``ValueError`` and ``RuntimeError`` keeps the failure
    catchable by callers written against either convention.
    """


class ManifestConflict(ManifestError):
    """Existing evidence cannot be safely consumed or overwritten."""


class ManifestValidationError(ManifestError):
    """A manifest or artifact is structurally invalid."""


class LockTimeout(RuntimeError):
    """A recoverable ``flock`` lock could not be acquired in time."""


def canonical_json(value: Any) -> str:
    """Return the canonical JSON text used for every identity digest."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("sha256_text requires a string")
    return sha256_bytes(text.encode("utf-8"))


def payload_sha256(value: Any) -> str:
    return sha256_text(canonical_json(value))


def identity_sha256(identity: dict) -> str:
    """Hash a stable identity object; volatile fields must not be present."""
    if not isinstance(identity, dict):
        raise ManifestValidationError("identity must be an object")
    return payload_sha256(identity)


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def json_bytes(payload: Any) -> bytes:
    """Encode a persisted artifact deterministically, with a final newline."""
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def atomic_write_bytes(path: Path, data: bytes, *, mode: Optional[int] = None) -> str:
    """Write bytes through a same-directory temporary file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-",
        dir=str(path.parent),
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(temporary, mode)
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return sha256_bytes(data)


def atomic_write_json(path: Path, payload: Any, *, mode: Optional[int] = None) -> str:
    """Atomically write canonical-ish pretty JSON and return its byte digest."""
    return atomic_write_bytes(path, json_bytes(payload), mode=mode)


def read_json(path: Path, *, description: str = "JSON artifact") -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ManifestConflict(f"{description} is unreadable: {path}: {exc}") from exc
    try:
        return json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ManifestValidationError(
            f"{description} is not valid JSON: {path}: {exc}"
        ) from exc


def _require_sha256(value: Any, field: str, *, description: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ManifestValidationError(
            f"{description} field {field} is not a SHA-256 digest"
        )
    return value


def make_manifest(
    *,
    kind: str,
    identity: dict,
    created_at: Optional[str] = None,
    **extra: Any,
) -> dict:
    """Build a versioned manifest whose identity digest is self-verifying."""
    manifest = dict(extra)
    manifest.update(
        {
            "manifest_version": MANIFEST_VERSION,
            "kind": kind,
            "created_at": created_at
            or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "identity": identity,
            "identity_sha256": identity_sha256(identity),
        }
    )
    return manifest


def validate_manifest(manifest: Any, *, kind: str) -> dict:
    """Validate a manifest version, kind, identity, and self-digest.

    Version or kind incompatibility is reported as a conflict rather than as a
    validation error because existing bytes must be preserved and the operator
    must choose a new run directory.
    """
    if not isinstance(manifest, dict):
        raise ManifestValidationError("manifest must be a JSON object")
    version = manifest.get("manifest_version")
    if version != MANIFEST_VERSION:
        raise ManifestConflict(
            f"manifest version {version!r} is incompatible with "
            f"version {MANIFEST_VERSION}; preserve the existing run and "
            "start a new output directory"
        )
    if manifest.get("kind") != kind:
        raise ManifestConflict(
            f"manifest kind {manifest.get('kind')!r} is not {kind!r}"
        )
    identity = manifest.get("identity")
    if not isinstance(identity, dict):
        raise ManifestValidationError("manifest identity must be an object")
    declared = manifest.get("identity_sha256")
    _require_sha256(declared, "identity_sha256", description="manifest")
    if declared != identity_sha256(identity):
        raise ManifestConflict(
            "manifest identity digest does not match its stable identity"
        )
    created_at = manifest.get("created_at")
    if not isinstance(created_at, str) or not created_at:
        raise ManifestValidationError("manifest created_at is missing")
    return identity


def validate_completion_marker(marker: Any, *, case_id: str) -> dict:
    """Validate the public completion marker without opening the mapping."""
    if not isinstance(marker, dict):
        raise ManifestValidationError("completion marker must be an object")
    if marker.get("manifest_version") != MANIFEST_VERSION:
        raise ManifestConflict(
            f"completion marker version {marker.get('manifest_version')!r} "
            "is incompatible"
        )
    if marker.get("kind") != CASE_COMPLETION_KIND:
        raise ManifestConflict("completion marker has an unexpected kind")
    if marker.get("case_id") != case_id:
        raise ManifestConflict(
            f"completion marker case {marker.get('case_id')!r} does not match "
            f"{case_id!r}"
        )
    _require_sha256(
        marker.get("pair_sha256"), "pair_sha256", description="completion marker"
    )
    _require_sha256(
        marker.get("mapping_sha256"),
        "mapping_sha256",
        description="completion marker",
    )
    # Bind the marker to the generation run that produced its pair.  Without
    # this digest a valid pair and marker from another run with the same
    # case_id could be transplanted and silently accepted.
    if marker.get("generation_identity_sha256") is None:
        raise ManifestConflict(
            "completion marker has no generation identity proof (legacy "
            "format); preserve it and start a new output directory"
        )
    _require_sha256(
        marker.get("generation_identity_sha256"),
        "generation_identity_sha256",
        description="completion marker",
    )
    return marker


def validate_case_record(record: Any, *, case_id: str) -> dict:
    """Validate a private generation-side case record."""
    if not isinstance(record, dict):
        raise ManifestValidationError("case record must be an object")
    if record.get("manifest_version") != MANIFEST_VERSION:
        raise ManifestConflict("case record version is incompatible")
    if record.get("kind") != CASE_RECORD_KIND:
        raise ManifestConflict("case record has an unexpected kind")
    if record.get("case_id") != case_id:
        raise ManifestConflict("case record case_id does not match")
    identity = record.get("identity")
    if not isinstance(identity, dict):
        raise ManifestValidationError("case record identity must be an object")
    declared = record.get("identity_sha256")
    _require_sha256(declared, "identity_sha256", description="case record")
    if declared != identity_sha256(identity):
        raise ManifestConflict("case record identity digest mismatch")
    _require_sha256(
        record.get("pair_sha256"), "pair_sha256", description="case record"
    )
    _require_sha256(
        record.get("mapping_sha256"), "mapping_sha256", description="case record"
    )
    return record


def validate_staging_record(record: Any, *, case_id: str) -> dict:
    """Validate the private staging-completion record written last."""
    if not isinstance(record, dict):
        raise ManifestValidationError("staging record must be an object")
    if record.get("manifest_version") != MANIFEST_VERSION:
        raise ManifestConflict("staging record version is incompatible")
    if record.get("kind") != CASE_STAGING_KIND:
        raise ManifestConflict("staging record has an unexpected kind")
    if record.get("case_id") != case_id:
        raise ManifestConflict("staging record case_id does not match")
    identity = record.get("identity")
    if not isinstance(identity, dict):
        raise ManifestValidationError("staging record identity must be an object")
    declared = record.get("identity_sha256")
    _require_sha256(declared, "identity_sha256", description="staging record")
    if declared != identity_sha256(identity):
        raise ManifestConflict("staging record identity digest mismatch")
    _require_sha256(
        record.get("pair_sha256"), "pair_sha256", description="staging record"
    )
    _require_sha256(
        record.get("mapping_sha256"),
        "mapping_sha256",
        description="staging record",
    )
    return record


def validate_score_payload(payload: Any) -> dict:
    """Validate the outer score file before it is published or reused."""
    if not isinstance(payload, dict):
        raise ManifestValidationError("score payload must be an object")
    if payload.get("manifest_version") != MANIFEST_VERSION:
        raise ManifestConflict("score payload version is incompatible")
    if payload.get("kind") != SCORE_KIND:
        raise ManifestConflict("score payload has an unexpected kind")
    if not isinstance(payload.get("case_id"), str) or not payload["case_id"]:
        raise ManifestValidationError("score payload case_id is missing")
    _require_sha256(
        payload.get("pair_sha256"), "pair_sha256", description="score payload"
    )
    _require_sha256(
        payload.get("scoring_identity_sha256"),
        "scoring_identity_sha256",
        description="score payload",
    )
    if not isinstance(payload.get("request_identity"), dict):
        raise ManifestValidationError("score payload request_identity is missing")
    if not isinstance(payload.get("review"), dict):
        raise ManifestValidationError("score payload review is missing")
    return payload


def safe_endpoint(base_url: Any) -> str:
    """Return an endpoint identity without userinfo, query, or fragment.

    The path is retained because gateways commonly distinguish deployments by
    path.  Credentials, signed query strings, and fragments are never written.
    """
    raw = str(base_url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    if not parts.scheme and not parts.netloc:
        # Accept a bare host/path without inventing a scheme.
        parts = urlsplit("//" + raw)
    host = (parts.hostname or "").lower()
    if host and ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urlunsplit((parts.scheme.lower(), netloc, parts.path or "", "", ""))


def _safe_lock_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))
    return cleaned or "unnamed"


def _lock_timeout() -> float:
    try:
        return max(float(os.environ.get("SCAI_EVAL_LOCK_TIMEOUT", "60")), 0.0)
    except ValueError:
        return 60.0


class FileLock:
    """An exclusive, crash-recoverable ``flock`` on a lock file."""

    def __init__(self, path: Path, *, timeout: Optional[float] = None) -> None:
        self.path = path
        self.timeout = _lock_timeout() if timeout is None else max(timeout, 0.0)
        self._handle = None

    def __enter__(self) -> "FileLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+b")
        deadline = time.monotonic() + self.timeout
        try:
            while True:
                try:
                    fcntl.flock(
                        handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
                    )
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise LockTimeout(
                            f"could not acquire evaluation lock {self.path} "
                            f"within {self.timeout:g}s"
                        )
                    time.sleep(0.05)
        except BaseException:
            handle.close()
            raise
        self._handle = handle
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._handle is not None:
            try:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            finally:
                self._handle.close()
                self._handle = None


def run_lock(output_dir: Path, *, timeout: Optional[float] = None) -> FileLock:
    """Serialize generation, commit, run creation, and scoring for one run."""
    return FileLock(output_dir / ".locks" / "run.lock", timeout=timeout)


def case_lock(
    output_dir: Path, case_id: str, *, timeout: Optional[float] = None
) -> FileLock:
    """Serialize inspection, recovery, and commit for a single case."""
    return FileLock(
        output_dir / ".locks" / f"case-{_safe_lock_name(case_id)}.lock",
        timeout=timeout,
    )


def safe_case_name(case_id: str) -> str:
    """Return a filesystem-safe case name without changing ordinary case ids."""
    return _safe_lock_name(case_id)
