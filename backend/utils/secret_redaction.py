"""Secret sealing and log-safe redaction helpers.

Runtime configuration keeps plaintext credentials in memory because upstream
clients need them.  Every serialized ``AnalysisState`` seals those credentials
with the installation Fernet key, and validation opens them again after load.
Logging uses a stable preview format: first three characters, six asterisks,
and the final three characters.
"""

from __future__ import annotations

import json
import hashlib
import logging
import os
import re
import copy
import stat
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Tuple
from urllib.parse import parse_qsl, urlsplit

from backend.utils.crypto import decrypt_value, encrypt_value


logger = logging.getLogger(__name__)

SEALED_SECRET_PREFIX = "@scai-secret:v1:"
SECRET_FIELD_NAMES = frozenset({
    "api_key",
    "deep_research_api_key",
    "google_api_key",
    # A proxy URL may carry HTTP Basic authentication in its userinfo.  It is
    # operational configuration, so it receives the same at-rest sealing and
    # export treatment as an API key rather than being written in clear text.
    "proxy_url",
})


def _transform_nested_secret_fields(
    value: Any, transform, fields: frozenset[str] = SECRET_FIELD_NAMES
) -> Any:
    """Copy a small config tree while transforming recognized secret fields."""
    if isinstance(value, dict):
        return {
            key: (
                transform(item)
                if key in fields and item
                else _transform_nested_secret_fields(item, transform, fields)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_transform_nested_secret_fields(item, transform, fields) for item in value]
    return value


def mask_api_key(value: str) -> str:
    """Return the required non-reversible display preview for an API key."""
    text = str(value or "")
    if not text:
        return ""
    return f"{text[:3]}******{text[-3:]}"


def seal_secret(value: str) -> str:
    """Encrypt one plaintext secret, preserving empty/already-sealed values."""
    text = str(value or "")
    if not text or text.startswith(SEALED_SECRET_PREFIX):
        return text
    return SEALED_SECRET_PREFIX + encrypt_value(text)


def open_secret(value: str) -> str:
    """Decrypt one sealed secret, preserving plaintext legacy values.

    A secret sealed under a *different* installation key cannot be opened here.
    That is the normal case for a session imported from another instance, and
    for any instance whose ``SCAI_CONFIG_SECRET`` was rotated. Degrading to an
    empty value keeps the surrounding payload loadable: raising would abort
    ``AnalysisState`` validation, which in turn makes an imported LangGraph
    checkpoint impossible to deserialize and blocks the workflow from resuming.

    Dropping the credential is the same outcome portable export already chooses
    (:func:`strip_analysis_state_secrets` blanks these fields), and matches the
    rule stated in :func:`preserve_runtime_secrets` — credentials are
    operational configuration, not historical scientific state. The user
    reconfigures them; nothing else about the session is lost.
    """
    text = str(value or "")
    if not text.startswith(SEALED_SECRET_PREFIX):
        return text
    try:
        return decrypt_value(text[len(SEALED_SECRET_PREFIX):])
    except Exception as exc:
        # Never log the ciphertext itself — only why it could not be opened.
        logger.warning(
            "Sealed credential could not be decrypted (%s); treating it as unset. "
            "This is expected for a session imported from another instance or "
            "after SCAI_CONFIG_SECRET was rotated — reconfigure the API key.",
            type(exc).__name__,
        )
        return ""


def _transform_secret_fields(payload: Mapping[str, Any], transform) -> dict[str, Any]:
    # model_dump already owns its nested payload. Keep this helper selective so
    # multi-GB analysis state does not get deep-copied merely to transform a few
    # short credential strings.
    result = dict(payload)
    raw_server_configs = result.get("agent_server_configs")
    server_configs = dict(raw_server_configs) if isinstance(raw_server_configs, dict) else raw_server_configs
    if isinstance(server_configs, dict):
        for agent_name, raw_config in list(server_configs.items()):
            config = dict(raw_config) if isinstance(raw_config, dict) else raw_config
            if not isinstance(config, dict):
                continue
            server_configs[agent_name] = config
            for field in SECRET_FIELD_NAMES:
                if field in config and config[field]:
                    config[field] = transform(config[field])
        result["agent_server_configs"] = server_configs

    raw_literature_config = result.get("literature_config")
    literature_config = (
        dict(raw_literature_config)
        if isinstance(raw_literature_config, dict)
        else raw_literature_config
    )
    if isinstance(literature_config, dict):
        for field in SECRET_FIELD_NAMES:
            if field in literature_config and literature_config[field]:
                literature_config[field] = transform(literature_config[field])
        result["literature_config"] = literature_config

    # Imported analysis configurations may repeat default, per-agent, and
    # literature credentials in a compact nested snapshot.
    config_snapshot = result.get("config_snapshot")
    if isinstance(config_snapshot, dict):
        result["config_snapshot"] = _transform_nested_secret_fields(
            config_snapshot, transform
        )
    return result


def seal_analysis_state_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a selectively copied state payload with credentials encrypted."""
    return _transform_secret_fields(payload, seal_secret)


def open_analysis_state_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a selectively copied state payload with credentials decrypted."""
    return _transform_secret_fields(payload, open_secret)


def _scrub_known_fields(
    value: Any,
    *,
    clear_endpoints: bool,
    endpoint_transform: Callable[[Any], Any],
) -> Any:
    """Recursively blank recognised credential fields in a portable payload.

    Portable export is a one-way copy, not a hot save path, so this walk is
    allowed to inspect the whole document.  The earlier section-only helper
    missed a credential nested in an arbitrary state record or in a history
    file under ``states/``.
    """
    if isinstance(value, dict):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            key_name = str(key)
            if key_name in SECRET_FIELD_NAMES:
                result[key] = "" if item not in (None, "") else item
            elif clear_endpoints and key_name in ENDPOINT_FIELD_NAMES:
                result[key] = (
                    endpoint_transform(item) if item not in (None, "") else item
                )
            else:
                result[key] = _scrub_known_fields(
                    item,
                    clear_endpoints=clear_endpoints,
                    endpoint_transform=endpoint_transform,
                )
        return result
    if isinstance(value, list):
        return [
            _scrub_known_fields(
                item,
                clear_endpoints=clear_endpoints,
                endpoint_transform=endpoint_transform,
            )
            for item in value
        ]
    return value


# Endpoint fields are not credentials, but they are just as installation-bound:
# an archive that keeps them points the destination's agents at a host only the
# source could reach, and — since the paired api_key is stripped — invites the
# destination to send its own credential there.
ENDPOINT_FIELD_NAMES = frozenset({
    "llm_base_url",
    "base_url",
    "deep_research_llm_base_url",
    "proxy_url",
})

# These fields are owned by the deployment process. Persisting them in app_meta
# would override the current code defaults or operator environment on startup.
DEPLOYMENT_ONLY_SYSTEM_CONFIG_FIELDS = frozenset({
    "enable_method_decision_guidance",
    "post_execution_review_max_iterations",
    "runtime_max_namespace_count",
    "runtime_max_single_object_bytes",
    "runtime_max_anndata_total_bytes",
    "runtime_max_rss_bytes",
    "runtime_max_pkl_bytes",
    "runtime_max_save_seconds",
})


_ENDPOINT_BEARING_SECTIONS = (
    "agent_server_configs",
    "literature_config",
    "config_snapshot",
)


def strip_analysis_state_secrets(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a portable payload with credentials and endpoints removed entirely.

    Every recognised field is visited, not only the three historically known
    sections: a state archive may carry historical records under other keys,
    and a credential left there would otherwise travel with the archive.
    """
    return _scrub_known_fields(
        payload,
        clear_endpoints=True,
        endpoint_transform=lambda _value: "",
    )


# Query-parameter names that make a URL credential-bearing even though the
# credential sits in the query string rather than in the userinfo component.
_CREDENTIAL_QUERY_KEYS = frozenset({
    "api_key",
    "apikey",
    "access_token",
    "auth",
    "authorization",
    "key",
    "password",
    "secret",
    "sig",
    "signature",
    "token",
})


def sanitize_url_credentials(value: Any) -> Tuple[str, bool]:
    """Return ``(url, dropped)`` for a URL that may embed authentication data.

    A URL carrying userinfo cannot be told apart from the route itself once it
    leaves the installation: the userinfo component *is* the authentication
    data.  The same is true for common authentication query parameters.  Such
    a value is removed entirely rather than guessed at; the caller is expected
    to log or otherwise surface ``dropped``.
    """
    text = str(value or "").strip()
    if not text:
        return "", False
    # A masked placeholder is not routing information; never store or export
    # it as if it were an endpoint.
    if set(text) <= {"*", "•"}:
        return "", True
    try:
        parsed = urlsplit(text)
    except ValueError:
        return "", True
    if parsed.username is not None or parsed.password is not None:
        return "", True
    try:
        query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
    except ValueError:
        return "", True
    for name, query_value in query_pairs:
        if query_value and name.casefold() in _CREDENTIAL_QUERY_KEYS:
            return "", True
    return text, False


def _read_blob_text(blob_dir: str | Path, digest: str) -> str:
    """Read one blob sidecar through a no-follow descriptor inside its store.

    Session directories are writable by the analysis sandbox.  Resolving the
    sidecar by pathname would let a symlink installed there turn a state export
    into a read of an arbitrary host file, so the store root and the sidecar
    are both verified before the bytes are returned.
    """
    root = Path(blob_dir)
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(f"{digest}.b64", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("invalid blob store member")
            return _verified_blob_text(stream.read(), digest)
    finally:
        os.close(directory)


def _verified_blob_text(raw: bytes, digest: str) -> str:
    if hashlib.sha256(raw).hexdigest() != digest:
        raise OSError("blob content does not match its recorded digest")
    return raw.decode("utf-8")


def strip_analysis_state_credentials(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a payload with credentials removed but ordinary endpoints kept.

    Imported archives and browser uploads are external input.  Their API keys
    and other secrets are always dropped before the first ``AnalysisState`` is
    constructed, because a destination must never inherit a credential the
    source happened to ship.  Endpoints are retained: they are routing
    information, not a secret, and the paired-credential fallback in the
    runtime uses them to decide whether a custom gateway has a credential of
    its own.  Endpoints that *do* embed a credential are cleared, exactly as
    the portable export does.
    """
    return _scrub_known_fields(
        payload,
        clear_endpoints=True,
        endpoint_transform=lambda value: sanitize_url_credentials(value)[0],
    )


_LOG_REDACT_FIELDS = SECRET_FIELD_NAMES | ENDPOINT_FIELD_NAMES


def redact_log_record(value: Any, field_name: str = "") -> Any:
    """Copy one parsed log record with credentials and endpoints removed."""
    if isinstance(value, dict):
        return {
            key: (
                ""
                if key in _LOG_REDACT_FIELDS and item not in (None, "")
                else redact_log_record(item, str(key))
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_log_record(item, field_name) for item in value]
    if isinstance(value, str):
        return redact_secrets(value)
    return value


def redact_jsonl_text(text: str) -> Tuple[str, int]:
    """Redact every JSONL record and count unparseable lines.

    Malformed lines are omitted because their structure is unknown.
    """
    rendered_lines = []
    unparseable = 0
    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except (TypeError, ValueError):
            unparseable += 1
            continue
        rendered_lines.append(
            json.dumps(redact_log_record(record), ensure_ascii=False)
        )
    if not rendered_lines:
        return "", unparseable
    return "\n".join(rendered_lines) + "\n", unparseable


def redact_log_file_bytes(name: str, raw: bytes) -> Tuple[Optional[bytes], int]:
    """Return redacted bytes for one known session log, or ``None`` to omit it.

    Only the structured LLM usage log (``.jsonl``) is session data this build
    understands.  Anything else under ``logs/`` is an operational/admin file
    whose fields cannot be distinguished from user content, so it is omitted
    rather than copied through.  The second value is the number of
    structurally unparseable JSONL lines.
    """
    if not name.casefold().endswith(".jsonl"):
        return None, 0
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, 0
    redacted, unparseable = redact_jsonl_text(text)
    return redacted.encode("utf-8"), unparseable


def sanitize_session_logs(logs_dir: str | Path) -> dict[str, int]:
    """Redact imported session logs in place and count what was omitted."""
    from backend.utils.files import validate_path_within

    root = Path(logs_dir)
    report = {"unparseable_logs": 0, "binary_logs": 0, "removed_logs": 0}
    if root.is_symlink() or not root.is_dir():
        return report
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        for name in list(dirnames):
            candidate = directory_path / name
            if candidate.is_symlink():
                candidate.unlink(missing_ok=True)
                dirnames.remove(name)
                report["removed_logs"] += 1
        for name in sorted(filenames):
            entry = directory_path / name
            if entry.is_symlink():
                entry.unlink(missing_ok=True)
                report["removed_logs"] += 1
                continue
            try:
                validate_path_within(entry, root)
            except Exception:
                entry.unlink(missing_ok=True)
                report["removed_logs"] += 1
                continue
            try:
                raw = entry.read_bytes()
            except OSError:
                report["removed_logs"] += 1
                continue
            redacted, unparseable = redact_log_file_bytes(entry.name, raw)
            if redacted is None:
                entry.unlink(missing_ok=True)
                report["binary_logs"] += 1
                continue
            report["unparseable_logs"] += unparseable
            if redacted != raw:
                try:
                    entry.write_bytes(redacted)
                except OSError:
                    report["removed_logs"] += 1
    return report


def _blob_digest(value: str) -> Optional[str]:
    from backend.utils.blob_store import BLOB_REF_PREFIX

    if not value.startswith(BLOB_REF_PREFIX):
        return None
    digest = value[len(BLOB_REF_PREFIX):]
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        return "!" + digest
    return digest


def _referenced_digests(value: Any, found: set[str]) -> None:
    if isinstance(value, str):
        digest = _blob_digest(value)
        if digest and not digest.startswith("!"):
            found.add(digest)
        return
    if isinstance(value, list):
        for item in value:
            _referenced_digests(item, found)
        return
    if isinstance(value, dict):
        for item in value.values():
            _referenced_digests(item, found)


def _sanitize_blob_text(text: str) -> str:
    """Redact credentials in an externalized string before it travels again."""
    if text and "://" in text and not any(character.isspace() for character in text):
        sanitized, dropped = sanitize_url_credentials(text)
        if dropped:
            return ""
        text = sanitized
    return redact_secrets(text)


def _count_orphan_blobs(blob_dir: Path, payload: Any) -> int:
    try:
        if blob_dir.is_symlink() or not blob_dir.is_dir():
            return 0
    except OSError:
        return 0
    reachable: set[str] = set()
    _referenced_digests(payload, reachable)
    count = 0
    for entry in blob_dir.iterdir():
        try:
            metadata = entry.lstat()
        except OSError:
            continue
        if (
            not stat.S_ISREG(metadata.st_mode)
            or stat.S_ISLNK(metadata.st_mode)
            or not entry.name.endswith(".b64")
        ):
            continue
        if entry.name[:-4] not in reachable:
            count += 1
    return count


def _inline_reachable_blobs(value: Any, blob_dir: Path, report: dict[str, int], read_blob=None) -> Any:
    """Expand blob references, omitting unreadable sidecars instead of failing."""
    if isinstance(value, str):
        digest = _blob_digest(value)
        if digest is None:
            return value
        report["blob_refs"] = report.get("blob_refs", 0) + 1
        if digest.startswith("!"):
            report["invalid_blobs"] = report.get("invalid_blobs", 0) + 1
            return ""
        try:
            text = read_blob(digest) if read_blob is not None else _read_blob_text(blob_dir, digest)
        except FileNotFoundError:
            report["missing_blobs"] = report.get("missing_blobs", 0) + 1
            return ""
        except (OSError, UnicodeError):
            report["invalid_blobs"] = report.get("invalid_blobs", 0) + 1
            return ""
        # The sidecar is part of the state, so its content is sanitized while
        # it is inline.  Doing this after externalizing would leave the secret
        # inside the rebuilt blob.
        return _sanitize_blob_text(text)
    if isinstance(value, list):
        return [_inline_reachable_blobs(item, blob_dir, report, read_blob) for item in value]
    if isinstance(value, dict):
        return {
            key: _inline_reachable_blobs(item, blob_dir, report, read_blob)
            for key, item in value.items()
        }
    return value


def scrub_portable_json_payload(
    payload: Any,
    blob_dir: str | Path,
    rebuilt_blob_dir: str | Path,
    report: Optional[dict[str, int]] = None,
    *, read_blob=None,
) -> Any:
    """Sanitize one historical state document without changing its layout.

    ``session.json`` is loaded through ``inline_blobs``, so it can be expanded
    and re-externalized freely.  Files under ``states/`` are read directly by
    their consumers.  They must keep their structure and their blob references;
    only recognised secret/endpoint fields and the contents behind reachable
    references are rewritten.
    """
    from backend.utils.blob_store import externalize_blobs

    report = report if report is not None else {}

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            result: dict[Any, Any] = {}
            for key, item in node.items():
                key_name = str(key)
                if key_name in SECRET_FIELD_NAMES:
                    result[key] = "" if item not in (None, "") else item
                elif key_name in ENDPOINT_FIELD_NAMES:
                    result[key] = "" if item not in (None, "") else item
                else:
                    result[key] = _walk(item)
            return result
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if not isinstance(node, str):
            return node

        digest = _blob_digest(node)
        if digest is None:
            if "://" in node and not any(character.isspace() for character in node):
                sanitized, dropped = sanitize_url_credentials(node)
                return "" if dropped else node
            return node

        report["blob_refs"] = report.get("blob_refs", 0) + 1
        if digest.startswith("!"):
            report["invalid_blobs"] = report.get("invalid_blobs", 0) + 1
            return ""
        try:
            text = read_blob(digest) if read_blob is not None else _read_blob_text(blob_dir, digest)
        except FileNotFoundError:
            report["missing_blobs"] = report.get("missing_blobs", 0) + 1
            return ""
        except (OSError, UnicodeError):
            report["invalid_blobs"] = report.get("invalid_blobs", 0) + 1
            return ""
        sanitized_text = _sanitize_blob_text(text)
        return externalize_blobs(
            {"_": sanitized_text}, Path(rebuilt_blob_dir)
        )["_"]

    return _walk(payload)


def prepare_portable_state_payload(
    payload: Mapping[str, Any],
    blob_dir: str | Path,
    rebuilt_blob_dir: str | Path,
    *,
    keep_endpoints: bool,
    read_blob=None,
) -> Tuple[dict[str, Any], dict[str, int]]:
    """Expand blob references, sanitize, then rebuild the reachable blobs.

    The order matters.  Redacting before expanding would miss secrets living
    inside externalized strings, and rebuilding before redacting would keep
    blobs that only the removed content referenced.  The returned payload
    carries references into *rebuilt_blob_dir*, which therefore contains
    exactly the blobs the payload reaches -- orphan sidecars are never copied.
    """
    from backend.utils.blob_store import externalize_blobs

    if not isinstance(payload, Mapping):
        raise ValueError("session state is not a JSON object")
    report: dict[str, int] = {}
    source_blobs = Path(blob_dir)
    orphans = _count_orphan_blobs(source_blobs, dict(payload)) if read_blob is None else 0
    if orphans:
        report["orphan_blobs"] = orphans
    expanded = _inline_reachable_blobs(dict(payload), source_blobs, report, read_blob)
    if keep_endpoints:
        sanitized = strip_analysis_state_credentials(expanded)
    else:
        sanitized = strip_analysis_state_secrets(expanded)
    portable = externalize_blobs(sanitized, Path(rebuilt_blob_dir))
    return portable, report


def replace_blob_store(payload: Mapping[str, Any], blob_dir: str | Path) -> dict[str, int]:
    """Publish only sanitized blobs reachable from the imported current state and history.

    The caller owns a newly allocated, unpublished session directory. On any
    failure its import lifecycle removes the entire partial session.
    """
    import tempfile
    import shutil
    from backend.utils.blob_store import externalize_blobs
    from backend.routes.export_import_parts.core import is_runtime_generation_name, is_runtime_h5ad_name

    target = Path(blob_dir)
    report = {"removed_blobs": 0, "unparseable_members": 0}
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".import-blobs-") as stage:
        rebuilt = Path(stage)
        externalize_blobs(payload, rebuilt)
        for folder in ("states", "snapshots"):
            root = target.parent / folder
            if not root.is_dir():
                continue
            for document in sorted(root.rglob("*")):
                if document.suffix.lower() not in {".json", ".ipynb"} or not document.is_file():
                    continue
                if is_runtime_generation_name(document.name) or is_runtime_h5ad_name(document.name):
                    continue  # immutable runtime manifests have their own validation
                try:
                    original = json.loads(document.read_bytes())
                except (UnicodeError, ValueError):
                    document.unlink()
                    report["unparseable_members"] += 1
                    continue
                sibling_store = document.with_name(document.stem + "_blobs")
                local_store = folder == "snapshots" and sibling_store.is_dir()
                source = sibling_store if local_store else target
                if local_store:
                    with tempfile.TemporaryDirectory(dir=document.parent) as snapshot_stage:
                        cleaned = scrub_portable_json_payload(original, source, snapshot_stage, report)
                        shutil.rmtree(source)
                        shutil.copytree(snapshot_stage, source)
                else:
                    cleaned = scrub_portable_json_payload(original, source, rebuilt, report)
                if cleaned != original:
                    document.write_text(json.dumps(cleaned, ensure_ascii=False), encoding="utf-8")
        if target.exists():
            report["removed_blobs"] = sum(1 for item in target.iterdir() if item.is_file())
            shutil.rmtree(target)
        if any(rebuilt.iterdir()):
            rebuilt.rename(target)
    return report


def prepare_imported_state_payload(
    payload: Mapping[str, Any], blob_dir: str | Path,
) -> Tuple[dict[str, Any], dict[str, int]]:
    """Expand and sanitize external state before constructing AnalysisState.

    Final publication follows path remapping, when all historical references
    can be rebuilt together.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("session state is not a JSON object")
    report: dict[str, int] = {}
    expanded = _inline_reachable_blobs(dict(payload), Path(blob_dir), report)
    return strip_analysis_state_secrets(expanded), report


def seal_system_config_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Encrypt global API credentials before writing configuration metadata."""
    result = copy.deepcopy(dict(payload))
    for field in DEPLOYMENT_ONLY_SYSTEM_CONFIG_FIELDS:
        result.pop(field, None)
    api = result.get("api")
    if isinstance(api, dict):
        for field in ("api_key", "proxy_url"):
            if api.get(field):
                api[field] = seal_secret(api[field])
    return result


def open_system_config_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Decrypt global API credentials, accepting plaintext legacy metadata."""
    result = copy.deepcopy(dict(payload))
    for field in DEPLOYMENT_ONLY_SYSTEM_CONFIG_FIELDS:
        result.pop(field, None)
    api = result.get("api")
    if isinstance(api, dict):
        for field in ("api_key", "proxy_url"):
            if api.get(field):
                api[field] = open_secret(api[field])
    return result


def preserve_runtime_secrets(source: Any, target: Any) -> None:
    """Copy current credentials into a credential-free restored state.

    Credentials are operational configuration, not historical scientific state.
    Snapshots intentionally omit them, so restore keeps the current credentials
    instead of rolling secrets backward or importing them from an archive.
    """
    if source is None or target is None:
        return
    source_servers = getattr(source, "agent_server_configs", {}) or {}
    target_servers = getattr(target, "agent_server_configs", {}) or {}
    for agent_name, source_config in source_servers.items():
        if not isinstance(source_config, dict):
            continue
        target_config = target_servers.setdefault(agent_name, {})
        if not isinstance(target_config, dict):
            continue
        for field in SECRET_FIELD_NAMES:
            if source_config.get(field):
                target_config[field] = source_config[field]
    target.agent_server_configs = target_servers

    source_literature = getattr(source, "literature_config", {}) or {}
    target_literature = getattr(target, "literature_config", {}) or {}
    for field in SECRET_FIELD_NAMES:
        if source_literature.get(field):
            target_literature[field] = source_literature[field]
    target.literature_config = target_literature


_NAMED_SECRET_RE = re.compile(
    r"(?P<prefix>(?:api_key|deep_research_api_key|google_api_key)"
    r"(?:\\?['\"])?\s*(?:=|:)\s*(?:\\?['\"])?)(?P<secret>[^\s,}'\"\\]+)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(?P<prefix>\bBearer\s+)(?P<secret>[^\s,}'\"\\]+)", re.IGNORECASE)
_COMMON_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_.-]{6,}")


def redact_secrets(text: str) -> str:
    """Redact recognizable credentials in already-formatted log text."""
    rendered = str(text)

    def _named(match: re.Match[str]) -> str:
        return match.group("prefix") + mask_api_key(match.group("secret"))

    rendered = _NAMED_SECRET_RE.sub(_named, rendered)
    rendered = _BEARER_RE.sub(_named, rendered)
    rendered = _COMMON_KEY_RE.sub(lambda match: mask_api_key(match.group(0)), rendered)
    return rendered


class SecretRedactionFilter(logging.Filter):
    """Format a record once, then replace any credential with a safe preview."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            record.msg = redact_secrets(rendered)
            record.args = ()
        except Exception:
            # Logging must never become a new application failure path.
            pass
        return True
