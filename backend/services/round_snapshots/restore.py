"""Restore one decision snapshot into a new session. Part B spec 4.6.

Restoring forks; it never rewinds. The source session is opened read-only, is
not locked, may be running, and is not modified -- what comes out is a new
session parked on the same decision, holding what the source held at that
instant.

This is an import from a local bundle, and it says so by using the import
path's primitives rather than copies of them: the two-phase lifecycle claim
that makes a half-built session invisible and reclaimable, the anchored path
remap that rewrites a data root without touching URLs or free text, and the
re-signing that makes a foreign dump this installation's own. The differences
from an archive import are small and deliberate: the manifest is this
installation's own and is verified rather than re-keyed on trust, the
continuation is a parked gate rather than a fresh start, and the reports and
logs are not carried at all -- a rolled-back session has not produced them.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from backend.services.session_save_receipt import require_session_write
from backend.constants import GATE_INTEGRATION_SELECTION

from .layout import (
    BLOBS_DIRNAME,
    CONTINUATION_NAME,
    MANIFEST_NAME,
    NOTEBOOKS_DIRNAME,
    PAIR_CHECKPOINT_RELPATH,
    PAIR_EXECUTOR_RELPATH,
    PAIR_STATE_RELPATH,
    RUNTIME_MANIFEST_RELPATH,
    RUNTIME_PKL_RELPATH,
    SESSION_STATE_NAME,
    WORKSPACE_DIRNAME,
    SnapshotsDisabled,
    parse_snapshot_id,
    snapshot_dir,
    uploads_root,
)
from .manifest import (
    SnapshotManifestError,
    read_snapshot_manifest,
    validate_continuation,
)

logger = logging.getLogger(__name__)

_CHUNK = 4 * 1024 * 1024

#: Channels the capsule never carries. The analysis state is restored from
#: ``session.json``, the message list is rebuilt by the graph, and
#: ``integration_next`` is a one-shot route consumed before any decision
#: snapshot opens.
_UNCARRIED_CHANNELS = frozenset({
    "analysis_state",
    "integration_next",
    "messages",
})

#: Captures written before ``integration_next`` became explicitly uncarried
#: recorded the in-memory route even when the paired checkpoint had not yet
#: persisted it. Only the integration gate can prove that the route was already
#: consumed: its signed capsule derives the post-action target independently.
_LEGACY_MISSING_CHANNELS_BY_GATE = {
    GATE_INTEGRATION_SELECTION: frozenset({"integration_next"}),
}

#: Transient graph channels that have a reviewed, non-carried duplicate in the
#: canonical AnalysisState. ``round_result`` is the one such channel today:
#: AnalysisState.round_results is authoritative, and the post-action targets do
#: not need the transient copy. Any other non-JSON channel is a refusal rather
#: than a silent drop.
_KNOWN_REDUNDANT_GRAPH_CHANNELS = frozenset({"round_result"})

#: The complete set of report URL fields the workflow writes into persisted
#: messages or top-level API shapes. Kept in one place so a new producer has to
#: update the census test rather than silently bypassing restore sanitation.
_REPORT_URL_FIELDS = frozenset({
    "html_url",
    "report_html_url",
    "detailed_report_url",
    "exploration_report_url",
    "annotation_report_url",
    "integration_report_url",
})

#: Relative local report endpoints whose backing report/log was deliberately
#: not copied into the restored child. The session id segment is intentionally
#: not restricted to the source or child: whatever a snapshot happens to embed,
#: the new session cannot serve it until it generates that report itself.
#:
#: Only relative paths are local. An absolute URL with the same path shape
#: belongs to some external origin and must survive sanitization; production
#: emits these paths relatively, so accepting every host would delete a
#: legitimate citation.
_LOCAL_REPORT_URL = re.compile(
    r"^/api/session/[^/?#\s]+/"
    r"(?:report|exploration-report|annotation-report|integration-report|"
    r"detailed-report|stage-review-report)(?:/|$|[?#])"
)


class SnapshotRestoreError(RuntimeError):
    """The bundle cannot be turned into a session, and nothing was left behind."""

    def __init__(self, reason: str, detail: str):
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}")


def _refuse(reason: str, detail: str) -> SnapshotRestoreError:
    return SnapshotRestoreError(reason, detail)


# --------------------------------------------------------------- materialising


def _verified_copy(source: Path, target: Path, expected: str, progress) -> int:
    """Copy one declared file, refusing bytes the manifest does not describe.

    Verified while copying rather than afterwards: a second pass over a
    multi-gigabyte dump doubles the read, and a file checked after it has been
    published is a file that was briefly usable while wrong.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with open(source, "rb") as reader, open(target, "wb") as writer:
        while True:
            chunk = reader.read(_CHUNK)
            if not chunk:
                break
            writer.write(chunk)
            digest.update(chunk)
            size += len(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    if digest.hexdigest() != expected:
        raise _refuse(
            "bundle_corrupt",
            f"{source.name} does not match the digest its manifest declares",
        )
    if progress is not None:
        progress(size)
    return size


def _verify_in_place(source: Path, expected: str, progress) -> None:
    digest = hashlib.sha256()
    size = 0
    with open(source, "rb") as reader:
        while True:
            chunk = reader.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    if digest.hexdigest() != expected:
        raise _refuse(
            "bundle_corrupt",
            f"{source.name} does not match the digest its manifest declares",
        )
    if progress is not None:
        progress(size)


def _destination(
    relpath: str,
    session_id: str,
    source_session_id: str = "",
    source: Path | None = None,
) -> Path | None:
    """Where one declared bundle file lands in the new session, or nowhere.

    The graph checkpoint is read once and discarded: it is keyed by the source
    session's thread id and cannot be renamed into place, so a new session that
    installed it would resume a thread that does not exist here.
    """
    from backend.config import (
        get_session_dir,
        get_session_states,
    )

    states = get_session_states(session_id)
    if relpath == SESSION_STATE_NAME:
        return get_session_dir(session_id) / "session.json"
    if relpath == CONTINUATION_NAME:
        return None
    if relpath.startswith("adata-checkpoints/"):
        return get_session_dir(session_id) / relpath
    if relpath.startswith(f"{BLOBS_DIRNAME}/"):
        return get_session_dir(session_id) / relpath
    if relpath.startswith(f"{NOTEBOOKS_DIRNAME}/"):
        name = relpath.split("/", 1)[1]
        # The bundle stores the notebook under the name it had, which is the
        # source session's id. A session reads its history from the file named
        # after itself, so laying it down unrenamed gives the fork an empty
        # notebook and leaves its real history in a file naming a session that
        # does not exist here -- which then travels into the fork's own
        # exports. Anything else in the directory keeps the name it had.
        if source_session_id and name == f"{source_session_id}.ipynb":
            name = f"{session_id}.ipynb"
        return states / name
    if relpath.startswith(f"{WORKSPACE_DIRNAME}/"):
        return get_session_dir(session_id) / relpath
    if relpath == RUNTIME_PKL_RELPATH:
        return states / f"{session_id}_session.pkl"
    if relpath == PAIR_STATE_RELPATH:
        return states / f"{session_id}_state.json"
    if relpath == PAIR_EXECUTOR_RELPATH:
        from backend.agents.bioinformatics.executor_checkpoint import (
            executor_checkpoint_prefix,
        )
        try:
            payload = json.loads(source.read_text(encoding="utf-8")) if source else {}
        except (OSError, ValueError) as exc:
            raise _refuse(
                "runtime_unverified",
                f"the captured executor position is unreadable: {exc}",
            ) from exc
        scope_digest = str(payload.get("_scope_digest") or "")
        if not scope_digest:
            return states / f"{session_id}_bioinfo_checkpoint.json"
        run_kind = str(payload.get("run_kind") or "")
        if (
            run_kind not in {"ordinary", "supplementary", "figure_followup", "chat"}
            or not re.fullmatch(r"[0-9a-f]{24}", scope_digest)
            or bool(payload.get("figure_followup"))
            != (run_kind == "figure_followup")
        ):
            raise _refuse(
                "runtime_unverified",
                "the captured executor position has an invalid scoped identity",
            )
        prefix = executor_checkpoint_prefix(
            run_kind=run_kind,
            scope_digest=scope_digest,
            figure_followup=bool(payload.get("figure_followup")),
        )
        return states / f"{session_id}_{prefix}_checkpoint.json"
    # The generation manifest is rebuilt and re-signed under this
    # installation's key rather than copied, and the checkpoint is read in
    # place. Both are handled outside this table.
    return None


def _materialise(bundle: Path, manifest: dict, session_id: str, progress) -> None:
    """Lay the bundle down inside the claimed session directory.

    Not a second staging area: the directory is invisible until the lifecycle
    record says ``active``, and ``cleanup_failed_import_generation`` removes it
    whole on failure, so staging it twice would buy nothing and cost a copy.
    """
    from backend.config import ensure_session_dirs

    ensure_session_dirs(session_id)
    for relpath, entry in sorted(manifest["files"].items()):
        source = bundle / relpath
        if not source.is_file():
            raise _refuse("bundle_incomplete", f"{relpath} is missing from the bundle")
        target = _destination(
            relpath,
            session_id,
            manifest["source_session_id"],
            source=source,
        )
        if target is None:
            # Read in place rather than installed -- the graph checkpoint and
            # the generation manifest are both handled elsewhere -- but still
            # verified here, or a bundle that had lost one would reach its
            # reader unchecked and fail with a message about SQLite.
            _verify_in_place(source, entry["sha256"], progress)
            continue
        _verified_copy(source, target, entry["sha256"], progress)


def _materialise_uploads(source_session_id: str, manifest: dict, session_id: str, progress) -> None:
    """The inputs, from the copy every snapshot of the source session shares.

    A digest that no longer matches is refused rather than warned about: the
    inputs are what the restored analysis re-reads, and a session whose data
    silently changed under it is worse than one that would not open.
    """
    from backend.config import get_session_uploads

    shared = uploads_root(source_session_id)
    destination = get_session_uploads(session_id)
    for relpath, entry in sorted(manifest["uploads"].items()):
        source = shared / relpath
        if not source.is_file():
            raise _refuse("bundle_incomplete", f"input {relpath} is missing")
        _verified_copy(source, destination / relpath, entry["sha256"], progress)


# --------------------------------------------------------------- the state


def _strip_report_paths(payload: Any, roots: tuple[str, ...]) -> Any:
    """Remove references to reports and logs the restored session has not made.

    A rolled-back session has not produced the later report, and a path left
    dangling would render as a broken link rather than as an absence. Done on
    the payload rather than by naming fields, because the field list is exactly
    the sort of thing that grows without this code hearing about it.
    """
    if isinstance(payload, str):
        return None if any(root in payload for root in roots) else payload
    if isinstance(payload, list):
        return [
            item for item in (_strip_report_paths(value, roots) for value in payload)
            if item is not None
        ]
    if isinstance(payload, dict):
        return {key: _strip_report_paths(value, roots) for key, value in payload.items()}
    return payload


def _is_unavailable_local_report_url(value: Any) -> bool:
    """Whether a field value is a local report endpoint the child cannot serve."""
    return bool(
        isinstance(value, str)
        and value
        and _LOCAL_REPORT_URL.match(value.strip())
    )


def _strip_unavailable_report_urls(payload: Any) -> Any:
    """Null report URL fields that point at an uncopied local report.

    Applied only at the field boundary: the message, list, decision content,
    external citations, and arbitrary prose that merely mentions a session id
    all survive. A top-level report path is handled by ``_strip_report_paths``;
    this covers URLs embedded inside retained messages, which path removal
    cannot see.
    """
    if isinstance(payload, dict):
        return {
            key: (
                None
                if key in _REPORT_URL_FIELDS
                and _is_unavailable_local_report_url(value)
                else _strip_unavailable_report_urls(value)
            )
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [_strip_unavailable_report_urls(item) for item in payload]
    return payload


def _rebound_state(source_session_id: str, session_id: str, user_id: str):
    """The source's state, rewritten to belong to the new session."""
    from backend.config import (
        DATA_BASE_DIR,
        get_session_dir,
        get_session_logs,
        get_session_reports,
    )
    from backend.models.schemas import AnalysisState
    from backend.routes.export_import_parts.import_archive_policy import (
        _rebind_session_id_values,
        _remap_paths_in_text,
    )
    from backend.utils.blob_store import inline_blobs

    payload = json.loads(
        (get_session_dir(session_id) / "session.json").read_text(encoding="utf-8")
    )
    payload = inline_blobs(payload, get_session_dir(session_id) / BLOBS_DIRNAME)
    text = json.dumps(payload, ensure_ascii=False)
    text = _remap_paths_in_text(
        text, str(DATA_BASE_DIR), str(DATA_BASE_DIR), source_session_id, session_id,
    )
    payload = _rebind_session_id_values(
        json.loads(text), source_session_id, session_id,
    )
    payload = _strip_report_paths(
        payload,
        (str(get_session_reports(session_id)), str(get_session_logs(session_id))),
    )
    # After path remapping and identity rebinding (so top-level source ids have
    # already become the child's) and before validation: no source/child report
    # endpoint may survive inside a retained message.
    payload = _strip_unavailable_report_urls(payload)
    try:
        state = AnalysisState.model_validate(payload)
    except Exception as exc:
        raise _refuse("state_unusable", f"the captured session state is unreadable: {exc}") from exc
    state.id = session_id
    state.user_id = user_id
    state.created_at = datetime.now(timezone.utc)
    from backend.services.legacy_state_sanitizer import sanitize_legacy_state
    from backend.services.escalations import republish_batch_review_readiness
    from backend.services.gate_decisions import republish_integration_readiness

    sanitize_legacy_state(state, workflow_active=False)
    republish_batch_review_readiness(state)
    republish_integration_readiness(state)
    return state


def restored_session_name(source_name: str, round_number: int, gate: str, *, ambiguous: bool) -> str:
    """What the new session is called. Decided by the project owner.

    ``rollback <source> round N``, with the decision appended only where a
    round holds more than one -- round 1 has both the annotation and the
    direction gate, and two sessions named the same thing would be worse than a
    longer name.
    """
    from .layout import GATE_WORDS

    base = f"rollback {source_name or 'session'} round {int(round_number)}"
    return f"{base} {GATE_WORDS[gate]}" if ambiguous else base


# --------------------------------------------------------------- continuation


def _supported_continuation_json_default(value: Any) -> Any:
    """Serialize only reviewed model values carried by graph channels."""
    from backend.models.schemas import DataDrivenMechanismProgram

    if isinstance(value, DataDrivenMechanismProgram):
        return value.model_dump(mode="json")
    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable"
    )


def _jsonable(value: Any) -> Any | None:
    """The value if it survives a JSON round trip, else None.

    Reviewed Pydantic values that the workflow deliberately puts inside a
    graph-channel dict are normalized exactly as ``AnalysisState`` would write
    them to ``session.json``. Arbitrary live objects still fail closed.
    """
    try:
        # Python's default encoder accepts NaN/Infinity even though they are
        # not valid JSON and would be rejected by strict consumers later.
        json.dumps(value, allow_nan=False)
    except TypeError:
        try:
            encoded = json.dumps(
                value,
                allow_nan=False,
                default=_supported_continuation_json_default,
            )
            return json.loads(encoded)
        except (TypeError, ValueError):
            return None
    except ValueError:
        return None
    return value


def _continuation_channels(
    checkpoint: Path, source_session_id: str, capsule: dict,
) -> dict[str, Any]:
    """The graph channels the source run held, read from its paired checkpoint.

    Read here and then discarded, rather than installed: the database is keyed
    by the source's thread id (spec 3.6) and cannot be renamed into place, so a
    new session that kept it would resume a thread that does not exist.
    """
    from backend.utils.checkpoint import DurableJsonPlusSerializer

    if not checkpoint.is_file():
        raise _refuse("continuation_unreadable", "the paired graph checkpoint is missing")
    try:
        with closing(
            sqlite3.connect(checkpoint.resolve().as_uri() + "?mode=ro", uri=True)
        ) as connection:
            row = connection.execute(
                "SELECT type, checkpoint FROM checkpoints WHERE thread_id=? "
                "AND checkpoint_ns='' ORDER BY checkpoint_id DESC LIMIT 1",
                (source_session_id,),
            ).fetchone()
        if row is None:
            raise ValueError("the paired checkpoint holds no root position")
        serde = DurableJsonPlusSerializer(allowed_json_modules=[
            ("backend.models.schemas", name)
            for name in ("AgentType", "AnalysisState", "AnalysisPhase",
                         "RoundResult", "TaskStatus", "MessageRole")
        ])
        values = serde.loads_typed(row)["channel_values"]
    except Exception as exc:
        raise _refuse(
            "continuation_unreadable", f"the paired graph checkpoint is unusable: {exc}",
        ) from exc

    held = values.get("analysis_state")
    if getattr(held, "id", None) not in (None, source_session_id):
        raise _refuse(
            "continuation_unreadable",
            "the paired checkpoint belongs to a different session",
        )

    carried: dict[str, Any] = {}
    intentionally_skipped: set[str] = set()
    redundant: list[str] = []
    for key, value in values.items():
        name = str(key)
        if name in _UNCARRIED_CHANNELS or name.startswith("_"):
            # The analysis state is restored from session.json, messages are
            # rebuilt by the graph, and underscore channels are one-shot
            # routing internals that must never enter a persisted capsule.
            intentionally_skipped.add(name)
            continue
        if name in _KNOWN_REDUNDANT_GRAPH_CHANNELS:
            # Reviewed transient duplicate: the canonical value lives in
            # AnalysisState (round_results), and the post-action target does
            # not need the live model object that cannot survive JSON.
            intentionally_skipped.add(name)
            if value is not None:
                redundant.append(name)
            continue
        safe = _jsonable(value)
        if safe is None and value is not None:
            # A future channel holding a live object is not a hint to drop.
            # Refuse before the child is published so the lifecycle tombstone
            # path leaves nothing behind.
            raise _refuse(
                "continuation_unreadable",
                f"graph channel {name!r} holds a value that cannot be "
                "persisted; restore cannot continue",
            )
        carried[name] = safe
    if redundant:
        logger.info(
            "Snapshot restore omitted known redundant graph channel(s) that "
            "cannot be persisted: %s", ", ".join(sorted(redundant)),
        )
    legacy_missing = _LEGACY_MISSING_CHANNELS_BY_GATE.get(
        str(capsule.get("gate") or ""), frozenset(),
    )
    missing = sorted(
        set(capsule["workflow_state_keys"])
        - set(carried)
        - intentionally_skipped
        - legacy_missing
    )
    if missing:
        raise _refuse(
            "continuation_unreadable",
            "the paired checkpoint has lost channels the capture recorded: "
            + ", ".join(missing),
        )
    return carried


def _capture_inherited_execution_bindings(state, source_lineage_id: str) -> None:
    """Bind retained source identities before the active branch changes."""
    source = str(source_lineage_id or "main")
    bindings = [dict(item) for item in (state.inherited_record_bindings or [])]
    seen = {
        (str(item.get("lineage_id") or ""), str(item.get("dispatch_id") or item.get("id") or ""))
        for item in bindings
    }
    loop = state.round_loop
    for kind, records in (
        ("dispatch", loop.additional_execution_dispatches),
        ("budget_extension", loop.budget_extensions),
        ("gate_decision", state.gate_decision_records),
        ("direction_admission", loop.direction_round_admissions),
        ("supplementary_charge", loop.supplementary_charges),
    ):
        for record in records:
            lineage = str(
                getattr(record, "lineage_id", None)
                or getattr(record, "origin_lineage_id", None)
                or "main"
            )
            if lineage != source:
                continue
            identity = str(
                record.dispatch_id if kind == "dispatch" else record.id
            )
            if not identity or (lineage, identity) in seen:
                continue
            scope = str(getattr(record, "budget_scope", "") or "")
            number = int(getattr(record, "round_number", 0) or 0)
            if not number and scope.startswith("r"):
                number = int(scope.split(":", 1)[0][1:])
            bindings.append({
                "kind": kind,
                "dispatch_id" if kind == "dispatch" else "id": identity,
                "lineage_id": lineage,
                "round_number": number,
                "budget_scope": scope,
                "plan_id": str(getattr(record, "plan_id", "") or ""),
            })
            seen.add((lineage, identity))
    state.inherited_record_bindings = bindings


def _arm(state, capsule: dict, source_session_id: str, snapshot: str, channels: dict) -> None:
    """Park the new session on the decision the snapshot precedes.

    Whatever the source's skip time was, a restored session waits: there is no
    workflow running a timeout here, and the person who restored it is the
    reason it exists.
    """
    from backend.config import get_session_workspace
    from backend.models.schemas import TaskStatus
    from backend.services.figure_followup import revalidate_publication_figures
    from backend.services.report.lineage import clone_publication_figures_for_branch
    from backend.services.plan_scope import (
        clone_foundation_inventories_for_branch,
        resolve_foundation_inventory,
    )
    from backend.workflow.direction_coverage import clone_round_results_for_branch
    from backend.workflow.restore_targets import (
        stable_restore_branch_id,
        stable_restore_branch_label,
    )

    state.restore_resume_kind = "semantic_gate"
    state.restore_resume_gate = capsule["gate"]
    state.restore_resume_node = None
    state.restore_resume_workflow_state = channels
    state.restore_start_intent = None
    source_lineage_id = state.restore_branch_id or "main"
    if state.restore_branch_id and not any(
        (getattr(record, "lineage_id", None) or "main") == source_lineage_id
        for records in (
            state.round_results,
            state.publication_figures,
            state.publication_tables,
            state.code_history,
        )
        for record in (records or [])
    ):
        source_lineage_id = (
            state._legacy_restore_source_lineage() or source_lineage_id
        )
    if source_lineage_id == (state.restore_branch_id or "main"):
        from backend.services.run_budget import capture_lineage_report_budget

        capture_lineage_report_budget(state)
    state.restore_source_lineage_id = source_lineage_id
    branch_seed = f"{source_session_id[:8]}-{snapshot}"
    branch_id = stable_restore_branch_id(branch_seed, None)
    branch_label = stable_restore_branch_label(branch_seed, None)
    origin = f"{source_session_id}/{snapshot}"
    state.round_results = clone_round_results_for_branch(
        state.round_results,
        branch_id=branch_id,
        branch_label=branch_label,
        source_snapshot_id=origin,
        source_lineage_id=source_lineage_id,
    )
    state.publication_figures = clone_publication_figures_for_branch(
        state.publication_figures,
        branch_id=branch_id,
        source_lineage_id=source_lineage_id,
        workspace_path=get_session_workspace(state.id),
        state=state,
    )
    # Legacy staged sessions may have only the successful Round 1 boundary and
    # candidate receipts. Reconstruct while those records still belong to the
    # source lineage, then clone the bounded inventory into the child.
    resolve_foundation_inventory(state, reconstruct=True)
    # Capture exact unfinished dispatch/review identities while the records
    # still name the source lineage; the binding survives later restores.
    _capture_inherited_execution_bindings(state, source_lineage_id)
    state.restore_branch_id = branch_id
    state.restore_branch_label = branch_label
    revalidate_publication_figures(state)
    clone_foundation_inventories_for_branch(
        state,
        source_lineage_id=source_lineage_id,
        branch_id=branch_id,
    )
    state.last_restored_snapshot_id = origin
    state.restore_provenance_snapshot_id = origin
    from backend.services.escalations import rebuild_restored_gate_escalation
    from backend.services.plan_format import (
        apply_structured_read_only,
        is_structured_read_only,
    )

    if is_structured_read_only(state):
        # A restored structured copy stays read-only.  Do not let the
        # capsule's historical status turn it into an executable/waiting
        # session, and never rebuild a gate question for it.
        apply_structured_read_only(state)
    else:
        rebuild_restored_gate_escalation(state, capsule["gate"])
        state.status = TaskStatus(capsule["restored_status"])
        state.waiting_input_started_at = datetime.now(timezone.utc)
    state.wait_input_reason = None
    state.runtime_restore_status = "complete"
    state.runtime_restore_warning = None
    state.runtime_recompute_pending = False
    from backend.services.run_budget import reconcile_usage_on_load

    # The snapshot interval itself was never active work. Old wait keys name
    # the source session's gate/escalation identities, not this child's; keep
    # accumulated history but replace them with the exact restored wait owner.
    usage = getattr(state, "budget_usage", None)
    if usage is not None:
        usage.parked_reasons = {}
    reconcile_usage_on_load(state, has_open_user_wait=True)


# --------------------------------------------------------------- the runtime


def _rekey_runtime(state, bundle: Path, manifest: dict, session_id: str) -> None:
    """Make the restored generation this installation's and this session's.

    The dump arrives verified against a manifest this installation signed, so
    unlike an archive import there is no question of trusting a foreign key.
    What still has to change is identity: the HMAC is keyed to the file, the
    generation manifest names a state revision, and the notebook record names a
    session. The pairing's checkpoint is cleared because the graph position is
    deliberately not carried, which is the same thing ``validate_imported_pairing``
    does for a reallocated import.
    """
    from backend.utils.runtime_manifest import (
        build_runtime_manifest,
        runtime_manifest_path,
        write_runtime_manifest,
    )
    from backend.config import get_session_states
    from backend.utils.sandbox import _integrity_dir, _write_pkl_signature

    states = get_session_states(session_id)
    pkl = states / f"{session_id}_session.pkl"
    _write_pkl_signature(pkl, _integrity_dir(session_id))

    committed = read_snapshot_runtime_manifest(bundle)
    write_runtime_manifest(
        runtime_manifest_path(session_id, states_dir=states),
        build_runtime_manifest(
            revision=committed["revision"],
            state_revision=int(getattr(state, "state_version", 0) or 0),
            pkl_digest=manifest["pkl_sha256"],
            saved_names=committed["saved_names"],
            skipped_names=committed["skipped_names"],
            serializer_version=committed["serializer_version"],
            pairing={
                "state_version": int(getattr(state, "state_version", 0) or 0),
                "checkpoint": None,
            },
            carried_definitions=committed.get("carried_definitions"),
        ),
    )

    record_path = states / f"{session_id}_state.json"
    if record_path.is_file():
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise _refuse(
                "runtime_unverified", f"the captured notebook record is unreadable: {exc}",
            ) from exc
        record["session_id"] = session_id
        record["lifecycle_generation"] = int(getattr(state, "lifecycle_generation", 0) or 0)
        persistence = record.get("runtime_persistence")
        if isinstance(persistence, dict):
            persistence["lifecycle_generation"] = record["lifecycle_generation"]
            persistence["pair_restore"] = None
            pairing = persistence.get("committed_pairing")
            if isinstance(pairing, dict):
                pairing["checkpoint"] = None
                pairing["state_version"] = int(getattr(state, "state_version", 0) or 0)
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    from backend.agents.bioinformatics.executor_checkpoint import (
        find_executor_checkpoint_paths,
    )

    executors = find_executor_checkpoint_paths(states, session_id=session_id)
    if len(executors) > 1:
        raise _refuse(
            "runtime_unverified",
            "the restored generation contains multiple executor positions",
        )
    for executor in executors:
        try:
            payload = json.loads(executor.read_text(encoding="utf-8"))
            payload["session_id"] = session_id
            if payload.get("_scope_digest"):
                parent_lineage = str(
                    payload.get("current_lineage_id") or "main"
                )
                payload["origin_lineage_id"] = str(
                    payload.get("origin_lineage_id") or parent_lineage
                )
                payload["reconcile_from_lineage_id"] = parent_lineage
                payload["current_lineage_id"] = str(
                    getattr(state, "restore_branch_id", None) or "main"
                )
            executor.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except (OSError, ValueError) as exc:
            raise _refuse(
                "runtime_unverified",
                f"the captured executor position is unreadable: {exc}",
            ) from exc

    from backend.services.session_store import refresh_runtime_persistence_projection

    refresh_runtime_persistence_projection(session_id, state)


def read_snapshot_runtime_manifest(bundle: Path) -> dict:
    """The generation manifest the source save signed, read out of the bundle.

    Verified against the *source* installation's key, which is this one -- a
    snapshot never travels, so unlike an archive there is no foreign signature
    to re-key on trust.
    """
    from backend.utils.runtime_manifest import RuntimeManifestError, read_runtime_manifest

    try:
        return read_runtime_manifest(bundle / RUNTIME_MANIFEST_RELPATH)
    except RuntimeManifestError as exc:
        raise _refuse(
            "runtime_unverified", f"the captured generation manifest is unusable: {exc}",
        ) from exc


def _verify_restored_runtime(state, session_id: str, capsule: dict) -> None:
    """Refuse to publish a session whose runtime would not come back.

    Three checks, all of them things a later start would discover the hard way:
    the dump loads against its own manifest, the record is coherent with the
    state, and -- for the annotation decision -- the executor position belongs
    to the generation beside it.
    """
    from backend.config import get_session_states
    from backend.constants import GATE_ANNOTATION_CONFIRMATION
    from backend.utils.runtime_apply import state_runtime_coherence
    from backend.utils.runtime_manifest import runtime_manifest_path
    from backend.utils.sandbox_parts.runtime_restore import RuntimeIntegrityError, plan_restore

    states = get_session_states(session_id)
    try:
        plan_restore(
            runtime_manifest_path(session_id, states_dir=states),
            states / f"{session_id}_session.pkl",
        )
    except RuntimeIntegrityError as exc:
        raise _refuse("runtime_unverified", str(exc)) from exc

    coherence = state_runtime_coherence(state)
    if coherence != "current":
        raise _refuse(
            "runtime_unverified",
            f"the restored runtime reads {coherence!r} against its own state",
        )

    from backend.agents.bioinformatics.executor_checkpoint import (
        find_executor_checkpoint_paths,
    )

    executors = find_executor_checkpoint_paths(states, session_id=session_id)
    if len(executors) > 1:
        raise _refuse(
            "runtime_unverified",
            "the restored generation contains multiple executor positions",
        )
    if capsule["gate"] == GATE_ANNOTATION_CONFIRMATION and executors:
        from backend.agents.bioinformatics.executor_checkpoint import validate_checkpoint

        executor = executors[0]
        payload = json.loads(executor.read_text(encoding="utf-8"))
        persistence = dict(getattr(state, "runtime_persistence", None) or {})
        errors = validate_checkpoint(
            payload,
            current_round=int(getattr(state, "current_round", 0) or 0),
            planning_stage=str(payload.get("planning_stage") or ""),
            committed_revision=persistence.get("committed_revision"),
        )
        if errors:
            raise _refuse(
                "runtime_unverified",
                "the captured executor position does not belong to this "
                "generation: " + "; ".join(errors),
            )


# --------------------------------------------------------------- the job


async def restore_snapshot_into_new_session(
    *,
    source_session_id: str,
    snapshot: str,
    user_id: str,
    progress: Callable[[int], None] | None = None,
) -> str:
    """Create a new session from one decision snapshot. Returns its id.

    On any failure before publication the claimed session is tombstoned and
    removed, so a caller sees either a session or nothing -- never a directory
    that half exists.
    """
    import asyncio
    import uuid

    from backend.config import get_session_dir
    from backend.services.session_lifecycle import (
        bind_import_generation,
        claim_import_generation,
        commit_import_generation,
    )
    from backend.services.session_store import async_save_session, update_session_cache

    try:
        parse_snapshot_id(snapshot)
        bundle = snapshot_dir(source_session_id, snapshot)
    except (ValueError, SnapshotsDisabled) as exc:
        raise _refuse("unknown_snapshot", str(exc)) from exc
    # Verified before anything else in the bundle is opened, and before any
    # dill frame is loaded: per-file digests prove only what the manifest
    # claims, and re-signing anything first would authenticate a substitution.
    try:
        manifest = read_snapshot_manifest(bundle / MANIFEST_NAME)
    except SnapshotManifestError as exc:
        # The detail travels to the client, so it says what is wrong rather
        # than where: the underlying message names the manifest's absolute
        # path, which describes the server's storage layout to a caller who
        # can do nothing with it.
        logger.warning("Snapshot %s/%s failed verification: %s", source_session_id, snapshot, exc)
        raise _refuse(
            "snapshot_unverified",
            "The snapshot's manifest is missing, unsigned, or does not verify.",
        ) from exc
    if manifest["source_session_id"] != source_session_id:
        raise _refuse(
            "snapshot_unverified", "the bundle belongs to a different session",
        )
    capsule = _read_capsule(bundle, manifest)

    session_id = str(uuid.uuid4())
    while claim_import_generation(session_id, user_id, get_session_dir(session_id)) is None:
        session_id = str(uuid.uuid4())  # pragma: no cover - uuid4 collision

    try:
        await asyncio.to_thread(_materialise, bundle, manifest, session_id, progress)
        await asyncio.to_thread(
            _materialise_uploads, source_session_id, manifest, session_id, progress,
        )
        state = _rebound_state(source_session_id, session_id, user_id)
        # ``scai_version`` means the application version that created *this*
        # session. The signed snapshot version is provenance only and must not
        # select compatibility behavior; reports render it separately.
        from backend.constants import VERSION

        state.scai_version = VERSION
        state.restore_source_scai_version = manifest["scai_version"]
        state.name = restored_session_name(
            manifest["source_session_name"], manifest["round"], manifest["gate"],
            ambiguous=_round_holds_more_than_one_decision(source_session_id, manifest),
        )
        channels = _continuation_channels(
            bundle / PAIR_CHECKPOINT_RELPATH, source_session_id, capsule,
        )
        _arm(state, capsule, source_session_id, snapshot, channels)
        bind_import_generation(state)
        from backend.services.adata_checkpoints import (
            rebase_inherited_source_state,
            reconcile_catalog_availability,
        )

        rebase_inherited_source_state(
            state,
            child_lineage_id=str(state.restore_branch_id or "main"),
            runtime_available=True,
        )
        available_checkpoint_ids = {
            str(getattr(record, "checkpoint_id", "") or "")
            for record in (getattr(state, "adata_checkpoints", None) or [])
            if str(getattr(record, "status", "")) == "available"
        }
        reconcile_catalog_availability(
            state, verify_digests=True, runtime_available=True,
        )
        unavailable_after_copy = [
            str(getattr(record, "checkpoint_id", "") or "")
            for record in (getattr(state, "adata_checkpoints", None) or [])
            if str(getattr(record, "checkpoint_id", "") or "")
            in available_checkpoint_ids
            and str(getattr(record, "status", "")) != "available"
        ]
        if unavailable_after_copy:
            raise _refuse(
                "bundle_corrupt",
                "materialized AnnData checkpoint blobs do not match the "
                "captured catalog",
            )
        _rekey_runtime(state, bundle, manifest, session_id)
        _verify_restored_runtime(state, session_id, capsule)

        await require_session_write(async_save_session(session_id, state, force=True))
        commit_import_generation(state)
        await update_session_cache(session_id, state)
    except BaseException:
        _discard(session_id)
        raise
    logger.info(
        "Restored %s/%s into a new session %s", source_session_id, snapshot, session_id,
    )
    return session_id


def _read_capsule(bundle: Path, manifest: dict) -> dict:
    payload = bundle / CONTINUATION_NAME
    entry = manifest["files"].get(CONTINUATION_NAME)
    try:
        raw = payload.read_bytes()
    except OSError as exc:
        raise _refuse("bundle_incomplete", f"the continuation is unreadable: {exc}") from exc
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise _refuse("bundle_corrupt", "the continuation does not match its digest")
    try:
        return validate_continuation(json.loads(raw.decode("utf-8")))
    except (ValueError, SnapshotManifestError) as exc:
        raise _refuse("bundle_corrupt", f"the continuation is unusable: {exc}") from exc


def _round_holds_more_than_one_decision(source_session_id: str, manifest: dict) -> bool:
    """Whether the source's round has snapshots at more than one gate.

    Round 1 normally does -- the annotation confirmation and then the direction
    selection -- and two restored sessions with the same name would be worse
    than a longer one.
    """
    from .listing import read_session_listing

    try:
        rows = read_session_listing(source_session_id)["snapshots"]
    except SnapshotsDisabled:
        return False
    gates = {
        row["gate"] for row in rows if int(row["round"]) == int(manifest["round"])
    }
    return len(gates) > 1


def _discard(session_id: str) -> None:
    """Remove a session that never reached publication.

    Uses the failed-import cleanup rather than an ``rmtree`` of its own: that
    path takes the cross-process lease, writes the tombstone before removing
    anything, and clears the integrity directory the re-signing created.
    """
    from backend.services.session_deletion import cleanup_failed_import_generation

    try:
        cleanup_failed_import_generation(session_id)
    except Exception:
        # Logged and left: the tombstone sweeper reclaims it on its next pass,
        # and raising here would replace the failure the caller came for.
        logger.exception("Could not discard the partial restore %s", session_id)
