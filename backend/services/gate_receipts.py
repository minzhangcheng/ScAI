"""Durable answer receipts for native gate presentations.

A user answer is first stored as ``pending_answer`` on its gate context and
forced to disk without applying any effect.  The gate's own consumer later
applies it, records the audited decision, marks the receipt applied and leaves
the waiting status in one save.  The module is deliberately pure: no I/O, no
locks and no events, so the round gate, plan gates and their HTTP routes share
exactly one receipt protocol.

Receipts are scoped by session, lineage, gate, presentation instance and
revision, plus the client request id and a canonical digest of the answer
(text, file references, queue intent and action).  A retry of the same answer
replays the original result even after the session has moved on; a different
answer for the same presentation is rejected.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional

from backend.services.gate_decisions import gate_context

PENDING_ANSWER_KEY = "pending_answer"
#: Receipts live outside the per-gate context so replacing that context for the
#: next round cannot forget an applied answer that a late retry will replay.
RECEIPTS_CONTEXT_KEY = "_answer_receipts"
LEGACY_RECEIPTS_KEY = "answer_receipts"
#: Receipts for the three native routes that apply their decision immediately
#: (``/confirm-annotations``, ``/choose-direction``,
#: ``/finalize-from-integration``).  They are kept apart from the answer
#: receipts above on purpose: an applied answer receipt is evidence the *gate*
#: consumed the answer, while these only prove the HTTP click was applied, so
#: merging them would let ``_decision_applied`` mistake one for the other.
ROUTE_RECEIPTS_KEY = "_route_receipts"

ANSWER_RECEIVED = "answer_received"
ANSWER_APPLIED = "answer_applied"
ANSWER_WITHDRAWN = "answer_withdrawn"

REPLAY = "replay"
CONFLICT = "conflict"
NONE = "none"


@dataclass(frozen=True)
class ReceiptLookup:
    """Result of matching a submission against durable receipt state."""

    action: str
    code: str = ""
    receipt: Optional[Dict[str, Any]] = None


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def session_id(state: Any) -> str:
    return str(getattr(state, "id", "") or "")


def lineage_id(state: Any) -> str:
    return str(getattr(state, "restore_branch_id", None) or "main")


def _canonical_files(files: Optional[Iterable[Any]]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for item in files or []:
        if hasattr(item, "model_dump"):
            item = item.model_dump(mode="json")
        if isinstance(item, Mapping):
            result.append(dict(item))
    return result


def answer_digest(
    *,
    text: str = "",
    files: Optional[Iterable[Any]] = None,
    clear_queue: bool = False,
    action: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Canonical digest of one answer's text, attachments and queue intent."""
    payload: Dict[str, Any] = {
        "text": str(text or ""),
        "files": _canonical_files(files),
        "clear_queue": bool(clear_queue),
    }
    if action is not None:
        payload["action"] = action
    if extra is not None:
        payload["extra"] = extra
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, default=str, separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _contexts(state: Any) -> Dict[str, Any]:
    contexts = getattr(state, "pending_gate_context", None)
    return contexts if isinstance(contexts, dict) else {}


def answer_receipts(state: Any, gate: str) -> List[Dict[str, Any]]:
    """All retained receipts for this gate, oldest first.

    The central store survives ``begin_gate_context`` replacing the gate's
    per-round context.  A context-local list is still merged for receipts
    written by an older build.
    """
    result: List[Dict[str, Any]] = []
    store = _contexts(state).get(RECEIPTS_CONTEXT_KEY)
    if isinstance(store, dict):
        central = store.get(gate)
        if isinstance(central, list):
            result.extend(central)
    local = gate_context(state, gate).get(LEGACY_RECEIPTS_KEY)
    if isinstance(local, list):
        # A context-local receipt written by an older build belongs to this
        # state by construction; make that scope explicit so lookup can reject
        # scope-less entries from any other (raw/partial) archive.
        for item in local:
            if not isinstance(item, Mapping):
                continue
            merged = dict(item)
            merged.setdefault("session_id", session_id(state))
            merged.setdefault("lineage_id", lineage_id(state))
            result.append(merged)
    return result


def pending_answer(state: Any, gate: str) -> Optional[Dict[str, Any]]:
    """The durable, not-yet-applied answer for this gate, if one exists."""
    answer = gate_context(state, gate).get(PENDING_ANSWER_KEY)
    if isinstance(answer, dict):
        return answer
    return None


def pending_answer_for_escalation(
    state: Any, gate: str, escalation_id: Any,
) -> Optional[Dict[str, Any]]:
    """The pending receipt this escalation row requested, if any.

    An escalation-backed answer is stored both on its row and as the generic
    gate receipt.  The row id in ``extra`` links the two views so a consumer
    holding the row applies exactly that receipt, while a receipt written by
    another surface (or an older persisted ``received`` row without one) is
    never mistaken for this row's answer.
    """
    if not str(escalation_id or ""):
        return None
    answer = pending_answer(state, gate)
    if not isinstance(answer, dict):
        return None
    extra = answer.get("extra")
    extra = extra if isinstance(extra, dict) else {}
    if str(extra.get("escalation_id") or "") != str(escalation_id):
        return None
    return answer


def pending_gate(state: Any) -> Optional[str]:
    """The gate that owns a pending answer, if any."""
    for gate, context in _contexts(state).items():
        if str(gate).startswith("_") or not isinstance(context, dict):
            continue
        answer = context.get(PENDING_ANSWER_KEY)
        if isinstance(answer, dict):
            return str(gate)
    return None


def mark_pending_answer_resume(state: Any, gate: str) -> bool:
    """Record that a durable Resume authorized this receipt's consumer.

    The flag is what lets a cold-rebuilt gate apply the answer while the
    session is still parked on the PAUSED status written for the rebuild.  It
    says nothing about the answer's content, so replay/idempotency is unchanged.
    """
    answer = pending_answer(state, gate)
    if answer is None:
        return False
    answer["resume_requested_at"] = _utcnow()
    answer["resume_requested_by"] = "resume"
    return True


def pending_answer_summary(answer: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(answer, dict):
        return None
    return {
        "gate": answer.get("gate"),
        "instance_id": answer.get("instance_id"),
        "presentation_revision": answer.get("presentation_revision"),
        "plan_id": answer.get("plan_id"),
        "actor": answer.get("actor"),
        "text": answer.get("text"),
        "files": _canonical_files(answer.get("files")),
        "clear_queue": bool(answer.get("clear_queue")),
        "client_request_id": answer.get("client_request_id"),
        "decision_id": answer.get("decision_id"),
        "digest": answer.get("digest"),
        "received_at": answer.get("received_at"),
    }


#: Fields a settled receipt keeps.  The full text and attachment references
#: stay in the audited ``human_messages`` history; retaining 32 full copies per
#: gate for idempotent replays made this store grow with every attachment of
#: every answered round.
_COMPACT_RECEIPT_KEYS = (
    "state", "session_id", "lineage_id", "gate", "instance_id",
    "presentation_revision", "plan_id", "actor", "client_request_id",
    "digest", "decision_id", "received_at", "applied_at", "withdrawn_at",
    "withdrawn_by", "withdraw_reason", "result", "clear_queue", "action",
    # A free-text answer's one-click identity is the digest of the text the
    # user typed (the action it was interpreted into is not part of the retry),
    # so it has to survive compaction for the retry to replay instead of
    # re-interpreting.
    "free_text_digest",
)


def compact_receipt(
    receipt: Mapping[str, Any], *, text_limit: int = 280,
) -> Dict[str, Any]:
    """The durable summary of a settled answer, safe to replay indefinitely."""
    compact = {
        key: receipt.get(key) for key in _COMPACT_RECEIPT_KEYS
        if key in receipt
    }
    extra = receipt.get("extra") or {}
    for key in ("escalation_id", "question_revision", "free_text_digest", "origin", "hard_wait_confirmed"):
        value = receipt.get(key, extra.get(key))
        if value is not None:
            compact[key] = value
    text = str(receipt.get("text") or "")
    if text:
        compact["text"] = text[:text_limit]
    files = _canonical_files(receipt.get("files"))
    if files:
        compact["files_count"] = len(files)
    return compact


def clear_resume_authorization(state: Any) -> List[tuple]:
    """Invalidate earlier Resume grants before a new Pause is persisted.

    A cold rebuild records ``resume_requested_at`` so its gate may apply the
    receipt.  That grant belongs to that Resume only.  A later user Pause must
    revoke it in the same durable save; otherwise a freshly constructed
    workflow (whose pause event starts set) could consume the answer while the
    session is paused.  Returns the removed pairs so a failed Pause can put
    them back.
    """
    removed: List[tuple] = []
    for context in _contexts(state).values():
        if not isinstance(context, dict):
            continue
        answer = context.get(PENDING_ANSWER_KEY)
        if not isinstance(answer, dict):
            continue
        for key in ("resume_requested_at", "resume_requested_by"):
            if key in answer:
                removed.append((answer, key, answer.pop(key)))
    return removed


def restore_resume_authorization(removed: List[tuple]) -> None:
    for answer, key, value in removed or []:
        answer[key] = value


def _same_presentation(
    answer: Mapping[str, Any],
    *,
    gate: str,
    instance_id: Any,
    presentation_revision: Any,
) -> bool:
    if str(answer.get("gate") or "") != str(gate):
        return False
    if str(answer.get("instance_id") or "") != str(instance_id or ""):
        return False
    try:
        left = int(answer.get("presentation_revision") or 0)
        right = int(presentation_revision or 0)
    except (TypeError, ValueError):
        return False
    return left == right


def _same_scope(
    answer: Mapping[str, Any], state: Any, gate: str, *,
    require_session: bool = False,
) -> bool:
    if str(answer.get("gate") or "") != str(gate):
        return False
    expected_session = session_id(state)
    recorded_session = str(answer.get("session_id") or "")
    if expected_session:
        if recorded_session and recorded_session != expected_session:
            return False
        if require_session and not recorded_session:
            # A scope-less partial archive entry is not authority to replay or
            # apply an answer in this session; only receipts written here (or
            # a legacy context-local receipt, annotated when it is read) carry
            # the session identity.
            return False
    return str(answer.get("lineage_id") or "main") == lineage_id(state)


def answer_scope_matches(
    answer: Optional[Dict[str, Any]],
    state: Any,
    gate: str,
    context: Optional[Dict[str, Any]] = None,
) -> bool:
    """Whether this durable answer belongs to the context it would apply to."""
    if not isinstance(answer, dict):
        return False
    context = context if isinstance(context, dict) else gate_context(state, gate)
    if not context:
        return False
    if not _same_scope(answer, state, gate):
        return False
    return _same_presentation(
        answer,
        gate=gate,
        instance_id=context.get("instance_id"),
        presentation_revision=context.get("presentation_revision"),
    )


def receipt_scope_matches(
    state: Any,
    gate: str,
    receipt: Any,
    *,
    require_session: bool = True,
) -> bool:
    """Whether a stored receipt is owned by this session and branch.

    Replay lookup deliberately ignores the *current* presentation so a retried
    click identified by ``client_request_id`` survives a successor
    presentation.  This helper is the second half of that contract: the
    session/branch half is always checked, while a caller deciding whether a
    legacy no-id retry is still on the same display uses
    :func:`receipt_matches_current_presentation`.
    """
    if not isinstance(receipt, Mapping):
        return False
    return _same_scope(
        receipt, state, gate, require_session=require_session,
    )


def receipt_matches_current_presentation(
    state: Any,
    gate: str,
    receipt: Any,
) -> bool:
    """Whether a receipt names the gate presentation currently on screen.

    Required for a retry without ``client_request_id``: legacy clients may
    replay the same answer only while its exact presentation is still current.
    A successor presentation is a different display, so the legacy retry must
    be rejected rather than applying/confirming the old question again.
    """
    if not isinstance(receipt, Mapping):
        return False
    context = gate_context(state, gate)
    if not context:
        return False
    return _same_presentation(
        receipt,
        gate=gate,
        instance_id=context.get("instance_id"),
        presentation_revision=context.get("presentation_revision"),
    )


def _request_identity_matches(
    receipt: Mapping[str, Any],
    *,
    instance_id: Any,
    presentation_revision: Any,
) -> bool:
    """Whether a request id's original receipt names the same presentation.

    Callers that omit the identity (legacy clients) keep the request-id replay;
    once the request names an instance or revision it must match exactly, so a
    reused request id can never answer a later presentation of the same gate.
    """
    if instance_id is not None and str(
        receipt.get("instance_id") or ""
    ) != str(instance_id):
        return False
    if presentation_revision is not None:
        try:
            if int(receipt.get("presentation_revision") or 0) != int(
                presentation_revision
            ):
                return False
        except (TypeError, ValueError):
            return False
    return True


def lookup_answer_receipt(
    state: Any,
    gate: str,
    *,
    instance_id: Any,
    presentation_revision: Any,
    digest: str,
    client_request_id: Optional[str] = None,
) -> ReceiptLookup:
    """Match a submission against the pending answer and applied receipts."""
    pending = pending_answer(state, gate)
    if pending is not None and _same_scope(pending, state, gate):
        if (
            client_request_id
            and str(pending.get("client_request_id") or "")
            == str(client_request_id)
            and not _same_presentation(
                pending,
                gate=gate,
                instance_id=instance_id,
                presentation_revision=presentation_revision,
            )
        ):
            return ReceiptLookup(
                CONFLICT, "client_request_id_conflict", pending,
            )
        if _same_presentation(
            pending,
            gate=gate,
            instance_id=instance_id,
            presentation_revision=presentation_revision,
        ):
            if pending.get("digest") == digest:
                return ReceiptLookup(REPLAY, ANSWER_RECEIVED, pending)
            return ReceiptLookup(CONFLICT, "answer_pending", pending)

    receipts = answer_receipts(state, gate)
    # The client request id outlives the display it answered: a retry after the
    # session moved on still gets its original result.  It is not a wildcard,
    # though: the same request id naming a different presentation identity or
    # carrying different content is a conflict, never a replay.
    if client_request_id:
        for receipt in reversed(receipts):
            if str(receipt.get("client_request_id") or "") != str(
                client_request_id
            ):
                continue
            if not _same_scope(
                receipt, state, gate, require_session=True,
            ):
                continue
            if receipt.get("digest") != digest:
                return ReceiptLookup(
                    CONFLICT, "client_request_id_conflict", receipt,
                )
            if not _request_identity_matches(
                receipt,
                instance_id=instance_id,
                presentation_revision=presentation_revision,
            ):
                return ReceiptLookup(
                    CONFLICT, "client_request_id_conflict", receipt,
                )
            return ReceiptLookup(
                REPLAY, str(receipt.get("state") or ""), receipt,
            )

    for receipt in reversed(receipts):
        if not _same_scope(
            receipt, state, gate, require_session=True,
        ):
            continue
        if not _same_presentation(
            receipt,
            gate=gate,
            instance_id=instance_id,
            presentation_revision=presentation_revision,
        ):
            continue
        state_name = str(receipt.get("state") or "")
        if state_name == ANSWER_WITHDRAWN:
            return ReceiptLookup(CONFLICT, "answer_withdrawn", receipt)
        if state_name not in (ANSWER_APPLIED, ANSWER_RECEIVED):
            # A partial raw entry that happens to share an identity and digest
            # is not a receipt this session wrote.
            continue
        if receipt.get("digest") == digest:
            return ReceiptLookup(REPLAY, state_name, receipt)
        return ReceiptLookup(CONFLICT, "answer_already_recorded", receipt)
    return ReceiptLookup(NONE)


def record_pending_answer(
    state: Any,
    gate: str,
    *,
    instance_id: Any,
    presentation_revision: Any,
    digest: str,
    text: str = "",
    files: Optional[Iterable[Any]] = None,
    clear_queue: bool = False,
    action: Optional[Dict[str, Any]] = None,
    actor: str = "user",
    client_request_id: Optional[str] = None,
    decision_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Store the answer on its presentation without applying any effect."""
    context = gate_context(state, gate)
    if not context:
        raise ValueError(f"no gate context for {gate!r}")
    existing = context.get(PENDING_ANSWER_KEY)
    if isinstance(existing, dict):
        same_scope = _same_scope(existing, state, gate)
        same_presentation = _same_presentation(
            existing,
            gate=gate,
            instance_id=(
                instance_id if instance_id is not None
                else context.get("instance_id")
            ),
            presentation_revision=(
                presentation_revision
                if presentation_revision is not None
                else context.get("presentation_revision")
            ),
        )
        if same_scope and same_presentation and (
            existing.get("digest") == str(digest)
        ):
            # A duplicate submission of the same durable answer is a replay,
            # never a second pending answer (no second audit row, no effects).
            return existing
        raise ValueError("answer_pending")
    answer: Dict[str, Any] = {
        "state": ANSWER_RECEIVED,
        "session_id": session_id(state),
        "lineage_id": lineage_id(state),
        "gate": str(gate),
        "instance_id": str(instance_id or context.get("instance_id") or ""),
        "presentation_revision": int(
            presentation_revision
            if presentation_revision is not None
            else context.get("presentation_revision") or 0
        ),
        "plan_id": str(
            context.get("presentation_plan_id")
            or context.get("plan_id")
            or ""
        ) or None,
        "actor": str(actor or "user"),
        "action": dict(action or {"action": "continue"}),
        "text": str(text or ""),
        "files": _canonical_files(files),
        "clear_queue": bool(clear_queue),
        "client_request_id": (
            str(client_request_id) if client_request_id else None
        ),
        "digest": str(digest),
        "decision_id": str(decision_id or uuid.uuid4().hex),
        "received_at": _utcnow(),
    }
    if extra:
        answer["extra"] = dict(extra)
    context[PENDING_ANSWER_KEY] = answer
    return answer


def _append_receipt(state: Any, gate: str, receipt: Dict[str, Any]) -> None:
    contexts = _contexts(state)
    store = contexts.get(RECEIPTS_CONTEXT_KEY)
    if not isinstance(store, dict):
        store = {}
        contexts[RECEIPTS_CONTEXT_KEY] = store
    receipts = store.get(gate)
    if not isinstance(receipts, list):
        receipts = []
        store[gate] = receipts
    receipts.append(receipt)


def mark_answer_applied(
    state: Any,
    gate: str,
    answer: Dict[str, Any],
    *,
    decision_id: Optional[str] = None,
    result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Move the pending answer to the applied receipt in the same save."""
    context = gate_context(state, gate)
    pending = context.get(PENDING_ANSWER_KEY)
    if isinstance(pending, dict) and (
        pending.get("client_request_id") == answer.get("client_request_id")
        and pending.get("digest") == answer.get("digest")
    ):
        context.pop(PENDING_ANSWER_KEY, None)
    applied = compact_receipt(answer)
    applied.update({
        "state": ANSWER_APPLIED,
        "applied_at": _utcnow(),
        "decision_id": str(decision_id or answer.get("decision_id") or ""),
        "result": dict(result or {}),
    })
    from .research_mandate import applied_acknowledgements
    applied_acknowledgements(state, gate, applied)
    _append_receipt(state, gate, applied)
    return applied


def withdraw_pending_answer(
    state: Any,
    gate: str,
    *,
    instance_id: Any,
    presentation_revision: Any,
    client_request_id: Optional[str] = None,
    reason: str = "",
    actor: str = "user",
) -> Optional[Dict[str, Any]]:
    """Durably withdraw the pending answer; no effect needs reverting."""
    pending = pending_answer(state, gate)
    if pending is None:
        return None
    if not _same_scope(pending, state, gate):
        raise ValueError("stale_answer_scope")
    if not _same_presentation(
        pending,
        gate=gate,
        instance_id=instance_id,
        presentation_revision=presentation_revision,
    ):
        raise ValueError("stale_gate_presentation")
    if client_request_id and pending.get("client_request_id") and str(
        client_request_id
    ) != str(pending.get("client_request_id")):
        raise ValueError("client_request_id_conflict")
    context = gate_context(state, gate)
    context.pop(PENDING_ANSWER_KEY, None)
    withdrawn = dict(pending)
    withdrawn.update({
        "state": ANSWER_WITHDRAWN,
        "withdrawn_at": _utcnow(),
        "withdrawn_by": str(actor or "user"),
        "withdraw_reason": str(reason or "")[:2000],
    })
    # The caller still needs the full text/files for this response's audit
    # row; the durable history keeps only the compact summary.
    _append_receipt(state, gate, compact_receipt(withdrawn))
    return withdrawn


def withdraw_pending_answers(
    state: Any, *, reason: str = "stop", actor: str = "user",
) -> int:
    """Withdraw every still-runnable answer receipt in the caller's Stop save.

    A Stop (and Stop & Summarize) closes answers that were received but whose
    consumer had not applied them yet.  The receipt moves to ``withdrawn`` and
    keeps its decision/audit payload; only the execution authority is removed.
    """
    withdrawn = 0
    for gate in list(_contexts(state).keys()):
        if str(gate).startswith("_"):
            continue
        answer = pending_answer(state, str(gate))
        if answer is None:
            continue
        try:
            result = withdraw_pending_answer(
                state,
                str(gate),
                instance_id=answer.get("instance_id"),
                presentation_revision=answer.get("presentation_revision"),
                client_request_id=answer.get("client_request_id"),
                reason=reason,
                actor=actor,
            )
        except ValueError:
            # A receipt whose stored scope no longer matches its own context is
            # not executable authority; leave it untouched for review.
            continue
        if result is not None:
            withdrawn += 1
    return withdrawn


def answer_projection(state: Any, gate: str) -> Dict[str, Any]:
    """Public answer state for the gate protocol projection."""
    context = gate_context(state, gate)
    pending = pending_answer(state, gate)
    if answer_scope_matches(pending, state, gate, context):
        return {
            "answer_state": ANSWER_RECEIVED,
            "resume_required": True,
            "pending_answer": pending_answer_summary(pending),
            "client_request_id": pending.get("client_request_id"),
        }
    for receipt in reversed(answer_receipts(state, gate)):
        if not _same_scope(receipt, state, gate, require_session=True):
            continue
        if not _same_presentation(
            receipt,
            gate=gate,
            instance_id=context.get("instance_id"),
            presentation_revision=context.get("presentation_revision"),
        ):
            continue
        state_name = str(receipt.get("state") or "")
        if state_name in (ANSWER_APPLIED, ANSWER_WITHDRAWN):
            return {
                "answer_state": state_name,
                "resume_required": False,
                "pending_answer": None,
                "client_request_id": receipt.get("client_request_id"),
            }
    return {
        "answer_state": "",
        "resume_required": False,
        "pending_answer": None,
        "client_request_id": None,
    }


# --------------------------------------------------------------------------
# Route receipts: one exact click on an immediately-applied native route
# --------------------------------------------------------------------------

#: How many settled route receipts to retain per gate.  Only a lost HTTP
#: response is replayed, so a handful is ample and bounds the session file.
ROUTE_RECEIPT_LIMIT = 8

ROUTE_APPLIED = "applied"


def route_receipt_digest(payload: Optional[Mapping[str, Any]] = None) -> str:
    """Canonical digest of one route click: the display and the exact payload.

    The gate is deliberately absent: the receipt's own scope carries it, and
    the direction/integration displays share one route whose persisted phase
    can legitimately name either gate when a click is retried.
    """
    return answer_digest(extra=dict(payload or {}))


def _route_store(state: Any, gate: str, *, create: bool) -> List[Dict[str, Any]]:
    contexts = _contexts(state)
    store = contexts.get(ROUTE_RECEIPTS_KEY)
    if not isinstance(store, dict):
        if not create:
            return []
        store = {}
        contexts[ROUTE_RECEIPTS_KEY] = store
    receipts = store.get(str(gate))
    if not isinstance(receipts, list):
        if not create:
            return []
        receipts = []
        store[str(gate)] = receipts
    return receipts


def route_receipts(state: Any, gate: str) -> List[Dict[str, Any]]:
    """All route receipts retained for this gate, oldest first."""
    return [
        dict(item) for item in _route_store(state, gate, create=False)
        if isinstance(item, Mapping)
    ]


def record_route_receipt(
    state: Any,
    gate: str,
    *,
    digest: str,
    client_request_id: Optional[str] = None,
    instance_id: Any = None,
    presentation_revision: Any = None,
    decision_id: Optional[str] = None,
    actor: str = "user",
    message: str = "",
    hard_wait_confirmed: bool = False,
    action_kind: Optional[str] = None,
    result: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Append the receipt for a click that was applied in the caller's save.

    The stored ``result`` is the exact response body the click produced, so a
    retry after a lost response returns the original result verbatim instead of
    applying the decision a second time.
    """
    revision: Optional[int]
    try:
        revision = (
            None if presentation_revision is None
            else int(presentation_revision)
        )
    except (TypeError, ValueError):
        revision = None
    stored_result = {
        "gate": str(gate),
        "gate_instance_id": (
            str(instance_id) if instance_id is not None else None
        ),
        "presentation_revision": revision,
        "client_request_id": (
            str(client_request_id) if client_request_id else None
        ),
        "decision_id": str(decision_id) if decision_id else None,
        "answer_state": ROUTE_APPLIED,
        **dict(result or {}),
    }
    receipt = {
        "state": ROUTE_APPLIED,
        "session_id": session_id(state),
        "lineage_id": lineage_id(state),
        "gate": str(gate),
        "instance_id": stored_result["gate_instance_id"],
        "presentation_revision": revision,
        "actor": str(actor or "user"),
        "client_request_id": stored_result["client_request_id"],
        "digest": str(digest),
        "decision_id": stored_result["decision_id"],
        "applied_at": _utcnow(),
        "message": str(message or ""),
        "result": stored_result,
    }
    from .research_mandate import applied_acknowledgements
    applied_acknowledgements(state, gate, {**receipt, "hard_wait_confirmed": hard_wait_confirmed, "action": {"action": action_kind}})
    receipts = _route_store(state, gate, create=True)
    receipts.append(receipt)
    if len(receipts) > ROUTE_RECEIPT_LIMIT:
        del receipts[:-ROUTE_RECEIPT_LIMIT]
    return stored_result


def lookup_route_receipt(
    state: Any,
    gate: str,
    *,
    client_request_id: Optional[str],
    digest: str,
    instance_id: Any = None,
    presentation_revision: Any = None,
) -> ReceiptLookup:
    """Replay the one click this request id already applied, if any.

    The lookup runs *before* any status, phase or presentation check: the
    response may have been lost after the decision reached disk and the session
    has since moved on.  A request id that names different content, or a
    different display, is a conflict rather than a replay.
    """
    target = str(client_request_id or "")
    if not target:
        return ReceiptLookup(NONE)
    for receipt in reversed(route_receipts(state, gate)):
        if str(receipt.get("client_request_id") or "") != target:
            continue
        if not _same_scope(receipt, state, gate, require_session=True):
            continue
        if str(receipt.get("digest") or "") != str(digest):
            return ReceiptLookup(CONFLICT, "client_request_id_conflict", receipt)
        if not _request_identity_matches(
            receipt,
            instance_id=instance_id,
            presentation_revision=presentation_revision,
        ):
            return ReceiptLookup(CONFLICT, "client_request_id_conflict", receipt)
        if str(receipt.get("state") or "") != ROUTE_APPLIED:
            continue
        return ReceiptLookup(REPLAY, ROUTE_APPLIED, receipt)
    return ReceiptLookup(NONE)
