"""The cold-restart intent: one writer, one consumer, one durable authority.

Spec: PLAN.md §6.1-§6.6 (T3).  A *cold decision* is an answer, approval, skip or
completion that arrives while no workflow consumes it.  Round 2 recorded such a
decision and then tried to describe the continuation with the snapshot restore
fields (``restore_resume_kind`` / ``restore_resume_node``).  Those fields are
now only for real snapshots, and a cold decision instead leaves exactly one
:class:`~backend.models.schemas.RestartIntent` behind, in the very save that
commits the decision.

Rules this module owns:

* **One writer per cold decision.**  Only the caller that commits the decision
  arms the intent (§6.2.1).  ``notify_reconnect`` never writes state.
* **PAUSED has two meanings** (§3.5).  A PAUSED session with a valid intent is
  *technical*: exactly the consumer the intent names may advance, and it leaves
  PAUSED at its first commit.  A PAUSED session without one is *user paused*:
  nobody may advance.
* **A suspended intent authorizes nothing.**  Pause suspends; an explicit Resume
  lifts the suspension in the same save it returns (§6.3).
* **The handoff is exact-once across two writes** (§6.5): the session JSON and
  the LangGraph checkpoint are independent, so the intent also records what a
  completed handoff looks like.  ``reconcile_restart_intent_handoff`` repairs an
  intent whose target already committed before the consumption write landed.

Nothing here performs I/O, takes a lock, or saves: every helper is a pure state
mutation so the caller can put it inside its own ``StateTransaction``.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from backend.models.schemas import RestartIntent, TaskStatus

logger = logging.getLogger(__name__)

RESTART_INTENT_KINDS = frozenset({
    "cold_plan_decision",
    "cold_plan_review",
    "cold_gate_consumer",
    "cold_answer_redrive",
    "cold_report",
})

#: The binding fields §6.1 names.  ``arm_restart_intent`` accepts exactly these
#: keyword names (plus ``source`` / ``lifecycle_generation`` / ``created_at``).
BINDING_FIELDS: Tuple[str, ...] = (
    "target_node",
    "gate",
    "instance_id",
    "presentation_revision",
    "lineage_id",
    "decision_id",
    "dispatch_intent_id",
    "receipt_client_request_id",
    "supplementary_request_id",
    "host_answer",
)
ARM_EXTRA_FIELDS: Tuple[str, ...] = ("source", "lifecycle_generation", "created_at")

#: The kinds whose target is a gate consumer rather than a graph node.
GATE_CONSUMER_KINDS = frozenset({"cold_gate_consumer", "cold_answer_redrive"})

_PLAN_GATES = ("plan_review", "plan_revision")

#: ``connection_start_action`` results (§6.4.2).
START_HOLD = "hold"
START_REPORT_ONLY = "report_only"
START_RESUME = "resume"
START_RUN = "run"

#: ``restart_authorization`` results.
AUTH_NONE = "none"
AUTH_GRANTED = "granted"
AUTH_HOLD = "hold"


class RestartIntentOwnerError(RuntimeError):
    """The in-memory state is no longer the canonical owner of the session."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _state_id(state: Any) -> str:
    return str(getattr(state, "id", "") or getattr(state, "session_id", "") or "")


def _current_lineage(state: Any) -> str:
    from backend.services.lineage_visibility import current_lineage_id
    return current_lineage_id(state)


def owner_is_current(state: Any) -> bool:
    """Whether ``state`` is still the canonical owner installed for its id.

    Authority helpers verify this before mutating a persisted record: a stale
    workflow copy must never arm, suspend or consume an intent for a session the
    process already replaced (restore, delete or a newer generation).
    """
    sid = _state_id(state)
    if not sid:
        return False
    from backend.state import sessions
    current = sessions.get(sid)
    return current is None or current is state


def restart_intent_of(state: Any) -> Optional[RestartIntent]:
    """The stored intent, typed, whether or not it is still authority."""
    raw = getattr(state, "restart_intent", None)
    if isinstance(raw, RestartIntent):
        return raw
    if isinstance(raw, dict):
        try:
            parsed = RestartIntent.model_validate(raw)
        except Exception:  # noqa: BLE001 - an unparseable intent is no intent
            logger.warning(
                "Session %s: unparseable restart intent ignored", _state_id(state),
            )
            return None
        # Keep the typed object on the state so a later mutation of it is the
        # mutation the caller saves.
        try:
            state.restart_intent = parsed
        except Exception:  # noqa: BLE001 - a frozen/mock state stays read-only
            pass
        return parsed
    return None


def _generation_matches(state: Any, intent: RestartIntent) -> bool:
    try:
        return int(intent.lifecycle_generation or 0) == int(
            getattr(state, "lifecycle_generation", 0) or 0
        )
    except (TypeError, ValueError):
        return False


def _lineage_matches(state: Any, intent: RestartIntent) -> bool:
    recorded = str(intent.lineage_id or "").strip()
    if not recorded:
        return True
    return recorded == _current_lineage(state)


def active_restart_intent(state: Any) -> Optional[RestartIntent]:
    """The intent that authorizes work *right now*, or ``None`` (§3.5).

    Rejects a suspended intent, a consumed intent, one written by another
    lifecycle generation and one written for another branch.  A rejected intent
    is not authority; callers only need to know whether one exists at all if
    they want to distinguish "user paused" from "authority was replaced" (use
    :func:`restart_authorization` for that).
    """
    intent = restart_intent_of(state)
    if intent is None:
        return None
    if intent.kind not in RESTART_INTENT_KINDS:
        return None
    if intent.suspended or intent.suspended_at is not None:
        return None
    if intent.consumed_at is not None or intent.consumed_by:
        return None
    if intent.revoked_at is not None or intent.revoked_by:
        return None
    if not _generation_matches(state, intent):
        return None
    if not _lineage_matches(state, intent):
        return None
    return intent


def _binding_snapshot(intent: RestartIntent) -> Tuple[Any, ...]:
    """Everything that makes two intents the *same effective ownership*."""
    return (
        intent.kind,
        str(intent.target_node or ""),
        str(intent.target_status or ""),
        str(intent.gate or ""),
        str(intent.instance_id or ""),
        "" if intent.presentation_revision is None
        else str(intent.presentation_revision),
        str(intent.lineage_id or ""),
        int(intent.lifecycle_generation or 0),
        str(intent.decision_id or ""),
        str(intent.dispatch_intent_id or ""),
        str(intent.receipt_client_request_id or ""),
        str(intent.supplementary_request_id or ""),
        intent.host_answer,
    )


async def arm_restart_intent(
    state: Any,
    kind: str,
    *,
    target_status: TaskStatus = TaskStatus.PAUSED,
    **fields: Any,
) -> RestartIntent:
    """Write the typed intent and its status in the caller's decision save.

    The caller owns the ``StateTransaction`` and the single forced save of the
    cold decision; this helper mutates ``state`` (intent + status + version) and
    nothing else.  Binding kwargs are exactly the §6.1 field names.

    Idempotent for the same effective ownership: a retry of the same cold
    decision returns the already-armed intent instead of minting a second one,
    and a *suspended* intent stays suspended (a duplicate late write must never
    silently re-authorize work the user paused).
    """
    if kind not in RESTART_INTENT_KINDS:
        raise ValueError(f"Unknown restart intent kind {kind!r}")
    unknown = set(fields) - set(BINDING_FIELDS) - set(ARM_EXTRA_FIELDS)
    if unknown:
        raise TypeError(
            "arm_restart_intent received unknown field(s): "
            + ", ".join(sorted(unknown))
        )
    if not owner_is_current(state):
        raise RestartIntentOwnerError(
            "The session owner changed before the cold decision was written"
        )

    # ``cold_report`` is the one kind whose status is not PAUSED (§6.1): report
    # generation only accepts Stop, never Pause, so it cannot be suspended.
    if kind == "cold_report":
        target_status = TaskStatus.GENERATING_REPORT
        # The intent names the one report generation it authorizes.  Reuse the
        # generation already registered for this decision (the cold finalize
        # decision id), otherwise mint one now and stamp it on the session so a
        # later completion can only reconcile against *that* generation.
        generation = str(
            fields.get("decision_id")
            or getattr(state, "report_generation_id", None)
            or ""
        ).strip()
        if not generation:
            generation = str(uuid.uuid4())
        fields["decision_id"] = generation
        try:
            state.report_generation_id = generation
        except Exception:  # noqa: BLE001 - a read-only mock state stays read-only
            pass

    lineage = str(fields.get("lineage_id") or "") or _current_lineage(state)
    if not state.lifecycle_generation:
        from backend.services.session_lifecycle import assert_generation_writable
        assert_generation_writable(state.id, state)
    generation = fields.get("lifecycle_generation")
    if generation is None:
        generation = int(getattr(state, "lifecycle_generation", 0) or 0)
    candidate = RestartIntent(
        kind=kind,
        target_status=target_status,
        target_node=fields.get("target_node"),
        gate=fields.get("gate"),
        instance_id=fields.get("instance_id"),
        presentation_revision=fields.get("presentation_revision"),
        lineage_id=lineage,
        decision_id=fields.get("decision_id"),
        dispatch_intent_id=fields.get("dispatch_intent_id"),
        receipt_client_request_id=fields.get("receipt_client_request_id"),
        supplementary_request_id=fields.get("supplementary_request_id"),
        host_answer=fields.get("host_answer"),
        lifecycle_generation=int(generation),
        source=str(fields.get("source") or ""),
        created_at=fields.get("created_at") or _utcnow(),
    )

    existing = restart_intent_of(state)
    if (
        existing is not None
        and existing.consumed_at is None
        and not existing.consumed_by
        and existing.revoked_at is None
        and not existing.revoked_by
        and _binding_snapshot(existing) == _binding_snapshot(candidate)
    ):
        if existing.suspended:
            # A Pause still owns authority over this binding.
            return existing
        if getattr(state, "status", None) != target_status:
            state.status = target_status
            await state.increment_version()
        return existing

    state.restart_intent = candidate
    state.status = target_status
    await state.increment_version()
    return candidate


# Shared by the exact receipt, connection startup, and crash-time reconciliation.
HOST_ANSWER_NODES = {
    "mid_batch": "mid_batch_park",
    "run_budget": "run_budget_gate",
    "integration_conclusion_readiness": "integration_synthesis",
}


def host_answer_kind(row):
    if row.context == "mid_batch":
        return "mid_batch"
    return (row.result_summary or {}).get("subcontext")


def host_answer_binding(state, row, *, require_owner=True):
    """Identify one received host answer using the same owner as its graph node."""
    from backend.models.schemas import HostAnswerBinding
    from backend.workflow.gate_recovery import pending_integration_conclusion_owner
    from backend.workflow.agent_nodes.mid_batch import pending_mid_batch_park
    from backend.services.run_budget_gate import run_budget_row

    kind = host_answer_kind(row)
    if kind not in HOST_ANSWER_NODES or row.status != "answered" or not row.answer_digest:
        return None
    lineage = _current_lineage(state)
    park = None
    if kind == "mid_batch":
        if require_owner:
            park = pending_mid_batch_park(state)
        else:
            park = next((p for p in state.round_loop.mid_batch_parks if p.escalation_id == row.id), None)
        if (park is None or park.escalation_id != row.id or park.lineage_id != lineage
                or park.answer_digest != row.answer_digest or park.dispatch_id != row.dispatch_id
                or park.question_revision != row.question_revision):
            return None
    elif kind == "run_budget":
        identity = (row.result_summary or {}).get("admission_identity") or {}
        if identity.get("origin_lineage_id", "main") != lineage or (require_owner and run_budget_row(state) is not row):
            return None
    elif kind == "integration_conclusion_readiness":
        if (row.result_summary or {}).get("lineage_id", "main") != lineage:
            return None
        if require_owner:
            owner = pending_integration_conclusion_owner(state)
            if owner is None or owner[0] is not row:
                return None
    return HostAnswerBinding(
        kind=kind, escalation_id=row.id, answer_digest=row.answer_digest,
        question_revision=row.question_revision, park_id=park.id if park else None,
        dispatch_id=row.dispatch_id or (row.result_summary or {}).get("intent_dispatch_id") or None,
    )


def settle_host_answer(state, row):
    """Retire only the receipt that this consumer is committing as consumed."""
    intent = active_restart_intent(state)
    if (intent and intent.host_answer and intent.host_answer.escalation_id == row.id
            and matching_host_answer(state, intent, applied=True)):
        consume_restart_intent(state, consumed_by=f"host_answer:{row.id}", intent_id=intent.id)


def matching_host_answer(state, intent, *, applied=False):
    binding = intent.host_answer
    row = next((r for r in state.escalations if r.id == binding.escalation_id), None)
    if row is None or binding != host_answer_binding(state, row, require_owner=not applied):
        return False
    return row.resolution_phase == ("consumed" if applied else "received")


async def arm_host_answer(state, row):
    binding = host_answer_binding(state, row)
    if binding is None:
        raise ValueError("The host answer no longer belongs to the current consumer")
    return await arm_restart_intent(
        state, "cold_answer_redrive", target_status=TaskStatus.WAITING_INPUT,
        target_node=HOST_ANSWER_NODES[binding.kind], gate=row.gate,
        instance_id=row.gate_instance_id, host_answer=binding, source=binding.kind,
    )


async def recover_legacy_host_answers(state):
    """Upgrade a cold 0.65.92 receipt before exposing the loaded session."""
    if state.plan_format != "text" or state.round_loop.user_summary_requested:
        return False
    old = restart_intent_of(state)
    if old and (old.consumed_at or old.revoked_at):
        # An earlier, finished plan/review intent is not the owner of this receipt.
        old = None
    if old is not None:
        if (active_restart_intent(state) is None or old.host_answer or old.kind != "cold_answer_redrive"
                or old.source not in {"", "mid_batch", "run_budget", "integration_conclusion_readiness",
                                      "cold_mid_batch_answer", "cold_run_budget_answer", "cold_integration_conclusion_answer"}
                or state.status not in {TaskStatus.WAITING_INPUT, TaskStatus.PAUSED}):
            return False
    elif state.status != TaskStatus.WAITING_INPUT:
        return False

    candidates = [
        row for row in state.escalations
        if row.status == "answered" and row.resolution_phase == "received"
        and host_answer_binding(state, row, require_owner=False) is not None
    ]
    if not candidates:
        return False
    if (len(candidates) == 1 and host_answer_binding(state, candidates[0]) is not None
            and not any(row.status in {"open", "queued"} for row in state.escalations)
            and (not old or (
                (not old.instance_id or old.instance_id == candidates[0].gate_instance_id)
                and (not old.gate or old.gate == candidates[0].gate)
                and (not old.decision_id or old.decision_id == candidates[0].decision_id)
                and (not old.target_node or old.target_node == HOST_ANSWER_NODES[host_answer_kind(candidates[0])])
            ))):
        await arm_host_answer(state, candidates[0])
        return True

    # An old receipt lacked a unique consumer. Retain the old human decision
    # for audit and publish a fresh revision for each still-owned question.
    owners = [row for row in candidates if host_answer_binding(state, row) is not None]
    if not owners:
        return False
    if old:
        revoke_restart_intent(state, revoked_by="ambiguous_host_answer")
    state.status = TaskStatus.WAITING_INPUT
    already_open = any(row.status == "open" for row in state.escalations)
    for row in candidates:
        summary = dict(row.result_summary or {})
        summary["previous_host_answer"] = {
            "answer": row.answer, "digest": row.answer_digest, "revision": row.question_revision,
        }
        if all(row is not other for other in owners):
            row.status = "withdrawn"
            row.result_summary = summary
            continue
        row.status = "queued" if already_open else "open"
        already_open = True
        row.answer = row.answer_digest = row.answered_by = row.answered_at = None
        row.resolution_phase = None
        row.question_revision += 1
        row.free_text_followup_count = 0
        row.last_free_text_digest = row.followup_question = None
        # A recovered, ambiguous receipt requires a new human decision even
        # if the old judgement row had a recommended option and a soft timer.
        row.hard_trigger = "recovery_requires_user"
        row.category = "hard"
        row.deadline_at = row.paused_remaining_seconds = None
        row.soft_timeout_seconds = row.timeout_seconds = row.timeout_source = None
        row.question.recommended = None
        for key in ("action", "answer_digest", "answered_by"):
            summary.pop(key, None)
        row.result_summary = {
            **summary, "status": row.status, "applied": False, "answer_received": False,
            "phase": "ready" if row.status == "open" else "queued", "ready_question_revision": row.question_revision,
        }
        if row.context == "mid_batch":
            from backend.workflow.agent_nodes.mid_batch import pending_mid_batch_park
            park = pending_mid_batch_park(state)
            park.status = "pending"
            park.resolution_phase = park.answer_digest = park.answered_by = park.answered_at = None
            park.answer_option_index = None
            park.answer_action = {}
            park.answer_text = ""
            park.question_revision = row.question_revision
            park.result_summary = {}
    await state.increment_version()
    return True


def _revoke_receipt_authorization(state: Any) -> None:
    """A Pause revokes any receipt grant in the same projection it persists."""
    from backend.services.gate_receipts import clear_resume_authorization
    clear_resume_authorization(state)


def suspend_restart_intent(state: Any) -> bool:
    """Suspend the armed intent for a final Pause transaction (§6.3).

    Synchronous and version-free: the Pause caller writes the status, the frozen
    clocks and this suspension in one save.  Returns True when the suspension
    was newly written.  A ``cold_report`` intent cannot be suspended (report
    generation accepts Stop only), and a consumed intent has nothing to guard.
    """
    intent = restart_intent_of(state)
    if (
        intent is None
        or intent.consumed_at is not None
        or intent.revoked_at is not None
    ):
        return False
    if intent.kind == "cold_report":
        return False
    if intent.suspended:
        return False
    if not owner_is_current(state):
        return False
    intent.suspended = True
    intent.suspended_at = _utcnow()
    intent.suspended_by = "user"
    intent.revision = int(intent.revision or 0) + 1
    _revoke_receipt_authorization(state)
    return True


def resume_restart_intent(state: Any) -> bool:
    """Lift a Pause's suspension in the explicit Resume save (§6.3).

    Synchronous and version-free: the Resume caller saves and increments the
    version itself.  Returns True when a suspension was actually lifted; the
    caller still reports ``needs_reconnect`` for a cold session either way.
    """
    intent = restart_intent_of(state)
    if (
        intent is None
        or intent.consumed_at is not None
        or intent.revoked_at is not None
    ):
        return False
    if not intent.suspended:
        return False
    if not owner_is_current(state):
        return False
    intent.suspended = False
    intent.suspended_at = None
    intent.suspended_by = None
    intent.revision = int(intent.revision or 0) + 1
    return True


def revoke_restart_intent(
    state: Any, *, reason: str = "", revoked_by: str = "user",
) -> bool:
    """Close an unconsumed intent in the caller's Stop save.

    Stop is not a handoff: nothing consumed the authority, the user withdrew
    it.  The intent keeps its binding and decision ids so the audit trail can
    still name the work that was stopped, but it can never authorize a target
    again.  A consumed intent has already handed its work over; Stop closes
    that work through its own records instead and does not rewrite history
    here.  Returns True when this call revoked something.
    """
    intent = restart_intent_of(state)
    if intent is None:
        return False
    if intent.revoked_at is not None or intent.revoked_by:
        return False
    if intent.consumed_at is not None or intent.consumed_by:
        return False
    if not (owner_is_current(state) and _generation_matches(state, intent) and _lineage_matches(state, intent)):
        return False
    intent.revoked_at = _utcnow()
    intent.revoked_by = str(revoked_by or "user")
    intent.revoke_reason = str(reason or "stop")[:2000]
    intent.revision = int(intent.revision or 0) + 1
    return True


def intent_is_suspended(state: Any) -> bool:
    """Whether an unconsumed intent exists and a Pause currently holds it.

    Distinguishes "wait for the Resume" from "the authority was replaced":
    only a suspension can be lifted, so only a suspension is worth waiting on.
    """
    intent = restart_intent_of(state)
    return bool(
        intent is not None
        and intent.consumed_at is None
        and not intent.consumed_by
        and intent.revoked_at is None
        and not intent.revoked_by
        and intent.suspended
    )


def restart_authorization(
    state: Any,
    *,
    kind: Optional[str] = None,
    gate: Optional[str] = None,
    instance_id: Optional[str] = None,
) -> str:
    """``"none"`` | ``"granted"`` | ``"hold"`` for the consumer asking.

    ``"hold"`` means an intent exists but is not authority (suspended, or bound
    to a replaced lifecycle/lineage): the consumer must stop at its commit
    point and wait for the durable Resume (§6.5.3), never commit on the strength
    of the old intent.
    """
    intent = restart_intent_of(state)
    if intent is None:
        return AUTH_NONE
    if intent.consumed_at is not None or intent.consumed_by:
        return AUTH_NONE
    if intent.revoked_at is not None or intent.revoked_by:
        # Stop withdrew the authority.  This is not a hold: nothing may wait
        # for a Resume to lift a revocation.
        return AUTH_NONE
    active = active_restart_intent(state)
    if active is None:
        return AUTH_HOLD
    if kind is not None:
        wanted = {kind} if isinstance(kind, str) else set(kind)
        if active.kind not in wanted:
            return AUTH_NONE
    if gate is not None and active.gate and str(active.gate) != str(gate):
        return AUTH_NONE
    if (
        instance_id is not None
        and active.instance_id
        and str(active.instance_id) != str(instance_id)
    ):
        return AUTH_NONE
    return AUTH_GRANTED


def intent_names_receipt(state: Any, answer: Any) -> bool:
    """Whether the active intent names exactly this received receipt."""
    active = active_restart_intent(state)
    if active is None or active.kind != "cold_gate_consumer":
        return False
    if not isinstance(answer, dict):
        return False
    if active.gate and str(active.gate) != str(answer.get("gate") or ""):
        return False
    if active.instance_id and str(active.instance_id) != str(
        answer.get("instance_id") or ""
    ):
        return False
    if active.presentation_revision is not None and str(
        active.presentation_revision
    ) != str(answer.get("presentation_revision")):
        return False
    if active.receipt_client_request_id and str(
        active.receipt_client_request_id
    ) != str(answer.get("client_request_id") or ""):
        return False
    return _lineage_matches(state, active)


def consume_restart_intent(
    state: Any,
    *,
    consumed_by: str,
    kinds: Optional[Iterable[str]] = None,
    intent_id: Optional[str] = None,
    clear_paused: bool = True,
) -> Optional[RestartIntent]:
    """Mark the intent consumed in the target's *first* commit save (§6.5.2).

    Returns the consumed intent, or ``None`` when this state holds no matching
    active intent.  Consumption is authority-free: a suspended intent is not
    consumed (the consumer waits for the resume instead), and a superseded
    owner never writes.
    """
    intent = restart_intent_of(state)
    if (
        intent is None
        or intent.consumed_at is not None
        or intent.revoked_at is not None
    ):
        return None
    if kinds is not None:
        wanted = {kinds} if isinstance(kinds, str) else set(kinds)
        if intent.kind not in wanted:
            return None
    if intent_id and str(intent.id) != str(intent_id):
        return None
    if intent.suspended:
        return None
    if not _generation_matches(state, intent) or not _lineage_matches(state, intent):
        return None
    if not owner_is_current(state):
        return None
    intent.consumed_at = _utcnow()
    intent.consumed_by = str(consumed_by or intent.kind)
    intent.revision = int(intent.revision or 0) + 1
    if (
        clear_paused
        and intent.target_status == TaskStatus.PAUSED
        and getattr(state, "status", None) == TaskStatus.PAUSED
    ):
        # The intent is what kept this session PAUSED; its consumer's commit is
        # the transition out of it (§3.5).
        state.status = TaskStatus.RUNNING
    return intent


def revert_restart_intent_consumption(intent: Optional[RestartIntent]) -> None:
    """Undo a consumption whose surrounding save was refused."""
    if intent is None:
        return
    intent.consumed_at = None
    intent.consumed_by = None
    intent.revision = int(intent.revision or 0) + 1


def _receipt_applied(state: Any, intent: RestartIntent) -> bool:
    from backend.services.gate_receipts import (
        ANSWER_APPLIED, answer_receipts,
    )

    gate = str(intent.gate or "")
    if not gate:
        return False
    for receipt in answer_receipts(state, gate):
        if str(receipt.get("state") or "") != ANSWER_APPLIED:
            continue
        if intent.receipt_client_request_id and str(
            receipt.get("client_request_id") or ""
        ) != str(intent.receipt_client_request_id):
            continue
        if intent.instance_id and str(receipt.get("instance_id") or "") != str(
            intent.instance_id
        ):
            continue
        return True
    return False


def _supplementary_finished(state: Any, request_id: str) -> bool:
    try:
        from backend.services.supplementary_budget import (
            is_terminal_supplementary_status,
        )
    except Exception:  # noqa: BLE001
        return False
    target = str(request_id or "").strip()
    if not target:
        return False
    requests = (getattr(state, "sandbox_state", None) or {}).get(
        "supplementary_requests_v1"
    )
    request = requests.get(target) if isinstance(requests, dict) else None

    def _terminal(record: Any) -> bool:
        if isinstance(record, dict):
            for key in ("status", "phase", "state", "resolution_phase"):
                if is_terminal_supplementary_status(record.get(key)):
                    return True
            return bool(record.get("applied") is True)
        if record is None:
            return False
        for key in ("status", "phase", "state", "resolution_phase"):
            if is_terminal_supplementary_status(getattr(record, key, None)):
                return True
        return bool(getattr(record, "applied", False))

    if _terminal(request):
        return True
    # A charge is the other durable representation of the same request.  A
    # terminal charge is evidence the request finished even if the request-map
    # projection was compacted or written by an older build.
    for charge in getattr(
        getattr(state, "round_loop", None), "supplementary_charges", None,
    ) or []:
        if str(getattr(charge, "request_id", "") or "") == target and _terminal(
            charge
        ):
            return True
    return False


def _decision_applied(state: Any, intent: RestartIntent) -> bool:
    """Durable evidence that the gate *applied* this recorded decision.

    The HTTP route records a cold decision before any consumer exists, so the
    bare existence of a ``GateDecisionRecord`` with the intent's id proves only
    that the click was accepted.  The handoff is complete only when the gate
    itself committed the decision: its context is terminal and tracks that id,
    or the escalation/pending row reached an applied/consumed result, or the
    gate receipt store holds the applied receipt for the same presentation.
    """
    from backend.services.gate_decisions import gate_context

    gate = str(intent.gate or "")
    decision_id = str(intent.decision_id or "")
    instance_id = str(intent.instance_id or "")
    context = gate_context(state, gate) if gate else {}

    tracked: set[str] = set()
    record_ids = context.get("record_ids")
    if isinstance(record_ids, (list, tuple, set)):
        tracked.update(str(item) for item in record_ids)
    decision_ids = context.get("decision_ids")
    if isinstance(decision_ids, dict):
        tracked.update(str(item) for item in decision_ids.values() if item)
    terminal = bool(
        context.get("terminal_recorded")
        or context.get("stop_recorded")
        or context.get("presentation_resolved")
    )
    if decision_id:
        if decision_id in tracked and terminal:
            return True
        if terminal and any(
            str(getattr(record, "id", "")) == decision_id
            for record in (getattr(state, "gate_decision_records", None) or [])
        ):
            return True
    # A row-backed consumer (batch review, integration readiness, mid-batch)
    # records the applied result on the row/park instead of a gate receipt.
    for row in getattr(state, "escalations", None) or []:
        row_gate = str(getattr(row, "gate", "") or "")
        if gate and row_gate and row_gate != gate:
            continue
        if instance_id:
            row_instance = str(getattr(row, "gate_instance_id", "") or "")
            if row_instance and row_instance != instance_id:
                continue
        row_decision = str(getattr(row, "decision_id", "") or "")
        summary = getattr(row, "result_summary", None) or {}
        if not isinstance(summary, dict):
            summary = {}
        applied = bool(
            summary.get("applied") is True
            or str(getattr(row, "resolution_phase", "") or "")
            in {"applied", "consumed"}
        )
        if not applied:
            continue
        if decision_id and row_decision and row_decision != decision_id:
            # A different terminal decision on this row cannot prove that the
            # intent's own recorded decision was applied.
            continue
        return True
    if gate:
        try:
            from backend.services.gate_receipts import (
                ANSWER_APPLIED, answer_receipts,
            )

            for receipt in answer_receipts(state, gate):
                if str(receipt.get("state") or "") != ANSWER_APPLIED:
                    continue
                if instance_id and str(
                    receipt.get("instance_id") or ""
                ) != instance_id:
                    continue
                receipt_decision = str(receipt.get("decision_id") or "")
                if decision_id and receipt_decision and receipt_decision != decision_id:
                    continue
                if intent.receipt_client_request_id and str(
                    receipt.get("client_request_id") or ""
                ) != str(intent.receipt_client_request_id):
                    continue
                return True
        except Exception:
            return False
    return False


def _run_budget_row(state: Any) -> Any:
    try:
        from backend.services.run_budget_gate import run_budget_row

        return run_budget_row(state)
    except Exception:  # noqa: BLE001 - absence of the gate module is not failure
        return None


def _supplementary_successor_published(state: Any, intent: RestartIntent) -> bool:
    """Whether a retired display actually published the request's successor.

    A supplementary request that retired a presentation hands over only when
    its one successor presentation is out (§7.2.3).  The request becoming
    terminal is *not* that handoff: the terminal record is what the finish tail
    still has to publish from, so a restart between the two must keep the
    ``cold_gate_consumer`` intent that starts that finish.  A request that did
    not retire a display (a nonlegacy co-PI admission, an older archive) has no
    successor publication of its own and is unaffected.
    """
    from backend.services.gate_decisions import gate_context

    request_id = str(intent.supplementary_request_id or "")
    gate = str(intent.gate or "")
    context = gate_context(state, gate) if gate else {}
    if not isinstance(context, dict) or not context:
        return True
    try:
        from backend.services.supplementary_authority import (
            retirement_of, successor_published,
        )
    except Exception:  # noqa: BLE001 - absence of the module is not a refusal
        return True
    retirement = retirement_of(context)
    if retirement is None or str(
        retirement.get("request_id") or ""
    ) != request_id:
        return True
    return bool(successor_published(context, request_id))


def handoff_result(state: Any, intent: RestartIntent) -> Optional[str]:
    """The durable evidence that this intent already handed its work over.

    §6.5.4 decides restarts from the session JSON, never from the checkpoint, so
    every kind names the exact record its target writes on commit.
    """
    if intent.kind == "cold_plan_decision":
        dispatch_id = str(intent.dispatch_intent_id or "")
        if dispatch_id:
            from backend.services.execution_cycles import find_dispatch

            record = find_dispatch(state, dispatch_id)
            if record is not None:
                return str(record.dispatch_id)
            row = _run_budget_row(state)
            if row is not None:
                summary = dict(getattr(row, "result_summary", None) or {})
                if str(summary.get("intent_dispatch_id") or "") == dispatch_id:
                    return f"run_budget:{getattr(row, 'id', '')}"
        return None
    if intent.kind == "cold_plan_review":
        from backend.services.gate_decisions import gate_context

        for gate in _PLAN_GATES:
            context = gate_context(state, gate)
            if str(context.get("restart_recovery_intent_id") or "") == intent.id:
                return f"plan_recovery:{context.get('instance_id') or ''}"
        return None
    if intent.kind == "cold_gate_consumer":
        if intent.receipt_client_request_id and _receipt_applied(state, intent):
            return f"receipt:{intent.receipt_client_request_id}"
        if intent.supplementary_request_id and _supplementary_finished(
            state, intent.supplementary_request_id,
        ) and _supplementary_successor_published(state, intent):
            # Terminal *and* published: only then did this intent hand its
            # request over (§7.2.3).  A retired request whose successor is not
            # out yet still needs the consumer this intent authorizes.
            return f"supplementary:{intent.supplementary_request_id}"
        return None
    if intent.kind == "cold_answer_redrive":
        if intent.host_answer:
            return f"host_answer:{intent.host_answer.escalation_id}" if matching_host_answer(state, intent, applied=True) else None
        decision_id = str(intent.decision_id or "")
        if decision_id and _decision_applied(state, intent):
            return f"decision:{decision_id}"
        if not decision_id and _decision_applied(state, intent):
            return f"gate_decision:{intent.gate or ''}"
        return None
    if intent.kind == "cold_report":
        generation = str(getattr(state, "report_generation_id", None) or "")
        expected = str(intent.decision_id or "")
        # Only a completion of *this* report generation proves the handoff.
        # Registering report generation, or completing a different generation,
        # is not enough (§6.5.2).
        if (
            expected
            and generation
            and generation == expected
            and getattr(state, "status", None) == TaskStatus.COMPLETED
        ):
            return f"report:{generation}"
        return None
    return None


def reconcile_restart_intent_handoff(state: Any) -> bool:
    """Repair an intent whose target already committed (§6.5.4).

    Returns True when the intent is (now) consumed, which tells ``resume()`` to
    take the ordinary checkpoint path instead of re-seeding.  The target node
    then re-enters and reuses the dispatch/budget question/decision it already
    wrote, by its recorded id.
    """
    intent = restart_intent_of(state)
    if intent is None:
        return False
    if intent.revoked_at is not None or intent.revoked_by:
        # Stop withdrew this authority; a target's old commit evidence must
        # not turn the revoked intent back into a completed handoff.
        return False
    if intent.consumed_at is not None:
        return True
    # A user Pause owns this intent.  Repairing it would silently remove the
    # hold's authority; only the explicit Resume may lift a suspension.
    if intent.suspended or intent.suspended_at is not None:
        return False
    if not owner_is_current(state):
        return False
    evidence = handoff_result(state, intent)
    if evidence is None:
        return False
    intent.consumed_at = _utcnow()
    intent.consumed_by = evidence
    intent.revision = int(intent.revision or 0) + 1
    # The target already committed, so this is a *technical* PAUSED.  Leaving
    # it behind would strand an otherwise completed handoff in the user-hold
    # branch; a user pause is never repaired here (see the suspension guard).
    if (
        intent.target_status == TaskStatus.PAUSED
        and getattr(state, "status", None) == TaskStatus.PAUSED
    ):
        state.status = TaskStatus.RUNNING
    return True


def _plan_action_name(action: Any) -> str:
    if isinstance(action, dict):
        return str(action.get("action") or "").strip().lower()
    return str(action or "").strip().lower()


_APPROVE_ACTIONS = frozenset({
    "approve", "approved", "proceed", "approved_after_clarification",
})
_SKIP_ACTIONS = frozenset({"skip", "skipped"})
_STOP_ACTIONS = frozenset({
    "stop", "stop_and_summarize", "summarize", "abort",
})


PLAN_REVIEW_TARGETS = {
    "approved": "bioinformatics_analysis",
    "approved_stage2": "bioinformatics_analysis",
    "approved_revision": "bioinformatics_analysis",
    "revise": "planning_dialogue",
    "abort": "generate_final_report",
}


def plan_decision_successor(state: Any, action: Any) -> Optional[str]:
    """The node the live plan gate routes to after the *committed* decision.

    Shared by the live gate and the cold router (§6.6.1) so the two can never
    disagree about where an approval or a skip goes.  ``None`` means the
    successor cannot be computed from the committed state; the caller must
    refuse the cold decision (409 ``resume_required_for_cold_decision``) instead
    of guessing a node.

    * A stop/summarize decision leaves the gate on its report exit.
    * An approval is an execution decision only when the plan is committed as
      approved *and* the pending dispatch intent it approved is the current
      plan's; that successor is ``bioinformatics_analysis``.
    * A skip keeps the live gate's route (the "approved" edge, since the gate
      leaves ``plan_approved`` true and the dispatch boundary decides what may
      run), which is also ``bioinformatics_analysis``.
    """
    name = _plan_action_name(action)
    if name in _STOP_ACTIONS:
        return PLAN_REVIEW_TARGETS["abort"]
    plan = getattr(state, "current_plan", None)
    if plan is None:
        return None
    loop = getattr(state, "round_loop", None)
    pending = getattr(loop, "pending_text_revision_dispatch", None)
    pending_matches_plan = bool(
        pending is not None
        and str(getattr(pending, "plan_id", "") or "") == str(getattr(plan, "id", "") or "")
    )
    if name in _APPROVE_ACTIONS:
        if str(getattr(plan, "status", "") or "") != "approved":
            return None
        if not pending_matches_plan:
            return None
        return PLAN_REVIEW_TARGETS["approved"]
    if name in _SKIP_ACTIONS:
        if pending_matches_plan or str(getattr(plan, "status", "") or "") in {
            "approved", "skipped",
        }:
            return PLAN_REVIEW_TARGETS["approved"]
        return None
    return None


def species_resume_node(state: Any) -> Optional[str]:
    """The workflow node that owns this round's saved species question."""
    info = getattr(state, "species_input_info", None)
    if not isinstance(info, dict) or not info.get("prompt_id"):
        return None
    if info.get("round") != getattr(state, "current_round", None):
        return None
    if info.get("source") == "pi_inference":
        return "pi_planning"
    if info.get("source") == "gene_validation":
        return "bioinformatics_analysis"
    return None


def waiting_gate_start_action(state: Any) -> Optional[str]:
    """Keep a waiting gate ahead of round-count report inference on reconnect.

    A human wait owns the reconnect decision even when its presentation
    pointer is absent, stale, completed, or names a gate belonging to a
    different kind of wait.  Only a genuinely open gate may lend its frozen
    mandate; every other waiting case uses the mandate in force now.
    """
    from backend.services.gate_decisions import active_gate_context, effective_gate_mode

    status = state.status
    if status == TaskStatus.WAITING_INPUT:
        # Exceptional waits (for example LLM failure) have their own recovery dialog.
        from backend.constants import WaitInputReason
        if getattr(state, "wait_input_reason", None) in tuple(WaitInputReason):
            return START_HOLD
        allowed_gates = {"direction", "round_acceptance", "integration"}
    elif status == TaskStatus.WAITING_ANNOTATION:
        allowed_gates = {"annotation"}
    else:
        return None

    mode = getattr(getattr(state, "research_mandate", None), "autonomy", "legacy")
    gate, context = active_gate_context(state)
    if (
        gate in allowed_gates
        and context.get("round_number") == state.current_round
        and not context.get("terminal_recorded")
        and not context.get("stop_recorded")
        and (not context.get("presentation_resolved") or context.get("retired_for_supplement"))
    ):
        mode = effective_gate_mode(state, gate)
    return START_HOLD if mode == "legacy" else START_RESUME


def connection_start_action(state: Any, *, config: Any = None) -> str:
    """What a *new connection* must do for this session (§6.4.2).

    One helper for the WebSocket handler and the headless runner, in this order:

    1. a valid, unsuspended intent: ``cold_report`` → ``report_only``,
       everything else → ``resume``.  The status is deliberately ignored: a
       save between arming and consuming must not strand the intent.
    2. PAUSED → ``hold``: nobody runs (user pause, or a suspended intent).
    3. an explicit "write the report" decision → ``report_only``; a saved
       species question resumes its original owner.
    4. a waiting native gate holds or resumes its owner, even before it has
       published an instance for this round.
    5. otherwise use report-only inference, resume, or run.
    """
    intent = active_restart_intent(state)
    retained = restart_intent_of(state)
    if (intent is None and retained and retained.host_answer and not retained.consumed_at
            and not retained.revoked_at):
        return START_HOLD
    if intent is not None and intent.host_answer:
        if state.status in {TaskStatus.STOPPED, TaskStatus.FAILED, TaskStatus.COMPLETED}:
            return START_HOLD
        if matching_host_answer(state, intent):
            return START_RESUME
        if not matching_host_answer(state, intent, applied=True):
            return START_HOLD
        # This node has already consumed the answer. Its ordinary successor
        # owns restart, including a report that the node committed.
        intent = None
    if intent is not None:
        return START_REPORT_ONLY if intent.kind == "cold_report" else START_RESUME
    if getattr(state, "status", None) == TaskStatus.PAUSED:
        return START_HOLD
    from backend.routes.websockets import (
        _in_integration_loop,
        _needs_report_only,
        should_resume_workflow,
    )

    if not (getattr(state, "sandbox_state", None) or {}).get("node_retry"):
        if state.final_report_requested or (
            state.status == TaskStatus.GENERATING_REPORT
            and report_generation_start_decision(state) == REPORT_START_ADOPT
        ):
            return START_REPORT_ONLY
    if (
        getattr(state, "status", None) in {TaskStatus.RUNNING, TaskStatus.WAITING_SPECIES_INPUT}
        and not getattr(state, "final_report_requested", False)
        and species_resume_node(state)
    ):
        return START_RESUME
    gate_action = waiting_gate_start_action(state)
    if gate_action is not None:
        return gate_action
    max_rounds = int(getattr(state, "max_rounds", 0) or 0)
    if max_rounds <= 0 and config is not None:
        max_rounds = int(getattr(config, "max_rounds", 0) or 0)
    if max_rounds <= 0:
        max_rounds = 1
    if _needs_report_only(state, max_rounds, _in_integration_loop(state)):
        return START_REPORT_ONLY
    return START_RESUME if should_resume_workflow(state) else START_RUN


# --------------------------------------------------------------------------
# E8: migration of a pre-intent cold approval (94a101f9 shape)
# --------------------------------------------------------------------------

LEGACY_COLD_APPROVAL_REASON = "unproven_cold_approval"


def legacy_cold_approval_pending(state: Any) -> Any:
    """The old cold-approval shape, or ``None`` (§6.5.5).

    Only the old restore fields, PAUSED, and an un-dispatched pending record —
    and no intent: a session that already has one is not a legacy case.
    """
    if restart_intent_of(state) is not None:
        return None
    if getattr(state, "status", None) != TaskStatus.PAUSED:
        return None
    if str(getattr(state, "restore_resume_kind", None) or "") != "graph_node":
        return None
    if str(getattr(state, "restore_resume_node", None) or "") != "bioinformatics_analysis":
        return None
    return getattr(getattr(state, "round_loop", None), "pending_text_revision_dispatch", None)


def _clear_legacy_restore_fields(state: Any) -> None:
    state.restore_resume_kind = None
    state.restore_resume_node = None
    state.restore_resume_gate = None
    state.restore_resume_phase = None
    state.restore_resume_workflow_state = None


def _proven_user_approval(state: Any, plan: Any) -> Optional[str]:
    """The one applied user approval for this plan's current gate instance."""
    from backend.services.gate_decisions import gate_context

    plan_id = str(getattr(plan, "id", "") or "")
    if not plan_id:
        return None
    for gate in _PLAN_GATES:
        context = gate_context(state, gate)
        if not context:
            continue
        if str(context.get("plan_id") or "") != plan_id:
            continue
        if not context.get("terminal_recorded"):
            continue
        instance_id = str(context.get("instance_id") or "")
        if not instance_id:
            continue
        applied_id = str(
            (context.get("decision_ids") or {}).get("terminal") or ""
        )
        matches = [
            record
            for record in (getattr(state, "gate_decision_records", None) or [])
            if str(getattr(record, "id", "")) == applied_id
            and str(getattr(record, "gate", "")) == gate
            and str(getattr(record, "actor", "")) == "user"
            and not getattr(record, "reversed_by", None)
            and _plan_action_name(getattr(record, "action", None)) in _APPROVE_ACTIONS
            and (
                not getattr(record, "gate_instance_id", None)
                or str(record.gate_instance_id) == instance_id
            )
        ]
        if len(matches) == 1:
            return str(matches[0].id)
    return None


async def migrate_legacy_cold_approval(state: Any) -> bool:
    """Convert a pre-intent cold approval when the user explicitly resumes.

    Decision E8 (§6.5.5): every branch clears the old ``restore_resume_*``
    fields, and the caller saves once and notifies the reconnect once.  Returns
    True when a branch applied.
    """
    pending = legacy_cold_approval_pending(state)
    if pending is None:
        return False
    if not owner_is_current(state):
        return False

    legacy_dispatch_id = str(getattr(pending, "dispatch_id", "") or "")
    plan = getattr(state, "current_plan", None)

    # 1. The work already started: one dispatch record or one budget question
    #    that names this exact old dispatch intent.
    dispatch = None
    if legacy_dispatch_id:
        from backend.services.execution_cycles import find_dispatch

        dispatch = find_dispatch(state, legacy_dispatch_id)
    budget_row = _run_budget_row(state)
    budget_matches = bool(
        budget_row is not None
        and legacy_dispatch_id
        and str(
            (getattr(budget_row, "result_summary", None) or {}).get(
                "intent_dispatch_id"
            ) or ""
        )
        == legacy_dispatch_id
    )
    if dispatch is not None or budget_matches:
        _clear_legacy_restore_fields(state)
        state.round_loop.pending_text_revision_dispatch = None
        intent = await arm_restart_intent(
            state,
            "cold_plan_decision",
            target_node="bioinformatics_analysis",
            dispatch_intent_id=legacy_dispatch_id,
            decision_id=None,
            source="legacy_cold_approval_migration",
        )
        intent.consumed_at = _utcnow()
        intent.consumed_by = (
            str(dispatch.dispatch_id)
            if dispatch is not None
            else f"run_budget:{getattr(budget_row, 'id', '')}"
        )
        intent.revision = int(intent.revision or 0) + 1
        return True

    # 2. Approval is provable from the plan, the pending record and the one
    #    applied user decision for this instance.
    approval_id = _proven_user_approval(state, plan) if plan is not None else None
    plan_matches_record = bool(
        plan is not None
        and str(getattr(plan, "status", "") or "") == "approved"
        and str(getattr(plan, "id", "") or "")
        == str(getattr(pending, "plan_id", "") or "")
    )
    if plan_matches_record and approval_id:
        _clear_legacy_restore_fields(state)
        await arm_restart_intent(
            state,
            "cold_plan_decision",
            target_node="bioinformatics_analysis",
            dispatch_intent_id=legacy_dispatch_id,
            decision_id=approval_id,
            source="legacy_cold_approval_migration",
        )
        return True

    # 3. Nothing proves it: quarantine the old record and reopen the plan gate.
    _clear_legacy_restore_fields(state)
    state.quarantined_dispatch_intents = [
        *(getattr(state, "quarantined_dispatch_intents", None) or []),
        {
            "dispatch_id": legacy_dispatch_id,
            "plan_id": str(getattr(pending, "plan_id", "") or ""),
            "stage": str(getattr(pending, "stage", "") or ""),
            "budget_scope": str(getattr(pending, "budget_scope", "") or ""),
            "reason": LEGACY_COLD_APPROVAL_REASON,
            "quarantined_at": _utcnow().isoformat(),
            "detail": (
                "The legacy cold approval could not be proven from the "
                "committed plan and decision records; it can never be "
                "dispatched and the plan gate reopens for an explicit decision."
            ),
        },
    ]
    state.round_loop.pending_text_revision_dispatch = None
    await arm_restart_intent(
        state,
        "cold_plan_review",
        target_node="user_review_gate",
        gate="plan_review",
        lineage_id=_current_lineage(state),
        source="legacy_cold_approval_migration",
    )
    return True


def quarantined_dispatch_ids(state: Any) -> List[str]:
    """Every old dispatch intent that may never be dispatched again."""
    return [
        str(row.get("dispatch_id") or "")
        for row in (getattr(state, "quarantined_dispatch_intents", None) or [])
        if isinstance(row, dict) and row.get("dispatch_id")
    ]


def dispatch_is_quarantined(state: Any, dispatch_id: Any) -> bool:
    target = str(dispatch_id or "")
    return bool(target and target in quarantined_dispatch_ids(state))


# --------------------------------------------------------------------------
# §6.8: the durable report generation record
# --------------------------------------------------------------------------
#
# The report task registry (``_report_tasks``) lives in the process and dies with
# it, so the record below is the authority: which report generation is running,
# which one finished, and which intent it belonged to.  Pure state mutation; the
# caller owns the forced save.

REPORT_STATUS_RUNNING = "running"
REPORT_STATUS_COMPLETED = "completed"
REPORT_STATUS_CANCELLED = "cancelled"

#: A report generation accepted by a partial-report approval.  The approval
#: owns exactly one generation: a retry, an adoption after a crash and the
#: completed replay all keep this id, while a new analysis (or a genuinely new
#: approval) must mint another one.
PARTIAL_REPORT_SOURCE = "partial_report_approval"

#: ``report_generation_start_decision`` results (§6.8.3).
REPORT_START_COMPLETED = "completed"
REPORT_START_ADOPT = "adopt"
REPORT_START_FRESH = "fresh"


def report_generation_record(state: Any) -> Optional[Dict[str, Any]]:
    """The durable report generation record, if this session has one."""
    record = getattr(state, "report_generation", None)
    return record if isinstance(record, dict) else None


def report_generation_id(state: Any) -> str:
    """The generation a report start must use, without minting a new one.

    A ``cold_report`` intent names exactly one generation (§6.8.1); otherwise
    the id stamped on the session (or none, letting the caller mint one).
    """
    intent = active_restart_intent(state)
    if (
        intent is not None
        and intent.kind == "cold_report"
        and str(intent.decision_id or "").strip()
    ):
        return str(intent.decision_id).strip()
    return str(getattr(state, "report_generation_id", None) or "").strip()


def report_generation_is_stopped(state: Any) -> bool:
    """Check the generation held by this worker against its durable owner."""
    from backend.state import sessions

    generation = report_generation_id(state)
    if not generation:
        return False
    current = sessions.get(_state_id(state)) or state
    if current is not state and report_generation_id(current) != generation:
        # A detached worker cannot complete a later generation after Stop / Resume.
        return True
    record = report_generation_record(current) or {}
    intent = restart_intent_of(current)
    return (
        (record.get("id") == generation and record.get("status") == REPORT_STATUS_CANCELLED)
        or (intent is not None and intent.kind == "cold_report"
            and intent.decision_id == generation and intent.revoked_at is not None)
    )


def partial_report_generation_record(state: Any) -> Optional[Dict[str, Any]]:
    """The generation owned by this session's *current* partial approval.

    ``None`` means the approval that would start now is a new request: either
    no partial report was ever approved, or the last one belongs to a report
    generation the session no longer points at (a new analysis reset it).
    A running record is the same request after a crash; a completed record is
    the same request whose report is already published.
    """
    record = report_generation_record(state)
    if record is None:
        return None
    if record.get("source") not in {PARTIAL_REPORT_SOURCE, "explicit_report_resume"}:
        return None
    if not bool(getattr(state, "allow_partial_report", False)):
        return None
    generation = str(getattr(state, "report_generation_id", None) or "").strip()
    if not generation or str(record.get("id") or "") != generation:
        return None
    return record


def settle_partial_report_receipt(state: Any, record: dict) -> None:
    request_id = record.get("client_request_id")
    if request_id:
        state.partial_report_receipts[request_id] = {
            "generation": record["id"], "status": record["status"],
        }


def reset_report_generation_for_new_analysis(state: Any) -> bool:
    """Detach the previous report request when a new analysis starts.

    A report generation id describes one report, not the session.  Re-analysis
    (and an explicit new Start) must not inherit the completed record of the
    previous run, or the next report start would be replayed as "already
    published" and no new report would ever be produced.  Published artifacts
    stay on disk; only the session's pointer to the finished generation is
    retired.  Pure mutation, the caller owns the save.

    A ``cold_report`` intent still owns the session while it is unconsumed, so
    nothing is cleared under it: that intent names the report the session owes.
    """
    intent = active_restart_intent(state)
    if intent is not None and intent.kind == "cold_report":
        return False
    changed = bool(state.report_generation_id or state.report_generation or state.allow_partial_report
                   or state.partial_report_requested_at or state.final_report_requested)
    state.report_generation_id = None
    state.report_generation = None
    state.allow_partial_report = False
    state.partial_report_requested_at = None
    state.final_report_requested = False
    return changed


def report_generation_start_decision(state: Any) -> str:
    """What a report start entry must do for the generation it would publish.

    * the recorded generation already completed → start nothing, the published
      report is the result;
    * the recorded generation is still ``running`` → adopt it (no new record);
    * anything else → this is a fresh start.
    """
    record = report_generation_record(state)
    target = report_generation_id(state)
    if record is None or not target or str(record.get("id") or "") != target:
        return REPORT_START_FRESH
    status = str(record.get("status") or "")
    if status == REPORT_STATUS_COMPLETED:
        if (
            record.get("round_number") is not None
            and record["round_number"] != state.current_round
            and active_restart_intent(state) is None
        ):
            return REPORT_START_FRESH
        return REPORT_START_COMPLETED
    if status == REPORT_STATUS_RUNNING:
        return REPORT_START_ADOPT
    return REPORT_START_FRESH


def begin_report_generation(
    state: Any,
    *,
    source: str = "",
    lifecycle_generation: Optional[int] = None,
    generation_id: Optional[str] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Register the running generation in the caller's forced save (§6.8.2).

    Returns ``(record, changed)``.  ``changed`` is True only when the durable
    record must be written: a restarted run that adopts the same generation is
    not a new record and does not rewrite ``started_at``; it only counts the
    attempt.  The intent is deliberately **not** consumed here.

    ``generation_id`` lets an acceptance boundary (a partial-report approval)
    stamp exactly the generation it accepted instead of inheriting whatever id
    an old completed report left on the session.
    """
    previous = report_generation_record(state)
    generation = str(generation_id or "").strip() or report_generation_id(state)
    if (
        generation_id is None
        and previous and previous.get("id") == generation
        and previous.get("status") == REPORT_STATUS_COMPLETED
        and active_restart_intent(state) is None
        and report_generation_start_decision(state) == REPORT_START_FRESH
    ):
        generation = uuid.uuid4().hex
    if not generation:
        generation = str(
            getattr(state, "report_generation_id", None) or uuid.uuid4()
        )
    try:
        state.report_generation_id = generation
    except Exception:  # noqa: BLE001 - a read-only mock state stays read-only
        pass
    generation_number = (
        int(lifecycle_generation)
        if lifecycle_generation is not None
        else int(getattr(state, "lifecycle_generation", 0) or 0)
    )
    existing = report_generation_record(state)
    if existing is not None and str(existing.get("id") or "") == generation:
        if str(existing.get("status") or "") == REPORT_STATUS_COMPLETED:
            # A published generation is never re-opened by a start entry.
            return dict(existing), False
        existing["attempts"] = int(existing.get("attempts") or 1) + 1
        existing["resumed_at"] = _utcnow().isoformat()
        if source:
            existing["last_source"] = str(source)
        return dict(existing), False
    record = {
        "id": generation,
        "status": REPORT_STATUS_RUNNING,
        "started_at": _utcnow().isoformat(),
        "lifecycle_generation": generation_number,
        "attempts": 1,
        "source": str(source or ""),
        "round_number": state.current_round,
    }
    state.report_generation = record
    return dict(record), True


def publish_report_generation(
    state: Any, *, generation_id: Optional[str] = None,
) -> bool:
    """Mark the published generation and consume its intent in one save.

    Called by the report publication boundary *before* the terminal status is
    written, so the ``cold_report`` authority never outlives the report it
    authorized and a crashed publication can never be mistaken for a finished
    one.  Returns True when anything changed and therefore must be persisted.
    """
    if report_generation_is_stopped(state):
        return False
    record = report_generation_record(state)
    generation = str(
        generation_id
        or (record or {}).get("id")
        or getattr(state, "report_generation_id", None)
        or ""
    )
    changed = False
    if record is not None and generation and str(record.get("id") or "") == generation:
        if str(record.get("status") or "") != REPORT_STATUS_COMPLETED:
            record["status"] = REPORT_STATUS_COMPLETED
            record["completed_at"] = _utcnow().isoformat()
            settle_partial_report_receipt(state, record)
            changed = True
    intent = restart_intent_of(state)
    if (
        generation
        and intent is not None
        and intent.kind == "cold_report"
        and intent.consumed_at is None
        and str(intent.decision_id or "") == generation
    ):
        changed = (
            consume_restart_intent(
                state,
                kinds={"cold_report"},
                consumed_by=f"report_publication:{generation}",
                clear_paused=False,
            )
            is not None
        ) or changed
    return changed
