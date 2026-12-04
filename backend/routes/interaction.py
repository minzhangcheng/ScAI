"""Interaction routes: human-input, confirm-annotations, supplementary-analysis, choose-direction, request-input.

Extracted from backend/main.py to decouple human-in-the-loop route handlers.
"""
import asyncio
import copy
import hashlib
import json
import logging
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request

from backend.services.session_save_receipt import require_session_write
from backend.models.api_requests import (
    HumanInputRequest, HumanInputWithdrawRequest, AnnotationConfirmation,
    SupplementaryAnalysisRequest, DirectionChoice, IntegrationFinalizeRequest,
    PlanReviewRequest, SpeciesInputRequest, EscalationAnswerRequest, DeadlineExtensionRequest,
)
from backend.models.schemas import AnalysisPhase, APIResponse, TaskStatus
from backend.services.escalations import (
    answer_digest,
    batch_review_context_key,
    escalation_for_gate,
    escalation_projection,
    open_escalation,
    promote_next_queued_escalation,
    recommended_timer_action,
    record_resolution,
    timer_action_for_gate,
    utcnow,
)
from backend.services.gate_actions import (
    GateActionError,
    apply_gate_action,
    enter_stage2_after_round_continue,
    validate_gate_action,
)
from backend.services.gate_decisions import (
    active_gate_context,
    effective_gate_mode,
    gate_mandate_policy,
    mark_gate_protocol_ready,
)
from backend.services.plan_approval import (
    PlanPreparationError,
    prepare_plan_approval,
)
from backend.services.session_store import (
    async_save_session, ensure_session_loaded,
    update_session_cache as _update_session_cache,
    notify_reconnect,
    pause_and_restart_ws as _pause_and_restart_ws_impl,
)
from backend.services.restart_intent import (
    arm_restart_intent,
    plan_decision_successor,
)
from backend.state import (
    get_receipt_lock,
    state_lock as _state_lock,
    workflows,
    get_session_lock,
    workflow_consumer_is_active,
)
from backend.utils.auth import require_session_ownership
from backend.utils.files import validate_session_id
from backend.utils.websocket_delivery import (
    close_analysis_websocket,
    send_analysis_json,
)
from backend.routes._helpers import (
    mark_gate_action_received,
    send_gate_action_received,
)
from backend.services.interaction_record_capture import (
    find_open_integration_record,
    get_or_open_direction_record,
)
from backend.services.gate_decisions import (
    CLOCK_SKEW_TOLERANCE_SECONDS,
    begin_gate_context,
    copy_restored_gate_snapshot,
    ensure_gate_context,
    gate_context,
    gate_decision_id,
    gate_presentation_deadline,
    gate_presentation_error,
    has_captured_gate_mandate,
)
from backend.services.gate_presentation import WAIT_STATUS_BY_GATE as _WAIT_STATUS_BY_GATE, prepare_stopped_gate
from backend.services.gate_receipts import (
    ANSWER_APPLIED,
    ANSWER_RECEIVED,
    ANSWER_WITHDRAWN,
    CONFLICT as RECEIPT_CONFLICT,
    REPLAY as RECEIPT_REPLAY,
    ReceiptLookup,
    # The receipt digest is keyword-only and semantically different from the
    # legacy escalation digest imported above; importing it under the same
    # name silently replaced that positional API and made every cold
    # structured answer raise TypeError.
    answer_digest as receipt_answer_digest,
    answer_receipts,
    lineage_id as receipt_lineage_id,
    lookup_answer_receipt,
    lookup_route_receipt,
    pending_answer as pending_gate_answer,
    pending_answer_for_escalation,
    pending_answer_summary,
    pending_gate,
    receipt_matches_current_presentation,
    receipt_scope_matches,
    record_pending_answer,
    record_route_receipt,
    route_receipt_digest,
    withdraw_pending_answer,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/session", tags=["interaction"])

from backend.services.state_transaction import (
    StateTransaction,
    durable_state_commit_confirmed,
)

_UNSAFE_PATTERN = re.compile(r'[{}\[\]\\;`$]|__\w+__|import\s|exec\s*\(|eval\s*\(')


def _ensure_writable(state) -> None:
    from backend.services.plan_format import (
        StructuredReadOnlyError, ensure_plan_writable,
    )

    try:
        ensure_plan_writable(state)
    except StructuredReadOnlyError as exc:
        raise HTTPException(409, str(exc)) from exc


async def _pause_and_restart_ws(session_id: str, state):
    await _pause_and_restart_ws_impl(session_id, state)


def _pending_dispatch_intent_id(state) -> Optional[str]:
    pending = getattr(
        getattr(state, "round_loop", None),
        "pending_text_revision_dispatch",
        None,
    )
    return pending.dispatch_id if pending else None


def _cold_gate_fields(state, gate: Optional[str], context: Optional[dict] = None) -> dict:
    """The presentation identity a cold intent may consume (PLAN §6.1)."""
    if context is None and gate:
        context = gate_context(state, gate)
    context = context or {}
    return {
        "gate": str(gate) if gate else None,
        "instance_id": str(context.get("instance_id") or "") or None,
        "presentation_revision": context.get("presentation_revision"),
        "lineage_id": receipt_lineage_id(state),
    }


async def _arm_cold_answer_redrive(
    state, *, gate: Optional[str] = None, context: Optional[dict] = None,
    decision_id: Optional[str] = None, source: str = "cold_structured_answer",
):
    """Authorize the gate to re-apply one answer already committed cold.

    The intent and the answer decision share the caller's one forced save; no
    status, receipt or decision is written here beyond that same commit.
    """
    return await arm_restart_intent(
        state,
        "cold_answer_redrive",
        target_status=TaskStatus.PAUSED,
        target_node=None,
        decision_id=decision_id,
        source=source,
        **_cold_gate_fields(state, gate, context),
    )


async def _arm_cold_plan_decision(
    state,
    action,
    *,
    gate: Optional[str],
    context: Optional[dict] = None,
    decision_id: Optional[str] = None,
    source: str = "cold_plan_review",
):
    """Arm the one successor the committed cold plan decision must enter.

    The successor is computed by the same routing helper the live plan gate
    uses (PLAN §6.6).  If it cannot be computed the decision is rejected before
    this transaction is saved; nothing has been persisted at that point.
    """
    action_dict = dict(action) if isinstance(action, dict) else {"action": str(action)}
    target_node = plan_decision_successor(state, action_dict)
    if not target_node:
        raise HTTPException(409, "resume_required_for_cold_decision")
    return await arm_restart_intent(
        state,
        "cold_plan_decision",
        target_status=TaskStatus.PAUSED,
        target_node=str(target_node),
        decision_id=decision_id,
        dispatch_intent_id=_pending_dispatch_intent_id(state),
        source=source,
        **_cold_gate_fields(state, gate, context),
    )


async def _arm_cold_report(
    state, *, gate: Optional[str] = None, context: Optional[dict] = None,
    decision_id: Optional[str] = None, source: str = "finalize_from_integration",
):
    """A completed cold finalize authorizes report generation, not a gate."""
    return await arm_restart_intent(
        state,
        "cold_report",
        target_status=TaskStatus.GENERATING_REPORT,
        target_node=None,
        decision_id=decision_id,
        source=source,
        **_cold_gate_fields(state, gate, context),
    )





def _user_decision_id(state, gate: str, context: dict, action: dict | None = None) -> str | None:
    if action is not None and action.get("action") == "supplementary":
        # A supplementary request is nonterminal, so no decision id exists
        # before apply_gate_action records the decision together with the
        # request/charge.  Returning None avoids fabricating one; callers that
        # already hold a durable id pass it separately.
        return None
    if gate in {"plan_review", "plan_revision"}:
        return gate_decision_id(state, gate, "terminal")
    if gate == "annotation":
        return gate_decision_id(state, gate, "user")
    if gate in ("direction", "integration"):
        from backend.services.interaction_record_capture import (
            get_or_open_direction_record,
        )

        if gate == "integration":
            rec = get_or_open_direction_record(
                state,
                round_number=int(context.get("round_number", state.current_round)),
                phase="integration",
                integration_cycle=state.integration_cycle,
            )
        else:
            rec = get_or_open_direction_record(
                state,
                round_number=int(context.get("round_number", state.current_round)),
                phase="exploration",
            )
        return rec.decision_id or uuid.uuid4().hex
    return gate_decision_id(state, gate, "terminal")


def _signal_gate_answer(session_id: str, state, gate: str, action: dict, workflow, row):
    if workflow is None:
        return
    if (
        action.get("action") == "supplementary"
        and gate in ("annotation", "direction", "round_acceptance")
    ):
        target = (
            "round" if gate == "round_acceptance"
            else "direction" if gate == "direction" else "annotation"
        )
        summary = row.result_summary or {}
        request_id = summary.get("supplementary_request_id")
        if request_id:
            workflow.signal_supplementary_analysis(
                request_id, target, request_id=request_id,
            )
        return
    if gate in {"plan_review", "plan_revision"}:
        if pending_answer_for_escalation(state, gate, row.id):
            event = getattr(workflow, "_plan_review_event", None)
            if isinstance(event, asyncio.Event):
                event.set()
                return
        workflow.signal_plan_review(
            str(action.get("action") or "skip"),
            str(action.get("user_input") or ""),
        )
    elif gate == "annotation":
        workflow.signal_annotation_confirmed()
    else:
        workflow.signal_continue()


def _current_plan_gate(state) -> str:
    revision = gate_context(state, "plan_revision")
    current_plan = getattr(state, "current_plan", None)
    if (
        revision
        and not revision.get("terminal_recorded")
        and not revision.get("presentation_resolved")
        and state.status == TaskStatus.WAITING_PLAN_REVIEW
        and (
            not revision.get("plan_id")
            or current_plan is None
            or str(revision.get("plan_id")) == str(getattr(current_plan, "id", ""))
        )
    ):
        return "plan_revision"
    return "plan_review"


def _nonlegacy_open_row(state, gate: str):
    context = gate_context(state, gate)
    if not context:
        return None
    if effective_gate_mode(state, gate) == "legacy":
        return None
    return escalation_for_gate(
        state, gate, context.get("instance_id"),
    )


def _supplementary_request_map(state) -> Dict[str, Any]:
    sandbox_state = dict(getattr(state, "sandbox_state", None) or {})
    request_map = sandbox_state.get("supplementary_requests_v1")
    return dict(request_map) if isinstance(request_map, dict) else {}


_TERMINAL_SUPPLEMENTARY_STATUSES = frozenset({
    "completed", "failed", "cancelled", "withdrawn", "applied",
    "consumed", "done",
})

_SUPPLEMENTARY_TARGET_GATE = {
    "annotation": "annotation",
    "direction": "direction",
    "round": "round_acceptance",
}


def _retired_supplementary_owner(state, gate: str, context: Optional[dict]) -> str:
    """The one nonterminal supplementary request that owns this gate.

    A supplementary request retires the presentation that asked for it but
    keeps execution authority.  A read-only prepare must return that owner
    instead of publishing yet another presentation (T5 §8.1.3).
    """
    request_map = _supplementary_request_map(state)
    if not request_map or not gate:
        return ""
    instance = str((context or {}).get("instance_id") or "")
    lineage = str(getattr(state, "restore_branch_id", None) or "main")
    matches: list[str] = []
    for request_id, record in request_map.items():
        if not isinstance(record, dict):
            continue
        if _SUPPLEMENTARY_TARGET_GATE.get(
            str(record.get("target") or ""), "",
        ) != str(gate):
            continue
        if instance and str(record.get("gate_instance_id") or "") != instance:
            continue
        if str(record.get("client_lineage_id") or "main") != lineage:
            continue
        status = str(record.get("status") or "").lower()
        if status in _TERMINAL_SUPPLEMENTARY_STATUSES:
            continue
        matches.append(str(request_id))
    return matches[0] if len(matches) == 1 else ""


def _supplementary_request_digest(state, body, request_text: str) -> str:
    """Bind one click to its session lineage, gate display and exact payload."""
    from backend.services.lineage_visibility import current_lineage_id

    payload = {
        "session_id": str(getattr(state, "id", "") or ""),
        "lineage_id": current_lineage_id(state),
        "target": str(body.target or ""),
        "request_text": str(request_text),
        "gate_instance_id": str(getattr(body, "gate_instance_id", "") or ""),
        "presentation_revision": getattr(body, "presentation_revision", None),
        "hard_wait_confirmed": bool(
            getattr(body, "hard_wait_confirmed", False)
        ),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _supplementary_replay(state, body) -> Optional[APIResponse]:
    """Return the durable result of the one click that already admitted work.

    Checked before any status guard: a connection can lose the response after
    the request was durably admitted and the session has already moved on.
    """
    client_request_id = str(
        getattr(body, "client_request_id", "") or ""
    ).strip()
    if not client_request_id:
        return None
    request_text = str(body.request_text or "")[:2000]
    digest = _supplementary_request_digest(state, body, request_text)
    for record in _supplementary_request_map(state).values():
        if not isinstance(record, dict):
            continue
        if str(record.get("client_request_id") or "") != client_request_id:
            continue
        if str(record.get("client_request_digest") or "") != digest:
            raise HTTPException(409, {
                "code": "client_request_conflict",
                "message": (
                    "This client_request_id was already used for a different "
                    "supplementary request."
                ),
                "client_request_id": client_request_id,
            })
        result = record.get("client_result")
        if not isinstance(result, dict):
            result = {
                "request_id": str(
                    record.get("request_id") or ""
                ),
                "target": str(record.get("target") or body.target),
                "status": str(record.get("status") or "queued"),
            }
        return APIResponse(
            success=True,
            message="Supplementary analysis started",
            data=dict(result),
        )
    return None


def _notify_applied_native_click(workflow, state, gate: str) -> None:
    from backend.workflow.gate_protocol import native_click_committed_event

    event = native_click_committed_event(workflow, state, gate)
    if event is not None:
        event.set()
    if gate == "annotation":
        workflow.signal_annotation_confirmed()
    else:
        workflow.signal_continue()


def _route_click_digest(payload: Dict[str, Any]) -> str:
    return route_receipt_digest(payload)


def _route_click_replay(
    state, gate: str, body, digest: str,
) -> Optional[APIResponse]:
    """Replay one click that already applied, before any gate/status check.

    A connection can lose the response after the decision reached disk while
    the session has moved on (GENERATING_REPORT, PAUSED, another round).  The
    retry is the same click, so it must return the original result rather than
    re-apply the decision, start a second report or answer a later display.
    """
    lookup = lookup_route_receipt(
        state,
        gate,
        client_request_id=getattr(body, "client_request_id", None),
        digest=digest,
        instance_id=getattr(body, "gate_instance_id", None),
        presentation_revision=getattr(body, "presentation_revision", None),
    )
    if lookup.action == RECEIPT_REPLAY:
        receipt = lookup.receipt or {}
        return APIResponse(
            success=True,
            message=str(receipt.get("message") or "Decision already applied"),
            data=dict(receipt.get("result") or {}),
        )
    if lookup.action == RECEIPT_CONFLICT:
        raise HTTPException(409, lookup.code)
    return None


def _record_route_click(
    state,
    gate: str,
    body,
    digest: str,
    *,
    decision_id: Optional[str],
    message: str,
    actor: str = "user",
    action_kind: Optional[str] = None,
    result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Append this click's receipt inside the caller's one forced save."""
    context = gate_context(state, gate)
    instance_id = getattr(body, "gate_instance_id", None) or context.get(
        "instance_id",
    )
    revision = getattr(body, "presentation_revision", None)
    if revision is None:
        revision = context.get("presentation_revision")
    return record_route_receipt(
        state,
        gate,
        digest=digest,
        client_request_id=getattr(body, "client_request_id", None),
        instance_id=instance_id,
        presentation_revision=revision,
        decision_id=decision_id,
        actor=actor,
        hard_wait_confirmed=getattr(body, "hard_wait_confirmed", False),
        action_kind=action_kind,
        message=message, result=result,
    )


def _answered_gate_row(state, gate: str, instance_id):
    """The settled row this display answered, kept for an exact replay.

    Once a nonlegacy row is answered it is no longer the gate's *open* row, so
    looking only for an open row turns a retried click into "no open
    escalation".  The row still owns the durable answer: the shared answer
    path replays it when the digest matches and refuses a different answer.
    """
    target = str(instance_id or "")
    if not target:
        return None
    for row in reversed(getattr(state, "escalations", None) or []):
        if str(getattr(row, "gate", "") or "") != str(gate):
            continue
        if str(getattr(row, "gate_instance_id", "") or "") != target:
            continue
        if str(getattr(row, "status", "") or "") in (
            "answered", "timed_out",
        ):
            return row
    return None


def _plan_presentation_error(state, gate: str, body, *, live: bool = True) -> str:
    """Why this answer cannot address the presentation on screen, if any."""
    origin = getattr(body, "origin", None)
    if origin not in ("user", "client_countdown"):
        return "missing_presentation_origin"
    context = gate_context(state, gate)
    if not context:
        return "missing_presentation"
    if context.get("presentation_revision") is None:
        # Live nonlegacy presentations are identified by the escalation row.
        row = _nonlegacy_open_row(state, gate)
        if row is None:
            return "missing_presentation"
        if (
            not getattr(body, "gate_instance_id", None)
            or row.gate_instance_id != body.gate_instance_id
        ):
            return "stale_gate_instance"
    else:
        error = gate_presentation_error(
            state,
            gate,
            instance_id=getattr(body, "gate_instance_id", None),
            presentation_revision=getattr(body, "presentation_revision", None),
            plan_id=getattr(body, "plan_id", None),
        )
        if error:
            return error
    hard_wait = bool(
        context.get("hard_wait") or context.get("requires_explicit_user")
    )
    if origin == "client_countdown":
        if hard_wait:
            return "countdown_not_allowed_for_hard_wait"
        if getattr(body, "action", None) != "skip" or (
            str(getattr(body, "user_input", "") or "").strip()
        ):
            return "countdown_only_allows_skip"
        deadline = gate_presentation_deadline(state, gate)
        if deadline is None:
            return "countdown_not_in_progress"
        if datetime.now(timezone.utc) < deadline - timedelta(
            seconds=CLOCK_SKEW_TOLERANCE_SECONDS
        ):
            return "countdown_before_deadline"
    if hard_wait:
        error = _plan_hard_wait_error(
            getattr(body, "action", None),
            hard_wait_confirmed=getattr(body, "hard_wait_confirmed", False),
        )
        if error:
            return error
    if (
        not live
        and context.get("presentation_revision") is not None
        and not context.get("presentation_prepared")
    ):
        return "presentation_not_prepared"
    return ""


_NATIVE_GATE_KINDS = frozenset(
    {"annotation", "direction", "integration", "round_acceptance"}
)
_PLAN_GATE_KINDS = frozenset({"plan_review", "plan_revision"})


def _plan_hard_wait_error(action, *, hard_wait_confirmed) -> str:
    """Why a hard plan answer still needs the user's explicit confirmation.

    Only an approval carries the trigger acknowledgement.  Asking for a
    modification is not an approval, so it stays available while the hard-wait
    box is unchecked (R5 §8.2); a skip is never allowed at a hard wait.
    """
    kind = action.get("action") if isinstance(action, dict) else action
    if kind == "skip":
        return "hard_wait_skip_not_allowed"
    if kind == "modify":
        return ""
    if not hard_wait_confirmed:
        return "hard_wait_confirmation_required"
    return ""


def _plan_gate_hard_wait(state, row) -> bool:
    """Whether this plan escalation is a hard, explicit-approval gate."""
    gate = str(getattr(row, "gate", "") or "")
    if gate not in _PLAN_GATE_KINDS:
        return False
    context = gate_context(state, gate) or {}
    return bool(
        context.get("hard_wait")
        or context.get("requires_explicit_user")
        or getattr(row, "category", "") in ("hard", "authority")
        or getattr(row, "hard_trigger", None)
    )


def _native_gate_answer_error(
    state,
    row,
    *,
    option_index=None,
    action=None,
    origin=None,
    expected_gate_instance_id=None,
    presentation_revision=None,
    hard_wait_confirmed=False,
) -> str:
    """Why a native four-gate escalation answer cannot be applied, if any.

    Nonlegacy four-gate questions are published through their escalation row
    rather than a plan-style presentation, so the row carries the identity and
    the server timer for this display.  Every answer must name who is
    answering and which displayed instance it addresses.  A browser countdown
    may only reproduce the gate's own default timeout action, only after the
    frozen deadline, and it is recorded as the timer rather than a human
    confirmation; a hard wait additionally requires an explicit user
    acknowledgement.
    """
    gate = row.gate
    if gate not in _NATIVE_GATE_KINDS:
        return ""
    if origin not in ("user", "client_countdown"):
        return "missing_presentation_origin"
    context = gate_context(state, gate) or {}
    instance_id = str(row.gate_instance_id or context.get("instance_id") or "")
    if (
        not expected_gate_instance_id
        or str(expected_gate_instance_id) != instance_id
    ):
        return "stale_gate_instance"
    current_revision = context.get("presentation_revision")
    if current_revision is not None and (
        presentation_revision is None
        or int(presentation_revision) != int(current_revision)
    ):
        # The row was answered against an outdated display of the gate.
        return "stale_presentation"
    if not isinstance(action, dict) and option_index is not None:
        options = getattr(row.question, "options", None) or []
        if 0 <= int(option_index) < len(options):
            action = dict(options[int(option_index)].action or {})
    hard = bool(
        row.category in ("hard", "authority")
        or row.hard_trigger
        or context.get("hard_wait")
        or context.get("requires_explicit_user")
    )
    if origin == "client_countdown":
        if hard:
            return "countdown_not_allowed_for_hard_wait"
        if not isinstance(action, dict):
            return "countdown_not_in_progress"
        recommended = recommended_timer_action(row, gate)
        if recommended is None:
            return "countdown_not_in_progress"
        normalized = timer_action_for_gate(gate, action)
        if json.dumps(normalized, sort_keys=True, default=str) != json.dumps(
            recommended, sort_keys=True, default=str
        ):
            return "countdown_only_allows_timeout_action"
        deadline = row.deadline_at
        if deadline is None:
            return "countdown_not_in_progress"
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        if utcnow() < deadline - timedelta(
            seconds=CLOCK_SKEW_TOLERANCE_SECONDS
        ):
            return "countdown_before_deadline"
        return ""
    if hard and not hard_wait_confirmed:
        return "hard_wait_confirmation_required"
    return ""


def _native_gate_identity_error(
    state, row, *, origin, expected_gate_instance_id,
    presentation_revision=None, include_plan_gates=False,
) -> str:
    """Identity-only check for free-text and subcontext answers.

    Free text and the special subcontext flows keep their own action
    semantics, but a row that belongs to a structured gate with a live
    presentation still has to prove it answers the presentation the user saw.
    Plan gates use the same contract as the native four gates (R5 §8.2), so
    free text is rejected before interpretation when its display identity is
    stale.  Rows outside those gates, or without a gate presentation, keep the
    legacy behaviour.
    """
    gate = str(getattr(row, "gate", "") or "")
    checked_gates = (
        _NATIVE_GATE_KINDS | _PLAN_GATE_KINDS
        if include_plan_gates else _NATIVE_GATE_KINDS
    )
    if gate not in checked_gates:
        return ""
    context = gate_context(state, gate)
    if not context:
        return ""
    if origin not in ("user", "client_countdown"):
        return "missing_presentation_origin"
    expected = str(expected_gate_instance_id or "")
    current = str(row.gate_instance_id or context.get("instance_id") or "")
    if not expected or expected != current:
        return "stale_gate_instance"
    current_revision = context.get("presentation_revision")
    if current_revision is not None and (
        presentation_revision is None
        or int(presentation_revision) != int(current_revision)
    ):
        return "stale_presentation"
    if origin == "client_countdown":
        # Free text and subcontext answers are never the gate's default
        # timeout action, so a browser countdown must not submit them.
        return "countdown_not_in_progress"
    return ""


def _native_gate_hard_wait_error(state, gate, *, hard_wait_confirmed) -> str:
    """Why a native-gate answer must first acknowledge a hard wait.

    The presented hard-wait protocol (``hard_wait`` /
    ``requires_explicit_user``) and the durable row's own hard category are
    both authoritative: a legacy four-gate presentation has no row, while a
    nonlegacy row may carry the hard trigger even when the protocol map was
    reset.  Skip-like timer actions never reach this check because they are
    rejected earlier as countdowns.
    """
    if gate not in _NATIVE_GATE_KINDS:
        return ""
    row = escalation_for_gate(state, gate)
    context = gate_context(state, gate) or {}
    hard = bool(
        context.get("hard_wait")
        or context.get("requires_explicit_user")
        or (
            row is not None
            and (row.category in ("hard", "authority") or row.hard_trigger)
        )
    )
    if context.get("presentation_resolved") or context.get("terminal_recorded"):
        # A resolved presentation no longer demands an acknowledgement.  The
        # durable flags survive the answer on legacy paths, so without this
        # guard the snapshot/runtime-persistence recovery call on the same
        # WAITING_INPUT status would be refused as a new hard-wait answer.
        return ""
    if hard and hard_wait_confirmed is not True:
        return "hard_wait_confirmation_required"
    return ""


def _plan_escalation_answer_error(state, row, body, *, live: bool) -> str:
    """Why a plan decision answered through the generic escalation route fails.

    Plan presentations are normally answered through ``/plan-review``, but the
    durable escalation row is also a legitimate surface (the review panel falls
    back to it whenever a row is open).  Both surfaces must enforce the same
    origin/instance/revision/hard-wait contract, otherwise the generic route
    silently bypasses a hard-wait approval.
    """
    gate = str(getattr(row, "gate", "") or "")
    if gate not in _PLAN_GATE_KINDS:
        return ""
    origin = getattr(body, "origin", None)
    if origin not in ("user", "client_countdown"):
        return "missing_presentation_origin"
    context = gate_context(state, gate)
    if not context:
        return "missing_presentation"
    instance_id = str(row.gate_instance_id or context.get("instance_id") or "")
    if (
        not getattr(body, "expected_gate_instance_id", None)
        or str(body.expected_gate_instance_id) != instance_id
    ):
        return "stale_gate_instance"
    current_revision = context.get("presentation_revision")
    if current_revision is not None and (
        getattr(body, "presentation_revision", None) is None
        or int(body.presentation_revision) != int(current_revision)
    ):
        return "stale_presentation"
    action = getattr(body, "action", None)
    if not isinstance(action, dict) and getattr(body, "option_index", None) is not None:
        options = getattr(getattr(row, "question", None), "options", None) or []
        index = int(body.option_index)
        if 0 <= index < len(options):
            action = dict(options[index].action or {})
    hard = _plan_gate_hard_wait(state, row)
    if origin == "client_countdown":
        # Only the per-gate review loop owns a plan countdown, and it records
        # the timer itself.  A browser countdown must never approve or skip a
        # plan through this route.
        return "countdown_not_allowed_for_plan_escalation"
    if hard:
        error = _plan_hard_wait_error(
            action,
            hard_wait_confirmed=getattr(body, "hard_wait_confirmed", False),
        )
        if error:
            return error
    if (
        not live
        and context.get("presentation_revision") is not None
        and not context.get("presentation_prepared")
    ):
        return "presentation_not_prepared"
    return ""


async def _send_gate_state_sync(session_id: str, state, change_type: str) -> None:
    open_row = open_escalation(state)
    async with _state_lock:
        live = workflow_consumer_is_active(workflows.get(session_id))
    await send_analysis_json(session_id, {
        "type": "state_sync",
        "agent": None,
        "content": {
            "change_type": change_type,
            "version": state.state_version,
            "status": state.status.value,
            "current_round": state.current_round,
            "analysis_phase": state.analysis_phase.value,
            "timestamp": datetime.now().isoformat(),
            # T5 §8.1: WebSocket state_sync is the second authoritative front
            # door.  A live consumer must report resume_required=false;
            # omitting ``live`` would leave a cold page waiting forever.
            "gate_protocol": state.public_gate_protocol(live=live),
            "open_escalation": (
                escalation_projection(state, open_row) if open_row else None
            ),
            "escalations": [
                escalation_projection(state, row)
                for row in (state.escalations or [])[-50:]
            ],
            "gate_decision_records": [
                record.model_dump(mode="json")
                for record in state.gate_decision_records
            ],
        },
        "timestamp": datetime.now().isoformat(),
    })


def _sanitize_gate_action(state, gate: str, action: dict) -> dict:
    clean = dict(action)
    if gate in {"plan_review", "plan_revision"} and clean.get("action") == "modify":
        clean["user_input"] = _UNSAFE_PATTERN.sub(
            "", str(clean.get("user_input") or ""),
        )
    if gate == "annotation" and clean.get("action") == "confirm":
        prepared = []
        for entry in clean.get("overrides") or []:
            if not isinstance(entry, dict):
                continue
            cluster_id = entry.get("cluster_id", "")
            item = {"cluster_id": cluster_id}
            matched = any(
                cluster.cluster_id == cluster_id
                for cluster in (
                    getattr(state.annotation_state, "cluster_annotations", None)
                    or []
                )
            ) if state.annotation_state else False
            if matched and entry.get("user_override"):
                override = str(entry["user_override"]).strip()
                item["user_override"] = _UNSAFE_PATTERN.sub("", override)[:200]
            prepared.append(item)
        clean["overrides"] = prepared
    return clean


def _normalized_interpreted_batch_action(state, row, action):
    """Ignore plain interpreter commentary on custom revision requests only."""
    control = "control_action" if "control_action" in action else "action"
    body = "requested_change" if "requested_change" in action else "requested_changes"
    if (set(action) != {control, body, "reasoning"} or action[control] != "request_changes"
            or not isinstance(action["reasoning"], str)):
        return action
    from backend.services.batch_answer_validation import BatchAnswerError, validate_batch_answer

    try:
        validate_batch_answer(action, plan_stage=row.stage or getattr(state.current_plan, "stage", ""),
                              published_options=row.question.options, custom=False,
                              trigger=row.hard_trigger or (row.result_summary or {}).get("trigger"))
    except BatchAnswerError:
        return {key: value for key, value in action.items() if key != "reasoning"}
    return action  # A published explanation is part of the selected option.


def _remember_option_receipt(state, row, body, result):
    if body is not None and body.client_request_id:
        row.option_receipt = {
            "session_id": str(state.id), "lineage_id": state.restore_branch_id or "main",
            "client_request_id": body.client_request_id,
            "request_digest": answer_digest(body.model_dump(mode="json")),
            "result": copy.deepcopy(result),
        }


def _replay_option_receipt(state, row, body):
    receipt = row.option_receipt or {}
    if (not body.client_request_id or receipt.get("client_request_id") != body.client_request_id
            or receipt.get("session_id") != str(state.id)
            or receipt.get("lineage_id") != (state.restore_branch_id or "main")):
        return None
    if receipt["request_digest"] != answer_digest(body.model_dump(mode="json")):
        raise HTTPException(409, "client_request_id_conflict")
    return APIResponse(success=True, message="Answer already received", data=receipt["result"])


async def _answer_integration_readiness_locked(
    session_id: str, state, row, *, option_index=None, action=None, answer_extra=None,
    click_body=None,
):
    _ensure_writable(state)
    if option_index is not None:
        if not (0 <= option_index < len(row.question.options)):
            raise HTTPException(422, "option_index is out of range")
        action = dict(row.question.options[option_index].action)
    if not isinstance(action, dict) or not action:
        raise HTTPException(422, "an integration-readiness answer is required")
    if action.get("action") not in {
        "retry_integration_readiness", "integrate_available", "stop_integration",
    }:
        raise HTTPException(422, "unsupported integration-readiness action")
    digest = answer_digest({"action": action, "answer_extra": answer_extra or {}})
    if row.status == "answered":
        if digest != row.answer_digest:
            raise HTTPException(409, "conflicting answer")
        return APIResponse(
            success=True, message="Answer already applied",
            data=row.result_summary or {},
        )
    if getattr(state.round_loop, "user_summary_requested", False):
        raise HTTPException(409, "the user stopped this session")
    if row.status != "open":
        raise HTTPException(409, "escalation is not open")
    context = gate_context(state, "integration")
    if (
        not context
        or context.get("instance_id") != row.gate_instance_id
        or not context.get("integration_readiness")
        or context.get("protocol_ready") is not True
    ):
        raise HTTPException(409, "integration readiness is not durably published")
    summary = dict(row.result_summary or {})
    if action.get("action") == "integrate_available":
        available = list(summary.get("available") or [])
        if not available:
            raise HTTPException(
                422, "integrate_available has no offered integration source",
            )
        captured_fingerprint = str(summary.get("input_fingerprint") or "")
        if not captured_fingerprint:
            raise HTTPException(
                409, "integrate_available has no captured input identity",
            )
        supplied = str(action.get("input_fingerprint") or "")
        if supplied and supplied != captured_fingerprint:
            raise HTTPException(409, "integration input identity changed")
    transaction = StateTransaction(state)
    row.status = "answered"
    row.answered_by = "user"
    row.answer = {**dict(action), **(answer_extra or {})}
    row.answer_digest = digest
    row.answered_at = datetime.now(timezone.utc)
    row.resolution_phase = "received"
    row.result_summary = {
        **summary,
        "escalation_id": row.id,
        "status": "answered",
        "answered_by": row.answered_by,
        "action": dict(action),
        "applied": False,
    }
    _remember_option_receipt(state, row, click_body, row.result_summary)
    async with _state_lock:
        workflow = workflows.get(session_id)
    try:
        if workflow is None:
            await _arm_cold_answer_redrive(
                state,
                gate=str(getattr(row, "gate", "") or "") or None,
                decision_id=getattr(row, "decision_id", None),
                source="cold_integration_readiness_answer",
            )
        else:
            await state.increment_version()
        await _update_session_cache(session_id, state)
        saved = await async_save_session(session_id, state, force=True)
        if saved is not True:
            raise RuntimeError("session save refused")
    except BaseException as exc:
        transaction.rollback(exc)
        await _update_session_cache(session_id, state)
        if durable_state_commit_confirmed(exc):
            # The answer is durable; wake the owner that consumes it before the
            # marked cancellation propagates.
            _signal_batch_answer(workflow, row)
            raise
        if not isinstance(exc, Exception):
            raise
        raise HTTPException(503, "Could not persist the integration-readiness answer")
    await _send_gate_state_sync(
        session_id, state, "integration_readiness_answer_received",
    )
    _signal_batch_answer(workflow, row)
    return APIResponse(
        success=True, message="Answer received; integration will consume it.",
        data=row.result_summary,
    )


def _current_mid_batch_park(state, row):
    """Validate the exact durable mid-batch owner and question material."""
    from backend.services.execution_cycles import find_dispatch
    from backend.services.lineage_visibility import (
        current_lineage_id, record_visible_for_state,
    )
    from backend.workflow.agent_nodes.mid_batch import pending_mid_batch_park

    park = pending_mid_batch_park(state)
    if (
        park is None
        or str(park.escalation_id or "") != str(row.id)
        or str(park.dispatch_id) != str(row.dispatch_id or "")
    ):
        raise HTTPException(409, "the mid-batch park is no longer current")
    if str((row.result_summary or {}).get("phase") or "") != "ready":
        raise HTTPException(409, "the mid-batch question is not durably published")
    if str(current_lineage_id(state)) != str(park.lineage_id or "main"):
        raise HTTPException(409, "the mid-batch park belongs to another lineage")
    plan = getattr(state, "current_plan", None)
    if (
        not park.checkpoint_name
        or str(park.plan_id or "") != str(getattr(plan, "id", "") or "")
        or str(park.plan_version or "") != str(getattr(plan, "id", "") or "")
        or int(park.round_number or 0) != int(state.current_round or 0)
    ):
        raise HTTPException(409, "the mid-batch park's execution owner changed")
    if int(row.question_revision or 0) != int(park.question_revision or 0):
        raise HTTPException(409, "the mid-batch question revision changed")
    question_digest = hashlib.sha256(
        row.question.model_dump_json().encode("utf-8")
    ).hexdigest()
    if int(row.question_revision or 1) == 1 and str(
        park.question_digest or ""
    ) != question_digest:
        raise HTTPException(409, "the mid-batch question content changed")
    if not str(park.question_digest or ""):
        raise HTTPException(409, "the mid-batch checkpoint question is unbound")
    dispatch = find_dispatch(state, str(park.dispatch_id or ""))
    if (
        dispatch is None
        or str(dispatch.plan_id or "") != str(park.plan_id or "")
        or int(dispatch.round_number or 0) != int(park.round_number or 0)
        or not record_visible_for_state(dispatch, state)
    ):
        raise HTTPException(409, "the mid-batch dispatch is no longer current")
    return park


async def _wake_host_answer(session_id, state, row, workflow):
    if workflow_consumer_is_active(workflow):
        _signal_batch_answer(workflow, row)
    else:
        from backend.services.restart_intent import active_restart_intent
        intent = active_restart_intent(state)
        if intent and intent.host_answer and intent.host_answer.escalation_id == row.id:
            await notify_reconnect(session_id)
            # An API-only session has no browser to reconnect.  The runner
            # rechecks the durable intent under the lifecycle barrier, releases
            # only a residual idle workflow owner, and claims the normal single
            # startup slot; a connected client still gets its reconnect signal
            # first and observes that one consumer.
            from backend.services.workflow_runner import (
                start_host_answer_consumer_if_needed,
            )

            await start_host_answer_consumer_if_needed(
                session_id,
                expected_state=state,
                escalation_id=str(row.id),
            )


async def _store_host_answer(session_id, state, row, transaction, change_type):
    from backend.services.restart_intent import arm_host_answer

    async with _state_lock:
        workflow = workflows.get(session_id)
    try:
        if workflow_consumer_is_active(workflow):
            await state.increment_version()
        else:
            await arm_host_answer(state, row)
        await _update_session_cache(session_id, state)
        if await async_save_session(session_id, state, force=True) is not True:
            raise RuntimeError("session save refused")
    except BaseException as exc:
        transaction.rollback(exc)
        await _update_session_cache(session_id, state)
        if durable_state_commit_confirmed(exc):
            await _wake_host_answer(session_id, state, row, workflow)
            raise
        if not isinstance(exc, Exception):
            raise
        raise HTTPException(503, "Could not persist the host answer") from exc
    try:
        await _send_gate_state_sync(session_id, state, change_type)
    finally:
        await _wake_host_answer(session_id, state, row, workflow)


async def _retry_host_answer(session_id, state, row):
    from backend.services.restart_intent import active_restart_intent, matching_host_answer
    intent = active_restart_intent(state)
    if (intent and intent.host_answer and intent.host_answer.escalation_id == row.id
            and matching_host_answer(state, intent)):
        async with _state_lock:
            workflow = workflows.get(session_id)
        if not workflow_consumer_is_active(workflow):
            await _wake_host_answer(session_id, state, row, workflow)


async def _answer_mid_batch_locked(
    session_id: str, state, row, *, option_index=None, action=None,
    text=None, answer_extra=None,
    click_body=None,
):
    """Persist one canonical mid-batch answer on the exact park before signal."""
    from backend.workflow.agent_nodes.mid_batch import (
        normalize_mid_batch_action,
    )

    _ensure_writable(state)
    if row.status == "answered":
        from backend.services.lineage_visibility import current_lineage_id
        park = next((item for item in state.round_loop.mid_batch_parks
                     if item.escalation_id == row.id and item.lineage_id == current_lineage_id(state)
                     and item.answer_digest == row.answer_digest), None)
        if park is None:
            raise HTTPException(409, "The saved mid-batch answer has no matching park")
    else:
        park = _current_mid_batch_park(state, row)
    if action is not None and option_index is not None:
        raise HTTPException(422, "choose one answer form")
    if option_index is not None:
        if not (0 <= option_index < len(row.question.options)):
            raise HTTPException(422, "option_index is out of range")
        action = dict(row.question.options[option_index].action)
    if action is not None:
        legal_actions = [
            dict(option.action) for option in row.question.options
        ]
        if action not in legal_actions:
            raise HTTPException(
                422, "the answer is not one of the current published options",
            )
    if action is None and not str(text or "").strip():
        raise HTTPException(422, "an answer is required")
    try:
        action = normalize_mid_batch_action(
            action if action is not None
            else {"action": "continue", "guidance": str(text or "")}
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    digest = answer_digest({
        "action": action,
        "text": str(text or ""),
        "answer_extra": answer_extra or {},
    })
    if park.status in {"answered", "consumed"}:
        if digest != park.answer_digest:
            raise HTTPException(409, "conflicting answer")
        await _retry_host_answer(session_id, state, row)
        return APIResponse(
            success=True, message="Answer already applied",
            data=park.result_summary or {},
        )
    if row.status != "open":
        raise HTTPException(409, "the mid-batch question is not open")
    if state.status != TaskStatus.WAITING_INPUT:
        raise HTTPException(409, "session is not waiting at the mid-batch park")
    if getattr(state.round_loop, "user_summary_requested", False):
        raise HTTPException(409, "the user stopped this session")
    transaction = StateTransaction(state)
    park.status = "answered"
    park.answered_by = "user"
    park.answered_at = datetime.now(timezone.utc)
    park.answer_option_index = (
        int(option_index) if option_index is not None else None
    )
    park.answer_action = dict(action or {})
    park.answer_text = str(text or "")
    park.answer_digest = digest
    park.resolution_phase = "received"
    row.status = "answered"
    row.answered_by = "user"
    row.answered_at = park.answered_at
    row.answer = {
        **({"action": dict(action)} if action is not None else {}),
        **({"text": str(text or "")} if text else {}),
        **(answer_extra or {}),
    }
    row.answer_digest = digest
    row.resolution_phase = "received"
    row.result_summary = {
        **(row.result_summary or {}),
        "status": "answered",
        "answered_by": "user",
        "park_id": park.id,
        "answer_digest": digest,
        "answer_received": True,
        "applied": False,
    }
    _remember_option_receipt(state, row, click_body, park.result_summary or row.result_summary)
    await _store_host_answer(session_id, state, row, transaction, "mid_batch_answer_received")
    return APIResponse(
        success=True, message="Answer received; the parked executor will apply it.",
        data=park.result_summary or row.result_summary,
    )


async def _answer_integration_conclusion_readiness_locked(
    session_id: str, state, row, *, option_index=None, action=None,
    answer_extra=None,
    click_body=None,
):
    if row.status == "open":
        await _validate_free_text_target(state, row)
    else:
        _ensure_writable(state)
    if option_index is not None:
        if not (0 <= option_index < len(row.question.options)):
            raise HTTPException(422, "option_index is out of range")
        action = dict(row.question.options[option_index].action)
    if (
        not isinstance(action, dict)
        or action.get("action") not in {
            "finalize_with_limitations", "stop_integration",
        }
    ):
        raise HTTPException(422, "unsupported integration conclusion action")
    digest = answer_digest({
        "action": action, "answer_extra": answer_extra or {},
    })
    if row.status == "answered":
        if digest != row.answer_digest:
            raise HTTPException(409, "conflicting answer")
        await _retry_host_answer(session_id, state, row)
        return APIResponse(
            success=True, message="Answer already applied",
            data=row.result_summary or {},
        )
    if row.status != "open":
        raise HTTPException(409, "the integration readiness question is not open")
    if state.status != TaskStatus.WAITING_INPUT:
        raise HTTPException(409, "session is not waiting at the integration readiness gate")
    if getattr(state.round_loop, "user_summary_requested", False):
        raise HTTPException(409, "the user stopped this session")
    transaction = StateTransaction(state)
    row.status = "answered"
    row.answered_by = "user"
    row.answer = {**dict(action), **(answer_extra or {})}
    row.answer_digest = digest
    row.answered_at = datetime.now(timezone.utc)
    row.resolution_phase = "received"
    row.result_summary = {
        **(row.result_summary or {}),
        "status": "answered",
        "answered_by": "user",
        "action": dict(action),
        "applied": False,
    }
    _remember_option_receipt(state, row, click_body, row.result_summary)
    if action.get("action") == "finalize_with_limitations":
        from backend.services.conclusion_readiness import (
            record_user_limitation_acceptance,
        )

        record_user_limitation_acceptance(
            state,
            trigger_code="conclusion_not_ready",
            trigger_detail=str(
                (row.result_summary or {}).get("trigger_detail") or ""
            ),
            round_number=int(row.round_number or 0),
            lineage_id=str(
                (row.result_summary or {}).get("lineage_id") or "main"
            ),
        )
    await _store_host_answer(session_id, state, row, transaction, "integration_conclusion_readiness_answer_received")
    return APIResponse(
        success=True, message="Answer received; integration will consume it.",
        data=row.result_summary,
    )


async def _answer_run_budget_locked(
    session_id: str, state, row, *, option_index=None, action=None,
    answer_extra=None,
    click_body=None,
):
    """Persist one canonical run-budget answer before signaling its owner."""
    from backend.services.run_budget_gate import (
        mark_answered, validate_run_budget_action,
    )

    if row.status == "open":
        await _validate_free_text_target(state, row)
    else:
        _ensure_writable(state)
    if option_index is not None:
        if not (0 <= option_index < len(row.question.options)):
            raise HTTPException(422, "option_index is out of range")
        action = dict(row.question.options[option_index].action)
    try:
        validated = validate_run_budget_action(state, row, action)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    digest = answer_digest({
        "action": validated,
        "answer_extra": answer_extra or {},
    })
    if row.status == "answered":
        if digest != row.answer_digest:
            raise HTTPException(409, "conflicting answer")
        await _retry_host_answer(session_id, state, row)
        return APIResponse(
            success=True, message="Answer already applied",
            data=row.result_summary or {},
        )
    if row.status == "queued":
        raise HTTPException(409, "the run-budget question is not yet open")
    if row.status != "open":
        raise HTTPException(409, "run-budget question is not open")
    if state.status != TaskStatus.WAITING_INPUT:
        raise HTTPException(409, "session is not waiting at the run-budget gate")
    if getattr(state.round_loop, "user_summary_requested", False):
        raise HTTPException(409, "the user stopped this session")
    transaction = StateTransaction(state)
    mark_answered(row, validated)
    row.answer_digest = digest
    row.answer = {**validated, **(answer_extra or {})}
    row.result_summary = {
        **(row.result_summary or {}),
        "status": "answered",
        "action": dict(validated),
        "remaining_limitations": list(
            validated.get("remaining_limitations") or []
        )[:20],
        "answered_by": "user",
        "applied": False,
    }
    _remember_option_receipt(state, row, click_body, row.result_summary)
    await _store_host_answer(session_id, state, row, transaction, "run_budget_answer_received")
    return APIResponse(
        success=True, message="Answer received; budget will consume it.",
        data=row.result_summary,
    )


def _signal_batch_answer(workflow, row):
    signal = getattr(workflow, "signal_batch_review_answer", None)
    if callable(signal):
        signal(str(row.id))


def _check_reopened_question(row, body):
    if (row.result_summary or {}).get("previous_host_answer") and body.expected_question_revision is None:
        raise HTTPException(409, "The recovered question requires its current revision")
    if row.context != "batch_review":
        return
    invalidated = (row.result_summary or {}).get("invalidated_answers") or {}
    if invalidated and (
        body.expected_question_revision is None
        or str(body.expected_question_revision) in invalidated
        or (body.client_request_id and any(
            receipt.get("request_id") == body.client_request_id for receipt in invalidated.values()
        ))
    ):
        raise HTTPException(409, "batch_answer_invalidated_reanswer")


async def _answer_batch_review_locked(
    session_id: str,
    state,
    row,
    *,
    option_index=None,
    action=None,
    text=None,
    answer_extra=None,
    client_request_id=None,
    click_body=None,
):
    """Store a batch-review answer for the parked co-PI owner to consume."""
    _ensure_writable(state)
    if option_index is not None and (action is not None or text is not None):
        raise HTTPException(422, "choose one answer form")
    if action is not None and text is not None:
        raise HTTPException(422, "choose one answer form")
    if option_index is not None:
        if not (0 <= option_index < len(row.question.options)):
            raise HTTPException(422, "option_index is out of range")
        action = dict(row.question.options[option_index].action)
    from backend.services.batch_answer_validation import BatchAnswerError, validate_batch_answer
    try:
        action = validate_batch_answer(
            action, plan_stage=row.stage or getattr(state.current_plan, "stage", ""),
            published_options=row.question.options, trigger=row.hard_trigger or (row.result_summary or {}).get("trigger"),
            actor="interpreted" if answer_extra and not answer_extra.get("confirmed_proposal_token") else "user",
        )
    except BatchAnswerError as exc:
        raise HTTPException(422, str(exc)) from exc
    # Hash the canonical decision, not the spelling of legacy aliases.
    digest = answer_digest({
        "action": action,
        "answer_extra": answer_extra or {},
    })
    if row.status == "answered":
        if digest != row.answer_digest:
            raise HTTPException(409, "conflicting answer")
        return APIResponse(
            success=True, message="Answer already applied",
            data=row.result_summary or {},
        )
    if getattr(state.round_loop, "user_summary_requested", False):
        raise HTTPException(409, "the user stopped this session")
    if row.status != "open":
        # A timer (or a competing answer) already resolved this exact row.
        # Re-read under the receipt lock must never turn a timed-out question
        # into a user answer, or vice versa.
        raise HTTPException(409, "the batch-review question is no longer open")
    if state.status != TaskStatus.WAITING_INPUT:
        raise HTTPException(409, "session is not waiting at the batch review")
    pending = getattr(state.round_loop, "pending_execution_review", None)
    if pending is None or (
        str(row.dispatch_id or "") != str(pending.dispatch_id or "")
        or str(row.review_id or "") != str(pending.review_id or "")
    ):
        raise HTTPException(409, "batch review is no longer current")
    context_key = batch_review_context_key(
        str(row.dispatch_id or ""), str(row.review_id or ""),
    )
    context = (state.pending_gate_context or {}).get(context_key)
    if not isinstance(context, dict) or context.get("ready") is not True:
        raise HTTPException(409, "batch-review question is not durably published")
    transaction = StateTransaction(state)
    if row.answered_by is None:
        row.answered_by = "user"
    row.status = "answered"
    row.answer = {**dict(action), **(answer_extra or {})}
    row.answer_digest = digest
    row.answered_at = datetime.now(timezone.utc)
    row.resolution_phase = "received"
    row.result_summary = {
        **dict(row.result_summary or {}),
        "escalation_id": row.id,
        "status": "answered",
        "client_request_id": client_request_id,
        "gate": None,
        "context": "batch_review",
        "dispatch_id": row.dispatch_id,
        "review_id": row.review_id,
        "actor": row.answered_by,
        "action": dict(action),
        "applied": False,
    }
    _remember_option_receipt(state, row, click_body, row.result_summary)
    async with _state_lock:
        workflow = workflows.get(session_id)
    try:
        if workflow is None:
            await _arm_cold_answer_redrive(
                state,
                gate=str(getattr(row, "gate", "") or "") or None,
                decision_id=getattr(row, "decision_id", None),
                source="cold_batch_review_answer",
            )
        else:
            await state.increment_version()
        await _update_session_cache(session_id, state)
        saved = await async_save_session(session_id, state, force=True)
        if saved is not True:
            raise RuntimeError("session save refused")
    except BaseException as exc:
        transaction.rollback(exc)
        await _update_session_cache(session_id, state)
        if durable_state_commit_confirmed(exc):
            # The answer is durable; wake the owner that consumes it before the
            # marked cancellation propagates.
            _signal_batch_answer(workflow, row)
            raise
        if not isinstance(exc, Exception):
            raise
        raise HTTPException(503, "Could not persist the batch-review answer")
    await _send_gate_state_sync(session_id, state, "batch_review_answer_received")
    _signal_batch_answer(workflow, row)
    return APIResponse(
        success=True, message="Answer received; PI review will consume it.",
        data=row.result_summary,
    )


async def _free_text_receipt_replay(
    state, row, body, *, text_digest: str, session_id: str,
):
    """Find the receipt of this exact free-text click, before any guard.

    A free-text click is identified by its ``client_request_id`` plus the digest
    of the text the user typed: the retry re-sends the text, while the action
    the co-PI interpreted it into is the server's own record.  The lookup runs
    before the row/question-revision guards so a lost response still replays
    after a successor presentation was published (T5 §8.2.2), and it is never a
    wildcard: the same id with different text is a conflict, while a receipt
    written by another click is ignored.
    """
    client_request_id = str(
        getattr(body, "client_request_id", None) or ""
    )
    gate = str(getattr(row, "gate", "") or "")
    if not client_request_id or not gate:
        return None
    pending = pending_gate_answer(state, gate)
    receipts = [pending, *reversed(answer_receipts(state, gate))]
    for receipt in receipts:
        if not isinstance(receipt, dict) or not receipt_scope_matches(state, gate, receipt):
            continue
        if str(receipt.get("client_request_id") or "") != client_request_id:
            continue
        extra = receipt.get("extra") or {}
        recorded = receipt.get("free_text_digest") or extra.get("free_text_digest")
        if not recorded and gate in _PLAN_GATE_KINDS:
            # Older compact plan receipts can still prove this text and its
            # approval flags through the original row and its action digest.
            async with _state_lock:
                live = workflow_consumer_is_active(workflows.get(session_id))
            return _plan_row_replay(state, row, body, live=live, text_digest=text_digest)
        recorded_row = receipt.get("escalation_id") or extra.get("escalation_id")
        revision = receipt.get("question_revision", extra.get("question_revision"))
        if (
            recorded != text_digest
            or (recorded_row and recorded_row != row.id)
            or (body.expected_gate_instance_id and receipt.get("instance_id") != body.expected_gate_instance_id)
            or (body.presentation_revision is not None and receipt.get("presentation_revision") != body.presentation_revision)
            or (revision is not None and body.expected_question_revision is not None
                and revision != body.expected_question_revision)
            or bool(receipt.get("hard_wait_confirmed", extra.get("hard_wait_confirmed"))) != bool(body.hard_wait_confirmed)
            or (receipt.get("origin") or extra.get("origin") or "user") != (body.origin or "user")
        ):
            raise HTTPException(409, "client_request_id_conflict")
        state_name = str(receipt.get("state") or "")
        if state_name not in (ANSWER_APPLIED, ANSWER_RECEIVED):
            continue
        async with _state_lock:
            live = workflow_consumer_is_active(workflows.get(session_id))
        data = _receipt_response_data(state, gate, receipt, live=live)
        if receipt.get("result") is not None:
            data["result"] = receipt["result"]
        return APIResponse(
            success=True,
            message=(
                "Answer already received"
                if state_name == ANSWER_RECEIVED
                else "Answer already applied"
            ),
            data=data,
        )
    return None


async def _answer_escalation_locked(
    session_id: str,
    state,
    row,
    *,
    option_index=None,
    action=None,
    text=None,
    answer_extra=None,
    pending_input_fields=None,
    clear_queue=False,
    human_history_entry: dict | None = None,
    human_notification: dict | None = None,
    origin: str | None = None,
    hard_wait_confirmed: bool = False,
    client_request_id: str | None = None,
    native_click=None,
):
    _ensure_writable(state)
    if row.publication_pending:
        raise HTTPException(409, "decision is not durably published")
    if option_index is not None and (action is not None or text is not None):
        raise HTTPException(422, "choose one answer form")
    if action is not None and text is not None:
        raise HTTPException(422, "choose one answer form")
    if option_index is not None:
        if not (0 <= option_index < len(row.question.options)):
            raise HTTPException(422, "option_index is out of range")
        action = dict(row.question.options[option_index].action)
    if action is None and text is None:
        raise HTTPException(422, "an answer is required")
    if action is not None:
        action = _sanitize_gate_action(state, row.gate, action)
        if origin == "client_countdown" and row.gate in _NATIVE_GATE_KINDS:
            # The countdown reproduces the gate's default timeout action even
            # when the displayed options spell it differently (annotation).
            action = timer_action_for_gate(row.gate, action)
        workflow = None
        async with _state_lock:
            workflow = workflows.get(session_id)
        transaction = StateTransaction(state)
        saved = False
        try:
            intent_digest = (
                answer_digest({
                    "action": action,
                    "pending_input_fields": pending_input_fields or {},
                    "clear_queue": bool(clear_queue),
                    "human_target_agent": (
                        (human_history_entry or {}).get("target_agent")
                        if human_history_entry is not None else None
                    ),
                })
                if pending_input_fields is not None or clear_queue
                else None
            )
            already_answered = row.status == "answered"
            trigger_code = str(
                (row.result_summary or {}).get("trigger_code") or ""
            )
            trigger_detail = str(
                (row.result_summary or {}).get("trigger_detail") or ""
            )
            retained_review_id = str(
                (row.result_summary or {}).get("independent_review_id") or ""
            )
            retained_review_verdict = str(
                (row.result_summary or {}).get("reviewer_verdict") or ""
            )
            summary = await _apply_structured_answer(
                session_id, state, row, action,
                coordinator={"workflow": workflow},
                digest_override=intent_digest,
                free_text_digest=(answer_extra or {}).get("last_free_text_digest"),
                client_request_id=client_request_id,
                origin=origin,
                hard_wait_confirmed=hard_wait_confirmed,
            )
            # An escalation-backed plan answer lives on its row and on the
            # generic receipt at the same time.  The receipt is the durable
            # "received" view this response and the protocol report, while the
            # row remains the audit/consumption view.
            received_receipt = (
                pending_answer_for_escalation(state, row.gate, row.id)
                if str(getattr(row, "gate", "") or "") in _PLAN_GATE_KINDS
                else None
            )
            if not already_answered and retained_review_id:
                from backend.services.independent_review import (
                    attach_review_audit_to_gate_record,
                )

                decision_record = next(
                    (
                        item for item in (state.gate_decision_records or [])
                        if str(item.id) == str(summary.get("decision_id") or "")
                    ),
                    None,
                )
                retained = attach_review_audit_to_gate_record(
                    state, decision_record, retained_review_id,
                    retained_review_verdict,
                )
                if retained is not None:
                    summary = {
                        **summary,
                        "independent_review_id": retained.id,
                        "reviewer_verdict": retained.reviewer_verdict,
                        "record": (
                            decision_record.model_dump(mode="json")
                            if decision_record is not None else summary.get("record")
                        ),
                    }
                    row.result_summary = {
                        **(row.result_summary or {}),
                        **summary,
                    }
            if (
                not already_answered
                and str(action.get("action") or "") in {"continue", "finalize"}
                and trigger_code
            ):
                from backend.services.conclusion_readiness import (
                    record_user_limitation_acceptance,
                )
                from backend.services.lineage_visibility import (
                    current_lineage_id,
                )

                record_user_limitation_acceptance(
                    state,
                    trigger_code=trigger_code,
                    trigger_detail=trigger_detail,
                    round_number=int(row.round_number or 0),
                    lineage_id=current_lineage_id(state),
                    decision_id=str(summary.get("decision_id") or ""),
                )
            if already_answered:
                if received_receipt is not None:
                    # A retried click replays the durable "received" result;
                    # the gate's consumer still owns application.
                    await _send_gate_state_sync(
                        session_id, state, "plan_review_received",
                    )
                    return APIResponse(
                        success=True,
                        message="Answer already received",
                        data=_receipt_response_data(
                            state, row.gate, received_receipt,
                            live=workflow is not None,
                        ),
                    )
                await _send_gate_state_sync(
                    session_id, state, "gate_answer_idempotent",
                )
                return APIResponse(success=True, message="Answer already applied", data=summary)
            if pending_input_fields:
                for key, value in pending_input_fields.items():
                    setattr(state, key, value)
            if clear_queue and state.directions_queue:
                state.directions_queue = []
                state.max_rounds = state.current_round + 1
            if human_history_entry is not None:
                state.human_messages.append(dict(human_history_entry))
            if answer_extra:
                row.answer = {**dict(row.answer or {}), **answer_extra}
                if "last_free_text_digest" in answer_extra:
                    row.last_free_text_digest = answer_extra["last_free_text_digest"]
            promoted = (promote_next_queued_escalation(state) if received_receipt is None else None)
            if promoted is not None:
                # The successor's open state, captured deadline and ready
                # projection belong to this same forced save as the answer
                # effects; nothing is pushed before the save succeeds.
                from backend.workflow.agent_nodes.text_plan_batch import (
                    prepare_promoted_question,
                )

                prepare_promoted_question(state, promoted, transaction)
            received_only = received_receipt is not None
            if received_only:
                # A received plan answer keeps the waiting presentation: the
                # gate's own consumer applies it and owns the transition that
                # follows.  Only a cold edit is waiting for a Resume instead.
                await state.increment_version()
            elif workflow is None:
                # Commit the complete cold continuation in the answer write.
                gate_name = str(getattr(row, "gate", "") or "") or None
                decision_id = (
                    getattr(row, "decision_id", None)
                    or summary.get("decision_id")
                )
                if gate_name in _PLAN_GATE_KINDS and str(
                    action.get("action") or ""
                ) in {"approve", "skip"}:
                    await _arm_cold_plan_decision(
                        state,
                        action,
                        gate=gate_name,
                        context=gate_context(state, gate_name),
                        decision_id=decision_id,
                        source="cold_plan_escalation_answer",
                    )
                elif (
                    gate_name == "integration"
                    and action.get("action") == "finalize"
                ):
                    await _arm_cold_report(
                        state,
                        gate=gate_name,
                        context=gate_context(state, gate_name),
                        decision_id=decision_id,
                        source="cold_integration_finalize",
                    )
                else:
                    await _arm_cold_answer_redrive(
                        state,
                        gate=gate_name,
                        context=(
                            gate_context(state, gate_name)
                            if gate_name else None
                        ),
                        decision_id=decision_id,
                        source="cold_structured_answer",
                    )
            else:
                await mark_gate_action_received(state)
            if native_click is not None and client_request_id:
                body, click_digest = native_click
                summary = _record_route_click(
                    state, row.gate, body, click_digest,
                    decision_id=summary.get("decision_id"), actor=row.answered_by or "user",
                    message="Answer applied", result=summary,
                )
            await _update_session_cache(session_id, state)
            try:
                saved = await async_save_session(session_id, state, force=True)
                if saved is not True:
                    raise RuntimeError("session save refused")
            except BaseException as exc:
                if durable_state_commit_confirmed(exc):
                    # The answer is durable.  Tell the outer boundary not to
                    # roll the memory copy back and wake the consumer the
                    # success path would wake, then propagate the cancellation.
                    saved = True
                    if workflow is not None:
                        _signal_gate_answer(
                            session_id, state, row.gate, action, workflow, row,
                        )
                    raise
                if not isinstance(exc, Exception):
                    raise
                raise HTTPException(503, "Could not persist the gate answer")
            # The answer is now durable.  ``async_save_session`` acknowledges a
            # forced write by returning ``True``; clearing the pre-save
            # ``saved = False`` sentinel keeps any later await that raises from
            # rolling back the in-memory state (and overwriting the cache with
            # the old snapshot) even though the answer is already on disk.
            saved = True
            await _send_gate_state_sync(
                session_id, state,
                "plan_review_received" if received_only
                else "gate_answer_applied",
            )
            if human_notification is not None:
                await send_analysis_json(session_id, {
                    "type": "human_input_received",
                    "content": {
                        "message": human_notification.get("message", ""),
                        "uploaded_files": human_notification.get(
                            "uploaded_files", [],
                        ),
                    },
                    "target_agent": human_notification.get(
                        "target_agent", "pi",
                    ),
                    "timestamp": human_notification.get(
                        "timestamp", datetime.now().isoformat(),
                    ),
                })
            if workflow is not None:
                _signal_gate_answer(
                    session_id, state, row.gate, action, workflow, row,
                )
            else:
                await notify_reconnect(session_id)
            if received_only:
                return APIResponse(
                    success=True,
                    message=(
                        "Answer received; the plan gate will apply it."
                        if workflow is not None
                        else "Answer received; resume the session to apply it."
                    ),
                    data=_receipt_response_data(
                        state, row.gate, received_receipt,
                        live=workflow is not None,
                    ),
                )
            return APIResponse(success=True, message="Answer applied", data=summary)
        except BaseException as exc:
            if not saved:
                transaction.rollback(exc)
                await _update_session_cache(session_id, state)
            raise
    raise HTTPException(422, "free-text answers are handled separately")


async def _cold_pi_agent(state, session_id: str, user_id: str):
    from backend.agents.pi_agent import PIAgent
    from backend.config import SystemConfig
    from backend.utils.agent_llm import get_agent_llm_client
    from backend.utils.config_resolver import resolve_config_for_user
    from backend.utils.settings_provider import AgentSettingsProvider

    config = await resolve_config_for_user(user_id) or SystemConfig()
    client = get_agent_llm_client(state, config, "pi", session_id)
    provider = None
    try:
        provider = AgentSettingsProvider(
            state, config, global_client=client, session_id=session_id,
        )
        agent = PIAgent(settings_provider=provider)
        agent.set_session(session_id)
    except BaseException:
        try:
            if provider is not None:
                await provider.cleanup()
        finally:
            await client.close()
        raise
    return agent, client


def _find_escalation(state, escalation_id: str):
    for row in state.escalations:
        if row.id == escalation_id:
            if row.publication_pending:
                raise HTTPException(409, "decision is not durably published")
            return row
    raise HTTPException(404, "escalation not found")


async def _validate_free_text_target(state, row) -> None:
    _ensure_writable(state)
    if row.status != "open":
        raise HTTPException(409, "escalation is not open")
    subcontext = (row.result_summary or {}).get("subcontext")
    if subcontext in {"run_budget", "integration_conclusion_readiness"}:
        from backend.services.escalations import host_question_ready

        if not host_question_ready(row):
            raise HTTPException(409, "the host question is not durably published")
    if subcontext == "run_budget":
        from backend.services.lineage_visibility import current_lineage_id
        from backend.services.run_budget_gate import run_budget_policy_matches, run_budget_row

        if state.status != TaskStatus.WAITING_INPUT:
            raise HTTPException(
                409, "session is not waiting at this durable question",
            )
        if run_budget_row(state) is not row or row.resolution_phase == "consumed":
            raise HTTPException(409, "the run-budget question is no longer current")
        summary = dict(row.result_summary or {})
        identity = dict(summary.get("admission_identity") or {})
        plan = getattr(state, "current_plan", None)
        if (
            str(identity.get("origin_lineage_id") or "main")
            != current_lineage_id(state)
            or (
                str(summary.get("plan_id") or "")
                and str(summary.get("plan_id") or "")
                != str(getattr(plan, "id", "") or "")
            )
            or not run_budget_policy_matches(row, state.research_mandate)
        ):
            raise HTTPException(409, "the run-budget question material changed")
        return
    if subcontext == "integration_conclusion_readiness":
        if state.status != TaskStatus.WAITING_INPUT:
            raise HTTPException(
                409, "session is not waiting at this durable question",
            )
        from backend.services.lineage_visibility import current_lineage_id

        summary = dict(row.result_summary or {})
        if (
            row.resolution_phase == "consumed"
            or int(summary.get("round_number", row.round_number) or 0)
            != int(state.current_round or 0)
            or str(summary.get("lineage_id") or "main")
            != current_lineage_id(state)
        ):
            raise HTTPException(409, "the integration conclusion question changed")
        result = next(
            (
                item for item in reversed(state.round_results or [])
                if int(getattr(item, "round_number", 0) or 0)
                == int(state.current_round or 0)
                and str(getattr(item, "phase", "") or "") == "integration"
            ),
            None,
        )
        if (
            result is None
            or str(summary.get("result_identity") or "")
            != str(getattr(result, "result_identity_key", "") or "")
        ):
            raise HTTPException(409, "the integration result changed")
        return
    if row.context == "mid_batch":
        _current_mid_batch_park(state, row)
        if state.status != TaskStatus.WAITING_INPUT:
            raise HTTPException(409, "session is not waiting at the mid-batch park")
        return
    if row.context == "batch_review":
        pending = getattr(state.round_loop, "pending_execution_review", None)
        if pending is None or (
            str(pending.dispatch_id or "") != str(row.dispatch_id or "")
            or str(pending.review_id or "") != str(row.review_id or "")
        ):
            raise HTTPException(409, "batch review is no longer current")
        context = (state.pending_gate_context or {}).get(
            batch_review_context_key(
                str(row.dispatch_id or ""), str(row.review_id or ""),
            )
        )
        if not isinstance(context, dict) or context.get("ready") is not True:
            raise HTTPException(409, "batch-review question is not durably published")
        if state.status != TaskStatus.WAITING_INPUT:
            raise HTTPException(409, "session is not waiting at the batch review")
        return
    gate = row.gate
    context = gate_context(state, gate)
    if not context or context.get("instance_id") != row.gate_instance_id:
        raise HTTPException(409, "stale decision instance")
    if state.status != _WAIT_STATUS_BY_GATE.get(gate):
        raise HTTPException(409, "session is not waiting at this gate")
    protocol = state.public_gate_protocol()
    if effective_gate_mode(state, gate) != "legacy" and not (
        protocol.get("gate") == gate
        and protocol.get("instance_id") == row.gate_instance_id
        and protocol.get("ready") is True
    ):
        raise HTTPException(409, "decision is not durably published")


async def _apply_structured_answer(
    session_id: str,
    state,
    row,
    action: dict,
    *,
    coordinator,
    text: str = "",
    digest_override: str | None = None,
    free_text_digest: str | None = None,
    origin: str | None = None,
    hard_wait_confirmed: bool = False,
    client_request_id: str | None = None,
) -> dict:
    gate = row.gate
    if gate not in _WAIT_STATUS_BY_GATE:
        raise HTTPException(400, "escalation has no supported gate")
    digest = digest_override or answer_digest(action)
    if row.status == "answered":
        if digest != row.answer_digest:
            raise HTTPException(409, "conflicting answer")
        workflow = coordinator.get("workflow")
        context_now = gate_context(state, gate)
        protocol = state.public_gate_protocol()
        still_current = (
            bool(context_now)
            and context_now.get("instance_id") == row.gate_instance_id
            and protocol.get("gate") == gate
            and protocol.get("instance_id") == row.gate_instance_id
            and state.status == _WAIT_STATUS_BY_GATE[gate]
            and not context_now.get("terminal_recorded")
            and row.resolution_phase != "consumed"
        )
        if workflow is not None and still_current:
            _signal_gate_answer(session_id, state, gate, action, workflow, row)
        return row.result_summary or {}
    if row.status != "open":
        raise HTTPException(409, "escalation is not open")
    context = gate_context(state, gate)
    if not context or context.get("instance_id") != row.gate_instance_id:
        raise HTTPException(409, "stale decision instance")
    if effective_gate_mode(state, gate) != "legacy":
        protocol = state.public_gate_protocol()
        if not (
            protocol.get("gate") == gate
            and protocol.get("instance_id") == row.gate_instance_id
            and protocol.get("ready") is True
        ):
            raise HTTPException(409, "decision is not durably published")
    status = state.status
    if status != _WAIT_STATUS_BY_GATE[gate] and not (
        status == TaskStatus.RUNNING
        and effective_gate_mode(state, gate) != "legacy"
    ):
        raise HTTPException(409, "session is not waiting at this gate")

    from backend.workflow.restore_targets import prepare_restored_semantic_action
    from backend.constants import (
        GATE_ANNOTATION_CONFIRMATION,
        GATE_DIRECTION_SELECTION,
        GATE_INTEGRATION_SELECTION,
        GATE_ROUND_WAIT,
    )

    workflow = coordinator.get("workflow")
    # A browser countdown may only reproduce the gate's default timeout
    # action; it is the server timer answering, never a human confirmation.
    # Plan gates use the same timer-owned path when the countdown fires.
    native_timer = (
        origin == "client_countdown"
        and (gate in _NATIVE_GATE_KINDS or gate in _PLAN_GATE_KINDS)
    )
    actor = "timer" if native_timer else "user"
    try:
        validate_gate_action(state, gate, action, actor=actor)
    except GateActionError as exc:
        raise HTTPException(422, str(exc)) from exc

    if action.get("action") == "supplementary" and workflow is None:
        raise HTTPException(409, "resume the session before supplementary analysis")

    if (
        action.get("action") == "let_pi_decide"
        and effective_gate_mode(state, gate) != "legacy"
    ):
        if context.get("supplementary_budget_blocked"):
            raise HTTPException(409, "supplementary_budget_blocked")
        if gate not in ("direction", "integration"):
            raise HTTPException(422, "delegation is not available at this gate")
        if not has_captured_gate_mandate(state, gate):
            raise HTTPException(
                409,
                "delegation requires the captured gate mandate",
            )
        if row.category in ("hard", "authority"):
            raise HTTPException(
                409,
                "this question requires a concrete PI answer; delegation is disabled",
            )
        if workflow is None:
            raise HTTPException(409, "resume the session before delegating")
        row.status = "answered"
        row.answered_by = "user"
        row.answer = dict(action)
        row.answer_digest = digest
        row.answered_at = datetime.now(timezone.utc)
        row.decision_id = None
        row.resolution_phase = "applied"
        context["delegated_by"] = "user"
        context["delegation_requested"] = True
        row.result_summary = {
            "escalation_id": row.id,
            "status": "answered",
            "gate": gate,
            "decision_id": None,
            "applied": False,
            "nonterminal": True,
            "delegated": True,
            "action": dict(action),
            "supplementary_request_id": None,
            "record": None,
        }
        mark_gate_protocol_ready(state, gate, ready=False)
        return row.result_summary

    if gate in _PLAN_GATE_KINDS and (
        workflow is not None or action.get("action") == "modify"
    ):
        # A plan answer is first only a durable receipt: the row and the
        # receipt are two views of the same decision, and the gate's own
        # consumer applies it.  A live gate always has that consumer; a cold
        # edit has no interpreter yet, so it is retained for the next Resume.
        # A cold explicit approval keeps the synchronous commit below, because
        # there is nothing to reconnect in order to approve it.
        decision_id = (
            None
            if action.get("action") == "modify"
            else gate_decision_id(state, gate, "terminal")
        )
        question_summary = dict(row.result_summary or {})
        context["answer_escalation_id"] = row.id
        row.decision_id = decision_id
        row.answer = dict(action)
        row.answer_digest = digest
        row.status = "answered"
        row.answered_by = actor
        row.resolution_phase = "received"
        row.answered_at = datetime.now(timezone.utc)
        row.result_summary = {
            "escalation_id": row.id, "status": "answered", "gate": gate,
            "decision_id": decision_id, "applied": False,
            "nonterminal": action.get("action") == "modify",
            "action": dict(action), "supplementary_request_id": None,
            "record": None,
        }
        # Use the same receipt identity as the native plan-review route, so
        # either surface may replay the other's durable click.
        plan_id = str(context.get("presentation_plan_id") or context.get("plan_id") or "")
        receipt_digest = _plan_row_receipt_digest(
            action,
            origin=origin,
            plan_id=plan_id,
            hard_wait_confirmed=hard_wait_confirmed,
        )
        try:
            record_pending_answer(
                state,
                gate,
                instance_id=row.gate_instance_id,
                presentation_revision=context.get("presentation_revision"),
                digest=receipt_digest,
                text=str(action.get("user_input") or ""),
                action=dict(action),
                actor=actor,
                client_request_id=client_request_id,
                decision_id=decision_id,
                extra={
                    "origin": origin, "plan_id": plan_id,
                    "hard_wait_confirmed": bool(hard_wait_confirmed),
                    "escalation_id": row.id, "question_summary": question_summary,
                    "free_text_digest": free_text_digest,
                    "question_revision": row.question_revision,
                },
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc) or "answer_pending") from exc
        mark_gate_protocol_ready(state, gate, ready=False)
        return row.result_summary

    allow_legacy_plan_approval = (
        str(getattr(state.current_plan, "status", "")) == "approved"
        and getattr(
            state.current_plan, "scope_contract_version", None,
        ) is None
    )
    if gate in {"plan_review", "plan_revision"} and workflow is None:
        from backend.services.plan_approval import PlanHostIntegrityError

        try:
            prepare_plan_approval(
                state, state.current_plan,
                allow_legacy_approved=allow_legacy_plan_approval,
            )
        except PlanHostIntegrityError as exc:
            raise HTTPException(
                409,
                {
                    "code": getattr(exc, "code", "") or "plan_lineage_unresolved",
                    "message": str(exc),
                    "return_to_gate": True,
                },
            ) from exc
        except PlanPreparationError as exc:
            raise HTTPException(422, str(exc)) from exc

    decision_id = (
        gate_decision_id(
            state, gate,
            "terminal" if gate == "round_acceptance" else "timer",
        )
        if native_timer
        else _user_decision_id(state, gate, context, action)
    )
    if (
        gate in {"plan_review", "plan_revision"}
        and action.get("action") != "modify"
        and str(getattr(state, "plan_format", "structured")) == "text"
        and state.current_plan is not None
    ):
        from backend.services.gate_decisions import effective_gate_mandate
        from backend.services.plan_approval import (
            PlanCohortTriggerError,
            PlanHostIntegrityError,
            PlanScopeApprovalError,
            complete_text_plan_approval,
        )

        mandate = effective_gate_mandate(state, gate)
        try:
            complete_text_plan_approval(
                state,
                state.current_plan,
                actor=actor,
                decision_id=decision_id,
                mandate=mandate,
                planning_stage=str(
                    context.get("stage")
                    or getattr(state.current_plan, "stage", "")
                    or "full"
                ),
                escalation_id=row.id,
                allow_legacy_approved=allow_legacy_plan_approval,
            )
        except PlanHostIntegrityError as exc:
            # Host lineage damage cannot be repaired by the model or by
            # retrying the same answer: surface the code and leave the gate
            # open so the web client can ask how to proceed.
            raise HTTPException(
                409,
                {
                    "code": getattr(exc, "code", "") or "plan_lineage_unresolved",
                    "message": str(exc),
                    "return_to_gate": True,
                },
            ) from exc
        except PlanCohortTriggerError as exc:
            raise HTTPException(
                422,
                {"message": str(exc), "trigger": exc.trigger},
            ) from exc
        except PlanScopeApprovalError as exc:
            raise HTTPException(
                409,
                {
                    "code": exc.code,
                    "message": str(exc),
                    "missing": list(exc.decision.missing),
                    "available_sources": list(exc.decision.available_sources),
                    "return_to_gate": True,
                },
            ) from exc
        except PlanPreparationError as exc:
            raise HTTPException(422, str(exc)) from exc

    from backend.services.supplementary_budget import SupplementaryBudgetError

    try:
        result = apply_gate_action(
            state, gate, action,
            actor=actor, decision_id=decision_id,
            escalation=row,
            effective_context=context,
        )
    except SupplementaryBudgetError as exc:
        # A stale wall-clock/over-budget answer is rejected at the shared budget
        # boundary; surface the original-gate code instead of a 500. The caller
        # rolls the state transaction back, so the decision stays at the gate.
        raise HTTPException(
            409,
            {
                "code": exc.code,
                "message": str(exc),
                "gate": gate,
                "return_to_gate": True,
            },
        ) from exc
    if gate == "round_acceptance" and action.get("action") == "continue" and not result.already_applied:
        enter_stage2_after_round_continue(state)
    row.status = "answered"
    row.answered_by = actor
    row.answer = dict(action)
    row.answer_digest = digest
    row.answered_at = datetime.now(timezone.utc)
    row.decision_id = result.record.id if result.record else None
    row.resolution_phase = "applied"
    summary = {
        "escalation_id": row.id,
        "status": "answered",
        "gate": gate,
        "decision_id": row.decision_id,
        "answered_by": actor,
        "applied": result.applied,
        "nonterminal": result.nonterminal,
        "action": result.action,
        "supplementary_request_id": result.supplementary_request_id,
        "record": result.record.model_dump(mode="json") if result.record else None,
    }
    row.result_summary = summary
    if result.nonterminal:
        row.resolution_phase = "applied"
    mark_gate_protocol_ready(state, gate, ready=False)
    if result.supplementary_request_id:
        context["supplementary_request_id"] = result.supplementary_request_id
    if workflow is None:
        if gate == "annotation":
            prepare_restored_semantic_action(
                state, expected_gate=GATE_ANNOTATION_CONFIRMATION,
            )
        elif gate == "direction":
            prepare_restored_semantic_action(
                state, expected_gate=GATE_DIRECTION_SELECTION,
            )
        elif gate == "integration":
            if action.get("action") == "finalize":
                state.status = TaskStatus.GENERATING_REPORT
            else:
                prepare_restored_semantic_action(
                    state, expected_gate=GATE_INTEGRATION_SELECTION,
                )
        elif gate == "round_acceptance":
            prepare_restored_semantic_action(
                state, expected_gate=GATE_ROUND_WAIT,
            )
        elif gate in {"plan_review", "plan_revision"}:
            pass
    # The answer and this applied receipt are one durable fact (§8.2.1).  It
    # is written before the caller's forced save, so a retry can replay the
    # committed result even after the row/status or presentation moved on.
    _record_structured_applied_receipt(
        state,
        gate,
        row,
        action,
        actor=actor,
        client_request_id=client_request_id,
        origin=origin,
        hard_wait_confirmed=hard_wait_confirmed,
        summary=summary,
        context=context,
        free_text_digest=free_text_digest,
    )
    return summary


def _round_receipt_digest(body, files):
    has_input = bool(str(body.message or "").strip() or files)
    action = {"action": "continue", "has_input": has_input}
    return receipt_answer_digest(
        text=body.message,
        files=files,
        clear_queue=body.clear_queue,
        action=action,
    ), action


def _structured_action_for_body(state, row, body) -> Optional[dict]:
    """Resolve the exact structured action a retry would submit.

    This mirrors the action normalization performed by
    ``_answer_escalation_locked`` so the receipt lookup compares the same
    bytes the first request committed.  ``None`` means the body is not a
    structured answer (free text) or cannot be normalized yet; the normal
    validation path owns that error.
    """
    action = getattr(body, "action", None)
    option_index = getattr(body, "option_index", None)
    if option_index is not None:
        if action is not None:
            return None
        options = getattr(getattr(row, "question", None), "options", None) or []
        if not (0 <= int(option_index) < len(options)):
            return None
        action = dict(options[int(option_index)].action)
    if not isinstance(action, dict) or not action:
        return None
    action = _sanitize_gate_action(state, row.gate, action)
    if (
        getattr(body, "origin", None) == "client_countdown"
        and row.gate in _NATIVE_GATE_KINDS
    ):
        action = timer_action_for_gate(row.gate, action)
    return action


def _receipt_plan_id(receipt: dict) -> str:
    extra = receipt.get("extra")
    extra = extra if isinstance(extra, dict) else {}
    return str(receipt.get("plan_id") or extra.get("plan_id") or "")


def _structured_receipt_digest(
    state,
    gate: str,
    action: dict,
    *,
    origin,
    hard_wait_confirmed: bool,
    plan_id: Optional[str] = None,
) -> str:
    """The digest the matching structured-answer receipt would have stored."""
    if gate in _PLAN_GATE_KINDS:
        if plan_id is None:
            context = gate_context(state, gate)
            plan_id = str(
                context.get("presentation_plan_id")
                or context.get("plan_id")
                or ""
            )
        return _plan_row_receipt_digest(
            action,
            origin=origin,
            plan_id=plan_id,
            hard_wait_confirmed=bool(hard_wait_confirmed),
        )
    return answer_digest(action)


def _lookup_structured_replay(state, row, body, action=None) -> Optional[ReceiptLookup]:
    """Find this structured click's original receipt, before row/status checks.

    T5 §8.2: a client_request_id is a one-click identity that outlives the
    display it answered.  It is checked before the presentation/revision
    guards so a lost response still replays after the row moved on or a
    successor presentation was published.  The search is scoped by session,
    branch, gate and escalation row; content is compared with the receipt's
    own captured plan id, so a reused id with different content is a conflict.

    A legacy request without ``client_request_id`` only replays while its
    exact presentation is still current (T5 §8.2.4/T5-04b).  A successor
    presentation is a different question, never a legacy replay.
    """
    gate = str(getattr(row, "gate", "") or "")
    if not gate:
        return None
    if action is None:
        action = _structured_action_for_body(state, row, body)
    if action is None:
        return None
    client_request_id = str(
        getattr(body, "client_request_id", None) or ""
    )
    origin = getattr(body, "origin", None)
    hard_wait_confirmed = bool(
        getattr(body, "hard_wait_confirmed", False)
    )
    expected_instance = getattr(body, "expected_gate_instance_id", None)
    requested_revision = getattr(body, "presentation_revision", None)
    row_instance = str(getattr(row, "gate_instance_id", "") or "")
    row_id = str(getattr(row, "id", "") or "")

    candidates: list[dict] = []
    pending = pending_gate_answer(state, gate)
    if isinstance(pending, dict):
        candidates.append(pending)
    candidates.extend(
        receipt for receipt in reversed(answer_receipts(state, gate))
        if isinstance(receipt, dict)
    )

    for receipt in candidates:
        is_pending = receipt is pending
        if not receipt_scope_matches(state, gate, receipt):
            continue
        receipt_instance = str(receipt.get("instance_id") or "")
        receipt_revision = receipt.get("presentation_revision")
        identity_mismatch = False
        if expected_instance is not None and str(
            expected_instance
        ) != receipt_instance:
            identity_mismatch = True
        if requested_revision is not None:
            try:
                identity_mismatch = identity_mismatch or int(
                    receipt_revision or 0
                ) != int(requested_revision)
            except (TypeError, ValueError):
                identity_mismatch = True
        receipt_cid = str(receipt.get("client_request_id") or "")
        if client_request_id:
            if receipt_cid != client_request_id:
                if is_pending:
                    return ReceiptLookup(
                        RECEIPT_CONFLICT, "answer_pending", receipt,
                    )
                continue
            if identity_mismatch:
                return ReceiptLookup(
                    RECEIPT_CONFLICT, "client_request_id_conflict", receipt,
                )
        else:
            # Legacy clients: same display only, never a successor.
            if identity_mismatch:
                if is_pending:
                    return ReceiptLookup(
                        RECEIPT_CONFLICT, "answer_pending", receipt,
                    )
                continue
            if not receipt_matches_current_presentation(state, gate, receipt):
                return ReceiptLookup(
                    RECEIPT_CONFLICT, "stale_presentation", receipt,
                )
            linked = receipt.get("escalation_id")
            if not linked and isinstance(receipt.get("extra"), dict):
                linked = receipt["extra"].get("escalation_id")
            if linked and str(linked) != row_id:
                if is_pending:
                    return ReceiptLookup(
                        RECEIPT_CONFLICT, "answer_pending", receipt,
                    )
                continue
            if receipt_instance and row_instance and (
                receipt_instance != row_instance
            ):
                continue
        if not client_request_id and receipt_instance != row_instance:
            continue
        linked = receipt.get("escalation_id")
        if not linked and isinstance(receipt.get("extra"), dict):
            linked = receipt["extra"].get("escalation_id")
        if linked and str(linked) != row_id:
            if client_request_id:
                return ReceiptLookup(
                    RECEIPT_CONFLICT, "client_request_id_conflict", receipt,
                )
            if is_pending:
                return ReceiptLookup(
                    RECEIPT_CONFLICT, "answer_pending", receipt,
                )
            continue
        digest = _structured_receipt_digest(
            state, gate, action,
            origin=origin,
            hard_wait_confirmed=hard_wait_confirmed,
            plan_id=_receipt_plan_id(receipt),
        )
        if digest != str(receipt.get("digest") or ""):
            return ReceiptLookup(
                RECEIPT_CONFLICT,
                "answer_pending" if is_pending else (
                    "client_request_id_conflict"
                    if client_request_id else "answer_already_recorded"
                ),
                receipt,
            )
        state_name = str(receipt.get("state") or "")
        if state_name in (ANSWER_APPLIED, ANSWER_RECEIVED):
            return ReceiptLookup(RECEIPT_REPLAY, state_name, receipt)
        if state_name == ANSWER_WITHDRAWN:
            return ReceiptLookup(
                RECEIPT_CONFLICT, "answer_withdrawn", receipt,
            )
    return None


def _record_structured_applied_receipt(
    state,
    gate: str,
    row,
    action: dict,
    *,
    actor: str,
    client_request_id: Optional[str],
    origin,
    hard_wait_confirmed: bool,
    summary: dict,
    context: Optional[dict] = None,
    free_text_digest: Optional[str] = None,
) -> None:
    """Write the applied receipt for a synchronously applied structured answer.

    T5 §8.2.1: the cold structured approval and its applied receipt share the
    caller's one forced save.  The same receipt is what lets both the native
    plan dialog and the generic decision panel replay a lost response after a
    successor presentation has been published.

    ``free_text_digest`` identifies a click whose payload was free text: the
    retry re-sends the text, not the action the co-PI interpreted it into, so
    the receipt has to carry that digest for the same click to be recognised.
    """
    from backend.services.gate_receipts import (
        mark_answer_applied, record_pending_answer,
    )

    context = context if isinstance(context, dict) else gate_context(state, gate)
    plan_id = str(
        context.get("presentation_plan_id") or context.get("plan_id") or ""
    )
    try:
        answer = record_pending_answer(
            state,
            gate,
            instance_id=getattr(row, "gate_instance_id", None),
            presentation_revision=context.get("presentation_revision"),
            digest=_structured_receipt_digest(
                state, gate, action,
                origin=origin,
                hard_wait_confirmed=hard_wait_confirmed,
                plan_id=plan_id,
            ),
            text=str(action.get("user_input") or ""),
            action=dict(action),
            actor=actor,
            client_request_id=client_request_id,
            decision_id=summary.get("decision_id"),
            extra={
                "origin": origin,
                "plan_id": plan_id,
                "hard_wait_confirmed": bool(hard_wait_confirmed),
                "escalation_id": str(getattr(row, "id", "") or ""),
                "question_revision": getattr(row, "question_revision", None),
            },
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc) or "answer_pending") from exc
    if free_text_digest:
        answer["free_text_digest"] = str(free_text_digest)
    mark_answer_applied(
        state,
        gate,
        answer,
        decision_id=summary.get("decision_id"),
        result={
            "plan_id": plan_id or None,
            "decision_id": summary.get("decision_id"),
            "escalation_id": str(getattr(row, "id", "") or ""),
            "applied": summary.get("applied"),
            "nonterminal": summary.get("nonterminal"),
            "action": dict(action),
        },
    )


def _receipt_response_data(
    state,
    gate: str,
    receipt: dict,
    *,
    live: bool,
    continuation_started: bool = False,
):
    """The stable HTTP projection of one durable answer receipt."""
    state_name = str(receipt.get("state") or ANSWER_RECEIVED)
    summary = (
        pending_answer_summary(receipt)
        if state_name == ANSWER_RECEIVED else None
    )
    return {
        "gate": gate,
        "gate_instance_id": receipt.get("instance_id"),
        "presentation_revision": receipt.get("presentation_revision"),
        "plan_id": receipt.get("plan_id"),
        "client_request_id": receipt.get("client_request_id"),
        "pending_answer": summary,
        "answer_state": state_name,
        "resume_required": bool(
            state_name == ANSWER_RECEIVED and not live and state.status != TaskStatus.PAUSED
        ),
        "decision_id": receipt.get("decision_id"),
        "lineage_id": receipt.get("lineage_id") or receipt_lineage_id(state),
        "state_version": state.state_version,
        "continuation_started": continuation_started,
    }


def _withdrawn_receipt_for_retry(
    state, gate, *, instance_id, presentation_revision, client_request_id,
):
    state_session = str(getattr(state, "id", "") or "")
    state_lineage = receipt_lineage_id(state)
    for receipt in reversed(answer_receipts(state, gate)):
        if receipt.get("state") != ANSWER_WITHDRAWN:
            continue
        # A receipt from another session/lineage is not this answer even when
        # an instance id was reused by an import or a branch copy.
        if state_session and receipt.get("session_id") and str(
            receipt.get("session_id")
        ) != state_session:
            continue
        if str(receipt.get("lineage_id") or "main") != state_lineage:
            continue
        if str(receipt.get("instance_id") or "") != str(instance_id or ""):
            continue
        try:
            same_revision = int(
                receipt.get("presentation_revision") or 0
            ) == int(presentation_revision or 0)
        except (TypeError, ValueError):
            same_revision = False
        if not same_revision:
            continue
        if client_request_id and str(
            receipt.get("client_request_id") or ""
        ) != str(client_request_id):
            continue
        return receipt
    return None


@router.post("/{session_id}/human-input")
async def send_human_input(session_id: str, request: Request, body: HumanInputRequest):
    """Send human input/intervention to the analysis.

    The per-session receipt lock is acquired before the session lock: it
    serializes receipt acceptance against the gate consumer and withdrawal,
    and keeps one lock order with the state-sync callback (which takes the
    session lock).
    """

    async with get_receipt_lock(session_id):
        return await _send_human_input_locked(session_id, request, body)


async def _send_human_input_locked(
    session_id: str, request: Request, body: HumanInputRequest,
):
    user_id = getattr(request.state, "user_id", "")
    # P1-9: serialize read-modify-save with concurrent mutators on this session.
    sess_lock = get_session_lock(session_id)
    async with sess_lock:
        state = await require_session_ownership(session_id=session_id, user_id=user_id)

        files = [f.model_dump() for f in body.uploaded_files]
        round_context = gate_context(state, "round_acceptance")
        digest, receipt_action = _round_receipt_digest(body, files)
        origin = getattr(body, "origin", None)
        confirmed = bool(getattr(body, "hard_wait_confirmed", False))
        click_digest = _route_click_digest({
            "answer": digest, "target_agent": body.target_agent,
            "origin": origin, "hard_wait_confirmed": confirmed,
        })
        if origin != "client_countdown":
            replay = _route_click_replay(state, "round_acceptance", body, click_digest)
            if replay is not None:
                return replay
        # Idempotent replay and same-display conflicts are answered before any
        # status, writability or terminal-state check: a response lost after
        # the receipt was saved must still return its original result after
        # the session moved on, and a second different answer may not
        # overwrite the first.  The lookup is scoped by gate/session/lineage,
        # so it also works when this round's context has already been replaced.
        if getattr(body, "origin", None) != "client_countdown":
            lookup = lookup_answer_receipt(
                state,
                "round_acceptance",
                instance_id=getattr(body, "gate_instance_id", None),
                presentation_revision=getattr(
                    body, "presentation_revision", None,
                ),
                client_request_id=getattr(body, "client_request_id", None),
                digest=digest,
            )
            if lookup.action == RECEIPT_REPLAY:
                # Legacy no-id replies may only replay while they still name
                # the presentation on screen.  A successor presentation is a
                # different question (T5 §8.2.4/T5-04b).
                if not getattr(body, "client_request_id", None) and not (
                    receipt_matches_current_presentation(
                        state, "round_acceptance", lookup.receipt or {},
                    )
                ):
                    raise HTTPException(409, "stale_presentation")
                async with _state_lock:
                    replay_live = workflow_consumer_is_active(
                        workflows.get(session_id)
                    )
                return APIResponse(
                    success=True,
                    message="Human input already received",
                    data=_receipt_response_data(
                        state, "round_acceptance", lookup.receipt or {},
                        live=replay_live,
                    ),
                )
            if lookup.action == RECEIPT_CONFLICT:
                raise HTTPException(409, lookup.code)

        if getattr(body, "gate_instance_id", None) is not None and (
            state.status != TaskStatus.WAITING_INPUT
            or round_context.get("terminal_recorded")
            or round_context.get("presentation_resolved")
            or round_context.get("stop_recorded")
        ):
            raise HTTPException(409, "gate_presentation_resolved")

        _ensure_writable(state)

        hard_error = _native_gate_hard_wait_error(
            state, "round_acceptance",
            hard_wait_confirmed=getattr(body, "hard_wait_confirmed", None),
        )
        if hard_error:
            raise HTTPException(409, hard_error)

        if effective_gate_mode(state, "round_acceptance") != "legacy":
            row = _nonlegacy_open_row(state, "round_acceptance")
            if row is None:
                context = gate_context(state, "round_acceptance")
                row = next((
                    candidate
                    for candidate in reversed(state.escalations)
                    if candidate.gate == "round_acceptance"
                    and candidate.gate_instance_id == context.get("instance_id")
                    and candidate.status == "answered"
                ), None)
            if row is None:
                raise HTTPException(409, "no open round decision")
            if row.status == "open" and not any(
                option.action.get("action") == "continue"
                for option in row.question.options
            ):
                raise HTTPException(409, "this decision requires a listed option")
            from backend.services.gate_presentation import presentation_error
            code = presentation_error(
                state, "round_acceptance", origin=origin,
                gate_instance_id=getattr(body, "gate_instance_id", None),
                presentation_revision=getattr(body, "presentation_revision", None),
            )
            if code:
                raise HTTPException(409, code)
            if origin == "client_countdown":
                raise HTTPException(409, "countdown_not_allowed")
            uploads = [f.model_dump() for f in body.uploaded_files]
            timestamp = datetime.now().isoformat()
            history_entry = {
                "timestamp": timestamp,
                "message": body.message,
                "target_agent": body.target_agent,
                "uploaded_files": uploads,
            }
            notification = {
                "message": body.message,
                "uploaded_files": uploads,
                "target_agent": body.target_agent,
                "timestamp": timestamp,
            }
            return await _answer_escalation_locked(
                session_id, state, row,
                action={"action": "continue", "has_input": True},
                pending_input_fields={
                    "pending_human_input": body.message,
                    "pending_uploaded_files": uploads,
                    "human_input_requested": False,
                },
                clear_queue=body.clear_queue,
                human_history_entry=history_entry,
                human_notification=notification,
                origin=origin, hard_wait_confirmed=confirmed,
                client_request_id=getattr(body, "client_request_id", None), native_click=(body, click_digest),
            )

        # The snapshot-failure gate parks the session on WAITING_INPUT — the
        # same status the round-completion gate uses — and `signal_continue()`
        # below releases exactly the event `_wait_for_user_input` waits on. So
        # without this check the one endpoint whose purpose is to release the
        # round gate would also release a fail-closed snapshot gate and let the
        # graph advance into the next round while `snapshot_failure` is still
        # armed. Every other forward-motion endpoint (run, resume,
        # stop-and-summarize, choose-direction) already refuses here; only the
        # producer-aware retry/skip/terminate handlers may clear the gate.

        round_context = gate_context(state, "round_acceptance")
        if (
            state.status == TaskStatus.WAITING_INPUT
            and round_context
            and not round_context.get("terminal_recorded")
        ):
            from backend.services.gate_presentation import presentation_error

            code = presentation_error(
                state, "round_acceptance",
                origin=getattr(body, "origin", None),
                gate_instance_id=getattr(body, "gate_instance_id", None),
                presentation_revision=getattr(
                    body, "presentation_revision", None,
                ),
            )
            if code:
                raise HTTPException(409, code)
            if getattr(body, "origin", None) == "client_countdown":
                # The round timeout action is recorded by the workflow through
                # ``_record_round_continue``; a browser countdown must not
                # smuggle a human message into that decision.
                raise HTTPException(409, "countdown_not_allowed")
        # A terminal/absent round context is deliberately left alone: on the
        # round gate the published presentation is cleared once the decision is
        # recorded, and the same WAITING_INPUT status is used by the
        # snapshot/runtime-persistence failure gate whose only recovery path is
        # this endpoint's ``signal_continue``. Only an active presentation may
        # demand identity; the bypass is kept so fail-closed recovery works.

        if (
            state.status == TaskStatus.WAITING_INPUT
            and round_context
            and not round_context.get("terminal_recorded")
            and round_context.get("presentation_revision") is not None
        ):
            # Receipt, not application. The session stays WAITING_INPUT until
            # the gate's own consumer applies the answer, records the decision,
            # commits every effect and marks the receipt applied in one save.
            transaction = StateTransaction(state)
            try:
                answer = record_pending_answer(
                    state,
                    "round_acceptance",
                    instance_id=getattr(body, "gate_instance_id", None),
                    presentation_revision=getattr(
                        body, "presentation_revision", None,
                    ),
                    digest=digest,
                    text=body.message,
                    files=files,
                    clear_queue=body.clear_queue,
                    action=receipt_action,
                    client_request_id=getattr(
                        body, "client_request_id", None,
                    ),
                )
                state.human_messages.append({
                    "timestamp": datetime.now().isoformat(),
                    "message": body.message,
                    "target_agent": body.target_agent,
                    "uploaded_files": files,
                    "answer_state": ANSWER_RECEIVED,
                    "client_request_id": answer.get("client_request_id"),
                    "gate": "round_acceptance",
                    "gate_instance_id": answer.get("instance_id"),
                    "presentation_revision": answer.get(
                        "presentation_revision",
                    ),
                })
                # The receipt's first forced save is a real state transition;
                # clients order the acknowledgement against this version.
                await state.increment_version()
                saved = await async_save_session(
                    session_id, state, force=True,
                )
                if saved is not True:
                    raise OSError("session state save was refused")
            except BaseException as exc:
                committed = durable_state_commit_confirmed(exc)
                transaction.rollback(exc)
                await _update_session_cache(session_id, state)
                if committed:
                    # The receipt reached disk; the gate's own consumer must
                    # still be woken exactly as the success path wakes it,
                    # then the marked cancellation goes on to the caller.
                    async with _state_lock:
                        workflow = workflows.get(session_id)
                    if workflow_consumer_is_active(workflow):
                        workflow.signal_continue()
                    raise
                if isinstance(exc, HTTPException):
                    raise
                if not isinstance(exc, Exception):
                    # Never re-class a cancellation as a save failure.
                    raise
                logger.exception(
                    "[%s] Could not persist the received human input",
                    session_id,
                )
                raise HTTPException(
                    status_code=503,
                    detail="Human input could not be durably received",
                ) from exc

            await _update_session_cache(session_id, state)
            await send_analysis_json(session_id, {
                "type": "human_input_received",
                "content": {
                    "message": body.message,
                    "uploaded_files": files,
                    "answer_state": ANSWER_RECEIVED,
                },
                "target_agent": body.target_agent,
                "timestamp": datetime.now().isoformat(),
            })

            async with _state_lock:
                workflow = workflows.get(session_id)
            consumer_live = workflow_consumer_is_active(workflow)
            continuation_started = False
            if consumer_live:
                workflow.signal_continue()
                continuation_started = True
                logger.info(
                    "[%s] Human input receipt persisted, signalling workflow "
                    "to consume it", session_id,
                )
            data = _receipt_response_data(
                state, "round_acceptance", answer,
                live=consumer_live,
                continuation_started=continuation_started,
            )
            data.update({
                "target_agent": body.target_agent,
                "files_count": len(files),
            })
            return APIResponse(
                success=True,
                message="Human input received",
                data=data,
            )

        state.pending_human_input = body.message
        state.pending_uploaded_files = [f.model_dump() for f in body.uploaded_files]
        state.human_input_requested = False

        if body.clear_queue and state.directions_queue:
            cleared_count = len(state.directions_queue)
            state.directions_queue = []
            state.max_rounds = state.current_round + 1
            logger.info(f"[{session_id}] Direction queue cleared ({cleared_count} directions removed) by user")

        state.human_messages.append({
            "timestamp": datetime.now().isoformat(),
            "message": body.message,
            "target_agent": body.target_agent,
            "uploaded_files": [f.model_dump() for f in body.uploaded_files]
        })

        await send_analysis_json(session_id, {
                    "type": "human_input_received",
                    "content": {
                        "message": body.message,
                        "uploaded_files": [f.model_dump() for f in body.uploaded_files]
                    },
                    "target_agent": body.target_agent,
                    "timestamp": datetime.now().isoformat()
        })

        continuation_started = False
        async with _state_lock:
            workflow = workflows.get(session_id)
        if workflow and state.status == TaskStatus.WAITING_INPUT:
            await mark_gate_action_received(state)
            await send_gate_action_received(
                session_id, state, "human_input_received",
            )
            workflow.signal_continue()
            continuation_started = True
            # The round presentation was answered: retire its context so a
            # later recovery call on the same WAITING_INPUT status is not
            # refused as another hard-wait answer.
            round_context = gate_context(state, "round_acceptance")
            if round_context:
                round_context["terminal_recorded"] = True
                round_context["presentation_resolved"] = True
                round_context.pop("hard_wait", None)
                round_context.pop("hard_wait_reason", None)
                round_context.pop("requires_explicit_user", None)
            logger.info(f"[{session_id}] Human input received, signalling workflow to continue")

    return APIResponse(
        success=True,
        message="Human input received",
        data={
            "target_agent": body.target_agent,
            "files_count": len(body.uploaded_files),
            "continuation_started": continuation_started,
        }
    )


@router.post("/{session_id}/human-input/withdraw")
async def withdraw_human_input(
    session_id: str, request: Request, body: HumanInputWithdrawRequest,
):
    """Withdraw one received-but-not-applied native gate answer.

    Serialized with receipt acceptance, application and expiry by the shared
    per-session receipt lock (acquired before the session lock).
    """

    async with get_receipt_lock(session_id):
        return await _withdraw_human_input_locked(session_id, request, body)


async def _withdraw_human_input_locked(
    session_id: str, request: Request, body: HumanInputWithdrawRequest,
):
    """

    No effect has been applied at receipt time, so withdrawal only retires the
    pending answer (with an audit record) and, for the round gate, publishes a
    fresh presentation identity so the user can make a different choice.
    """
    user_id = getattr(request.state, "user_id", "")
    sess_lock = get_session_lock(session_id)
    async with sess_lock:
        state = await require_session_ownership(
            session_id=session_id, user_id=user_id,
        )
        gate = str(body.gate or "round_acceptance")
        if gate not in _WAIT_STATUS_BY_GATE:
            raise HTTPException(409, "unknown_gate")
        context = gate_context(state, gate)
        pending = pending_gate_answer(state, gate)

        if pending is None:
            receipt = _withdrawn_receipt_for_retry(
                state, gate,
                instance_id=body.gate_instance_id,
                presentation_revision=body.presentation_revision,
                client_request_id=body.client_request_id,
            )
            if receipt is None:
                raise HTTPException(409, "no_pending_answer")
            async with _state_lock:
                live = workflow_consumer_is_active(
                    workflows.get(session_id)
                )
            data = _receipt_response_data(
                state, gate, receipt, live=live,
            )
            data["gate_protocol"] = state.public_gate_protocol()
            if context:
                data["gate_instance_id"] = context.get("instance_id")
                data["presentation_revision"] = context.get(
                    "presentation_revision",
                )
            return APIResponse(
                success=True,
                message="Human input already withdrawn",
                data=data,
            )

        _ensure_writable(state)
        transaction = StateTransaction(state)
        try:
            try:
                withdrawn = withdraw_pending_answer(
                    state,
                    gate,
                    instance_id=body.gate_instance_id,
                    presentation_revision=body.presentation_revision,
                    client_request_id=body.client_request_id,
                    reason=body.reason,
                )
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            if gate in _PLAN_GATE_KINDS:
                extra = withdrawn.get("extra")
                extra = extra if isinstance(extra, dict) else {}
                linked_id = str(extra.get("escalation_id") or "")
                linked_row = next(
                    (
                        item for item in state.escalations
                        if linked_id and str(item.id) == linked_id
                        and str(item.gate or "") == gate
                    ),
                    None,
                )
                if (
                    linked_row is not None
                    and linked_row.status == "answered"
                    and linked_row.resolution_phase != "consumed"
                ):
                    # The row is the durable question this receipt answered.
                    # Withdrawing only the answer reopens that same question
                    # for the fresh revision published below; the next click
                    # is linked to the new display, never to the withdrawn one.
                    linked_row.status = "open"
                    linked_row.answer = {}
                    linked_row.answer_digest = None
                    linked_row.answered_by = None
                    linked_row.answered_at = None
                    linked_row.decision_id = None
                    linked_row.resolution_phase = None
                    linked_row.result_summary = dict(extra.get("question_summary") or {})
                    linked_row.question_revision += 1
                    # Reopen the same answer window promotion would start: the
                    # captured soft timeout (never the batch-only
                    # ``timeout_seconds``), and a frozen Pause remainder stays
                    # frozen for Resume instead of being restarted or lost.
                    from backend.services.escalations import (
                        reopen_escalation_timer,
                    )

                    reopen_escalation_timer(linked_row, paused=state.status == TaskStatus.PAUSED, state=state)
                    mark_gate_protocol_ready(
                        state, gate, ready=True, escalation_id=linked_row.id,
                        question_revision=linked_row.question_revision,
                    )
            state.human_messages.append({
                "timestamp": datetime.now().isoformat(),
                "message": withdrawn.get("text") or "",
                "target_agent": "pi",
                "uploaded_files": withdrawn.get("files") or [],
                "answer_state": ANSWER_WITHDRAWN,
                "client_request_id": withdrawn.get("client_request_id"),
                "gate": gate,
                "gate_instance_id": withdrawn.get("instance_id"),
                "presentation_revision": withdrawn.get(
                    "presentation_revision",
                ),
                "withdraw_reason": body.reason,
            })
            if context:
                # Retire the withdrawn revision and let the waiting gate show a
                # fresh one; the withdrawal and the new identity share this
                # forced save. ``publish_gate_presentation`` owns the clock.
                # Keeping the supplement id makes the successor the same
                # presentation across a restart instead of opening yet another
                # window, while the new revision invalidates the old answer.
                from backend.services.gate_decisions import (
                    publish_gate_presentation,
                )

                trigger = (
                    {
                        "code": str(context.get("trigger_code") or ""),
                        "detail": str(context.get("trigger_detail") or ""),
                    }
                    if context.get("trigger_code") else None
                )
                wait_seconds = context.get("wait_seconds")
                publish_gate_presentation(
                    state,
                    gate,
                    wait_seconds=(
                        int(wait_seconds) if wait_seconds is not None else -1
                    ),
                    plan_id=(
                        context.get("presentation_plan_id")
                        or context.get("plan_id")
                    ),
                    hard_wait=bool(context.get("hard_wait")),
                    hard_wait_reason=str(
                        context.get("hard_wait_reason") or ""
                    ),
                    trigger=trigger,
                    question_revision=context.get("question_revision"),
                    supplement_id=context.get("presentation_supplement_id"),
                )
            await state.increment_version()
            saved = await async_save_session(session_id, state, force=True)
            if saved is not True:
                raise OSError("session state save was refused")
        except BaseException as exc:
            committed = durable_state_commit_confirmed(exc)
            transaction.rollback(exc)
            await _update_session_cache(session_id, state)
            if committed and gate in _PLAN_GATE_KINDS:
                # The withdrawal and the fresh presentation are durable; wake
                # the plan gate so the new identity is read, then propagate the
                # marked cancellation.
                workflow = workflows.get(session_id)
                event = getattr(workflow, "_plan_review_event", None)
                if event is not None and workflow_consumer_is_active(workflow):
                    event.set()
                raise
            if isinstance(exc, HTTPException):
                raise
            if not isinstance(exc, Exception):
                raise
            logger.exception(
                "[%s] Could not persist the withdrawn human input",
                session_id,
            )
            raise HTTPException(
                status_code=503,
                detail="Human input could not be durably withdrawn",
            ) from exc

        await _update_session_cache(session_id, state)
        await send_analysis_json(session_id, {
            "type": "human_input_withdrawn",
            "content": {
                "gate": gate,
                "answer_state": ANSWER_WITHDRAWN,
                "client_request_id": withdrawn.get("client_request_id"),
            },
            "timestamp": datetime.now().isoformat(),
        })
        async with _state_lock:
            live = workflow_consumer_is_active(workflows.get(session_id))
        data = _receipt_response_data(
            state, gate, withdrawn, live=live,
        )
        if gate in _PLAN_GATE_KINDS:
            data["gate_protocol"] = state.public_gate_protocol(live=live)
            await _send_gate_state_sync(session_id, state, "plan_answer_withdrawn")
            workflow = workflows.get(session_id)
            event = getattr(workflow, "_plan_review_event", None)
            if live and event is not None:
                event.set()
        current = gate_context(state, gate)
        if current:
            data["gate_instance_id"] = current.get("instance_id")
            data["presentation_revision"] = current.get(
                "presentation_revision",
            )
        return APIResponse(
            success=True,
            message="Human input withdrawn",
            data=data,
        )


@router.get("/{session_id}/human-input")
async def get_human_input_status(session_id: str, request: Request):
    """Check if system is waiting for human input"""
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)

    return {
        "waiting_for_input": state.human_input_requested,
        "pending_input": state.pending_human_input,
        "history": state.human_messages[-10:]
    }


async def _republish_stopped_presentation(
    session_id: str, state, gate: str, code: str,
) -> bool:
    """Re-publish an old cold presentation once so the client can refresh.

    Plan §4.4(5): a presentation that predates the identity protocol must be
    re-published before it can be answered.  Only a missing idle presentation is
    republished, and only when no running workflow owns the live presentation.
    The answer itself is never consumed here — the request is still rejected as
    a 409 so the client retries against the new identity — which keeps the
    publish-then-consume rule of the submit path intact and avoids creating a
    second owner for the gate.
    """
    if code != "missing_presentation":
        return False
    if not gate_context(state, gate):
        return False
    async with _state_lock:
        if workflow_consumer_is_active(workflows.get(session_id)):
            return False
    from backend.services.gate_presentation import prepare_stopped_gate

    before = copy.deepcopy(state.pending_gate_context)
    try:
        _, created = prepare_stopped_gate(state, gate)
    except Exception:
        state.pending_gate_context = before
        logger.exception(
            "[%s] Could not republish the stopped %s presentation",
            session_id, gate,
        )
        return False
    if not created:
        return False
    await _update_session_cache(session_id, state)
    await require_session_write(async_save_session(session_id, state, force=True))
    return True


@router.post("/{session_id}/confirm-annotations")
async def confirm_annotations(session_id: str, request: Request, body: AnnotationConfirmation):
    """User confirms or modifies cell type annotations during exploration phase"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    # P1-9: serialize read-modify-save with concurrent mutators on this session.
    async with get_receipt_lock(session_id), get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        gate = "annotation"
        click_digest = _route_click_digest({
            "annotations": [
                dict(item) for item in (body.annotations or [])
                if isinstance(item, dict)
            ],
            "origin": body.origin,
            "hard_wait_confirmed": bool(body.hard_wait_confirmed),
        })
        # A lost response is replayed before the status/presentation checks:
        # the decision is already durable and the session may have moved on.
        replay = _route_click_replay(state, gate, body, click_digest)
        if replay is not None:
            return replay
        _ensure_writable(state)

        if state.status != TaskStatus.WAITING_ANNOTATION:
            raise HTTPException(status_code=400, detail="Session is not waiting for annotation confirmation")

        from backend.services.gate_presentation import presentation_error

        code = presentation_error(
            state, "annotation",
            origin=body.origin,
            gate_instance_id=body.gate_instance_id,
            presentation_revision=body.presentation_revision,
        )
        if code:
            republished = await _republish_stopped_presentation(
                session_id, state, "annotation", code,
            )
            if republished:
                raise HTTPException(409, "presentation_republished")
            raise HTTPException(409, code)

        countdown = body.origin == "client_countdown"
        if countdown and any(
            str(ua.get("user_override") or "").strip()
            for ua in body.annotations
        ):
            # A countdown may only reproduce the gate's default timeout action;
            # it can never carry human overrides (plan §4.4.3).
            raise HTTPException(409, "countdown_not_allowed")
        if countdown and _nonlegacy_open_row(state, "annotation") is not None:
            # A nonlegacy row is answered through its own escalation entry; the
            # browser countdown is not an owner of that decision.
            raise HTTPException(409, "countdown_not_allowed")
        hard_error = _native_gate_hard_wait_error(
            state, "annotation",
            hard_wait_confirmed=body.hard_wait_confirmed,
        )
        if hard_error:
            raise HTTPException(409, hard_error)

        nonlegacy_row = _nonlegacy_open_row(state, "annotation")
        if nonlegacy_row is None and effective_gate_mode(state, "annotation") != "legacy":
            # The row that displayed this instance owns the answer even after
            # it settled: a retried click replays it instead of 409-ing.
            nonlegacy_row = _answered_gate_row(
                state, "annotation", body.gate_instance_id,
            )
        if nonlegacy_row is not None:
            prepared = _sanitize_gate_action(
                state, "annotation",
                {"action": "confirm", "overrides": list(body.annotations)},
            )
            return await _answer_escalation_locked(
                session_id, state, nonlegacy_row,
                action=prepared,
                origin=body.origin, hard_wait_confirmed=bool(body.hard_wait_confirmed),
                client_request_id=body.client_request_id, native_click=(body, click_digest),
            )
        if (
            gate_context(state, "annotation")
            and effective_gate_mode(state, "annotation") != "legacy"
        ):
            raise HTTPException(409, "no open annotation escalation")

        # The confirmation, the receipt of this one click and the consumer that
        # may re-apply it are one forced save; nothing is signalled before it.
        transaction = StateTransaction(state)
        workflow = None
        try:
            decision_id = None
            if state.annotation_state:
                copy_restored_gate_snapshot(state, "annotation")
                decision_id = gate_decision_id(
                    state, "annotation", "timer" if countdown else "user",
                )
                if countdown:
                    # The default timeout behavior of the annotation gate accepts
                    # the PI labels; it is a timer decision, never a user confirm
                    # (plan §4.5.2, A09).
                    apply_gate_action(
                        state,
                        "annotation",
                        {"action": "accept_pi_labels"},
                        actor="timer",
                        decision_id=decision_id,
                        effective_context=gate_context(state, "annotation"),
                    )
                else:
                    prepared_overrides = []
                    for ua in body.annotations:
                        cluster_id = ua.get("cluster_id", "")
                        entry = {"cluster_id": cluster_id}
                        matched = any(
                            ca.cluster_id == cluster_id
                            for ca in state.annotation_state.cluster_annotations
                        )
                        # The old route only read/sanitized an override after
                        # matching the raw cluster id; unmatched entries were
                        # ignored untouched.
                        if matched and ua.get("user_override"):
                            override = ua["user_override"].strip()
                            entry["user_override"] = _UNSAFE_PATTERN.sub('', override)[:200]
                        prepared_overrides.append(entry)
                    apply_gate_action(
                        state,
                        "annotation",
                        {"action": "confirm", "overrides": prepared_overrides},
                        actor="user",
                        decision_id=decision_id,
                        effective_context=gate_context(state, "annotation"),
                    )

            async with _state_lock:
                workflow = workflows.get(session_id)
            if not workflow:
                from backend.constants import GATE_ANNOTATION_CONFIRMATION
                from backend.workflow.restore_targets import (
                    prepare_restored_semantic_action,
                )

                prepare_restored_semantic_action(
                    state,
                    expected_gate=GATE_ANNOTATION_CONFIRMATION,
                )
                # The confirmation and the consumer that may re-apply it are one
                # commit.  notify_reconnect below only closes the socket.
                await _arm_cold_answer_redrive(
                    state,
                    gate="annotation",
                    context=gate_context(state, "annotation"),
                    decision_id=decision_id,
                    source="cold_confirm_annotations",
                )
            else:
                await mark_gate_action_received(state)
            data = _record_route_click(
                state, gate, body, click_digest,
                decision_id=decision_id,
                action_kind="confirm",
                message="Annotations confirmed",
                actor="timer" if countdown else "user",
            )
            await _update_session_cache(session_id, state)
            if await async_save_session(session_id, state, force=True) is not True:
                raise OSError("session state save was refused")
        except BaseException as exc:
            committed = durable_state_commit_confirmed(exc)
            transaction.rollback(exc)
            await _update_session_cache(session_id, state)
            if committed:
                # The confirmation and its receipt are durable; wake the owner
                # the success path wakes, then propagate the marked cancellation.
                if workflow:
                    _notify_applied_native_click(workflow, state, gate)
                else:
                    await notify_reconnect(session_id)
                raise
            if isinstance(exc, HTTPException):
                raise
            if not isinstance(exc, Exception):
                raise
            logger.exception(
                "[%s] Could not persist the annotation confirmation", session_id,
            )
            raise HTTPException(
                503,
                "Could not persist the annotation confirmation; the session "
                "was not reconnected.",
            ) from exc

        if workflow:
            _notify_applied_native_click(workflow, state, gate)
            await send_gate_action_received(
                session_id, state, "annotation_confirmation_received",
            )
        else:
            await notify_reconnect(session_id)
        return APIResponse(
            success=True,
            message="Annotations confirmed",
            data=data,
        )


@router.post("/{session_id}/supplementary-analysis")
async def request_supplementary_analysis(
    session_id: str, request: Request, body: SupplementaryAnalysisRequest
):
    """User requests additional analysis at a HITL point before finalizing their decision."""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    # P1-9: serialize with other mutators on this session.
    async with get_receipt_lock(session_id), get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        _ensure_writable(state)

        # A lost response must be replayable even after the session moved on:
        # the one click is identified by the client_request_id it sent.
        replay = _supplementary_replay(state, body)
        if replay is not None:
            return replay

        gate_for_target = {
            "annotation": "annotation",
            "direction": "direction",
            "round": "round_acceptance",
        }[body.target]

        # Outside the legacy policy the question row owns both the identity and
        # the answer.  This endpoint must never answer it on the user's behalf:
        # a stale tab would otherwise close a question it never displayed.
        if effective_gate_mode(state, gate_for_target) != "legacy":
            row = _nonlegacy_open_row(state, gate_for_target)
            if row is None:
                raise HTTPException(409, "no open escalation for this target")
            raise HTTPException(409, {
                "code": "use_escalation_answer",
                "message": (
                    "Answer the current question through its escalation row; "
                    "this request was not recorded."
                ),
                "escalation_id": str(row.id),
                "question_revision": int(row.question_revision),
                "gate_instance_id": str(row.gate_instance_id or ""),
                "target": str(body.target),
            })

        # `signal_supplementary_analysis` sets `_continue_event` for both the
        # "direction" and "round" targets — the same event `/human-input`
        # releases and the same one `_wait_for_user_input` blocks on. Releasing
        # it here does not cross the round boundary (the wait loop re-parks),
        # but it does run a full PI-planned supplementary analysis: agent turns,
        # kernel steps, workspace and AnnData mutation, all past a point the
        # design guarantees is snapshotted and while `snapshot_failure` is still
        # armed. A later successful retry would then capture that work under the
        # label of the boundary it was supposed to precede. Checked before the
        # target/status branches below because "round" has no status guard at
        # all and would otherwise reach the signal from any status.

        if body.target == "annotation" and state.status != TaskStatus.WAITING_ANNOTATION:
            raise HTTPException(status_code=400, detail="Session is not at annotation confirmation point")
        if body.target == "direction" and state.status != TaskStatus.WAITING_INPUT:
            raise HTTPException(status_code=400, detail="Session is not at direction selection point")
        if body.target == "round" and state.status != TaskStatus.WAITING_INPUT:
            raise HTTPException(status_code=400, detail="Session is not at round decision point")

        async with _state_lock:
            workflow = workflows.get(session_id)
        if not workflow:
            raise HTTPException(status_code=400, detail="No active workflow for this session")

        from backend.services.supplementary_authority import presentation_retired

        if presentation_retired(gate_context(state, gate_for_target)):
            # The display that was on screen already produced its one result:
            # the supplementary request that retired it (§7.2.2).  A retry of
            # the *same* click was replayed above; a different request must
            # wait for the successor presentation.
            raise HTTPException(409, "supplementary_in_progress")

        # The request is admitted against the display the user actually saw.
        presentation_error_code = gate_presentation_error(
            state,
            gate_for_target,
            instance_id=body.gate_instance_id,
            presentation_revision=body.presentation_revision,
        )
        if presentation_error_code:
            raise HTTPException(409, presentation_error_code)
        context = gate_context(state, gate_for_target)
        active_gate, active_context = active_gate_context(state)
        if active_gate != gate_for_target or active_context.get("instance_id") != body.gate_instance_id:
            raise HTTPException(409, "stale_gate_instance")
        if pending_gate_answer(state, gate_for_target):
            raise HTTPException(409, "answer_pending")
        if context.get("presentation_resolved") or context.get("terminal_recorded"):
            raise HTTPException(409, "stale_presentation_revision")
        if context.get("supplementary_budget_blocked"):
            raise HTTPException(409, "wall_clock_budget_exhausted")
        if (
            context.get("hard_wait") or context.get("requires_explicit_user")
        ) and not body.hard_wait_confirmed:
            raise HTTPException(409, {
                "code": "hard_wait_confirmation_required",
                "message": (
                    "This gate requires an explicit confirmation of the "
                    "displayed trigger before requesting supplementary analysis."
                ),
                "gate_instance_id": str(body.gate_instance_id or ""),
                "presentation_revision": body.presentation_revision,
            })

        from backend.services.supplementary_budget import (
            SupplementaryBudgetError,
            admit_supplementary_charge,
            gate_supplementary_scope,
            validate_supplementary_admission,
        )

        # The admission uses the mandate frozen on this gate, and the scope is
        # resolved once here (not again when execution starts).
        mandate = gate_mandate_policy(state, gate_for_target)
        if mandate is None:
            raise HTTPException(409, "supplementary_policy_unavailable")
        stage_value, scope_value, _scope_round = gate_supplementary_scope(
            state, gate_for_target,
        )
        try:
            validate_supplementary_admission(
                state, actor="user", mandate=mandate,
                budget_scope_value=scope_value,
            )
        except SupplementaryBudgetError as exc:
            raise HTTPException(409, exc.code) from exc

        from backend.services.lineage_visibility import current_lineage_id

        request_text = str(body.request_text or "")[:2000]
        request_digest = _supplementary_request_digest(state, body, request_text)
        request_id = f"supp_{uuid.uuid4().hex[:12]}"
        request_scope_id = f"supp_scope_{uuid.uuid4().hex[:12]}"
        result_data = {
            "request_id": request_id,
            "target": str(body.target or ""),
            "status": "queued",
            "budget_scope": scope_value,
        }
        transaction = StateTransaction(state)
        try:
            charge = admit_supplementary_charge(
                state,
                request_id=request_id,
                gate=gate_for_target,
                actor="user",
                delegated_by="user",
                gate_instance_id=str(body.gate_instance_id or ""),
                run_scope_id=request_scope_id,
                settlement_scope_id=request_scope_id,
                source="supplementary_route",
                mandate=mandate,
                stage=stage_value,
                budget_scope_value=scope_value,
            )
            request_map = _supplementary_request_map(state)
            request_map[request_id] = {
                "request_id": request_id,
                "decision_id": "",
                "request_text": request_text,
                "target": str(body.target or ""),
                "round_number": int(getattr(state, "current_round", 0) or 0),
                "request_scope_id": request_scope_id,
                "status": "queued",
                "adata_source": None,
                "source_selection_signature": None,
                "adata_source_preparation_id": None,
                "charge_id": charge.id,
                "charge_actor": "user",
                "charge_counts_toward_budget": False,
                "budget_scope": charge.budget_scope,
                "stage": charge.stage,
                "plan_id": charge.plan_id,
                "plan_version": charge.plan_version,
                "dispatch_id": charge.dispatch_id,
                "gate_instance_id": str(body.gate_instance_id or ""),
                "presentation_revision": body.presentation_revision,
                "client_request_id": str(
                    body.client_request_id or ""
                ).strip(),
                "client_lineage_id": current_lineage_id(state),
                "client_request_digest": request_digest,
                "request_text_digest": hashlib.sha256(
                    request_text.encode("utf-8")
                ).hexdigest(),
                "client_result": dict(result_data),
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(),
                "error_summary": None,
            }
            sandbox_state = dict(getattr(state, "sandbox_state", None) or {})
            sandbox_state["supplementary_requests_v1"] = request_map
            state.sandbox_state = sandbox_state
            # §7.2.2: admission and the retirement of the display the user was
            # looking at are the same durable fact.  After this save the old
            # revision refuses answers and timers; the request keeps the
            # execution authority the gate will pick up when it wakes.
            from backend.services.supplementary_authority import (
                retire_for_supplement,
            )

            retire_for_supplement(
                context,
                request_id=request_id,
                gate=gate_for_target,
                instance_id=body.gate_instance_id,
                presentation_revision=context.get("presentation_revision"),
                lineage_id=current_lineage_id(state),
            )
            saved = await async_save_session(session_id, state, force=True)
            if saved is not True:
                raise RuntimeError("session save refused")
        except asyncio.CancelledError as exc:
            transaction.rollback(exc)
            if not durable_state_commit_confirmed(exc):
                # The request is not durably admitted; undo the in-memory
                # charge but let cancellation reach the caller instead of
                # turning it into an HTTP error.
                raise
            # The request is on disk. Wake the parked gate and publish the
            # cache exactly as the success path does, then propagate the
            # marked cancellation.
            workflow.signal_supplementary_analysis(
                request_id, body.target, request_id=request_id,
            )
            await _update_session_cache(session_id, state)
            raise
        except SupplementaryBudgetError as exc:
            transaction.rollback()
            raise HTTPException(409, exc.code) from exc
        except HTTPException:
            transaction.rollback()
            raise
        except Exception:
            # Admission and its request record are one durable fact: a failed
            # save must not leave a charge (or a queue signal) behind.
            transaction.rollback()
            raise HTTPException(
                503, "Could not persist the supplementary request",
            )

        # The request is on disk. Wake the gate that is still parked on this
        # HITL point synchronously, before any further await: a cache refresh
        # failure or a cancellation after this point must not strand a request
        # the user was already charged for. The signal is deduplicated by
        # request_id, so a live re-drive cannot enqueue it twice.
        workflow.signal_supplementary_analysis(
            request_id, body.target, request_id=request_id,
        )
        await _update_session_cache(session_id, state)

    return APIResponse(
        success=True,
        message="Supplementary analysis started",
        data=result_data,
    )


@router.post("/{session_id}/choose-direction")
async def choose_direction(session_id: str, request: Request, body: DirectionChoice):
    """User chooses research direction(s) for innovation phase after exploration report"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    # P1-9: serialize read-modify-save with concurrent mutators on this session.
    async with get_receipt_lock(session_id), get_session_lock(session_id):
        return await _choose_direction_locked(session_id, user_id, body)


async def _choose_direction_locked(session_id: str, user_id: str, body: DirectionChoice):
    state = await require_session_ownership(session_id=session_id, user_id=user_id)
    click_digest = _route_click_digest({
        "direction": str(body.direction or ""),
        "directions": [
            dict(item) for item in (body.directions or [])
            if isinstance(item, dict)
        ],
        "let_pi_decide": bool(body.let_pi_decide),
        "origin": getattr(body, "origin", None),
        "hard_wait_confirmed": bool(getattr(body, "hard_wait_confirmed", False)),
    })
    # One click, one result: replay the durable answer before everything else.
    # The same route serves the direction and integration displays, and applying
    # a selection moves the phase, so both gates' receipts are consulted.
    for candidate in ("direction", "integration"):
        replay = _route_click_replay(state, candidate, body, click_digest)
        if replay is not None:
            return replay
    _ensure_writable(state)

    # The phase repair, the gate context, the decision, this click's receipt and
    # the consumer handoff are one forced save; a refused save leaves the
    # session exactly as it was and wakes nobody.
    transaction = StateTransaction(state)
    workflow = None
    cache_updated = False
    try:
        if state.status != TaskStatus.WAITING_INPUT:
            raise HTTPException(status_code=400, detail="Session is not waiting for input")
        post_exploration_phase_drift = (
            state.current_round == 1
            and state.analysis_phase == AnalysisPhase.EXPLORATION
            and state.exploration_report is not None
            and not state.user_chosen_direction
            and not state.user_chosen_directions
        )
        if post_exploration_phase_drift:
            logger.warning(
                "[%s] Repairing post-exploration direction gate phase drift "
                "(EXPLORATION -> INNOVATION)",
                session_id,
            )
            state.analysis_phase = AnalysisPhase.INNOVATION
        exploration_gate = (
            state.current_round == 1
            and state.analysis_phase == AnalysisPhase.INNOVATION
            and not state.user_chosen_direction
        )
        integration_gate = (state.analysis_phase == AnalysisPhase.INTEGRATION)
        if not (exploration_gate or integration_gate):
            raise HTTPException(
                status_code=400,
                detail=("This endpoint is only valid at a direction selection gate "
                        "(post-exploration or integration). For mid-analysis input use "
                        "/supplementary-analysis or /human-input."),
            )
        from backend.services.gate_presentation import presentation_error

        code = presentation_error(
            state,
            "integration" if integration_gate else "direction",
            origin=getattr(body, "origin", None),
            gate_instance_id=getattr(body, "gate_instance_id", None),
            presentation_revision=getattr(body, "presentation_revision", None),
        )
        if code:
            raise HTTPException(409, code)
        if getattr(body, "origin", None) == "client_countdown":
            # The timer allowlist of the direction/integration gates only carries
            # explicit selections, and the gate's default timeout behavior (let PI
            # decide / continue) is produced by the workflow, not by this route.
            # A browser countdown may not submit a selection on the user's behalf.
            raise HTTPException(409, "countdown_not_allowed")
        hard_error = _native_gate_hard_wait_error(
            state,
            "integration" if integration_gate else "direction",
            hard_wait_confirmed=body.hard_wait_confirmed,
        )
        if hard_error:
            raise HTTPException(409, hard_error)
        if integration_gate and (body.direction and not body.directions):
            # Single direction string not allowed at integration gate;
            # use directions list, let_pi_decide, or /finalize-from-integration.
            raise HTTPException(
                status_code=400,
                detail="At the integration gate, select explicit new directions (list) or let PI decide.",
            )

        has_direction_choice = bool(body.let_pi_decide or body.direction or body.directions)
        if not has_direction_choice:
            raise HTTPException(
                status_code=400,
                detail="No direction provided: specify direction, directions list, or let_pi_decide",
            )

        gate_kind = "integration" if integration_gate else "direction"
        gate_ctx = gate_context(state, gate_kind)
        if body.let_pi_decide and gate_ctx.get("supplementary_budget_blocked"):
            raise HTTPException(409, "supplementary_budget_blocked")
        if effective_gate_mode(state, gate_kind) != "legacy":
            row = _nonlegacy_open_row(state, gate_kind)
            if row is None:
                row = _answered_gate_row(
                    state, gate_kind, body.gate_instance_id,
                )
            if row is None:
                raise HTTPException(409, "no open gate escalation")
            if body.let_pi_decide:
                answer_action = {"action": "let_pi_decide"}
            else:
                selections = (
                    list(body.directions) if body.directions
                    else [{"direction": body.direction, "notes": ""}]
                )
                answer_action = {
                    "action": "select",
                    "selections": selections,
                    "decision_outcome": "selected",
                }
            return await _answer_escalation_locked(
                session_id, state, row,
                action=answer_action,
                origin=body.origin, hard_wait_confirmed=bool(body.hard_wait_confirmed),
                client_request_id=body.client_request_id, native_click=(body, click_digest),
            )

        if integration_gate:
            existing_rec = find_open_integration_record(state)
            round_number = (
                existing_rec.round_number
                if existing_rec is not None else state.current_round
            )
            record_stage = (
                existing_rec.phase if existing_rec is not None else "integration"
            )
        else:
            existing_rec = get_or_open_direction_record(
                state, round_number=state.current_round, phase="exploration",
            )
            round_number = existing_rec.round_number
            record_stage = existing_rec.phase

        if body.let_pi_decide:
            answer_action = {"action": "let_pi_decide"}
        else:
            raw_selections = (
                list(body.directions) if body.directions
                else [{"direction": body.direction, "notes": ""}]
            )
            answer_action = {
                "action": "select",
                "selections": raw_selections,
                "decision_outcome": "selected",
            }

        ensure_gate_context(
            state,
            gate_kind,
            round_number=round_number,
            stage=record_stage,
        )
        copy_restored_gate_snapshot(state, gate_kind)
        decision_id = (
            existing_rec.decision_id
            if existing_rec is not None and existing_rec.decision_id
            else uuid.uuid4().hex
        )
        apply_gate_action(
            state,
            gate_kind,
            answer_action,
            actor="user",
            decision_id=decision_id,
            effective_context=gate_context(state, gate_kind),
            legacy_single_direction=(
                body.direction
                if not body.directions and body.direction else None
            ),
        )
        if body.directions and len(body.directions) > 0:
            logger.info(
                f"[{session_id}] Multi-direction mode: "
                f"{len(body.directions)} directions, max_rounds={state.max_rounds}"
            )

        async with _state_lock:
            workflow = workflows.get(session_id)
        if not workflow:
            from backend.constants import (
                GATE_DIRECTION_SELECTION,
                GATE_INTEGRATION_SELECTION,
            )
            from backend.workflow.restore_targets import (
                prepare_restored_semantic_action,
            )

            expected_gate = (
                GATE_INTEGRATION_SELECTION
                if integration_gate
                else GATE_DIRECTION_SELECTION
            )
            prepare_restored_semantic_action(
                state,
                expected_gate=expected_gate,
            )
            # Arm the exact gate owner in the same save as the decision/submit.
            await _arm_cold_answer_redrive(
                state,
                gate=gate_kind,
                context=gate_context(state, gate_kind),
                decision_id=decision_id,
                source="cold_choose_direction",
            )
        else:
            # The workflow may still be copying a large decision snapshot before
            # it reaches `_wait_for_user_input` and consumes this signal.  The
            # direction is already validated and owned by this route, so keeping
            # the authoritative status at WAITING_INPUT during that copy invites a
            # duplicate submission and makes the UI look unresponsive.
            await mark_gate_action_received(state)

        direction_count = len(body.directions) if body.directions else (1 if body.direction else 0)
        message = (
            f"Direction selected: {'PI decides' if body.let_pi_decide else f'{direction_count} direction(s)'}"
        )
        data = _record_route_click(
            state, gate_kind, body, click_digest,
            decision_id=decision_id,
            action_kind="let_pi_decide" if body.let_pi_decide else "select",
            message=message,
        )
        await _update_session_cache(session_id, state)
        cache_updated = True
        if await async_save_session(session_id, state, force=True) is not True:
            raise OSError("session state save was refused")
    except BaseException as exc:
        committed = durable_state_commit_confirmed(exc)
        transaction.rollback(exc)
        if cache_updated:
            await _update_session_cache(session_id, state)
        if committed:
            # The decision and its receipt are durable; wake the owner the
            # success path wakes before propagating the marked cancellation.
            if workflow:
                _notify_applied_native_click(workflow, state, gate_kind)
            else:
                await notify_reconnect(session_id)
            raise
        if isinstance(exc, HTTPException):
            raise
        if not isinstance(exc, Exception):
            raise
        logger.exception(
            "[%s] Could not persist the direction selection", session_id,
        )
        raise HTTPException(
            503,
            "Could not persist the direction selection; the session was not "
            "reconnected.",
        ) from exc

    if workflow:
        _notify_applied_native_click(workflow, state, gate_kind)
        await send_gate_action_received(session_id, state, "direction_selected")
    else:
        await notify_reconnect(session_id)
    return APIResponse(
        success=True,
        message=message,
        data=data,
    )


@router.post("/{session_id}/finalize-from-integration")
async def finalize_from_integration(
    session_id: str,
    request: Request,
    body: Optional[IntegrationFinalizeRequest] = None,
):
    """User stops the integration loop and proceeds to the final report."""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_receipt_lock(session_id), get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        body = body or IntegrationFinalizeRequest()
        gate = "integration"
        click_digest = _route_click_digest({
            "action": "finalize",
            "origin": body.origin,
            "hard_wait_confirmed": bool(body.hard_wait_confirmed),
        })
        # A lost response is replayed before the phase/status gate: after the
        # first click the session is already GENERATING_REPORT.
        replay = _route_click_replay(state, gate, body, click_digest)
        if replay is not None:
            return replay
        _ensure_writable(state)
        if not (state.analysis_phase == AnalysisPhase.INTEGRATION
                and state.status == TaskStatus.WAITING_INPUT):
            raise HTTPException(
                status_code=400,
                detail="finalize-from-integration is only valid at the integration gate.",
            )
        from backend.services.gate_presentation import presentation_error

        code = presentation_error(
            state, "integration",
            origin=getattr(body, "origin", None),
            gate_instance_id=getattr(body, "gate_instance_id", None),
            presentation_revision=getattr(body, "presentation_revision", None),
        )
        if code:
            raise HTTPException(409, code)
        if getattr(body, "origin", None) == "client_countdown":
            # Finalize is an explicit user decision; the integration gate's
            # default timeout behavior is produced by the workflow, never by a
            # browser countdown.
            raise HTTPException(409, "countdown_not_allowed")
        hard_error = _native_gate_hard_wait_error(
            state, "integration",
            hard_wait_confirmed=body.hard_wait_confirmed,
        )
        if hard_error:
            raise HTTPException(409, hard_error)
        if effective_gate_mode(state, "integration") != "legacy":
            row = _nonlegacy_open_row(state, "integration")
            if row is None:
                row = _answered_gate_row(
                    state, "integration", body.gate_instance_id,
                )
            if row is None:
                raise HTTPException(409, "no open integration escalation")
            return await _answer_escalation_locked(
                session_id, state, row,
                action={"action": "finalize"},
                origin=body.origin, hard_wait_confirmed=bool(body.hard_wait_confirmed),
                client_request_id=body.client_request_id, native_click=(body, click_digest),
            )

        # §6.8.1: the finalize decision, this click's receipt,
        # ``final_report_requested``, GENERATING_REPORT and the ``cold_report``
        # intent are one forced save.  A refused save changes nothing and the
        # reconnect only happens after it succeeded.
        transaction = StateTransaction(state)
        workflow = None
        try:
            # A required-snapshot failure at the integration gate leaves both
            # conditions above intact — the gate parks on WAITING_INPUT and never
            # touches `analysis_phase` — so the guard above cannot see it. Without
            # this check `signal_continue()` below releases the same
            # `_continue_event` `/human-input` was blocked from touching, the
            # integration gate consumes `final_report_requested`, and the graph runs
            # to a COMPLETED final report with the gate still armed. Nothing between
            # here and `generate_final_report` rechecks it, so this endpoint is the
            # only place the fail-closed contract can still hold.
            state.final_report_requested = True
            existing = find_open_integration_record(state)
            ensure_gate_context(
                state,
                "integration",
                round_number=(
                    existing.round_number
                    if existing is not None else state.current_round
                ),
                stage=(
                    existing.phase
                    if existing is not None else "integration"
                ),
            )
            copy_restored_gate_snapshot(state, "integration")
            decision_id = (
                existing.decision_id
                if existing is not None and existing.decision_id
                else uuid.uuid4().hex
            )
            result = apply_gate_action(
                state, "integration", {"action": "finalize"},
                actor="user", decision_id=decision_id,
                effective_context=gate_context(state, "integration"),
            )
            assert result.record is not None
            async with _state_lock:
                workflow = workflows.get(session_id)
            if workflow:
                await mark_gate_action_received(state)
            else:
                # A cold finalize authorizes report generation directly.  The
                # intent and the finalize decision share this one forced save; the
                # reconnect below is a notification, not a second write.
                await _arm_cold_report(
                    state,
                    gate="integration",
                    context=gate_context(state, "integration"),
                    decision_id=decision_id,
                    source="cold_finalize_from_integration",
                )
            data = _record_route_click(
                state, gate, body, click_digest,
                decision_id=decision_id,
                message="Finalizing: proceeding to the final report",
            )
            await _update_session_cache(session_id, state)
            if await async_save_session(session_id, state, force=True) is not True:
                raise OSError("session state save was refused")
        except BaseException as exc:
            committed = durable_state_commit_confirmed(exc)
            transaction.rollback(exc)
            await _update_session_cache(session_id, state)
            if committed:
                # The finalize and its intent are durable; wake the owner the
                # success path wakes, then propagate the marked cancellation.
                if workflow:
                    _notify_applied_native_click(workflow, state, gate)
                else:
                    await notify_reconnect(session_id)
                raise
            if isinstance(exc, HTTPException):
                raise
            if not isinstance(exc, Exception):
                raise
            logger.exception(
                "[%s] Could not persist the finalize request", session_id,
            )
            raise HTTPException(
                503,
                "Could not persist the finalize request; the session was not "
                "reconnected.",
            ) from exc

        if workflow:
            _notify_applied_native_click(workflow, state, gate)
            await send_gate_action_received(
                session_id, state, "integration_finalize_received",
            )
        else:
            await notify_reconnect(session_id)
        return APIResponse(
            success=True,
            message="Finalizing: proceeding to the final report",
            data=data,
        )


@router.post("/{session_id}/request-input")
async def request_human_input(session_id: str, request: Request):
    """Request human input (called by workflow when needing guidance)"""
    user_id = getattr(request.state, "user_id", "")
    # P1-9: serialize the flag flip with other mutators.
    async with get_receipt_lock(session_id), get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        _ensure_writable(state)
        state.human_input_requested = True

    await send_analysis_json(session_id, {
                "type": "human_input_requested",
                "content": "System is requesting human guidance",
                "timestamp": datetime.now().isoformat()
    })

    return APIResponse(success=True, message="Human input requested")


def _prepare_gate_for_state(state) -> str:
    """The native gate a stopped session is parked at, if any."""
    pointer = (state.pending_gate_context or {}).get("_active") or {}
    active = str(pointer.get("gate") or "")
    for gate, status in _WAIT_STATUS_BY_GATE.items():
        if state.status != status:
            continue
        if gate in ("plan_review", "plan_revision"):
            return _current_plan_gate(state)
        context = gate_context(state, gate)
        if active == gate and context:
            return gate
        if context and not context.get("terminal_recorded"):
            return gate
    return ""


def _native_prepare_data(
    state,
    gate: str,
    *,
    live: bool,
    prepared: bool,
    created: bool,
    reason: str = "",
    retry_after_ms: Optional[int] = None,
) -> dict:
    """One response shape: identity, protocol, and the matching dialog body.

    The body (plan, trigger detail, sample conflicts, wait facts) is read from
    the same saved state as the identity, so the user can never see content
    from one presentation while submitting the identity of another.
    """
    from backend.services.gate_presentation import presentation_material
    from backend.services.supplementary_authority import (
        merge_resume_projection, supplementary_resume_projection,
    )

    data = merge_resume_projection(
        dict(state.public_gate_protocol(live=live)),
        supplementary_resume_projection(state, gate, live=bool(live)),
    )
    data.update({
        "prepared": bool(prepared),
        "created": bool(created),
        "live": bool(live),
        "gate": gate,
        "identity_gate": gate,
        "presentation_ready": bool(prepared),
        "state_version": int(getattr(state, "state_version", 0) or 0),
        "lineage_id": str(
            getattr(state, "restore_branch_id", None) or "main"
        ),
        "material": presentation_material(state, gate),
    })
    if reason:
        data["reason"] = reason
    if retry_after_ms is not None:
        data["retry_after_ms"] = int(retry_after_ms)
    return data


@router.post("/{session_id}/deadline/extend")
async def extend_deadline(session_id: str, request: Request, body: DeadlineExtensionRequest):
    """Extend the exact displayed countdown by one captured positive window."""
    from backend.services.gate_decisions import parse_utc_datetime
    from backend.services.gate_receipts import ROUTE_RECEIPT_LIMIT
    from backend.services.supplementary_authority import presentation_retired
    from backend.workflow.gate_protocol import pause_in_progress

    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    async with get_receipt_lock(session_id), get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        _ensure_writable(state)
        identity = {**body.model_dump(mode="json"), "session_id": session_id,
                    "lineage_id": state.restore_branch_id or "main"}
        key = str(body.client_request_id)
        receipts = (state.pending_gate_context or {}).get("_deadline_extensions", {})
        previous = receipts.get(key)
        if previous:
            if previous["identity"] != identity:
                raise HTTPException(409, "client_request_id_conflict")
            return APIResponse(success=True, message="Deadline extended", data=previous["result"])
        if pause_in_progress(workflows.get(session_id), state):
            raise HTTPException(409, "deadline_paused")
        protocol = state.public_gate_protocol()
        row = open_escalation(state)
        context = gate_context(state, protocol["gate"]) if protocol["gate"] else {}
        same_native = bool(context and (not row or
                           (row.gate == protocol["gate"] and row.gate_instance_id == protocol["instance_id"])))
        if row is not None:
            if (row.id != body.escalation_id or row.question_revision != body.question_revision
                    or row.publication_pending or row.resolution_phase
                    or row.gate_instance_id != body.gate_instance_id):
                raise HTTPException(409, "stale_question")
            await _validate_free_text_target(state, row)
            if row.category in {"hard", "authority"} or row.hard_trigger or row.paused_remaining_seconds is not None:
                raise HTTPException(409, "deadline_unavailable")
            deadline = row.deadline_at
            window = row.timeout_seconds if row.timeout_seconds is not None else row.soft_timeout_seconds
        else:
            if body.escalation_id or body.question_revision is not None or not same_native:
                raise HTTPException(409, "stale_presentation")
            from backend.constants import WaitInputReason
            if (state.wait_input_reason in tuple(WaitInputReason)
                    or context.get("round_number") != state.current_round
                    or protocol["mode"] != "legacy" or not protocol["presentation_ready"]
                    or state.status != _WAIT_STATUS_BY_GATE.get(body.gate)):
                raise HTTPException(409, "deadline_unavailable")
            deadline = parse_utc_datetime(context.get("deadline_at"))
            window = context.get("wait_seconds")
        if same_native:
            if (protocol["gate"] != body.gate or protocol["instance_id"] != body.gate_instance_id
                    or protocol["presentation_revision"] != body.presentation_revision
                    or protocol["hard_wait"] or protocol.get("requires_explicit_user") or protocol["answer_state"]
                    or context.get("terminal_recorded") or context.get("presentation_resolved")
                    or context.get("stop_recorded") or context.get("paused_remaining_seconds") is not None
                    or presentation_retired(context)):
                raise HTTPException(409, "stale_presentation")
        elif body.gate is not None or body.presentation_revision is not None:
            raise HTTPException(409, "stale_presentation")
        from backend.services.research_mandate import blocking_reasons
        reasons = blocking_reasons(state, row if row else {**context, "gate": body.gate})
        if any(reason["requires_human"] for reason in reasons):
            raise HTTPException(409, "deadline_unavailable")
        if deadline is None or not isinstance(window, int) or window <= 0:
            raise HTTPException(409, "deadline_unavailable")
        deadline = deadline.replace(tzinfo=deadline.tzinfo or timezone.utc)
        if body.observed_deadline != deadline:
            raise HTTPException(409, "stale_deadline")
        if deadline <= utcnow():
            raise HTTPException(409, "deadline_expired")
        new_deadline = deadline + timedelta(seconds=window)
        result = {**body.model_dump(mode="json"), "deadline_at": new_deadline.isoformat()}
        transaction = StateTransaction(state)
        try:
            receipts = {**receipts, key: {"identity": identity, "result": result}}
            # An evicted old click cannot apply again: observed_deadline must
            # still match the current authoritative deadline on a fresh write.
            state.pending_gate_context["_deadline_extensions"] = dict(list(receipts.items())[-ROUTE_RECEIPT_LIMIT:])
            if row:
                row.deadline_at = new_deadline
            if same_native and (not row or context.get("deadline_at")):
                context["deadline_at"] = result["deadline_at"]
            await state.increment_version()
            await require_session_write(async_save_session(session_id, state, force=True))
        except BaseException as exc:
            transaction.rollback(exc)
            if not durable_state_commit_confirmed(exc) and isinstance(exc, Exception):
                raise HTTPException(503, "Could not persist the extended deadline") from exc
            raise
        await _update_session_cache(session_id, state)
        await _send_gate_state_sync(session_id, state, "gate_deadline_extended")
        return APIResponse(success=True, message="Deadline extended", data=result)


@router.post("/{session_id}/gate-presentation/prepare")
async def prepare_gate_presentation_route(session_id: str, request: Request):
    """Idempotently republish a cold gate presentation without touching /load.

    Reads the durable receipt state, so it takes the same per-session receipt
    lock (before the session lock) as acceptance/withdrawal/application.
    """

    async with get_receipt_lock(session_id):
        return await _prepare_gate_presentation_locked(session_id, request)


async def _prepare_gate_presentation_locked(
    session_id: str, request: Request,
):
    user_id = getattr(request.state, "user_id", "")
    async with get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        # Read-only on purpose until a mutation is actually needed.  A page
        # that already has a received-but-unapplied answer calls prepare only
        # to refresh ``resume_required``; that response must also work for a
        # legacy read-only structured session (T5 §8.1.3).
        workflow = workflows.get(session_id)
        live = workflow_consumer_is_active(workflow)
        gate = _prepare_gate_for_state(state)
        # A persisted answer identifies its own gate even if the active pointer moved.
        owner_gate = pending_gate(state)
        if owner_gate in _WAIT_STATUS_BY_GATE and _WAIT_STATUS_BY_GATE[owner_gate] == state.status:
            gate = owner_gate
        elif not live and state.status == TaskStatus.WAITING_INPUT:
            from backend.services.gate_presentation import unpublished_final_round_gate
            from backend.services.restart_intent import waiting_gate_start_action
            if waiting_gate_start_action(state) == "hold":
                gate = unpublished_final_round_gate(state) or gate
        if not gate or live:
            projection = state.public_gate_protocol(live=live)
            if projection.get("supplementary_request_id"):
                return APIResponse(
                    success=True, message="Supplementary analysis pending",
                    data={**projection, "prepared": False, "created": False, "live": live},
                )
        if not gate:
            return APIResponse(
                success=True,
                message="No native gate presentation to prepare",
                data={
                    "prepared": False,
                    "reason": "not_waiting_at_native_gate",
                    "gate": None,
                    "state_version": int(
                        getattr(state, "state_version", 0) or 0
                    ),
                },
            )
        pending = pending_gate_answer(state, gate)

        if live:
            data = _native_prepare_data(
                state, gate,
                live=True,
                prepared=True,
                created=False,
            )
            if pending is not None:
                # The answer is already durable; the live consumer will apply
                # it, so nothing is republished and no Resume is required.
                data["answer_state"] = ANSWER_RECEIVED
                data["resume_required"] = False
                return APIResponse(
                    success=True,
                    message="Gate answer already received",
                    data=data,
                )
            # Identity, not protocol readiness, is what an answer binds to.
            # A gate that created its context but has not published a
            # revision yet must be reported as pending.
            live_ready = data.get("presentation_revision") is not None
            if not live_ready:
                # The workflow is between creating the gate and publishing its
                # identity.  The client must wait for that identity rather than
                # mark itself ready and submit into a 409.
                data.update({
                    "prepared": False,
                    "created": False,
                    "presentation_ready": False,
                    "reason": "presentation_pending",
                    "retry_after_ms": 250,
                })
                return APIResponse(
                    success=True,
                    message="Gate presentation pending",
                    data=data,
                )
            data["presentation_ready"] = True
            return APIResponse(
                success=True, message="Live gate presentation", data=data,
            )

        from backend.services.supplementary_authority import (
            bind_legacy_retirement, retirement_of,
            supplementary_resume_projection,
        )

        # §7.2.4 (decision E6): a display retired by a supplementary request is
        # not re-presented.  The cold page is told the exact owner and starts it
        # with one automatic Resume.  An old pre-retirement legacy request is
        # bound here, in this one save, so it has the same durable evidence as
        # a request admitted by this build.
        projection = supplementary_resume_projection(state, gate)
        if projection is not None:
            bound = None
            if retirement_of(gate_context(state, gate)) is None:
                _ensure_writable(state)
                transaction = StateTransaction(state)
                bound = bind_legacy_retirement(state, gate)
                if bound is not None:
                    try:
                        await state.increment_version()
                        await require_session_write(async_save_session(session_id, state, force=True))
                    except BaseException as exc:
                        transaction.rollback(exc)
                        if not isinstance(exc, Exception):
                            raise
                        raise HTTPException(503, "Could not persist the supplementary retirement") from exc
                    await _update_session_cache(session_id, state)
            data = _native_prepare_data(
                state, gate,
                live=False,
                prepared=False,
                created=bound is not None,
                reason="supplementary_pending",
            )
            data["answer_state"] = "supplementary_pending"
            return APIResponse(
                success=True,
                message="Supplementary analysis pending",
                data=data,
            )

        if pending is not None:
            # Received-but-not-applied: return the existing identity and body
            # without publishing a new revision, and tell a cold page that it
            # must start the consumer exactly once.
            data = _native_prepare_data(
                state, gate,
                live=False,
                prepared=True,
                created=False,
            )
            data["answer_state"] = ANSWER_RECEIVED
            data["resume_required"] = True
            return APIResponse(
                success=True,
                message="Gate answer already received",
                data=data,
            )

        supplementary_owner = _retired_supplementary_owner(
            state, gate, gate_context(state, gate),
        )
        if supplementary_owner:
            # A retired supplementary request is already the owner of this
            # presentation.  Read-only prepare reports it; it never opens a
            # second presentation for the same gate (T5 §8.1.3).
            data = _native_prepare_data(
                state, gate,
                live=False,
                prepared=True,
                created=False,
            )
            data["answer_state"] = "supplementary_pending"
            data["resume_required"] = True
            data["supplementary_request_id"] = supplementary_owner
            return APIResponse(
                success=True,
                message="Supplementary request already pending",
                data=data,
            )

        before = copy.deepcopy(state.pending_gate_context or {})
        previous_version = int(getattr(state, "state_version", 0) or 0)
        previous_sync_timestamp = getattr(
            state, "last_sync_timestamp", None,
        )
        previous_updated_at = getattr(state, "updated_at", None)
        # Only now can this request mutate (republish a presentation).  Live
        # and pending branches above are deliberately read-only.
        _ensure_writable(state)
        try:
            _, created = prepare_stopped_gate(state, gate)
            context = gate_context(state, gate)
            marked_ready = False
            if (
                context is not None
                and context.get("escalation_id")
                and not context.get("protocol_ready")
            ):
                # A crash between the "not ready" save and the in-memory
                # "ready" flip left the durable copy answering 409
                # "decision is not durably published"; cold prepare is the
                # only chance to re-publish that bit.
                mark_gate_protocol_ready(
                    state,
                    gate,
                    ready=True,
                    escalation_id=context.get("escalation_id"),
                    question_revision=context.get("question_revision"),
                    instance_id=context.get("instance_id"),
                )
                marked_ready = True
            if created or marked_ready:
                # The version must advance in the same forced save so the
                # client can order a republished presentation against a
                # message or prepare response that was already in flight.
                await state.increment_version()
                save_result = await async_save_session(
                    session_id, state, force=True,
                )
                if save_result is not True:
                    raise RuntimeError("gate presentation save was skipped")
                await _update_session_cache(session_id, state)
        except BaseException:
            state.pending_gate_context = before
            state.state_version = previous_version
            state.last_sync_timestamp = previous_sync_timestamp
            state.updated_at = previous_updated_at
            logger.exception(
                "Failed to prepare gate presentation for %s", session_id,
            )
            raise HTTPException(
                status_code=500,
                detail="Gate presentation could not be prepared",
            )

        data = _native_prepare_data(
            state, gate,
            live=False,
            prepared=True,
            created=created,
        )
        return APIResponse(
            success=True, message="Gate presentation prepared", data=data,
        )


def _plan_answer_extra(body):
    """Fields of one plan click that are part of its durable identity."""
    return {
        "origin": getattr(body, "origin", None),
        "hard_wait_confirmed": bool(
            getattr(body, "hard_wait_confirmed", False)
        ),
        # The plan the click was displayed for is part of the answer: the same
        # request id sent for a different plan is a conflict, not a replay.
        "plan_id": str(getattr(body, "plan_id", None) or ""),
    }


def _plan_review_receipt_digest(body, action_payload, receipt_text):
    return receipt_answer_digest(
        text=receipt_text,
        action=dict(action_payload),
        extra=_plan_answer_extra(body),
    )


def _plan_row_receipt_digest(
    action_payload, *, origin, plan_id, hard_wait_confirmed,
):
    """The receipt identity one escalation-backed plan click records.

    The structured answer surface and the native plan-review route must agree
    on this digest, otherwise a retry through the other surface cannot find
    the applied receipt it already owns.
    """
    return receipt_answer_digest(
        text=str(dict(action_payload).get("user_input") or ""),
        action=dict(action_payload),
        extra={
            "origin": origin,
            "plan_id": str(plan_id or ""),
            "hard_wait_confirmed": bool(hard_wait_confirmed),
        },
    )


def _plan_row_replay(state, row, body, *, live, text_digest=None):
    """Replay the original receipt, including after another plan has been published."""
    if row.status != "answered":
        return None
    gate = row.gate
    candidates = answer_receipts(state, gate)
    pending = pending_answer_for_escalation(state, gate, row.id)
    if pending:
        candidates.append(pending)
    for receipt in reversed(candidates):
        if (receipt.get("session_id") != str(state.id)
                or receipt.get("lineage_id") != receipt_lineage_id(state)
                or receipt.get("instance_id") != row.gate_instance_id):
            continue
        linked = receipt.get("escalation_id") or (receipt.get("extra") or {}).get("escalation_id")
        if linked and linked != row.id:
            continue
        if not linked:
            # Old compact receipts dropped the row id. They may be replayed
            # only when a unique answered row on that instance matches the
            # retained action. Ambiguous history cannot decide a newer row.
            action = receipt.get("action") or {}
            matches = [r.id for r in state.escalations if r.gate == gate
                       and r.gate_instance_id == row.gate_instance_id and r.status == "answered"
                       and action and all((r.answer or {}).get(k) == v for k, v in action.items())]
            if matches != [row.id]:
                continue
        if receipt.get("state") not in (ANSWER_APPLIED, ANSWER_RECEIVED):
            continue
        if (body.expected_gate_instance_id != row.gate_instance_id
                or body.presentation_revision != receipt.get("presentation_revision")
                or (body.client_request_id or None) != (receipt.get("client_request_id") or None)):
            raise HTTPException(409, "stale_presentation")
        if text_digest is not None:
            if (row.answer or {}).get("interpreted_by") != "co_pi" or row.last_free_text_digest != text_digest:
                raise HTTPException(409, "conflicting answer")
            action = receipt["action"]
        else:
            if (row.answer or {}).get("interpreted_by") == "co_pi":
                raise HTTPException(409, "conflicting answer")
            action = body.action
            if body.option_index is not None:
                if action is not None or not 0 <= body.option_index < len(row.question.options):
                    raise HTTPException(422, "choose one valid answer")
                action = row.question.options[body.option_index].action
            if not isinstance(action, dict):
                raise HTTPException(422, "choose one valid answer")
            action = _sanitize_gate_action(state, gate, action)
        digest = _plan_row_receipt_digest(
            action, origin=body.origin, plan_id=receipt.get("plan_id"),
            hard_wait_confirmed=body.hard_wait_confirmed,
        )
        if digest != receipt.get("digest"):
            raise HTTPException(409, "client_request_id_conflict")
        if not getattr(body, "client_request_id", None) and not (
            receipt_matches_current_presentation(state, gate, receipt)
        ):
            # The no-id legacy contract replays only the identical display.
            raise HTTPException(409, "stale_presentation")
        data = _receipt_response_data(state, gate, receipt, live=live)
        if receipt.get("result") is not None:
            data["result"] = receipt["result"]
        message = "Answer already received" if receipt["state"] == ANSWER_RECEIVED else "Answer already applied"
        return APIResponse(success=True, message=message, data=data)
    return None


def _record_plan_review_answer(
    state, gate, body, *, digest, receipt_text, action_payload, actor,
    decision_id=None,
):
    """Queue the click's durable receipt, including who/what confirmed it."""
    extra = _plan_answer_extra(body)
    answer = record_pending_answer(
        state,
        gate,
        instance_id=getattr(body, "gate_instance_id", None),
        presentation_revision=getattr(
            body, "presentation_revision", None,
        ),
        digest=digest,
        text=receipt_text,
        action=action_payload,
        actor=actor,
        client_request_id=getattr(body, "client_request_id", None),
        decision_id=decision_id,
        extra=extra,
    )
    answer["origin"] = extra["origin"]
    answer["hard_wait_confirmed"] = extra["hard_wait_confirmed"]
    return answer


def _plan_gate_for_answer(state) -> str:
    """The plan gate this click addresses, preferring the active instance.

    ``_current_plan_gate`` only recognises ``plan_revision`` while the session
    is still waiting.  A retry after the worker moved on must still find the
    revision presentation it was bound to, so the active pointer wins whenever
    it names a plan gate.
    """
    gate, context = active_gate_context(state)
    if gate in _PLAN_GATE_KINDS and context:
        return gate
    return _current_plan_gate(state)


def _plan_answer_plan_error(state, gate, body) -> str:
    """Reject a click that names a different plan than the presentation.

    A request naming an older instance is the native row's replay to verify
    against its own durable answer; only the live instance is compared here.
    """
    supplied = str(getattr(body, "plan_id", None) or "")
    if not supplied:
        return ""
    context = gate_context(state, gate)
    target = str(getattr(body, "gate_instance_id", None) or "")
    if target and str(context.get("instance_id") or "") != target:
        return ""
    expected = str(
        context.get("presentation_plan_id") or context.get("plan_id") or ""
    )
    if expected and supplied != expected:
        return "stale_presentation_plan"
    return ""


def _plan_gate_row(state, gate, body):
    """The escalation row this click addresses, answered replays included.

    The request's displayed instance is authoritative.  Without one, only the
    active presentation of that gate is eligible; a historical row from an
    unrelated instance must never be replayed or answered.
    """
    target = str(getattr(body, "gate_instance_id", None) or "")
    if not target:
        active, context = active_gate_context(state)
        if active == gate and context:
            target = str(context.get("instance_id") or "")
    if not target:
        return _nonlegacy_open_row(state, gate)
    for row in reversed(getattr(state, "escalations", None) or []):
        if row.gate != gate or row.status == "withdrawn":
            continue
        if str(row.gate_instance_id or "") != target:
            continue
        if row.status in {"open", "answered", "timed_out"}:
            return row
    return None


def _answered_plan_row(state, body):
    """An answered native row for exactly this request, if any."""
    if not str(getattr(body, "gate_instance_id", None) or ""):
        gate = _plan_gate_for_answer(state)
        row = _plan_gate_row(state, gate, body)
        if row is not None and row.status == "answered":
            return gate, row
        return gate, None
    for gate in ("plan_review", "plan_revision"):
        row = _plan_gate_row(state, gate, body)
        if row is not None and row.status == "answered":
            return gate, row
    return _plan_gate_for_answer(state), None


def _plan_review_receipt_lookup(state, *, body, digest):
    """Find a receipt for this click on either plan presentation gate.

    A retried click must replay after the worker, a later presentation or a
    withdrawal moved the session on, so both plan gates are checked.  Without a
    client request id the receipt store still requires an exact
    session/lineage/presentation match; an empty id is never a wildcard.  A
    conflict from the other gate is accepted only for the same
    ``client_request_id``: an unrelated historical instance on the other gate
    must not block a distinct action on the current presentation.
    """
    current = _plan_gate_for_answer(state)
    other = "plan_revision" if current == "plan_review" else "plan_review"
    fallback = None
    for gate in (current, other):
        lookup = lookup_answer_receipt(
            state,
            gate,
            instance_id=getattr(body, "gate_instance_id", None),
            presentation_revision=getattr(
                body, "presentation_revision", None,
            ),
            digest=digest,
            client_request_id=getattr(body, "client_request_id", None),
        )
        if lookup.action == RECEIPT_REPLAY:
            return gate, lookup
        if lookup.action == RECEIPT_CONFLICT and (
            gate == current or lookup.code == "client_request_id_conflict"
        ):
            return gate, lookup
        if fallback is None:
            fallback = (gate, lookup)
    return fallback


def _plan_review_receipt_status(receipt) -> str:
    """The plain HTTP outcome of one plan receipt.

    ``received`` says the answer is durable (and, for a modify, may already
    have been applied as revision feedback).  ``approved`` is reserved for an
    applied approve/skip; a withdrawn answer is never reported as approved.
    """
    if str(receipt.get("state") or "") != ANSWER_APPLIED:
        return "received"
    result = receipt.get("result")
    result = result if isinstance(result, dict) else {}
    action = receipt.get("action")
    action = action if isinstance(action, dict) else {}
    if result.get("applied") is False:
        return "received"
    if result.get("outcome") == "proceed":
        return "approved"
    kind = str(result.get("action") or action.get("action") or "")
    return "approved" if kind in {"approve", "skip"} else "received"


def _plan_review_response_data(
    state, gate, receipt, *, live, continuation_started=False,
):
    data = _receipt_response_data(
        state, gate, receipt, live=live,
        continuation_started=continuation_started,
    )
    data["status"] = _plan_review_receipt_status(receipt)
    return data


async def _fail_plan_review_transition(session_id, state, transaction, exc):
    """Roll back one plan transition and preserve its real error class."""
    transaction.rollback(exc)
    await _update_session_cache(session_id, state)
    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, ValueError):
        # The receipt store's constraint errors (e.g. answer_pending) are
        # conflicts the client can resolve, not a persistence failure.
        raise HTTPException(409, str(exc)) from exc
    logger.exception("[%s] Could not persist the plan review answer", session_id)
    raise HTTPException(
        status_code=503,
        detail="Plan review could not be durably received",
    ) from exc


async def _save_plan_review_transition(
    session_id, state, transaction, *, increment_version=True,
):
    """Force the one durable save a plan receipt or decision needs."""
    try:
        if increment_version:
            await state.increment_version()
        saved = await async_save_session(session_id, state, force=True)
        if saved is not True:
            raise OSError("session state save was refused")
    except asyncio.CancelledError as exc:
        transaction.rollback(exc)
        if not durable_state_commit_confirmed(exc):
            raise
        # The receipt is durable: publish the cache like the success path and
        # keep the commit marker on the cancellation.
        await _update_session_cache(session_id, state)
        raise
    except BaseException as exc:
        await _fail_plan_review_transition(
            session_id, state, transaction, exc,
        )
    await _update_session_cache(session_id, state)


async def _commit_plan_review_receipt(
    session_id, state, gate, body, *, digest, receipt_text,
    action_payload, actor, decision_id=None, decision_id_factory=None,
):
    """Record the click and make it durable before any consumer is woken."""
    transaction = StateTransaction(state)
    try:
        if decision_id is None and decision_id_factory is not None:
            decision_id = decision_id_factory()
        answer = _record_plan_review_answer(
            state, gate, body,
            digest=digest,
            receipt_text=receipt_text,
            action_payload=action_payload,
            actor=actor,
            decision_id=decision_id,
        )
    except asyncio.CancelledError as exc:
        # No save has happened yet, so the recorded click has to be undone.
        transaction.rollback(exc)
        raise
    except BaseException as exc:
        await _fail_plan_review_transition(
            session_id, state, transaction, exc,
        )
    await _save_plan_review_transition(session_id, state, transaction)
    return answer


async def _arm_cold_plan_restart(state, action, *, gate, decision_id=None) -> None:
    """Arm the only node a reconnect may enter for this cold plan decision.

    The intent, its successor and the audited decision are committed by the
    caller in one forced save.  ``restore_resume_*`` keeps its snapshot-restore
    meaning; a cold plan decision no longer writes those fields (PLAN §6.6.3).
    When the successor cannot be determined the caller rolls the whole decision
    back and answers 409 instead of writing an answer that cannot continue.
    """
    state.pre_pause_status = None
    await _arm_cold_plan_decision(
        state,
        action,
        gate=gate,
        decision_id=decision_id,
        source="cold_plan_review_route",
    )


@router.post("/{session_id}/plan-review")
async def submit_plan_review(session_id: str, request: Request, body: PlanReviewRequest):
    """Submit user's review decision for an analysis plan."""
    from backend.services.gate_receipts import mark_answer_applied

    user_id = getattr(request.state, "user_id", "")
    # The per-session receipt lock is acquired before the session lock: receipt
    # acceptance, the gate consumer and withdrawal share it, and the state-sync
    # callback uses the same order.  No pending answer is held outside it.
    async with get_receipt_lock(session_id):
        # P1-9: serialize plan-state mutation with other mutators on this session.
        sess_lock = get_session_lock(session_id)
        async with sess_lock:
            state = await require_session_ownership(
                session_id=session_id, user_id=user_id,
            )
            action = body.action
            user_input = _UNSAFE_PATTERN.sub('', body.user_input) if body.user_input else ""
            # A browser countdown only reproduces the frozen default action; the
            # resulting decision belongs to the server timer, not to the user.
            countdown = body.origin == "client_countdown"
            actor = "timer" if countdown else "user"
            receipt_text = user_input if action == "modify" else ""
            action_payload = {"action": action}
            if action == "modify":
                action_payload["user_input"] = user_input
            digest = _plan_review_receipt_digest(
                body, action_payload, receipt_text,
            )

            # Idempotency and same-display conflicts are answered before any
            # status, writability or terminal check: a lost response must still
            # return its original result after the session moved on, and a
            # second different answer may not overwrite the first.
            plan_gate, lookup = _plan_review_receipt_lookup(
                state, body=body, digest=digest,
            )
            if lookup is not None and lookup.action == RECEIPT_REPLAY:
                if not getattr(body, "client_request_id", None) and not (
                    receipt_matches_current_presentation(
                        state, plan_gate, lookup.receipt or {},
                    )
                ):
                    raise HTTPException(409, "stale_presentation")
                async with _state_lock:
                    replay_live = workflow_consumer_is_active(
                        workflows.get(session_id)
                    )
                return APIResponse(
                    success=True,
                    message="Plan review already received",
                    data=_plan_review_response_data(
                        state, plan_gate, lookup.receipt or {},
                        live=replay_live,
                    ),
                )
            if lookup is not None and lookup.action == RECEIPT_CONFLICT:
                raise HTTPException(409, lookup.code)

            _ensure_writable(state)

            plan_gate = _plan_gate_for_answer(state)
            async with _state_lock:
                workflow = workflows.get(session_id)
            consumer_live = workflow_consumer_is_active(workflow)
            if not consumer_live:
                workflow = None

            # A native escalation row is its own durable authority.  An
            # answered row replays before the status check because the worker
            # may already have moved the session on after a lost response.
            replay_gate, replay_row = _answered_plan_row(state, body)
            if (
                replay_row is not None
                and effective_gate_mode(state, replay_gate) != "legacy"
            ):
                plan_error = _plan_answer_plan_error(
                    state, replay_gate, body,
                )
                if plan_error:
                    raise HTTPException(409, plan_error)
                action_payload = {"action": action}
                if action == "modify":
                    action_payload["user_input"] = user_input
                return await _answer_escalation_locked(
                    session_id, state, replay_row, action=action_payload,
                    origin=body.origin, client_request_id=body.client_request_id,
                    hard_wait_confirmed=body.hard_wait_confirmed,
                )

            if state.status != TaskStatus.WAITING_PLAN_REVIEW:
                raise HTTPException(
                    status_code=409,
                    detail="Session is not waiting for plan review",
                )

            presentation_error = _plan_presentation_error(
                state, plan_gate, body, live=consumer_live,
            )
            if presentation_error:
                raise HTTPException(
                    status_code=409,
                    detail=presentation_error,
                )
            plan_error = _plan_answer_plan_error(state, plan_gate, body)
            if plan_error:
                raise HTTPException(status_code=409, detail=plan_error)
            if effective_gate_mode(state, plan_gate) != "legacy":
                row = _plan_gate_row(state, plan_gate, body)
                if row is None:
                    raise HTTPException(409, "no open plan escalation")
                action_payload = {"action": action}
                if action == "modify":
                    action_payload["user_input"] = user_input
                # The durable escalation row is the authority for a nonlegacy
                # plan gate: the shared structured path already force-saves
                # the complete answer and its intent, so no second pending
                # receipt may be queued for a worker to apply again.
                return await _answer_escalation_locked(
                    session_id, state, row, action=action_payload,
                    origin=body.origin, client_request_id=body.client_request_id,
                    hard_wait_confirmed=body.hard_wait_confirmed,
                )

            if not workflow:
                if action == "modify":
                    # A cold modify has no workflow to interpret it yet.  The
                    # receipt is durable and the session stays at the gate
                    # until a Resume starts the consumer.
                    answer = await _commit_plan_review_receipt(
                        session_id, state, plan_gate, body,
                        digest=digest,
                        receipt_text=receipt_text,
                        action_payload=action_payload,
                        actor=actor,
                    )
                    return APIResponse(
                        success=True,
                        message="Plan revision request received",
                        data=_plan_review_response_data(
                            state, plan_gate, answer, live=False,
                        ),
                    )

                if state.current_plan is None:
                    raise HTTPException(
                        status_code=404,
                        detail=(
                            "No plan available to approve. "
                            "Resume the session first."
                        ),
                    )
                if not gate_context(state, plan_gate):
                    begin_gate_context(
                        state,
                        plan_gate,
                        round_number=state.current_round,
                        stage=str(
                            getattr(state.current_plan, "stage", "") or ""
                        ),
                        plan_id=str(
                            getattr(state.current_plan, "id", "") or ""
                        ),
                    )
                # A cold explicit approve/skip applies synchronously: the
                # receipt, the audited decision, the plan approval and the
                # dispatch intent are one forced, rollbackable commit.  Only
                # after it reaches disk may the cold owner be paused/restarted.
                transaction = StateTransaction(state)
                try:
                    decision_id = gate_decision_id(
                        state, plan_gate,
                        "timer" if countdown else "terminal",
                    )
                    answer = _record_plan_review_answer(
                        state, plan_gate, body,
                        digest=digest,
                        receipt_text=receipt_text,
                        action_payload=action_payload,
                        actor=actor,
                        decision_id=decision_id,
                    )
                    if (
                        str(
                            getattr(state, "plan_format", "structured")
                        ) == "text"
                        and state.current_plan is not None
                    ):
                        from backend.services.gate_decisions import (
                            effective_gate_mandate,
                        )
                        from backend.services.plan_approval import (
                            PlanCohortTriggerError,
                            PlanHostIntegrityError,
                            PlanScopeApprovalError,
                            complete_text_plan_approval,
                        )

                        context = gate_context(state, plan_gate)
                        mandate = effective_gate_mandate(state, plan_gate)
                        allow_legacy_plan_approval = (
                            str(
                                getattr(
                                    state.current_plan, "status", "",
                                )
                            ) == "approved"
                            and getattr(
                                state.current_plan,
                                "scope_contract_version", None,
                            ) is None
                        )
                        try:
                            prepare_plan_approval(
                                state, state.current_plan,
                                allow_legacy_approved=(
                                    allow_legacy_plan_approval
                                ),
                            )
                            complete_text_plan_approval(
                                state,
                                state.current_plan,
                                actor=actor,
                                decision_id=decision_id,
                                mandate=mandate,
                                planning_stage=str(
                                    context.get("stage")
                                    or getattr(
                                        state.current_plan, "stage", "",
                                    )
                                    or "full"
                                ),
                                escalation_id=(
                                    getattr(
                                        escalation_for_gate(
                                            state, plan_gate,
                                        ),
                                        "id", None,
                                    )
                                ),
                                allow_legacy_approved=(
                                    allow_legacy_plan_approval
                                ),
                            )
                        except PlanHostIntegrityError as exc:
                            raise HTTPException(
                                409,
                                {
                                    "code": getattr(exc, "code", "")
                                    or "plan_lineage_unresolved",
                                    "message": str(exc),
                                    "return_to_gate": True,
                                },
                            ) from exc
                        except PlanCohortTriggerError as exc:
                            raise HTTPException(
                                422,
                                {
                                    "message": str(exc),
                                    "trigger": exc.trigger,
                                },
                            ) from exc
                        except PlanScopeApprovalError as exc:
                            raise HTTPException(
                                409,
                                {
                                    "code": exc.code,
                                    "message": str(exc),
                                    "missing": list(exc.decision.missing),
                                    "available_sources": list(
                                        exc.decision.available_sources
                                    ),
                                    "return_to_gate": True,
                                },
                            ) from exc
                        except PlanPreparationError as exc:
                            raise HTTPException(422, str(exc)) from exc
                    try:
                        apply_gate_action(
                            state,
                            plan_gate,
                            {"action": action},
                            actor=actor,
                            decision_id=decision_id,
                            effective_context=gate_context(
                                state, plan_gate,
                            ),
                        )
                    except GateActionError as exc:
                        raise HTTPException(422, str(exc)) from exc
                    receipt = mark_answer_applied(
                        state,
                        plan_gate,
                        answer,
                        decision_id=decision_id,
                        result={
                            "action": action,
                            "plan_id": str(
                                getattr(state.current_plan, "id", "") or ""
                            ),
                        },
                    )
                    # The reconnect boundary belongs to the same commit as
                    # the approval and its dispatch intent.  If this process
                    # dies before the socket is restarted, the reconnect
                    # resumes the dispatched plan exactly once.
                    await _arm_cold_plan_restart(
                        state, {"action": action}, gate=plan_gate, decision_id=decision_id,
                    )
                except asyncio.CancelledError as exc:
                    transaction.rollback(exc)
                    raise
                except BaseException as exc:
                    await _fail_plan_review_transition(
                        session_id, state, transaction, exc,
                    )
                await _save_plan_review_transition(
                    session_id, state, transaction, increment_version=False,
                )
                await notify_reconnect(session_id)
                return APIResponse(
                    success=True,
                    message="Plan review applied",
                    data=_plan_review_response_data(
                        state, plan_gate, receipt, live=False,
                    ),
                )

            # The live answer is first only a durable receipt: the session
            # stays waiting and the gate's own consumer applies it.  The
            # workflow is woken after, and only after, that save.
            plan_commit_cancel: asyncio.CancelledError | None = None
            try:
                answer = await _commit_plan_review_receipt(
                    session_id, state, plan_gate, body,
                    digest=digest,
                    receipt_text=receipt_text,
                    action_payload=action_payload,
                    actor=actor,
                    decision_id_factory=(
                        None if action == "modify"
                        else lambda: gate_decision_id(
                            state, plan_gate,
                            "timer" if countdown else "terminal",
                        )
                    ),
                )
            except asyncio.CancelledError as exc:
                if not durable_state_commit_confirmed(exc):
                    raise
                # The receipt is durable. Wake the gate's consumer exactly as
                # the success path does before the marked cancellation leaves.
                answer = pending_gate_answer(state, plan_gate)
                plan_commit_cancel = exc

            plan_event = getattr(workflow, "_plan_review_event", None)
            if isinstance(plan_event, asyncio.Event):
                plan_event.set()
                accepted = True
            elif countdown:
                accepted = workflow.signal_plan_review(
                    action, user_input, origin="client_countdown",
                )
            else:
                accepted = workflow.signal_plan_review(action, user_input)
            if accepted is False:
                # The receipt is already durable and is the answer of record;
                # a stale in-memory action slot cannot revoke it.  The gate
                # consumer applies the receipt against this presentation.
                logger.info(
                    "[%s] Plan receipt persisted while the workflow already "
                    "held a plan review action", session_id,
                )
            if plan_commit_cancel is not None:
                raise plan_commit_cancel
            await send_gate_action_received(
                session_id, state, "plan_review_received",
            )
            return APIResponse(
                success=True,
                message=f"Plan review action '{action}' received",
                data=_plan_review_response_data(
                    state, plan_gate, answer, live=True,
                    continuation_started=bool(accepted),
                ),
            )


@router.post("/{session_id}/species-input")
async def species_input(session_id: str, request: Request, body: SpeciesInputRequest):
    """Answer the frozen species prompt with an explicit submit or skip."""
    user_id = getattr(request.state, "user_id", "")
    async with get_receipt_lock(session_id), get_session_lock(session_id):
        state = await require_session_ownership(session_id=session_id, user_id=user_id)
        _ensure_writable(state)
        if (state.status != TaskStatus.WAITING_SPECIES_INPUT
                and not (state.status == TaskStatus.RUNNING and (state.species_input_info or {}).get("answered"))):
            raise HTTPException(status_code=400, detail="Session is not waiting for species input")

        current = (
            dict(state.species_input_info)
            if isinstance(state.species_input_info, dict) else {}
        )
        current_prompt_id = str(current.get("prompt_id") or "")
        if not current_prompt_id:
            raise HTTPException(
                status_code=409,
                detail="No frozen species prompt is open for this session",
            )
        if not body.prompt_id:
            raise HTTPException(
                status_code=409,
                detail="prompt_id is required for species input",
            )
        if str(body.prompt_id) != current_prompt_id:
            raise HTTPException(
                status_code=409,
                detail="Species prompt has changed; answer the current prompt",
            )

        async with _state_lock:
            workflow = workflows.get(session_id)
        if not workflow:
            raise HTTPException(status_code=404, detail="No active workflow")

        answer_text = (body.input or "") if body.action == "submit" else ""
        committed_cancellation = None
        if current.get("answered"):
            if not (body.client_request_id
                    and current.get("client_request_id") == body.client_request_id
                    and current.get("answer_action") == body.action
                    and current.get("answer_input", "") == answer_text):
                raise HTTPException(409, "Species input has already been accepted")
        else:
            transaction = StateTransaction(state)
            state.species_input_info = {
                **current, "answered": True, "answer_action": body.action,
                "answer_input": answer_text, "client_request_id": body.client_request_id,
            }
            await mark_gate_action_received(state)
            try:
                await require_session_write(async_save_session(session_id, state, force=True))
            except BaseException as exc:
                if not durable_state_commit_confirmed(exc):
                    transaction.rollback(exc)
                    if isinstance(exc, Exception):
                        raise HTTPException(503, "Could not save species input") from exc
                    raise
                committed_cancellation = exc
        workflow.signal_species_input(
            answer_text, action=body.action, prompt_id=current_prompt_id,
            client_request_id=body.client_request_id,
        )
        try:
            await send_gate_action_received(session_id, state, "species_input_received")
        finally:
            if committed_cancellation is not None:
                raise committed_cancellation
    return APIResponse(success=True, message="Species input received")


def _proposal_response(proposal):
    return APIResponse(success=True, message="Confirm the interpreted decision", data={
        "status": "needs_confirmation", "proposal": proposal,
    })


async def _propose_text_if_needed(session_id, state, row, action, text, scope):
    from backend.services.text_answer_proposal import high_impact, build_proposal
    if not high_impact(row, action):
        return None
    try:
        proposal = build_proposal(state, row, action, text, scope)
    except (ValueError, GateActionError) as exc:
        raise HTTPException(422, str(exc)) from exc
    transaction = StateTransaction(state)
    try:
        row.pending_text_proposal = proposal
        await state.increment_version()
        await require_session_write(async_save_session(session_id, state, force=True))
    except BaseException as exc:
        transaction.rollback(exc)
        if not durable_state_commit_confirmed(exc) and isinstance(exc, Exception):
            raise HTTPException(503, "Could not persist the proposed decision") from exc
        raise
    await _update_session_cache(session_id, state)
    await _send_gate_state_sync(session_id, state, "gate_text_confirmation")
    return _proposal_response(proposal)


def _confirmed_text_body(state, row, body):
    from backend.services.text_answer_proposal import high_impact, proposal_scope, validated_proposal_action
    previous = row.answer or {}
    proposal = (previous.get("confirmed_proposal") if row.status == "answered" else row.pending_text_proposal) or {}
    text = str(body.text or "")
    digest = answer_digest({"text": text})
    scope = proposal.get("scope") or {}
    if (not isinstance(scope, dict) or not text.strip() or body.action is not None or body.option_index is not None or body.origin != "user"
            or not body.client_request_id or proposal.get("token") != body.confirmation_token
            or scope.get("session_id") != str(state.id) or scope.get("lineage_id") != (state.restore_branch_id or "main")
            or scope.get("text_digest") != digest or scope.get("escalation_id") != row.id
            or scope.get("question_revision") != body.expected_question_revision
            or scope.get("gate_instance_id") != body.expected_gate_instance_id
            or scope.get("presentation_revision") != body.presentation_revision):
        raise HTTPException(409, "stale_text_proposal")
    if row.status == "answered":
        if (previous.get("confirmed_proposal_token") != body.confirmation_token
                or previous.get("confirmation_request_id") != body.client_request_id):
            raise HTTPException(409, "stale_text_proposal")
    elif row.status != "open" or proposal_scope(state, row, digest) != scope:
        raise HTTPException(409, "stale_text_proposal")
    action = proposal.get("action")
    if not isinstance(action, dict) or proposal.get("action_digest") != answer_digest(action) or not high_impact(row, action):
        raise HTTPException(409, "stale_text_proposal")
    if row.status == "open":
        try:
            action = validated_proposal_action(state, row, action)
        except ValueError as exc:
            raise HTTPException(409, "stale_text_proposal") from exc
    return body.model_copy(update={"text": None, "action": action}), {
        "text": text, "interpreted_by": "co_pi", "last_free_text_digest": answer_digest(text),
        "confirmed_proposal": proposal,
        "confirmed_proposal_token": body.confirmation_token, "confirmation_request_id": body.client_request_id,
    }


@router.post("/{session_id}/escalations/{escalation_id}/answer")
async def answer_escalation(
    session_id: str, escalation_id: str, request: Request,
    body: EscalationAnswerRequest,
):
    """Answer one durable gate escalation, live or cold."""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    if body.text is None or body.confirmation_token:
        async with get_receipt_lock(session_id), get_session_lock(session_id):
            state = await require_session_ownership(
                session_id=session_id, user_id=user_id,
            )
            row = _find_escalation(state, escalation_id)
            confirmed_text = None
            if body.confirmation_token:
                body, confirmed_text = _confirmed_text_body(state, row, body)
            _check_reopened_question(row, body)
            option_replay = _replay_option_receipt(state, row, body)
            if option_replay is not None:
                await _retry_host_answer(session_id, state, row)
                return option_replay
            # T5 §8.2.2: a retried structured click is answered from its
            # durable receipt *before* the presentation/row/status guards.
            # A lost response may arrive after the row was applied or after a
            # successor presentation was published; the original result is
            # still that click's one result.  Legacy requests without a
            # client_request_id are limited to the identical live display.
            replay = _lookup_structured_replay(state, row, body)
            if replay is not None:
                if replay.action == RECEIPT_REPLAY:
                    async with _state_lock:
                        replay_live = workflow_consumer_is_active(
                            workflows.get(session_id)
                        )
                    data = _receipt_response_data(
                        state, row.gate, replay.receipt or {},
                        live=replay_live,
                    )
                    if replay.receipt is not None and replay.receipt.get(
                        "result"
                    ) is not None:
                        data["result"] = replay.receipt["result"]
                    return APIResponse(
                        success=True,
                        message=(
                            "Answer already received"
                            if replay.code == ANSWER_RECEIVED
                            else "Answer already applied"
                        ),
                        data=data,
                    )
                raise HTTPException(409, replay.code)
            if (
                body.expected_question_revision is not None
                and int(row.question_revision) != int(body.expected_question_revision)
            ) or (
                body.expected_gate_instance_id
                and str(row.gate_instance_id or "")
                != str(body.expected_gate_instance_id)
            ):
                raise HTTPException(409, "the decision changed before answering")
            subcontext = (row.result_summary or {}).get("subcontext")
            special_branch = (
                subcontext in {
                    "integration_readiness",
                    "integration_conclusion_readiness",
                    "run_budget",
                }
                or row.context in {"mid_batch", "batch_review"}
            )
            if special_branch:
                identity_error = _native_gate_identity_error(
                    state, row,
                    origin=body.origin,
                    expected_gate_instance_id=body.expected_gate_instance_id,
                    presentation_revision=body.presentation_revision,
                )
                if identity_error:
                    raise HTTPException(409, identity_error)
            if subcontext == "integration_readiness":
                return await _answer_integration_readiness_locked(
                    session_id, state, row,
                    answer_extra=confirmed_text, click_body=body, option_index=body.option_index, action=body.action,
                )
            if (
                (row.result_summary or {}).get("subcontext")
                == "integration_conclusion_readiness"
            ):
                return await _answer_integration_conclusion_readiness_locked(
                    session_id, state, row,
                    answer_extra=confirmed_text, click_body=body, option_index=body.option_index, action=body.action,
                )
            if (row.result_summary or {}).get("subcontext") == "run_budget":
                return await _answer_run_budget_locked(
                    session_id, state, row,
                    answer_extra=confirmed_text, click_body=body, option_index=body.option_index, action=body.action,
                )
            if row.context == "mid_batch":
                return await _answer_mid_batch_locked(
                    session_id, state, row,
                    answer_extra=confirmed_text, click_body=body, option_index=body.option_index, action=body.action,
                )
            if row.context == "batch_review":
                return await _answer_batch_review_locked(
                    session_id, state, row, client_request_id=body.client_request_id,
                    answer_extra=confirmed_text, click_body=body, option_index=body.option_index, action=body.action,
                )
            if str(row.gate) in _PLAN_GATE_KINDS:
                async with _state_lock:
                    plan_workflow = workflows.get(session_id)
                replay = _plan_row_replay(state, row, body, live=workflow_consumer_is_active(plan_workflow))
                if replay is not None:
                    return replay
                plan_error = _plan_escalation_answer_error(
                    state, row, body,
                    live=workflow_consumer_is_active(plan_workflow),
                )
                if plan_error:
                    raise HTTPException(409, plan_error)
            answer_error = _native_gate_answer_error(
                state,
                row,
                option_index=body.option_index,
                action=body.action,
                origin=body.origin,
                expected_gate_instance_id=body.expected_gate_instance_id,
                presentation_revision=body.presentation_revision,
                hard_wait_confirmed=body.hard_wait_confirmed,
            )
            if answer_error:
                raise HTTPException(409, answer_error)
            return await _answer_escalation_locked(
                session_id, state, row,
                option_index=body.option_index, action=body.action, answer_extra=confirmed_text,
                origin=body.origin,
                hard_wait_confirmed=bool(body.hard_wait_confirmed),
                client_request_id=body.client_request_id,
            )
    text = " ".join(str(body.text or "").split())
    if not text:
        raise HTTPException(422, "text answer is empty")
    if body.option_index is not None or body.action is not None:
        raise HTTPException(422, "choose one answer form")
    text_digest = answer_digest(text)
    proposal_text = str(body.text)
    proposal_digest = answer_digest({"text": proposal_text})
    async with get_receipt_lock(session_id), get_session_lock(session_id):
        state = await require_session_ownership(
            session_id=session_id, user_id=user_id,
        )
        row = _find_escalation(state, escalation_id)
        _check_reopened_question(row, body)
        option_replay = _replay_option_receipt(state, row, body)
        if option_replay is not None:
            await _retry_host_answer(session_id, state, row)
            return option_replay
        # T5 §8.2: this exact free-text click replays its recorded result before
        # the row/question-revision/presentation guards, so a lost response is
        # still that click's one result after a successor was published.
        replay = await _free_text_receipt_replay(
            state, row, body, text_digest=text_digest, session_id=session_id,
        )
        if replay is not None:
            return replay
        if (
            body.expected_question_revision is not None
            and int(row.question_revision) != int(body.expected_question_revision)
        ) or (
            body.expected_gate_instance_id
            and str(row.gate_instance_id or "")
            != str(body.expected_gate_instance_id)
        ):
            raise HTTPException(409, "the decision changed before answering")
        if row.status != "answered":
            identity_error = _native_gate_identity_error(
                state, row,
                origin=body.origin,
                expected_gate_instance_id=body.expected_gate_instance_id,
                presentation_revision=body.presentation_revision,
                # Plan gates follow the same identity-first rule as the native
                # gates: stale text is rejected before the model interprets it.
                include_plan_gates=True,
            )
            if identity_error:
                raise HTTPException(409, identity_error)
            if str(getattr(row, "gate", "") or "") in _NATIVE_GATE_KINDS:
                hard_error = _native_gate_hard_wait_error(
                    state, row.gate,
                    hard_wait_confirmed=body.hard_wait_confirmed,
                )
                if hard_error:
                    raise HTTPException(409, hard_error)
        if row.status == "answered":
            from backend.services.restart_intent import HOST_ANSWER_NODES, host_answer_kind
            is_host_answer = host_answer_kind(row) in HOST_ANSWER_NODES
            accepted_text_digest = (
                (row.answer or {}).get("last_free_text_digest") if is_host_answer else None
            ) or row.last_free_text_digest
            if accepted_text_digest == text_digest:
                if is_host_answer:
                    await _retry_host_answer(session_id, state, row)
                if str(getattr(row, "gate", "") or "") in _PLAN_GATE_KINDS:
                    async with _state_lock:
                        live = workflow_consumer_is_active(workflows.get(session_id))
                    replay = _plan_row_replay(state, row, body, live=live, text_digest=text_digest)
                    if replay is not None:
                        return replay
                return APIResponse(
                    success=True, message="Answer already applied",
                    data=row.result_summary or {},
                )
            raise HTTPException(409, "conflicting answer")
        await _validate_free_text_target(state, row)
        if (
            row.last_free_text_digest == text_digest
            and row.followup_question
        ):
            return {
                "success": True,
                "data": {
                    "status": "needs_followup",
                    "escalation_id": row.id,
                    "followup_question": row.followup_question,
                },
            }
        from backend.services.text_answer_proposal import proposal_scope
        scope = proposal_scope(state, row, proposal_digest)
        previous_proposal = row.pending_text_proposal or {}
        if previous_proposal.get("scope") == scope:
            return _proposal_response(previous_proposal)
        async with _state_lock:
            workflow = workflows.get(session_id)
        cold_client = None
        pi_agent = (
            getattr(workflow, "pi_agent", None)
            if workflow is not None else None
        )
        if pi_agent is None:
            pi_agent, cold_client = await _cold_pi_agent(
                state, session_id, user_id,
            )
        from backend.workflow.gate_protocol import decision_gate_context

        gate_ctx = (
            decision_gate_context(state, row.gate)
            if row.gate
            and (row.result_summary or {}).get("subcontext")
            not in {"run_budget", "integration_conclusion_readiness"}
            else {
                "gate": None,
                "mandate": row.mandate_snapshot
                or getattr(state, "research_mandate", None),
                "round_number": int(row.round_number or 0),
                "stage": str(row.stage or ""),
            }
        )
        captured = {
            "row_id": row.id,
            "question_revision": row.question_revision,
            "gate_instance_id": row.gate_instance_id,
            "status": row.status,
            "free_text_followup_count": row.free_text_followup_count,
            "last_free_text_digest": row.last_free_text_digest,
        }

    try:
        interpreted = await pi_agent.interpret_escalation_answer(
            state, row, text, gate_context=gate_ctx,
        )
    finally:
        if cold_client is not None:
            try:
                provider = getattr(pi_agent, "_provider", None)
                if provider is not None:
                    await provider.cleanup()
            finally:
                await cold_client.close()

    async with get_receipt_lock(session_id), get_session_lock(session_id):
        state = await require_session_ownership(
            session_id=session_id, user_id=user_id,
        )
        row = _find_escalation(state, escalation_id)
        _check_reopened_question(row, body)
        current_proposal = row.pending_text_proposal or {}
        if (row.status == "open" and current_proposal.get("scope") == scope
                and proposal_scope(state, row, proposal_digest) == scope):
            return _proposal_response(current_proposal)
        if (
            proposal_scope(state, row, proposal_digest) != scope
            or current_proposal.get("token") != previous_proposal.get("token")
            or row.status != captured["status"]
            or row.question_revision != captured["question_revision"]
            or row.gate_instance_id != captured["gate_instance_id"]
            or row.free_text_followup_count
            != captured["free_text_followup_count"]
            or row.last_free_text_digest
            != captured["last_free_text_digest"]
        ):
            raise HTTPException(409, "the decision changed while interpreting")
        await _validate_free_text_target(state, row)
        if (
            row.last_free_text_digest == text_digest
            and row.followup_question
        ):
            return {
                "success": True,
                "data": {
                    "status": "needs_followup",
                    "escalation_id": row.id,
                    "followup_question": row.followup_question,
                },
            }
        action = None
        followup = None
        malformed = False
        if (row.result_summary or {}).get("subcontext") == "integration_readiness":
            if isinstance(interpreted, dict):
                option_index = interpreted.get("option_index")
                raw_action = interpreted.get("action")
                raw_followup = interpreted.get("followup_question")
                has_option = (
                    isinstance(option_index, int)
                    and not isinstance(option_index, bool)
                )
                has_action = isinstance(raw_action, dict) and bool(raw_action)
                has_followup = (
                    isinstance(raw_followup, str) and bool(raw_followup.strip())
                )
                malformed = sum((has_option, has_action, has_followup)) != 1
                if has_option:
                    if 0 <= option_index < len(row.question.options):
                        action = dict(row.question.options[option_index].action)
                    else:
                        # An out-of-range index is not a usable answer and is
                        # never executed as one.  It falls through to the
                        # clarification turn below (at most once), never to an
                        # option or action the user did not select.
                        malformed = True
                elif has_action:
                    if raw_action.get("action") in {
                        "retry_integration_readiness",
                        "integrate_available",
                        "stop_integration",
                    }:
                        action = dict(raw_action)
                    else:
                        malformed = True
                elif has_followup:
                    followup = raw_followup.strip()[:1000]
            else:
                malformed = True
            if action is not None and not malformed:
                preview = await _propose_text_if_needed(session_id, state, row, action, proposal_text, scope)
                if preview is not None:
                    return preview
                return await _answer_integration_readiness_locked(
                    session_id, state, row,
                    action=action,
                    answer_extra={"text": text, "interpreted_by": "co_pi"},
                )
            if row.free_text_followup_count >= 1:
                raise HTTPException(
                    422, "answer could not be interpreted after one follow-up",
                )
            transaction = StateTransaction(state)
            row.free_text_followup_count = 1
            row.question_revision += 1
            row.followup_question = (
                followup
                or "Choose one of the integration-readiness options, or restate the answer."
            )
            row.last_free_text_digest = text_digest
            await state.increment_version()
            try:
                await _update_session_cache(session_id, state)
                saved = await async_save_session(session_id, state, force=True)
                if saved is not True:
                    raise RuntimeError("session save refused")
            except BaseException as exc:
                transaction.rollback(exc)
                await _update_session_cache(session_id, state)
                raise HTTPException(503, "Could not persist the gate answer")
            await _send_gate_state_sync(
                session_id, state, "integration_readiness_followup",
            )
            return {
                "success": True,
                "data": {
                    "status": "needs_followup",
                    "escalation_id": row.id,
                    "followup_question": row.followup_question,
                },
            }
        if (
            (row.result_summary or {}).get("subcontext")
            == "integration_conclusion_readiness"
        ):
            if isinstance(interpreted, dict):
                option_index = interpreted.get("option_index")
                raw_action = interpreted.get("action")
                raw_followup = interpreted.get("followup_question")
                has_option = (
                    isinstance(option_index, int)
                    and not isinstance(option_index, bool)
                )
                has_action = isinstance(raw_action, dict) and bool(raw_action)
                has_followup = (
                    isinstance(raw_followup, str) and bool(raw_followup.strip())
                )
                malformed = sum((has_option, has_action, has_followup)) != 1
                if has_option and 0 <= option_index < len(row.question.options):
                    action = dict(row.question.options[option_index].action)
                elif has_option:
                    malformed = True
                elif has_action:
                    action = dict(raw_action)
                elif has_followup:
                    followup = raw_followup.strip()[:1000]
            else:
                malformed = True
            if malformed:
                action = None
                followup = None
            if action is not None:
                preview = await _propose_text_if_needed(session_id, state, row, action, proposal_text, scope)
                if preview is not None:
                    return preview
                return await _answer_integration_conclusion_readiness_locked(
                    session_id, state, row,
                    action=action,
                    answer_extra={
                        "text": text, "interpreted_by": "co_pi",
                        "last_free_text_digest": text_digest,
                    },
                )
            if row.free_text_followup_count >= 1:
                raise HTTPException(
                    422, "answer could not be interpreted after one follow-up",
                )
            transaction = StateTransaction(state)
            row.free_text_followup_count = 1
            row.question_revision = int(row.question_revision or 1) + 1
            row.followup_question = (
                followup
                or "Choose finalize with limitations or stop and report."
            )
            row.last_free_text_digest = text_digest
            await state.increment_version()
            try:
                await _update_session_cache(session_id, state)
                saved = await async_save_session(session_id, state, force=True)
                if saved is not True:
                    raise RuntimeError("session save refused")
            except BaseException as exc:
                transaction.rollback(exc)
                await _update_session_cache(session_id, state)
                raise HTTPException(503, "Could not persist the gate answer")
            from backend.services.escalations import acknowledge_host_questions

            acknowledge_host_questions(state)
            await _send_gate_state_sync(
                session_id, state,
                "integration_conclusion_readiness_followup",
            )
            return {
                "success": True,
                "data": {
                    "status": "needs_followup",
                    "escalation_id": row.id,
                    "followup_question": row.followup_question,
                },
            }
        if (row.result_summary or {}).get("subcontext") == "run_budget":
            if isinstance(interpreted, dict):
                option_index = interpreted.get("option_index")
                raw_action = interpreted.get("action")
                raw_followup = interpreted.get("followup_question")
                has_option = (
                    isinstance(option_index, int)
                    and not isinstance(option_index, bool)
                )
                has_action = isinstance(raw_action, dict) and bool(raw_action)
                has_followup = (
                    isinstance(raw_followup, str) and bool(raw_followup.strip())
                )
                malformed = sum((has_option, has_action, has_followup)) != 1
                if has_option and 0 <= option_index < len(row.question.options):
                    action = dict(row.question.options[option_index].action)
                elif has_option:
                    malformed = True
                elif has_action:
                    action = dict(raw_action)
                elif has_followup:
                    followup = raw_followup.strip()[:1000]
            else:
                malformed = True
            if malformed:
                action = None
                followup = None
            if action is not None:
                preview = await _propose_text_if_needed(session_id, state, row, action, proposal_text, scope)
                if preview is not None:
                    return preview
                return await _answer_run_budget_locked(
                    session_id, state, row,
                    action=action,
                    answer_extra={
                        "text": text, "interpreted_by": "co_pi",
                        "last_free_text_digest": text_digest,
                    },
                )
            if row.free_text_followup_count >= 1:
                raise HTTPException(
                    422, "answer could not be interpreted after one follow-up",
                )
            transaction = StateTransaction(state)
            row.free_text_followup_count = 1
            row.question_revision = int(row.question_revision or 1) + 1
            row.followup_question = (
                followup
                or "Choose one of the run-budget options, or restate the answer."
            )
            row.last_free_text_digest = text_digest
            await state.increment_version()
            try:
                await _update_session_cache(session_id, state)
                saved = await async_save_session(session_id, state, force=True)
                if saved is not True:
                    raise RuntimeError("session save refused")
            except BaseException as exc:
                transaction.rollback(exc)
                await _update_session_cache(session_id, state)
                raise HTTPException(503, "Could not persist the gate answer")
            from backend.services.escalations import acknowledge_host_questions

            acknowledge_host_questions(state)
            await _send_gate_state_sync(
                session_id, state, "run_budget_answer_followup",
            )
            return {
                "success": True,
                "data": {
                    "status": "needs_followup",
                    "escalation_id": row.id,
                    "followup_question": row.followup_question,
                },
            }
        if row.context == "mid_batch":
            if isinstance(interpreted, dict):
                option_index = interpreted.get("option_index")
                raw_action = interpreted.get("action")
                raw_followup = interpreted.get("followup_question")
                has_option = (
                    isinstance(option_index, int)
                    and not isinstance(option_index, bool)
                )
                has_action = isinstance(raw_action, dict) and bool(raw_action)
                has_followup = (
                    isinstance(raw_followup, str) and bool(raw_followup.strip())
                )
                malformed = sum((has_option, has_action, has_followup)) != 1
                if has_option and 0 <= option_index < len(row.question.options):
                    action = dict(row.question.options[option_index].action)
                elif has_option:
                    malformed = True
                elif has_action:
                    action = dict(raw_action)
                elif has_followup:
                    followup = raw_followup.strip()[:1000]
            else:
                malformed = True
            if malformed:
                action = None
                followup = None
            if action is not None:
                preview = await _propose_text_if_needed(session_id, state, row, action, proposal_text, scope)
                if preview is not None:
                    return preview
                return await _answer_mid_batch_locked(
                    session_id, state, row,
                    action=action,
                    text=text,
                    answer_extra={
                        "text": text, "interpreted_by": "co_pi",
                        "last_free_text_digest": text_digest,
                    },
                )
            if row.free_text_followup_count >= 1:
                raise HTTPException(
                    422, "answer could not be interpreted after one follow-up",
                )
            transaction = StateTransaction(state)
            row.free_text_followup_count = 1
            row.question_revision = int(row.question_revision or 1) + 1
            row.followup_question = (
                followup
                or "Choose one of the mid-batch options, or restate the answer."
            )
            row.last_free_text_digest = text_digest
            from backend.workflow.agent_nodes.mid_batch import (
                pending_mid_batch_park,
            )

            exact_park = pending_mid_batch_park(state)
            if exact_park is not None:
                # Clarification UI revision only; the original immutable
                # checkpoint question digest/runtime binding is unchanged.
                exact_park.question_revision = int(
                    exact_park.question_revision or 1
                ) + 1
            await state.increment_version()
            try:
                await _update_session_cache(session_id, state)
                saved = await async_save_session(session_id, state, force=True)
                if saved is not True:
                    raise RuntimeError("session save refused")
            except BaseException as exc:
                transaction.rollback(exc)
                await _update_session_cache(session_id, state)
                raise HTTPException(503, "Could not persist the gate answer")
            await _send_gate_state_sync(
                session_id, state, "mid_batch_answer_followup",
            )
            return {
                "success": True,
                "data": {
                    "status": "needs_followup",
                    "escalation_id": row.id,
                    "followup_question": row.followup_question,
                },
            }
        if row.context == "batch_review":
            if isinstance(interpreted, dict):
                option_index = interpreted.get("option_index")
                raw_action = interpreted.get("action")
                raw_followup = interpreted.get("followup_question")
                has_option = (
                    isinstance(option_index, int)
                    and not isinstance(option_index, bool)
                )
                has_action = isinstance(raw_action, dict) and bool(raw_action)
                has_followup = (
                    isinstance(raw_followup, str) and bool(raw_followup.strip())
                )
                malformed = sum((has_option, has_action, has_followup)) != 1
                if not malformed:
                    if has_option:
                        if 0 <= option_index < len(row.question.options):
                            action = dict(row.question.options[option_index].action)
                        else:
                            malformed = True
                    elif has_action:
                        action = _normalized_interpreted_batch_action(
                            state, row, dict(raw_action),
                        )
                    else:
                        followup = raw_followup.strip()[:1000]
            else:
                malformed = True
            if malformed:
                action = None
                followup = None
            if action is None and row.free_text_followup_count >= 1:
                raise HTTPException(
                    422,
                    detail={
                        "detail": "answer could not be interpreted after one follow-up",
                        "options": [
                            {"label": option.label, "action": option.action}
                            for option in row.question.options
                        ],
                    },
                )
            if action is None:
                transaction = StateTransaction(state)
                row.free_text_followup_count = 1
                row.followup_question = (
                    followup
                    or "Choose one of the listed options, or restate the answer."
                )
                row.last_free_text_digest = text_digest
                await state.increment_version()
                try:
                    await _update_session_cache(session_id, state)
                    await require_session_write(async_save_session(session_id, state, force=True))
                except BaseException as exc:
                    transaction.rollback(exc)
                    await _update_session_cache(session_id, state)
                    raise HTTPException(503, "Could not persist the gate answer")
                await _send_gate_state_sync(
                    session_id, state, "batch_review_answer_followup",
                )
                return {
                    "success": True,
                    "data": {
                        "status": "needs_followup",
                        "escalation_id": row.id,
                        "followup_question": row.followup_question,
                    },
                }
            preview = await _propose_text_if_needed(session_id, state, row, action, proposal_text, scope)
            if preview is not None:
                return preview
            return await _answer_batch_review_locked(
                session_id, state, row, client_request_id=body.client_request_id,
                action=action,
                answer_extra={
                    "text": text,
                    "interpreted_by": "co_pi",
                    "last_free_text_digest": text_digest,
                },
            )
        if isinstance(interpreted, dict):
            option_index = interpreted.get("option_index")
            raw_action = interpreted.get("action")
            raw_followup = interpreted.get("followup_question")
            has_option = (
                isinstance(option_index, int)
                and not isinstance(option_index, bool)
            )
            has_action = isinstance(raw_action, dict) and bool(raw_action)
            has_followup = (
                isinstance(raw_followup, str) and bool(raw_followup.strip())
            )
            malformed = sum((has_option, has_action, has_followup)) != 1
            if not malformed:
                if has_option:
                    if 0 <= option_index < len(row.question.options):
                        action = dict(row.question.options[option_index].action)
                    else:
                        malformed = True
                elif has_action:
                    candidate = _sanitize_gate_action(
                        state, row.gate, raw_action,
                    )
                    try:
                        validate_gate_action(
                            state, row.gate, candidate, actor="user",
                        )
                    except GateActionError:
                        malformed = True
                    else:
                        action = candidate
                else:
                    followup = raw_followup.strip()[:1000]
        else:
            malformed = True
        if malformed:
            action = None
            followup = None

        if (
            action is not None
            and action.get("action") == "approve"
            and _plan_gate_hard_wait(state, row)
        ):
            # D3/R5 §8.2: free text may ask for a change or a clarification,
            # but a hard plan can only be approved by the user's explicit
            # choice on the displayed option, with the hard-wait confirmation.
            # Refuse before touching the row so the same trigger, question and
            # feedback stay on screen.
            raise HTTPException(409, "hard_wait_confirmation_required")

        if action is None:
            if row.free_text_followup_count >= 1:
                raise HTTPException(
                    422,
                    detail={
                        "detail": "answer could not be interpreted after one follow-up",
                        "options": [
                            {"label": option.label, "action": option.action}
                            for option in row.question.options
                        ],
                    },
                )
            transaction = StateTransaction(state)
            row.free_text_followup_count = 1
            row.followup_question = (
                followup
                or "Choose one of the listed options, or restate the answer."
            )
            row.last_free_text_digest = text_digest
            await state.increment_version()
            try:
                await _update_session_cache(session_id, state)
                await require_session_write(async_save_session(session_id, state, force=True))
            except BaseException as exc:
                transaction.rollback(exc)
                await _update_session_cache(session_id, state)
                raise HTTPException(503, "Could not persist the gate answer")
            await _send_gate_state_sync(
                session_id, state, "gate_answer_followup",
            )
            return {
                "success": True,
                "data": {
                    "status": "needs_followup",
                    "escalation_id": row.id,
                    "followup_question": row.followup_question,
                },
            }

        preview = await _propose_text_if_needed(session_id, state, row, action, proposal_text, scope)
        if preview is not None:
            return preview
        return await _answer_escalation_locked(
            session_id, state, row,
            action=action,
            origin=body.origin,
            hard_wait_confirmed=body.hard_wait_confirmed,
            client_request_id=body.client_request_id,
            answer_extra={
                "text": text,
                "interpreted_by": "co_pi",
                "last_free_text_digest": text_digest,
            },
        )
