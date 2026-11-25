"""Shared authority for a legacy supplementary request (PLAN §7.2, T4).

A user's supplementary request *retires* the presentation that was on screen:
the display that asked the question has exactly one result, and that result is
"the supplementary analysis the user asked for".  From then on

* the retired revision refuses user answers and timers (``presentation_error``
  reports ``supplementary_in_progress``);
* the request keeps execution authority even when no workflow is live: a cold
  load projects ``resume_required`` / ``resume_reason`` / ``resume_target`` and
  the page starts the exact consumer with one automatic Resume;
* the queue rebuild, the cold projection and the gate's wake arbitration all
  reach the same verdict, because all three call
  :func:`supplementary_execution_authority`.

The authority checks read the session. Admission and successor publication
use the receipt lock and persist their changes before exposing a new display.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.services.gate_decisions import gate_context
from backend.services.lineage_visibility import current_lineage_id
from backend.services.supplementary_budget import (
    is_terminal_supplementary_status,
    supplementary_target_gate,
)

#: The context field §7.2.1 adds.  It replaces the generic
#: ``presentation_resolved`` marker for a display retired by a supplement, so
#: ``_boundary_resolved`` never mistakes it for an answered presentation.
RETIRED_FOR_SUPPLEMENT = "retired_for_supplement"
#: Set by the finish tail once the direction gate regenerated the report for
#: exactly this request (§7.2.3).
REPORT_REGENERATED_FOR = "report_regenerated_for"

RESUME_REASON_PENDING = "supplementary_pending"
RESUME_REASON_FINISHING = "supplementary_finishing"

PHASE_EXECUTE = "execute"
PHASE_REPORT = "report"
PHASE_PUBLISH = "publish"

ACCEPTED_RETIREMENT = "retirement"
ACCEPTED_INTENT = "restart_intent"
ACCEPTED_GATE_MATCH = "gate_match"
ACCEPTED_LEGACY_MATCH = "legacy_match"

#: Refused because more than one archived request could own the same display.
#: One spelling, shared by the authority, the queue rebuild's diagnostic and the
#: routes: two different literals for this case left the rebuild reporting the
#: generic "no longer at the semantic gate" reason for an ambiguous archive.
REASON_AMBIGUOUS_MATCH = "ambiguous_match"
#: Refused because every accepted evidence path failed (§3.7/§7.2.5).
REASON_NO_MATCHING_EVIDENCE = "no_matching_evidence"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def retirement_of(context: Any) -> Optional[Dict[str, Any]]:
    """The retirement record of this gate context, if any."""
    if not isinstance(context, dict):
        return None
    record = context.get(RETIRED_FOR_SUPPLEMENT)
    return record if isinstance(record, dict) else None


def _same_revision(left: Any, right: Any) -> bool:
    try:
        return int(left or 0) == int(right or 0)
    except (TypeError, ValueError):
        return False


def presentation_retired(context: Any) -> bool:
    """Whether the *current* revision of this context was retired.

    A successor published by the finish tail adds a new presentation revision to
    the same context; that revision is answerable even though the retirement
    record of its predecessor is still retained.
    """
    record = retirement_of(context)
    if record is None or not isinstance(context, dict):
        return False
    return _same_revision(
        record.get("presentation_revision"),
        context.get("presentation_revision"),
    )


def retire_for_supplement(
    context: Dict[str, Any],
    *,
    request_id: str,
    gate: str,
    instance_id: Any,
    presentation_revision: Any,
    lineage_id: Optional[str] = None,
    retired_at: Optional[str] = None,
    migrated: bool = False,
) -> Optional[Dict[str, Any]]:
    """Write the retirement of the displayed revision (§7.2.1).

    Idempotent for the same (request, gate, instance, revision): a retry of the
    same admission keeps the first record instead of moving the retirement to a
    newer display.  Clears the clock so no timer can decide the retired show.
    """
    if not isinstance(context, dict) or presentation_revision is None:
        return None
    if not str(request_id or ""):
        return None
    existing = retirement_of(context)
    if existing is not None and retirement_matches(
        existing,
        request_id=request_id,
        gate=gate,
        instance_id=instance_id,
        presentation_revision=presentation_revision,
        lineage_id=lineage_id,
    ):
        context["deadline_at"] = None
        return existing
    if presentation_retired(context):
        # A different request cannot overwrite the retirement of a display
        # that is already retired: that display has one result already.
        return None
    record = {
        "request_id": str(request_id),
        "gate": str(gate or ""),
        "instance_id": str(instance_id or ""),
        "presentation_revision": int(presentation_revision),
        "lineage_id": str(lineage_id or "main"),
        "retired_at": str(retired_at or _utcnow().isoformat()),
        "migrated": bool(migrated),
    }
    context[RETIRED_FOR_SUPPLEMENT] = record
    # The clock belonged to the display the user just retired.
    context["deadline_at"] = None
    return record


def retirement_matches(
    record: Any,
    *,
    request_id: Any,
    gate: Any = None,
    instance_id: Any = None,
    presentation_revision: Any = None,
    lineage_id: Any = None,
) -> bool:
    """Whether a retirement record names exactly this request and display."""
    if not isinstance(record, dict):
        return False
    if str(record.get("request_id") or "") != str(request_id or ""):
        return False
    if gate is not None and str(record.get("gate") or "") != str(gate or ""):
        return False
    if instance_id is not None and str(
        record.get("instance_id") or ""
    ) != str(instance_id or ""):
        return False
    if presentation_revision is not None and not _same_revision(
        record.get("presentation_revision"), presentation_revision,
    ):
        return False
    if lineage_id is not None and str(
        record.get("lineage_id") or "main"
    ) != str(lineage_id or "main"):
        return False
    return True


def supplementary_request(state: Any, request_id: Any) -> Optional[Dict[str, Any]]:
    """The durable request record for ``request_id``, if it exists."""
    target = str(request_id or "")
    if not target:
        return None
    sandbox_state = getattr(state, "sandbox_state", None) or {}
    if not isinstance(sandbox_state, dict):
        return None
    request_map = sandbox_state.get("supplementary_requests_v1")
    if not isinstance(request_map, dict):
        return None
    record = request_map.get(target)
    return dict(record) if isinstance(record, dict) else None


def request_is_terminal(record: Any) -> bool:
    if not isinstance(record, dict):
        return True
    return is_terminal_supplementary_status(record.get("status"))


def owner_marker(gate: str, context: Dict[str, Any]) -> str:
    """The identity of this gate instance's presentation (§7.2.1)."""
    return ":".join([
        str(gate or ""),
        str(context.get("instance_id") or ""),
        str(context.get("presentation_revision")),
    ])


def executing_owner(record: Any) -> str:
    if not isinstance(record, dict):
        return ""
    return str(record.get("executing_owner") or "")


def mark_executing_owner(
    state: Any, gate: str, context: Dict[str, Any], request_id: str,
) -> bool:
    """Claim the request for this exact gate instance, in the caller's save.

    Returns True when the claim now belongs to this display.  A claim held by
    *another* display is kept: one request never runs twice.  A claim already
    held by this same display is re-affirmed rather than refused: it is the
    durable marker the request was authorized before any work started, so a
    process that died between the claim and the execution (status still
    ``queued``/``planning``/``running``/``interrupted``) must be able to take
    its own request back and resume it from its checkpoint.  Refusing here
    stranded exactly that request on a cold restart.
    """
    request_map = (getattr(state, "sandbox_state", None) or {}).get(
        "supplementary_requests_v1"
    )
    if not isinstance(request_map, dict):
        return False
    record = request_map.get(str(request_id or ""))
    if not isinstance(record, dict):
        return False
    marker = owner_marker(gate, context)
    current = executing_owner(record)
    if current and current != marker:
        return False
    if current == marker:
        return True
    record["executing_owner"] = marker
    record["executing_owner_since"] = _utcnow().isoformat()
    record["updated_at"] = record["executing_owner_since"]
    return True


def successor_published(context: Dict[str, Any], request_id: Any) -> bool:
    """Whether the successor presentation for this request is already out."""
    if not isinstance(context, dict):
        return False
    if str(context.get("presentation_supplement_id") or "") != str(
        request_id or ""
    ):
        return False
    if context.get("presentation_revision") is None:
        return False
    record = retirement_of(context)
    if record is None:
        return True
    return not _same_revision(
        record.get("presentation_revision"),
        context.get("presentation_revision"),
    )


def report_regenerated(context: Dict[str, Any], request_id: Any) -> bool:
    return str(context.get(REPORT_REGENERATED_FOR) or "") == str(
        request_id or ""
    )


def _gate_reports_budget_block(
    context: Dict[str, Any], request: Dict[str, Any],
) -> bool:
    """Whether this request already ran out of its wall-clock allowance.

    The request's own terminal status is the primary evidence; the gate-level
    marker ``_restrict_supplementary_gate`` writes is the projection of the same
    fact, and both must suppress a report regeneration (§7.2.3).
    """
    if str((request or {}).get("status") or "") == "budget_blocked":
        return True
    return bool(isinstance(context, dict) and context.get(
        "supplementary_budget_blocked"
    ))


def _record_visible(request: Dict[str, Any], state: Any) -> bool:
    return str(request.get("client_lineage_id") or "main") == current_lineage_id(
        state
    )


def _existing_path_accepts(
    state: Any,
    gate: str,
    context: Dict[str, Any],
    request_id: str,
    request: Dict[str, Any],
) -> bool:
    """The round-2 matching evidence, unchanged (§3.7 keeps it additive)."""
    if not isinstance(request, dict) or request_is_terminal(request):
        return False
    if supplementary_target_gate(request.get("target")) != str(gate or ""):
        return False
    if not _record_visible(request, state):
        # A sibling branch's identically named request is not authority here.
        return False
    instance = str(context.get("instance_id") or "")
    if request.get("gate_instance_id") and str(
        request.get("gate_instance_id")
    ) != instance:
        return False
    revision = request.get("presentation_revision")
    if revision is not None and not _same_revision(
        revision, context.get("presentation_revision"),
    ):
        return False
    request_round = request.get("round_number")
    if request_round is not None:
        try:
            if int(request_round) != int(
                getattr(state, "current_round", 0) or 0
            ):
                return False
        except (TypeError, ValueError):
            return False
    from backend.workflow.gate_recovery import supplementary_request_matches_gate

    return bool(
        supplementary_request_matches_gate(
            state, request, gate, context, request_id=request_id,
        )
    )


def _intent_names_request(state: Any, gate: str, request_id: str) -> bool:
    from backend.services.restart_intent import active_restart_intent

    intent = active_restart_intent(state)
    if intent is None or intent.kind != "cold_gate_consumer":
        return False
    if str(intent.supplementary_request_id or "") != str(request_id or ""):
        return False
    if intent.gate and str(intent.gate) != str(gate or ""):
        return False
    return True


@dataclass(frozen=True)
class SupplementaryAuthority:
    """One verdict about one request, shared by every consumer (§7.2.5)."""

    accepted: bool
    request_id: str = ""
    gate: str = ""
    reason: str = ""
    request: Optional[Dict[str, Any]] = None
    terminal: bool = False


def supplementary_execution_authority(
    state: Any,
    gate: Any,
    context: Any,
    request_id: Any,
) -> SupplementaryAuthority:
    """May this gate instance execute or finish exactly this request?

    The accepted evidence, in order (§7.2.5 / §3.7):

    1. the current display's retirement record names the request (a request
       admitted by this build);
    2. a valid restart intent names the request (a cold resume);
    3. the round-2 exact match (``supplementary_request_matches_gate``), which
       also covers a pre-retirement legacy request.

    A stop or a terminal gate authorizes nothing.  A request already claimed by
    another display is refused: it must not run twice.
    """
    context = context if isinstance(context, dict) else {}
    request_id = str(request_id or "")
    gate = str(gate or "")
    if not request_id or not gate or not context:
        return SupplementaryAuthority(False, request_id, gate, "missing_gate")
    if context.get("terminal_recorded") or context.get("stop_recorded"):
        return SupplementaryAuthority(False, request_id, gate, "gate_resolved")
    request = supplementary_request(state, request_id)
    if request is None:
        return SupplementaryAuthority(False, request_id, gate, "missing_request")

    marker = owner_marker(gate, context)
    claimed = executing_owner(request)
    if claimed and claimed != marker:
        return SupplementaryAuthority(
            False, request_id, gate, "executing_owner_conflict", request,
        )

    terminal = request_is_terminal(request)
    record = retirement_of(context)
    if record is not None and retirement_matches(
        record,
        request_id=request_id,
        gate=gate,
        instance_id=context.get("instance_id"),
        lineage_id=current_lineage_id(state),
    ):
        return SupplementaryAuthority(
            True, request_id, gate, ACCEPTED_RETIREMENT, request, terminal,
        )
    if _intent_names_request(state, gate, request_id):
        return SupplementaryAuthority(
            True, request_id, gate, ACCEPTED_INTENT, request, terminal,
        )
    if terminal:
        # A terminated request has no execution left; only the retirement or
        # the intent above may own its (single) finish.
        return SupplementaryAuthority(
            False, request_id, gate, "request_terminal", request, True,
        )
    if _existing_path_accepts(state, gate, context, request_id, request):
        from backend.services.gate_decisions import effective_gate_mode

        reason = ACCEPTED_GATE_MATCH
        if effective_gate_mode(state, gate) == "legacy":
            if legacy_candidates(state, gate, context) != [request_id]:
                return SupplementaryAuthority(
                    False, request_id, gate, REASON_AMBIGUOUS_MATCH, request,
                )
            reason = ACCEPTED_LEGACY_MATCH
        return SupplementaryAuthority(
            True, request_id, gate, reason, request, False,
        )
    return SupplementaryAuthority(
        False, request_id, gate, REASON_NO_MATCHING_EVIDENCE, request,
    )


def _existing_match_candidates(
    state: Any, gate: str, context: Dict[str, Any],
) -> List[str]:
    """Every request the round-2 exact path accepts for this one display.

    Gate mode is deliberately not consulted: the legacy queue rebuild binds
    these, and a nonlegacy display has the same evidence shape (gate instance,
    round, lineage, decision and charge).  Callers that need the legacy-only
    set use :func:`legacy_candidates`.
    """
    if not isinstance(context, dict) or not context.get("instance_id"):
        return []
    if context.get("terminal_recorded") or context.get("stop_recorded"):
        return []
    request_map = (getattr(state, "sandbox_state", None) or {}).get(
        "supplementary_requests_v1"
    )
    if not isinstance(request_map, dict):
        return []
    found: List[str] = []
    for request_id in sorted(request_map):
        record = request_map.get(request_id)
        if not isinstance(record, dict):
            continue
        if request_is_terminal(record):
            continue
        if not _existing_path_accepts(
            state, gate, context, str(request_id), record,
        ):
            continue
        found.append(str(request_id))
    return found


def legacy_candidates(state: Any, gate: str, context: Dict[str, Any]) -> List[str]:
    """Old requests this legacy gate may uniquely claim (§7.2.5 migration)."""
    from backend.services.gate_decisions import effective_gate_mode

    if effective_gate_mode(state, gate) != "legacy":
        return []
    return _existing_match_candidates(state, gate, context)


def bind_legacy_retirement(
    state: Any,
    gate: str,
    *,
    context: Optional[Dict[str, Any]] = None,
    request_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Bind the one uniquely matching old request to the current display.

    Called under the receipt lock in the caller's single forced save.  A gate
    without a published display, an ambiguous set of old requests, or an
    already-retired display binds nothing and executes nothing; the original
    gate keeps waiting for the user.
    """
    context = context if isinstance(context, dict) else gate_context(state, gate)
    if not isinstance(context, dict) or not context:
        return None
    if context.get("presentation_revision") is None:
        return None
    if presentation_retired(context):
        record = retirement_of(context)
        if request_id is None or (
            record and str(record.get("request_id") or "") == str(request_id)
        ):
            return record
        return None
    candidates = legacy_candidates(state, gate, context)
    if len(candidates) != 1:
        return None
    target = str(request_id or candidates[0])
    if target != candidates[0]:
        return None
    return retire_for_supplement(
        context,
        request_id=target,
        gate=gate,
        instance_id=context.get("instance_id"),
        presentation_revision=context.get("presentation_revision"),
        lineage_id=current_lineage_id(state),
        migrated=True,
    )


def _resume_candidate(
    state: Any, gate: str, context: Dict[str, Any],
) -> str:
    """The one request this display maps to, by the shared authority chain."""
    record = retirement_of(context)
    if record is not None and retirement_matches(
        record,
        request_id=record.get("request_id"),
        gate=gate,
        instance_id=context.get("instance_id"),
        lineage_id=current_lineage_id(state),
    ):
        return str(record.get("request_id") or "")
    # A pre-retirement request (94a101f9 shape, legacy or nonlegacy) is the
    # display's owner only when the shared evidence path matches exactly one.
    candidates = _existing_match_candidates(state, gate, context)
    return candidates[0] if len(candidates) == 1 else ""


def supplementary_resume_projection(
    state: Any,
    gate: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None,
    *,
    live: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """What a cold page must resume for a retired supplementary request (§7.2.4).

    Returns ``None`` when a live consumer owns the request (or when there is
    nothing to start).  Otherwise it names the exact request and whether the
    page must execute it or only finish its successor publication.
    """
    if live:
        return None
    from backend.models.schemas import TaskStatus

    if getattr(state, "status", None) in {TaskStatus.STOPPED, TaskStatus.COMPLETED}:
        return None
    if gate is None:
        from backend.services.gate_decisions import active_gate_context

        gate, context = active_gate_context(state)
        if not gate:
            # A raw/partial archive can retain its gate contexts without the
            # active pointer; the one gate still waiting is the display whose
            # request this is.
            for candidate in (
                "round_acceptance", "direction", "annotation",
                "integration", "plan_review", "plan_revision",
            ):
                candidate_context = gate_context(state, candidate)
                if (
                    candidate_context
                    and not candidate_context.get("terminal_recorded")
                    and not candidate_context.get("stop_recorded")
                ):
                    gate, context = candidate, candidate_context
                    break
    if gate and context is None:
        context = gate_context(state, gate)
    if not gate or not isinstance(context, dict) or not context:
        return None
    if context.get("terminal_recorded") or context.get("stop_recorded"):
        return None
    request_id = _resume_candidate(state, gate, context)
    if not request_id:
        return None
    request = supplementary_request(state, request_id) or {}
    if request_is_terminal(request):
        if successor_published(context, request_id):
            return None
        blocked = _gate_reports_budget_block(context, request)
        phase = (
            PHASE_REPORT
            if gate == "direction"
            and not blocked
            and not report_regenerated(context, request_id)
            else PHASE_PUBLISH
        )
        reason = RESUME_REASON_FINISHING
    else:
        phase = PHASE_EXECUTE
        reason = RESUME_REASON_PENDING
    return {
        "resume_required": True,
        "resume_reason": reason,
        "resume_target": {
            "kind": "supplementary",
            "request_id": request_id,
        },
        "supplementary_request_id": request_id,
        "supplementary_phase": phase,
        "gate": str(gate),
        "instance_id": context.get("instance_id"),
        "presentation_revision": context.get("presentation_revision"),
        "lineage_id": current_lineage_id(state),
    }


def merge_resume_projection(
    data: Dict[str, Any], projection: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Add the supplementary owner to a gate-protocol projection."""
    if not projection:
        return data
    merged = dict(data)
    merged.update({
        "gate": projection["gate"],
        "instance_id": projection["instance_id"],
        "presentation_revision": projection["presentation_revision"],
        "lineage_id": projection["lineage_id"],
        "answer_state": "supplementary_pending",
        "presentation_ready": False,
        "ready": False,
        "resume_required": bool(projection["resume_required"]),
        "resume_reason": projection["resume_reason"],
        "resume_target": dict(projection["resume_target"]),
        "supplementary_request_id": projection["supplementary_request_id"],
        "supplementary_phase": projection["supplementary_phase"],
    })
    return merged


async def finish_supplement_presentation(
    workflow: Any,
    state: Any,
    gate: str,
    request_id: str,
    *,
    wait_seconds: int,
    regenerate_report: Any = None,
    publish: Any = None,
) -> bool:
    """The shared finish tail (§7.2.3): report once, successor once.

    Takes the receipt lock after the request reaches its terminal state.  A gate whose
    successor is already published finishes nothing (exactly-once).  The
    direction gate regenerates the report for this request at most once; the
    marker and the successor publication then share the publish's own save.
    """
    from backend.models.schemas import TaskStatus
    from backend.services.restart_intent import active_restart_intent, consume_restart_intent, owner_is_current
    from backend.services.state_transaction import StateTransaction
    from backend.state import get_receipt_lock
    from backend.workflow.gate_protocol import pause_in_progress, publish_native_presentation

    lock = get_receipt_lock(str(state.id))
    publish = publish or publish_native_presentation

    def current_context():
        if not owner_is_current(state) or state.status in {TaskStatus.STOPPED, TaskStatus.COMPLETED}:
            return None
        context = gate_context(state, gate)
        if not context or context.get("stop_recorded") or context.get("terminal_recorded"):
            return None
        retirement = retirement_of(context)
        if not retirement or str(retirement.get("request_id") or "") != str(request_id):
            return None
        if not request_is_terminal(supplementary_request(state, request_id)) or successor_published(context, request_id):
            return None
        if pause_in_progress(workflow, state):
            intent = active_restart_intent(state)
            if not intent or intent.kind != "cold_gate_consumer" or intent.supplementary_request_id != request_id:
                return None
        return context

    async with lock:
        context = current_context()
        if context is None:
            return False
        needs_report = gate == "direction" and not (
            _gate_reports_budget_block(context, supplementary_request(state, request_id) or {})
            or report_regenerated(context, request_id)
        )
        revision = context.get("presentation_revision")

    # Model and file work can be slow. Keep it outside the receipt lock and
    # outside the canonical session until the owner is checked again.
    report_state = None
    if needs_report and regenerate_report is not None:
        report_state = state.model_copy(deep=True)
        await regenerate_report(report_state, request_id)

    async with lock:
        context = current_context()
        if context is None or context.get("presentation_revision") != revision:
            return False
        transaction = StateTransaction(state)
        try:
            if needs_report and not report_regenerated(context, request_id):
                if report_state is not None:
                    state.exploration_report = report_state.exploration_report
                    existing = {review.id for review in state.stage_review_reports}
                    state.stage_review_reports.extend(
                        review for review in report_state.stage_review_reports if review.id not in existing
                    )
                context[REPORT_REGENERATED_FOR] = str(request_id)
            intent = active_restart_intent(state)
            if intent and intent.kind == "cold_gate_consumer" and intent.supplementary_request_id == request_id:
                consume_restart_intent(state, consumed_by=f"supplementary_finish:{request_id}", kinds={"cold_gate_consumer"})
            state.status = TaskStatus.WAITING_INPUT
            await publish(workflow, state, gate, wait_seconds=int(wait_seconds), reuse=False,
                          supplement_id=str(request_id), change_type="waiting_input")
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        return successor_published(context, request_id)
