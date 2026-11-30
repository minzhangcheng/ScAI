"""Pure gate-decision recording and the shared annotation apply function.

No I/O, no locks, no events.  Callers persist the state as usual.
"""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from backend.constants import (
    GATE_ANNOTATION_CONFIRMATION,
    GATE_DIRECTION_SELECTION,
    GATE_INTEGRATION_SELECTION,
    GATE_PLAN_REVISION,
    GATE_ROUND_WAIT,
)
from backend.models.schemas import (
    AnalysisState,
    GateActor,
    GateDecisionRecord,
    GateKind,
    ResearchMandate,
)
from backend.services.interaction_record_capture import build_annotation_record

logger = logging.getLogger(__name__)

_UNSET = object()
_ACTIVE_CONTEXT_KEY = "_active"

_GATE_BY_WAIT = {
    GATE_ROUND_WAIT: "round_acceptance",
    GATE_DIRECTION_SELECTION: "direction",
    GATE_INTEGRATION_SELECTION: "integration",
    GATE_ANNOTATION_CONFIRMATION: "annotation",
    GATE_PLAN_REVISION: "plan_revision",
}

_DELEGATION_RANK = {None: 0, "timer": 1, "user": 2}


def gate_kind_for_wait_gate(wait_gate: str) -> Optional[GateKind]:
    """Map a frozen semantic-gate constant to the audit gate kind."""
    return _GATE_BY_WAIT.get(str(wait_gate or ""))


def _state_stage(state: AnalysisState) -> str:
    phase = getattr(state, "analysis_phase", None)
    value = getattr(phase, "value", None)
    return str(value if value is not None else (phase or ""))


def _state_round(state: AnalysisState) -> int:
    try:
        return int(getattr(state, "current_round", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _contexts(state: AnalysisState) -> Dict[str, Dict[str, Any]]:
    contexts = getattr(state, "pending_gate_context", None)
    if not isinstance(contexts, dict):
        contexts = {}
        state.pending_gate_context = contexts
    return contexts


def gate_context(state: AnalysisState, gate: GateKind) -> Dict[str, Any]:
    context = _contexts(state).get(gate)
    return context if isinstance(context, dict) else {}


def bind_gate_mandate(
    state: AnalysisState,
    gate: GateKind,
    *,
    mandate: Optional[ResearchMandate] = None,
) -> Dict[str, Any]:
    """Freeze the complete effective mandate on this gate instance once."""
    context = gate_context(state, gate)
    if not context:
        context = begin_gate_context(
            state, gate, round_number=_state_round(state),
            stage=_state_stage(state),
        )
    if not isinstance(context.get("mandate_snapshot"), dict):
        instance_id = context.get("instance_id")
        historical = any(
            row.gate == gate
            and row.gate_instance_id == instance_id
            and row.status != "withdrawn"
            for row in (getattr(state, "escalations", None) or [])
        )
        if historical and mandate is None:
            return context
        source = mandate or getattr(state, "research_mandate", None)
        if source is None:
            source = ResearchMandate()
        context["mandate_snapshot"] = source.model_dump(mode="json")
        context["mode"] = source.autonomy
        context["mandate_version"] = int(source.version)
        context["objective_id"] = source.objective_id
    return context


def _captured_mandate(context: Dict[str, Any]) -> Optional[ResearchMandate]:
    snapshot = context.get("mandate_snapshot")
    if not ResearchMandate.has_complete_snapshot(snapshot):
        return None
    try:
        return ResearchMandate.model_validate(snapshot)
    except (ValueError, TypeError):
        return None


def _escalation_captured_mandate(
    state: AnalysisState, gate: GateKind, instance_id: Any,
) -> Optional[ResearchMandate]:
    """The one policy snapshot this gate instance's own rows were shown under.

    Multiple distinct snapshots for one instance are ambiguous, so they grant
    no authority.  A withdrawn row is not evidence of what the user saw.
    """
    target = str(instance_id or "").strip()
    if not target:
        return None
    snapshots: Dict[str, ResearchMandate] = {}
    for row in getattr(state, "escalations", None) or []:
        if row.gate != gate:
            continue
        if str(row.gate_instance_id or "").strip() != target:
            continue
        if row.status == "withdrawn" or row.mandate_snapshot is None:
            continue
        key = json.dumps(
            row.mandate_snapshot.model_dump(mode="json"), sort_keys=True,
        )
        snapshots[key] = row.mandate_snapshot
    if len(snapshots) != 1:
        return None
    return next(iter(snapshots.values()))


def has_captured_gate_mandate(state: AnalysisState, gate: GateKind) -> bool:
    """Whether this presentation has a complete frozen policy."""
    return _captured_mandate(gate_context(state, gate)) is not None


def gate_mandate_policy(
    state: AnalysisState, gate: GateKind,
) -> Optional[ResearchMandate]:
    """The frozen policy of this presentation, from its context or own row."""
    context = gate_context(state, gate)
    captured = _captured_mandate(context)
    if captured is not None:
        return captured
    return _escalation_captured_mandate(
        state, gate, context.get("instance_id"),
    )


def effective_gate_mandate(
    state: AnalysisState, gate: GateKind,
) -> ResearchMandate:
    context = gate_context(state, gate)
    captured = _captured_mandate(context)
    if captured is not None:
        return captured
    current = getattr(state, "research_mandate", ResearchMandate())
    if not context:
        return current
    # No reconstruction of automatic authority from the latest edited policy.
    return ResearchMandate(
        version=0, objective_id=current.objective_id, objective=current.objective,
        autonomy=effective_gate_mode(state, gate),
        soft_escalation_timeout_seconds=-1, updated_at=current.updated_at,
    )


def effective_gate_mode(state: AnalysisState, gate: GateKind) -> str:
    context = gate_context(state, gate)
    captured = _captured_mandate(context)
    if captured is not None:
        return captured.autonomy
    historical_nonlegacy = context.get("mode") in ("manual", "tiered") or any(
        row.gate == gate and row.gate_instance_id == context.get("instance_id")
        and row.mode != "legacy"
        for row in (getattr(state, "escalations", None) or [])
    )
    if context and historical_nonlegacy:
        return "manual"
    if context.get("mode") == "legacy":
        return "legacy"
    autonomy = getattr(getattr(state, "research_mandate", None), "autonomy", "legacy")
    if context and autonomy != "legacy":
        return "manual"
    return autonomy if autonomy in ("legacy", "manual", "tiered") else "legacy"


def co_pi_decision_id(
    state: AnalysisState,
    gate: GateKind,
    action: Dict[str, Any],
    *,
    round_number: int,
    stage: str,
) -> str:
    """Reuse the id for the same applied payload; do not duplicate retries."""
    retained = gate_decision_id(state, gate, "co_pi")
    existing = _record_by_id(state, retained)
    if existing is None:
        return retained
    same_decision = (
        existing.gate == gate
        and existing.actor == "co_pi"
        and existing.round_number == int(round_number)
        and existing.stage == str(stage)
        and existing.action == action
    )
    if same_decision:
        return retained
    if effective_gate_mode(state, gate) != "legacy":
        raise ValueError("nonlegacy terminal decision already resolved")
    replacement = uuid.uuid4().hex
    mark_gate_context(
        state, gate, decision_id=replacement, slot="co_pi",
    )
    return replacement


def _set_active_gate(state: AnalysisState, gate: GateKind, context: Dict[str, Any]) -> None:
    _contexts(state)[_ACTIVE_CONTEXT_KEY] = {
        "gate": gate,
        "instance_id": context.get("instance_id"),
    }


def active_gate_context(
    state: AnalysisState,
) -> tuple[Optional[GateKind], Dict[str, Any]]:
    """The gate most recently published or ensured for this session."""
    pointer = _contexts(state).get(_ACTIVE_CONTEXT_KEY)
    if not isinstance(pointer, dict):
        return None, {}
    gate = pointer.get("gate")
    if gate not in (
        "plan_review", "plan_revision", "annotation", "direction",
        "round_acceptance", "integration",
    ):
        return None, {}
    context = gate_context(state, gate)
    if not context or context.get("instance_id") != pointer.get("instance_id"):
        return None, {}
    return gate, context


def begin_gate_context(
    state: AnalysisState,
    gate: GateKind,
    *,
    instance_id: Optional[str] = None,
    round_number: Optional[int] = None,
    stage: Optional[str] = None,
    plan_id: Optional[str] = None,
    snapshot_id: Optional[str] = None,
    delegated_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Start a fresh gate instance and replace any stale context for this gate."""
    context = {
        "instance_id": instance_id or uuid.uuid4().hex,
        "gate": gate,
        "round_number": _state_round(state) if round_number is None else int(round_number),
        "stage": _state_stage(state) if stage is None else str(stage),
        "plan_id": plan_id,
        "snapshot_id": snapshot_id if isinstance(snapshot_id, str) and snapshot_id else None,
        "delegated_by": delegated_by if delegated_by in ("user", "timer") else None,
        "decision_ids": {},
        "record_ids": [],
        "stop_recorded": False,
        "terminal_recorded": False,
        "presentation_resolved": False,
        "protocol_ready": False,
        "escalation_id": None,
    }
    _contexts(state)[gate] = context
    _set_active_gate(state, gate, context)
    return context


def ensure_gate_context(
    state: AnalysisState,
    gate: GateKind,
    *,
    round_number: Optional[int] = None,
    stage: Optional[str] = None,
    plan_id: Optional[str] = None,
    fresh_on_terminal: bool = False,
) -> Dict[str, Any]:
    """Reuse the current instance for the same presentation, else start one.

    ``fresh_on_terminal`` is for a genuinely new review presentation: a prior
    terminal action in the same round/stage/plan must not donate its id. It is
    never used by the same apply path; ``_approve_plan`` keeps the retained id.
    """
    context = gate_context(state, gate)
    wanted_round = _state_round(state) if round_number is None else int(round_number)
    wanted_stage = _state_stage(state) if stage is None else str(stage)
    if context and context.get("instance_id"):
        raw_round = context.get("round_number")
        try:
            context_round = int(raw_round) if raw_round is not None else None
        except (TypeError, ValueError):
            context_round = None
        same_round = context_round == wanted_round
        same_stage = str(context.get("stage") or "") == wanted_stage
        same_plan = (
            gate != "plan_review"
            or context.get("plan_id") == plan_id
        )
        # A Stop & Summarize record is authoritative only for the same actual
        # presentation. A stop in stage 1 must not donate its context to a new
        # stage 2/plan in the same round.
        stop_authority = (
            bool(context.get("stop_recorded"))
            and same_round
            and (
                (same_stage and same_plan)
                or (not str(context.get("stage") or "") and same_plan)
            )
        )
        reuse = same_round and (same_stage and same_plan or stop_authority)
        if (
            fresh_on_terminal
            and context.get("terminal_recorded")
        ):
            reuse = False
        if reuse:
            _set_active_gate(state, gate, context)
            return context
    return begin_gate_context(
        state,
        gate,
        round_number=wanted_round,
        stage=wanted_stage,
        plan_id=plan_id,
    )


def _record_by_id(state: AnalysisState, decision_id: str) -> Optional[GateDecisionRecord]:
    for record in getattr(state, "gate_decision_records", []) or []:
        if record.id == decision_id:
            return record
    return None


def _track_record(context: Dict[str, Any], record: GateDecisionRecord) -> None:
    if not context:
        return
    ids = context.setdefault("record_ids", [])
    if not isinstance(ids, list):
        ids = []
        context["record_ids"] = ids
    if record.id not in ids:
        ids.append(record.id)
    decision_ids = context.get("decision_ids")
    if isinstance(decision_ids, dict) and decision_ids.get("terminal") == record.id:
        context["terminal_recorded"] = True


def _fill_tracked_snapshot(
    state: AnalysisState, context: Dict[str, Any], snapshot_id: str,
) -> None:
    ids = context.get("record_ids")
    if not isinstance(ids, list):
        return
    tracked = set(str(item) for item in ids)
    for record in getattr(state, "gate_decision_records", []) or []:
        if record.id in tracked and not record.snapshot_id:
            record.snapshot_id = snapshot_id


def mark_gate_context(
    state: AnalysisState,
    gate: GateKind,
    *,
    instance_id: Optional[str] = None,
    snapshot_id: Any = _UNSET,
    delegated_by: Any = _UNSET,
    decision_id: Optional[str] = None,
    slot: Optional[str] = None,
    stop_recorded: Any = _UNSET,
    terminal_recorded: Any = _UNSET,
    presentation_resolved: Any = _UNSET,
    pending_actor: Any = _UNSET,
    pending_action: Any = _UNSET,
    pending_rationale: Any = _UNSET,
) -> Dict[str, Any]:
    """Merge fields into the current gate instance; never touch another instance."""
    context = gate_context(state, gate)
    if not context:
        return {}
    if instance_id is not None and context.get("instance_id") != instance_id:
        return context

    if snapshot_id is not _UNSET and isinstance(snapshot_id, str) and snapshot_id:
        context["snapshot_id"] = snapshot_id
        _fill_tracked_snapshot(state, context, snapshot_id)

    if delegated_by is not _UNSET and delegated_by in ("user", "timer"):
        current = context.get("delegated_by")
        if _DELEGATION_RANK.get(delegated_by, 0) >= _DELEGATION_RANK.get(current, 0):
            context["delegated_by"] = delegated_by

    if stop_recorded is not _UNSET:
        context["stop_recorded"] = bool(stop_recorded)
    if terminal_recorded is not _UNSET:
        context["terminal_recorded"] = bool(terminal_recorded)
    if presentation_resolved is not _UNSET:
        context["presentation_resolved"] = bool(presentation_resolved)
        if context["presentation_resolved"]:
            # A route may answer while the wait node is still saving/capturing.
            # Point the active boundary at the gate that was actually answered.
            _set_active_gate(state, gate, context)
    if pending_actor is not _UNSET:
        context["pending_actor"] = pending_actor
    if pending_action is not _UNSET:
        context["pending_action"] = pending_action
    if pending_rationale is not _UNSET:
        context["pending_rationale"] = pending_rationale

    if decision_id:
        decision_ids = context.setdefault("decision_ids", {})
        if isinstance(decision_ids, dict) and slot:
            decision_ids[slot] = decision_id
    return context


def mark_gate_protocol_ready(
    state: AnalysisState,
    gate: GateKind,
    *,
    ready: bool,
    escalation_id: Optional[str] = None,
    question_revision: Optional[int] = None,
    instance_id: Optional[str] = None,
) -> Dict[str, Any]:
    context = gate_context(state, gate)
    if not context:
        return {}
    if instance_id is not None and context.get("instance_id") != instance_id:
        return context
    context["protocol_ready"] = bool(ready)
    context["escalation_id"] = escalation_id or (
        context.get("escalation_id") if ready else None
    )
    if question_revision is not None:
        context["question_revision"] = int(question_revision)
    _set_active_gate(state, gate, context)
    return context


# The UI receives an absolute deadline, but the browser and the server do not
# share a clock.  A countdown submission may therefore arrive a little early;
# this is the only slack the server allows.
CLOCK_SKEW_TOLERANCE_SECONDS = 2.0


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_utc_datetime(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def native_human_reason(state: AnalysisState, gate: GateKind, trigger=None, *, include_clock_uncertainty=True):
    from backend.services.research_mandate import blocking_reasons

    context = {**gate_context(state, gate), "gate": gate}
    if not include_clock_uncertainty:
        # The clock recovery path already freezes this presentation. Its existing
        # answer contract needs no extra confirmation for the clock repair itself.
        context.pop("timing_source", None)
    if trigger:
        context["forced_hard_trigger"] = trigger
    reasons = blocking_reasons(state, context)
    human = next((r for r in reasons if r["requires_human"]), None)
    if human:
        return human
    if gate in {"annotation", "direction", "round_acceptance", "integration"} and reasons:
        mandate = effective_gate_mandate(state, gate)
        if getattr(mandate, "unattended_hard_wait_seconds", None) is not None:
            # A known-quality reason is disclosed but never automatically
            # answered by the opt-in.  Native zero-wait/rearm must not become
            # the fallback that bypasses that protection.
            quality = next((r for r in reasons if r.get("quality")), None)
            if quality is not None:
                return quality
            # Legacy native displays publish no machine-readable recommended
            # option.  A conflict with the opt-in policy must therefore wait.
            if effective_gate_mode(state, gate) == "legacy":
                return next((r for r in reasons if r["code"] in {"annotation_low_confidence", "sample_count_conflict"}), None)
    return None


def gate_presentation_deadline(
    state: AnalysisState, gate: GateKind,
) -> Optional[datetime]:
    return parse_utc_datetime(gate_context(state, gate).get("deadline_at"))


#: Kinds of persisted gate clock (plan §6.2).  ``running`` and ``expired`` have
#: a parseable deadline; the rest must not be "repaired" from the current wait
#: configuration.
PRESENTATION_NONE = "none"
PRESENTATION_HARD_WAIT = "hard_wait"
PRESENTATION_MANUAL = "manual"
PRESENTATION_PAUSED = "paused"
PRESENTATION_NO_WAIT = "no_wait"
PRESENTATION_RUNNING = "running"
PRESENTATION_EXPIRED = "expired"
PRESENTATION_UNVERIFIABLE = "unverifiable"

_TRUSTED_WITHOUT_DEADLINE = frozenset({
    PRESENTATION_HARD_WAIT,
    PRESENTATION_MANUAL,
    PRESENTATION_PAUSED,
    PRESENTATION_NO_WAIT,
})


def _presentation_wait_seconds(context: Dict[str, Any]) -> Optional[int]:
    raw = context.get("wait_seconds")
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def presentation_timing_status(
    state: AnalysisState, gate: GateKind,
) -> str:
    """Classify the persisted presentation clock once (plan §6.2 table).

    Only ``EXPIRED`` is an offline-expiry candidate; ``UNVERIFIABLE`` is a
    presentation whose finite clock cannot be trusted and must be re-published
    as a manual wait instead of receiving a fresh deadline from the current
    configuration.
    """
    context = gate_context(state, gate)
    if not context or context.get("presentation_revision") is None:
        return PRESENTATION_NONE
    if context.get("paused_remaining_seconds") is not None:
        return PRESENTATION_PAUSED
    if context.get("hard_wait") or context.get("requires_explicit_user"):
        return PRESENTATION_HARD_WAIT
    wait = _presentation_wait_seconds(context)
    if wait is not None and wait <= -1:
        return PRESENTATION_MANUAL
    if wait == 0:
        return PRESENTATION_NO_WAIT
    prepared = bool(
        context.get("presentation_prepared")
        and context.get("presentation_prepared_key")
    )
    deadline = parse_utc_datetime(context.get("deadline_at"))
    if deadline is not None:
        if deadline > _utcnow():
            return PRESENTATION_RUNNING if prepared else PRESENTATION_UNVERIFIABLE
        return PRESENTATION_EXPIRED if prepared else PRESENTATION_UNVERIFIABLE
    return PRESENTATION_UNVERIFIABLE


def presentation_timing_trusted(status: str) -> bool:
    """Whether an existing clock must be preserved rather than rebuilt."""
    return status in _TRUSTED_WITHOUT_DEADLINE or status in (
        PRESENTATION_RUNNING, PRESENTATION_EXPIRED,
    )




def gate_presentation_remaining(
    state: AnalysisState, gate: GateKind,
) -> Optional[float]:
    """Seconds left on the frozen presentation clock, if it has one."""
    context = gate_context(state, gate)
    paused = context.get("paused_remaining_seconds")
    if paused is not None:
        try:
            return max(0.0, float(paused))
        except (TypeError, ValueError):
            return None
    deadline = parse_utc_datetime(context.get("deadline_at"))
    if deadline is None:
        return None
    return max(0.0, (deadline - _utcnow()).total_seconds())


def publish_gate_presentation(
    state: AnalysisState,
    gate: GateKind,
    *,
    wait_seconds: int,
    plan_id: Optional[str] = None,
    hard_wait: bool = False,
    hard_wait_reason: str = "",
    trigger: Optional[Dict[str, Any]] = None,
    question_revision: Optional[int] = None,
    supplement_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Start one server-timed presentation of a gate.

    The deadline is frozen here and persisted with the session.  This is the
    single timer both the UI and the wait loop read; no server-side grace
    period is added on top.  ``wait_seconds == -1`` means the presentation
    never expires on its own (manual policy or a hard wait).
    """
    context = gate_context(state, gate)
    if not context:
        context = begin_gate_context(
            state,
            gate,
            round_number=_state_round(state),
            stage=_state_stage(state),
            plan_id=plan_id,
        )
    if plan_id:
        context["plan_id"] = str(plan_id)
    wait = int(wait_seconds)
    if not hard_wait and not question_revision:
        reason = native_human_reason(state, gate, trigger, include_clock_uncertainty=False)
        if reason:
            hard_wait, hard_wait_reason = True, reason["code"]
    if hard_wait or context.get("supplementary_budget_blocked"):
        wait = -1
    context["presentation_revision"] = int(
        context.get("presentation_revision") or 0
    ) + 1
    context["presentation_published_at"] = _utcnow().isoformat()
    context["presentation_plan_id"] = str(context.get("plan_id") or "")
    context["wait_seconds"] = wait
    context["hard_wait"] = bool(hard_wait)
    context["hard_wait_reason"] = str(hard_wait_reason or "")
    context["requires_explicit_user"] = bool(hard_wait)
    trigger_data = trigger or {}
    context["trigger_code"] = str(trigger_data.get("code") or "")
    context["trigger_detail"] = str(trigger_data.get("detail") or "")
    context["trigger_reasons"] = list(trigger_data.get("reasons") or [])
    context["trigger_input_digest"] = (
        hashlib.sha256(
            json.dumps(trigger_data, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
        if trigger_data
        else ""
    )
    context["origin_required"] = True
    context["paused_remaining_seconds"] = None
    context["presentation_resolved"] = False
    # A supplement successor keeps a stable identity across restarts so a
    # reload returns this presentation instead of opening another full window.
    context["presentation_supplement_id"] = (
        str(supplement_id) if supplement_id else None
    )
    # Set by callers that republish an untrustworthy or offline-expired clock.
    context["timing_source"] = ""
    if wait <= -1:
        context["deadline_at"] = None
    else:
        context["deadline_at"] = (
            _utcnow() + timedelta(seconds=max(0, wait))
        ).isoformat()
    # Record the material a cold-side republish would rebuild.  Without it a
    # reload cannot tell "same presentation" from "new presentation" and a
    # stopped session would restart the clock at full length after a crash.
    context["presentation_prepared_key"] = presentation_prepared_key(
        gate=gate,
        plan_id=str(plan_id or context.get("plan_id") or ""),
        round_number=int(context.get("round_number") or 0),
        stage=str(context.get("stage") or ""),
        wait_seconds=wait,
        hard_wait=bool(hard_wait),
        hard_wait_reason=str(hard_wait_reason or ""),
        trigger=trigger or None,
        question_revision=question_revision,
        supplement_id=supplement_id,
    )
    context["presentation_identity_key"] = presentation_identity_key(
        gate=gate,
        plan_id=str(plan_id or context.get("plan_id") or ""),
        round_number=int(context.get("round_number") or 0),
        stage=str(context.get("stage") or ""),
        hard_wait=bool(hard_wait),
        hard_wait_reason=str(hard_wait_reason or ""),
        trigger=trigger or None,
        question_revision=question_revision,
        supplement_id=supplement_id,
    )
    context["presentation_prepared"] = True
    _set_active_gate(state, gate, context)
    return context


def presentation_identity_key(
    *,
    gate: str,
    plan_id: str = "",
    round_number: int = 0,
    stage: str = "",
    hard_wait: bool = False,
    hard_wait_reason: str = "",
    trigger: Optional[Dict[str, Any]] = None,
    question_revision: Optional[int] = None,
    supplement_id: Optional[str] = None,
) -> str:
    """Identity of the question a presentation asks, independent of its clock.

    Plan §6.1/§6.2: changing only the wait *setting* must keep the frozen clock,
    while a different scientific plan, hard trigger, question revision or round
    owner is a different presentation and must receive a new identity.  The
    wait length is therefore deliberately absent from this key (it remains in
    ``presentation_prepared_key``, which owns clock idempotency).
    """
    payload = {
        "gate": str(gate),
        "plan_id": str(plan_id or ""),
        "round": int(round_number or 0),
        "stage": str(stage or ""),
        "hard": bool(hard_wait),
        "reason": str(hard_wait_reason or ""),
        "trigger": trigger or {},
        "question_revision": question_revision,
        "supplement": str(supplement_id or ""),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:24]


def presentation_prepared_key(
    *,
    gate: str,
    plan_id: str = "",
    round_number: int = 0,
    stage: str = "",
    wait_seconds: int = -1,
    hard_wait: bool = False,
    hard_wait_reason: str = "",
    trigger: Optional[Dict[str, Any]] = None,
    question_revision: Optional[int] = None,
    supplement_id: Optional[str] = None,
) -> str:
    """Idempotency key for a cold-side presentation republish."""
    payload = {
        "gate": str(gate),
        "plan_id": str(plan_id or ""),
        "round": int(round_number or 0),
        "stage": str(stage or ""),
        "wait": int(wait_seconds),
        "hard": bool(hard_wait),
        "reason": str(hard_wait_reason or ""),
        "trigger": trigger or {},
        "question_revision": question_revision,
        "supplement": str(supplement_id or ""),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:24]


def _stored_presentation_identity(
    context: Dict[str, Any], gate: GateKind,
) -> str:
    """The identity of an already-published presentation.

    Presentations written before identity binding existed are reconstructed
    from the fields they did persist, so a wait-setting change alone still
    keeps their frozen clock instead of republishing them once.
    """
    stored = context.get("presentation_identity_key")
    if isinstance(stored, str) and stored:
        return stored
    trigger = None
    if context.get("trigger_code") or context.get("trigger_detail"):
        trigger = {
            "code": str(context.get("trigger_code") or ""),
            "detail": str(context.get("trigger_detail") or ""),
        }
    return presentation_identity_key(
        gate=gate,
        plan_id=str(
            context.get("presentation_plan_id")
            or context.get("plan_id")
            or ""
        ),
        round_number=int(context.get("round_number") or 0),
        stage=str(context.get("stage") or ""),
        hard_wait=bool(
            context.get("hard_wait")
            or context.get("requires_explicit_user")
        ),
        hard_wait_reason=str(context.get("hard_wait_reason") or ""),
        trigger=trigger,
        question_revision=context.get("question_revision"),
        supplement_id=context.get("presentation_supplement_id"),
    )


def prepare_gate_presentation(
    state: AnalysisState,
    gate: GateKind,
    *,
    wait_seconds: int,
    plan_id: Optional[str] = None,
    hard_wait: bool = False,
    hard_wait_reason: str = "",
    trigger: Optional[Dict[str, Any]] = None,
    question_revision: Optional[int] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Return (context, created) for an idempotent cold presentation.

    A live workflow publishes its own presentation; this is only for a session
    that was stopped at the gate and reloaded.  The persisted clock is
    classified first (plan §6.2); only an untrustworthy or offline-expired
    finite clock is rebuilt, and it becomes a manual wait instead of receiving
    a new deadline from the current wait configuration.

    The identity of the question is checked before the clock.  A different
    scientific plan, hard trigger, question revision or round owner is a new
    presentation and must be published even when the stored clock looks
    trusted; a changed wait *setting* for the same question keeps that clock.
    """
    context = gate_context(state, gate) or {}
    # §3.10: a presentation with a received-but-unapplied answer is frozen.
    # Preparing it again must not mint a new revision that would strand the
    # answer, nor restart the clock the user's receipt was bound to.
    if isinstance(context.get("pending_answer"), dict):
        return context, False
    if not hard_wait and not question_revision:
        reason = native_human_reason(state, gate, trigger, include_clock_uncertainty=False)
        if reason:
            wait_seconds, hard_wait, hard_wait_reason = -1, True, reason["code"]
    restricted = bool(context.get("supplementary_budget_blocked"))
    if restricted:
        wait_seconds = -1
    requested_identity = presentation_identity_key(
        gate=gate,
        plan_id=str(plan_id or context.get("plan_id") or ""),
        round_number=int(context.get("round_number") or 0),
        stage=str(context.get("stage") or ""),
        hard_wait=bool(hard_wait),
        hard_wait_reason=str(hard_wait_reason or ""),
        trigger=trigger,
        question_revision=question_revision,
        supplement_id=context.get("presentation_supplement_id"),
    )
    identity_changed = bool(
        context.get("presentation_revision") is not None
        and _stored_presentation_identity(context, gate) != requested_identity
    )
    status = presentation_timing_status(state, gate)
    if (
        context
        and not context.get("presentation_resolved")
        and not identity_changed
        and (not restricted or context.get("wait_seconds") == -1)
    ):
        if status in _TRUSTED_WITHOUT_DEADLINE or status == PRESENTATION_RUNNING:
            return context, False
        if status in (PRESENTATION_UNVERIFIABLE, PRESENTATION_EXPIRED):
            reason = (
                "unverifiable"
                if status == PRESENTATION_UNVERIFIABLE
                else "offline_expired"
            )
            published = publish_gate_presentation(
                state,
                gate,
                wait_seconds=-1,
                plan_id=plan_id,
                hard_wait=False,
                hard_wait_reason="",
                trigger=None,
                question_revision=question_revision,
            )
            published["timing_source"] = reason
            return published, True
    key = presentation_prepared_key(
        gate=gate,
        plan_id=str(plan_id or context.get("plan_id") or ""),
        round_number=int(context.get("round_number") or 0),
        stage=str(context.get("stage") or ""),
        wait_seconds=wait_seconds,
        hard_wait=hard_wait,
        hard_wait_reason=hard_wait_reason,
        trigger=trigger,
        question_revision=question_revision,
        supplement_id=context.get("presentation_supplement_id"),
    )
    published = publish_gate_presentation(
        state,
        gate,
        wait_seconds=wait_seconds,
        plan_id=plan_id,
        hard_wait=hard_wait,
        hard_wait_reason=hard_wait_reason,
        trigger=trigger,
        question_revision=question_revision,
    )
    published["presentation_prepared_key"] = key
    published["presentation_prepared"] = True
    return published, True


def gate_presentation_error(
    state: AnalysisState,
    gate: GateKind,
    *,
    instance_id: Optional[str],
    presentation_revision: Any,
    plan_id: Optional[str] = None,
) -> Optional[str]:
    """Validate an answer against the presentation it claims to answer."""
    context = gate_context(state, gate)
    if not context or not context.get("instance_id"):
        return "missing_presentation"
    if not instance_id or context.get("instance_id") != str(instance_id):
        return "stale_gate_instance"
    current = context.get("presentation_revision")
    try:
        current_revision = int(current or 0)
    except (TypeError, ValueError):
        current_revision = 0
    try:
        requested_revision = int(presentation_revision or 0)
    except (TypeError, ValueError):
        requested_revision = 0
    if current_revision <= 0 or requested_revision != current_revision:
        return "stale_presentation_revision"
    if plan_id and str(context.get("plan_id") or "") != str(plan_id):
        return "stale_presentation_plan"
    return None


def snapshot_gate_presentation(
    state: AnalysisState, gate: GateKind,
) -> Dict[str, Any]:
    """Capture the timing fields so a failed save can roll them back."""
    context = gate_context(state, gate)
    return {
        "instance_id": context.get("instance_id"),
        "deadline_at": context.get("deadline_at"),
        "paused_remaining_seconds": context.get("paused_remaining_seconds"),
        "wait_seconds": context.get("wait_seconds"),
    }


def restore_gate_presentation(
    state: AnalysisState, gate: GateKind, snapshot: Dict[str, Any],
) -> None:
    context = gate_context(state, gate)
    if not context or not snapshot:
        return
    if snapshot.get("instance_id") != context.get("instance_id"):
        return
    for key in ("deadline_at", "paused_remaining_seconds", "wait_seconds"):
        if key in snapshot:
            context[key] = snapshot[key]


def suspend_gate_presentation(state: AnalysisState, gate: GateKind) -> bool:
    """Freeze the presentation clock; resuming re-arms from the same remainder."""
    context = gate_context(state, gate)
    deadline = parse_utc_datetime(context.get("deadline_at"))
    if deadline is None:
        return False
    context["paused_remaining_seconds"] = max(
        0.0, (deadline - _utcnow()).total_seconds()
    )
    context["deadline_at"] = None
    return True


def rearm_gate_presentation(state: AnalysisState, gate: GateKind) -> bool:
    context = gate_context(state, gate)
    paused = context.get("paused_remaining_seconds")
    if paused is None and context.get("deadline_at") is None:
        return False
    if reason := native_human_reason(state, gate):
        context.update(deadline_at=None, paused_remaining_seconds=None, wait_seconds=-1,
                       hard_wait=True, requires_explicit_user=True, hard_wait_reason=reason["code"])
        return True
    if paused is None:
        return False
    try:
        remaining = max(0.0, float(paused))
    except (TypeError, ValueError):
        return False
    context["deadline_at"] = (
        _utcnow() + timedelta(seconds=remaining)
    ).isoformat()
    context["paused_remaining_seconds"] = None
    return True


def suspend_active_gate_presentation(state: AnalysisState) -> bool:
    gate, context = active_gate_context(state)
    if not gate or not context:
        return False
    return suspend_gate_presentation(state, gate)


def rearm_active_gate_presentation(state: AnalysisState) -> bool:
    gate, context = active_gate_context(state)
    if not gate or not context:
        return False
    return rearm_gate_presentation(state, gate)


def republish_integration_readiness(state: AnalysisState) -> bool:
    """Re-expose an already-saved integration-readiness question after load."""
    context = gate_context(state, "integration")
    if not context.get("integration_readiness"):
        return False
    if context.get("terminal_recorded") or context.get("stop_recorded"):
        return False
    if context.get("protocol_ready") is True:
        return False
    row = next(
        (
            item for item in getattr(state, "escalations", None) or []
            if item.context == "gate"
            and item.gate == "integration"
            and item.gate_instance_id == context.get("instance_id")
            and (item.result_summary or {}).get("subcontext")
            == "integration_readiness"
            and item.status == "open"
            and item.resolution_phase != "consumed"
        ),
        None,
    )
    if row is None:
        return False
    mark_gate_protocol_ready(
        state, "integration", ready=True,
        escalation_id=row.id, instance_id=context.get("instance_id"),
    )
    return True


def gate_decision_id(
    state: AnalysisState, gate: GateKind, slot: str = "terminal",
) -> str:
    """Allocate one UUID4 per actual gate/action and retain it durably."""
    context = gate_context(state, gate)
    if not context:
        context = begin_gate_context(
            state,
            gate,
            round_number=_state_round(state),
            stage=_state_stage(state),
        )
    decision_ids = context.setdefault("decision_ids", {})
    if not isinstance(decision_ids, dict):
        decision_ids = {}
        context["decision_ids"] = decision_ids
    existing = decision_ids.get(slot)
    if isinstance(existing, str) and existing:
        return existing
    decision_id = uuid.uuid4().hex
    decision_ids[slot] = decision_id
    return decision_id


def _restored_snapshot_for_gate(
    state: AnalysisState, gate: GateKind,
) -> Optional[str]:
    if getattr(state, "restore_resume_kind", None) != "semantic_gate":
        return None
    restored_gate = getattr(state, "restore_resume_gate", None)
    if gate_kind_for_wait_gate(str(restored_gate or "")) != gate:
        return None
    snapshot = getattr(state, "last_restored_snapshot_id", None)
    return snapshot if isinstance(snapshot, str) and snapshot else None


def copy_restored_gate_snapshot(
    state: AnalysisState, gate: GateKind,
) -> Optional[str]:
    """Persist the restored snapshot on the matching live gate context."""
    snapshot = _restored_snapshot_for_gate(state, gate)
    if not snapshot:
        return None
    if not gate_context(state, gate):
        begin_gate_context(
            state,
            gate,
            round_number=_state_round(state),
            stage=_state_stage(state),
        )
    mark_gate_context(state, gate, snapshot_id=snapshot)
    return snapshot


def record_gate_decision(
    state: AnalysisState,
    *,
    gate: GateKind,
    actor: GateActor,
    action: Dict[str, Any],
    round_number: Optional[int] = None,
    stage: Optional[str] = None,
    rationale: str = "",
    delegated_by: Optional[str] = None,
    snapshot_id: Optional[str] = None,
    decision_id: Optional[str] = None,
    mode: Optional[str] = None,
    mandate_version: Optional[int] = None,
    escalation_id: Optional[str] = None,
    claim_ids: Optional[List[str]] = None,
    gate_instance_id: Optional[str] = None,
    independent_review_id: Optional[str] = None,
    reviewer_verdict: Optional[str] = None,
) -> GateDecisionRecord:
    """Append and return one validated gate-decision record.

    Idempotent within a session by ``decision_id``: an existing record with
    that id is returned unchanged.  Invalid metadata raises; this is an
    implementation error, not a reason to drop the audit row.
    """
    decision_id = decision_id or uuid.uuid4().hex
    existing = _record_by_id(state, decision_id)
    if existing is not None:
        return existing

    context = gate_context(state, gate)
    restored_snapshot = _restored_snapshot_for_gate(state, gate)
    if restored_snapshot:
        resolved_snapshot = restored_snapshot
    elif isinstance(snapshot_id, str) and snapshot_id:
        resolved_snapshot = snapshot_id
    else:
        resolved_snapshot = context.get("snapshot_id")
        if not isinstance(resolved_snapshot, str) or not resolved_snapshot:
            resolved_snapshot = None

    resolved_delegation = (
        delegated_by if delegated_by is not None else context.get("delegated_by")
    )
    if actor != "co_pi" or resolved_delegation not in ("user", "timer"):
        resolved_delegation = None

    resolved_mode = mode or context.get("mode")
    if resolved_mode not in ("legacy", "manual", "tiered"):
        mandate = getattr(state, "research_mandate", None)
        resolved_mode = getattr(mandate, "autonomy", "legacy")
        if resolved_mode not in ("legacy", "manual", "tiered"):
            resolved_mode = "legacy"
    resolved_version = mandate_version
    if resolved_mode == "legacy":
        resolved_version = None
    elif resolved_version is None:
        raw_version = context.get("mandate_version")
        if isinstance(raw_version, int):
            resolved_version = raw_version
    resolved_escalation = (
        escalation_id
        if escalation_id is not None
        else context.get("answer_escalation_id")
    )
    resolved_instance = (
        gate_instance_id
        if gate_instance_id is not None
        else context.get("instance_id")
    )

    record = GateDecisionRecord(
        id=decision_id,
        lineage_id=str(getattr(state, "restore_branch_id", None) or "main"),
        gate=gate,
        round_number=(
            _state_round(state) if round_number is None else int(round_number)
        ),
        stage=_state_stage(state) if stage is None else str(stage),
        gate_instance_id=resolved_instance,
        actor=actor,
        delegated_by=resolved_delegation,
        mode=resolved_mode,
        action=dict(action),
        rationale=rationale,
        claim_ids=list(claim_ids or []),
        escalation_id=resolved_escalation,
        mandate_version=resolved_version,
        snapshot_id=resolved_snapshot,
        independent_review_id=independent_review_id,
        reviewer_verdict=reviewer_verdict,
    )
    state.gate_decision_records.append(record)
    _track_record(context, record)
    return record


def latest_gate_decision(
    state: AnalysisState, gate: GateKind, round_number: int,
) -> Optional[GateDecisionRecord]:
    for record in reversed(getattr(state, "gate_decision_records", []) or []):
        if record.gate == gate and record.round_number == int(round_number):
            return record
    return None


def apply_annotation_confirmation(
    state: AnalysisState,
    overrides: List[Dict[str, Any]],
    *,
    actor: GateActor,
    decision_id: str,
    rationale: str = "",
    escalation_id: Optional[str] = None,
    mode: Optional[str] = None,
    mandate_version: Optional[int] = None,
    gate_instance_id: Optional[str] = None,
) -> Optional[GateDecisionRecord]:
    """Apply one annotation confirmation and record who decided it.

    ``overrides`` has one entry per submitted annotation; an entry without a
    ``user_override`` key still marks that cluster ``user_confirmed``.  A
    ``user_override`` value is assigned exactly as supplied: the route already
    applies strip/regex/truncation.
    """
    annotation_state = getattr(state, "annotation_state", None)
    if annotation_state is None:
        return None

    applied_overrides: List[str] = []
    if actor == "user":
        for entry in overrides:
            # Match exactly as the original route did: no coercion. A numeric
            # request cluster id therefore does not start matching a string
            # cluster id after this refactor.
            cluster_id = entry.get("cluster_id", "")
            for cluster in annotation_state.cluster_annotations:
                if cluster.cluster_id != cluster_id:
                    continue
                if "user_override" in entry:
                    cluster.user_override = entry.get("user_override")
                    if cluster.user_override:
                        applied_overrides.append(str(cluster.cluster_id))
                cluster.user_confirmed = True
                break
        auto_confirmed = False
        action = {"overrides": applied_overrides}
    else:
        auto_confirmed = True
        action = {"accepted": "pi_labels"}

    annotation_state.confirmed = True
    annotation_state.pending = False
    state.annotation_record = build_annotation_record(
        state, auto_confirmed=auto_confirmed,
    )
    record = record_gate_decision(
        state,
        gate="annotation",
        actor=actor,
        action=action,
        round_number=_state_round(state),
        stage=_state_stage(state),
        decision_id=decision_id,
        rationale=rationale,
        escalation_id=escalation_id,
        mode=mode,
        mandate_version=mandate_version,
        gate_instance_id=gate_instance_id,
    )
    state.annotation_record.decision_id = record.id
    mark_gate_context(
        state, "annotation", terminal_recorded=True, presentation_resolved=True,
    )
    return record
