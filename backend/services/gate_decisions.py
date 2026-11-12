"""Pure gate-decision recording and the shared annotation apply function.

No I/O, no locks, no events.  Callers persist the state as usual.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional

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

    if decision_id:
        decision_ids = context.setdefault("decision_ids", {})
        if isinstance(decision_ids, dict) and slot:
            decision_ids[slot] = decision_id
    return context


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

    record = GateDecisionRecord(
        id=decision_id,
        gate=gate,
        round_number=(
            _state_round(state) if round_number is None else int(round_number)
        ),
        stage=_state_stage(state) if stage is None else str(stage),
        actor=actor,
        delegated_by=resolved_delegation,
        mode="legacy",
        action=dict(action),
        rationale=rationale,
        snapshot_id=resolved_snapshot,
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
    )
    state.annotation_record.decision_id = record.id
    mark_gate_context(
        state, "annotation", terminal_recorded=True, presentation_resolved=True,
    )
    return record
