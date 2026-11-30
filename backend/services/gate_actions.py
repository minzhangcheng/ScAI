"""Pure, validated application of one gate action (Phase 1).

No I/O, locks, events, or workflow imports. Callers persist and signal.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from backend.models.schemas import (
    AnalysisPhase,
    AnalysisState,
    DirectionSelectionRecord,
    GateActor,
    GateDecisionRecord,
    SelectionEntry,
)
from backend.services.gate_decisions import (
    apply_annotation_confirmation,
    bind_gate_mandate,
    effective_gate_mode,
    gate_context,
    gate_decision_id,
    gate_mandate_policy,
    mark_gate_context,
    record_gate_decision,
)
from backend.services.supplementary_budget import (
    SupplementaryBudgetError,
    admit_supplementary_charge,
    gate_supplementary_source,
    validate_supplementary_admission,
)
from backend.services.interaction_record_capture import (
    get_or_open_direction_record,
    map_selections,
    populate_direction_record_from_state,
    resolve_integration_gate,
)


class GateActionError(ValueError):
    """Invalid action payload or actor for the gate."""


@dataclass(frozen=True)
class GateApplyResult:
    applied: bool
    action: Dict[str, Any]
    record: Optional[GateDecisionRecord]
    already_applied: bool = False
    nonterminal: bool = False
    supplementary_request_id: Optional[str] = None
    detail: str = ""


_GATE_ACTIONS = {
    "plan_review": {"approve", "skip", "modify"},
    "plan_revision": {"approve", "skip", "modify"},
    "annotation": {"confirm", "accept_pi_labels", "supplementary"},
    "direction": {"select", "let_pi_decide", "supplementary"},
    "round_acceptance": {"continue", "stop", "supplementary"},
    "integration": {"select", "let_pi_decide", "finalize"},
}

_ACTOR_ACTIONS = {
    "plan_review": {
        "user": {"approve", "skip", "modify"},
        "co_pi": {"approve", "skip"},
        "timer": {"approve", "skip"},
    },
    "plan_revision": {
        "user": {"approve", "skip", "modify"},
        "co_pi": {"approve", "skip"},
        "timer": {"approve", "skip"},
    },
    "annotation": {
        "user": {"confirm", "supplementary"},
        "co_pi": {"accept_pi_labels", "supplementary"},
        "timer": {"accept_pi_labels"},
    },
    "direction": {
        "user": {"select", "let_pi_decide", "supplementary"},
        "co_pi": {"select", "supplementary"},
        "timer": {"select"},
    },
    "round_acceptance": {
        "user": {"continue", "stop", "supplementary"},
        "co_pi": {"continue", "stop", "supplementary"},
        "timer": {"continue", "stop"},
    },
    "integration": {
        "user": {"select", "let_pi_decide", "finalize"},
        "co_pi": {"select", "finalize"},
        "timer": {"select", "finalize"},
    },
}


def _err(message: str) -> None:
    raise GateActionError(message)


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        _err(f"{name} must be boolean")
    return value


def _text(value: Any, name: str, *, max_length: int = 4000) -> str:
    if not isinstance(value, str):
        _err(f"{name} must be a string")
    text = value.strip()
    if not text:
        _err(f"{name} is required")
    if len(text) > max_length:
        _err(f"{name} is too long")
    return text


def _selection_entries(state: AnalysisState, gate: str) -> List[Dict[str, Any]]:
    if gate == "integration":
        return list(getattr(state, "integration_gate_candidates", None) or [])
    report = getattr(state, "exploration_report", None)
    return list(
        getattr(report, "research_direction_candidates", None) or []
        if report else []
    )


def _validate_selections(
    state: AnalysisState,
    gate: str,
    selections: Any,
    *,
    actor: GateActor,
    allow_empty: bool,
) -> List[Dict[str, Any]]:
    if not isinstance(selections, list):
        _err("selections must be a list")
    if not selections and not allow_empty:
        _err("selections may not be empty")
    candidates = _selection_entries(state, gate)
    texts = {
        str(candidate.get("direction") or "").strip()
        for candidate in candidates
        if str(candidate.get("direction") or "").strip()
    }
    normalized: List[Dict[str, Any]] = []
    for entry in selections:
        if not isinstance(entry, dict):
            _err("each selection must be an object")
        direction = _text(entry.get("direction"), "selection.direction")
        notes = entry.get("notes", "")
        if not isinstance(notes, str):
            _err("selection.notes must be a string")
        is_custom = entry.get("is_custom")
        if is_custom is not None and not isinstance(is_custom, bool):
            _err("selection.is_custom must be boolean")
        idx = entry.get("candidate_index")
        if idx is not None and (not isinstance(idx, int) or isinstance(idx, bool)):
            _err("selection.candidate_index must be an integer or null")
        if actor != "user" and direction not in texts:
            _err("co-PI/timer selection must match a current candidate")
        normalized.append({
            "direction": direction,
            "notes": notes,
            **(
                {"is_custom": is_custom}
                if is_custom is not None else {}
            ),
            **(
                {"candidate_index": idx}
                if idx is not None else {}
            ),
        })
    return normalized


def validate_gate_action(
    state: AnalysisState,
    gate: str,
    action: Dict[str, Any],
    *,
    actor: GateActor,
) -> Dict[str, Any]:
    if gate not in _GATE_ACTIONS:
        _err(f"unsupported gate {gate!r}")
    if actor not in ("user", "co_pi", "timer"):
        _err(f"unsupported actor {actor!r}")
    if not isinstance(action, dict):
        _err("action must be an object")
    kind = str(action.get("action") or "")
    if kind not in _GATE_ACTIONS[gate]:
        _err(f"unsupported action {kind!r} for {gate}")
    if kind not in _ACTOR_ACTIONS[gate][actor]:
        _err(f"actor {actor} may not use {kind} at {gate}")
    normalized: Dict[str, Any] = {"action": kind}

    if gate in {"plan_review", "plan_revision"}:
        if kind == "modify":
            if actor != "user":
                _err("only the user may modify a plan")
            from backend.models.schema_parts.session import validate_plan_feedback
            user_input = _text(action.get("user_input"), "user_input", max_length=65536)
            try:
                normalized["user_input"] = validate_plan_feedback(user_input)
            except ValueError as exc:
                _err(str(exc))
        allowed = {"action", "user_input"}
        extra = set(action) - allowed
        if extra:
            _err(f"unknown plan action fields: {sorted(extra)}")
        return normalized

    if gate == "annotation":
        if kind == "confirm":
            overrides = action.get("overrides", [])
            if not isinstance(overrides, list):
                _err("overrides must be a list")
            clean = []
            annotation_state = getattr(state, "annotation_state", None)
            cluster_ids = {
                cluster.cluster_id
                for cluster in (
                    getattr(annotation_state, "cluster_annotations", None) or []
                )
            } if annotation_state else set()
            for entry in overrides:
                if not isinstance(entry, dict):
                    _err("each override must be an object")
                cluster_id = entry.get("cluster_id", "")
                item = {"cluster_id": cluster_id}
                matched = cluster_id in cluster_ids
                if "user_override" in entry:
                    value = entry.get("user_override")
                    if matched and value is not None and not isinstance(value, str):
                        _err("override.user_override must be a string or null")
                    item["user_override"] = value
                clean.append(item)
            normalized["overrides"] = clean
        elif kind == "accept_pi_labels":
            pass
        else:
            normalized["request_text"] = _text(
                action.get("request_text"), "request_text", max_length=2000,
            )
        extra = set(action) - {"action", "overrides", "request_text"}
        if extra:
            _err(f"unknown annotation action fields: {sorted(extra)}")
        return normalized

    if gate in ("direction", "integration"):
        if kind == "select":
            allow_empty = gate == "direction"
            normalized["selections"] = _validate_selections(
                state, gate, action.get("selections", []),
                actor=actor, allow_empty=allow_empty,
            )
            for key in ("rejected_directions", "deferred_directions"):
                value = action.get(key, [])
                if value is not None and not isinstance(value, list):
                    _err(f"{key} must be a list")
                normalized[key] = list(value or [])
            outcome = action.get("decision_outcome")
            if outcome is not None and outcome not in (
                "selected", "none_selected", "tooling_failure",
            ):
                _err("decision_outcome is invalid")
            if outcome is not None:
                normalized["decision_outcome"] = outcome
            if gate == "integration" and not normalized["selections"]:
                _err("integration selection must be non-empty; use finalize")
        elif kind == "supplementary":
            normalized["request_text"] = _text(
                action.get("request_text"), "request_text", max_length=2000,
            )
        extra = set(action) - {
            "action", "selections", "rejected_directions",
            "deferred_directions", "decision_outcome", "request_text",
        }
        if extra:
            _err(f"unknown direction action fields: {sorted(extra)}")
        return normalized

    # round_acceptance
    if kind == "continue":
        if "has_input" in action:
            normalized["has_input"] = _bool(action["has_input"], "has_input")
    elif kind == "supplementary":
        normalized["request_text"] = _text(
            action.get("request_text"), "request_text", max_length=2000,
        )
    extra = set(action) - {"action", "has_input", "request_text"}
    if extra:
        _err(f"unknown round action fields: {sorted(extra)}")
    return normalized


def _stop_recommendation_is_proven(state: AnalysisState, stop) -> bool:
    """Whether this exact recommendation is the one its round result recorded.

    A reused gate instance can be replayed after a later recommendation
    replaced the earlier one.  When the recommendation carries review/dispatch
    identity, only an identity recorded with a round result of the same round
    and lineage may be consumed; legacy recommendations with no identity keep
    their historical behavior.  A later result for the same round (for example
    an integration result) does not hide the exploration result that owns the
    recommendation.
    """
    review_id = str(getattr(stop, "review_id", "") or "")
    dispatch_id = str(getattr(stop, "dispatch_id", "") or "")
    if not review_id and not dispatch_id:
        return True
    target_round = int(getattr(stop, "round_number", -1) or 0)
    target_lineage = str(getattr(stop, "lineage_id", None) or "main")
    for result in reversed(getattr(state, "round_results", None) or []):
        if int(getattr(result, "round_number", -1) or -1) != target_round:
            continue
        if str(getattr(result, "lineage_id", None) or "main") != target_lineage:
            continue
        recorded = getattr(result, "pi_stop_recommendation", None)
        if not isinstance(recorded, dict):
            continue
        if (
            str(recorded.get("review_id") or "") == review_id
            and str(recorded.get("dispatch_id") or "") == dispatch_id
        ):
            return True
    return False


def consume_round_stop_recommendation(
    state: AnalysisState, action: str, *, stage2_owner_commits: bool = False,
) -> bool:
    """Consume the advisory that this terminal answer has superseded.

    Only a gate answer owner or the lifecycle Stop owner calls this, in the
    same save as the decision it records; routing only reads the persisted
    facts.  A ``stage2`` Continue normally belongs to the same-round
    transition owner, which consumes the recommendation together with the
    transition it commits; that owner passes ``stage2_owner_commits=True``.
    A Stop always consumes, including on a Stage 1 ``stage2`` recommendation
    (the transition must not run).
    """
    loop = getattr(state, "round_loop", None)
    stop = getattr(loop, "round_stop_recommendation", None)
    if stop is None or getattr(stop, "consumed", False):
        return False
    if (
        action == "continue"
        and getattr(stop, "resume_stage", None) == "stage2"
        and not stage2_owner_commits
    ):
        return False
    from backend.services.lineage_visibility import current_lineage_id

    if int(getattr(stop, "round_number", -1)) != int(
        getattr(state, "current_round", 0) or 0
    ):
        return False
    if str(getattr(stop, "lineage_id", "") or "main") != current_lineage_id(state):
        return False
    if not _stop_recommendation_is_proven(state, stop):
        return False
    stop.consumed = True
    # The durable recommendation is a copy of this end-analysis continuation.
    # Consuming the copy must also retire the original, or a restart would
    # route back through literature research instead of honouring the answer.
    continuation = getattr(loop, "execution_review_continuation", None)
    if (
        continuation is not None
        and not getattr(continuation, "consumed", False)
        and str(getattr(continuation, "action", "") or "") == "end_analysis"
        and str(getattr(continuation, "review_id", "") or "")
        == str(getattr(stop, "review_id", "") or "")
        and str(getattr(continuation, "dispatch_id", "") or "")
        == str(getattr(stop, "dispatch_id", "") or "")
    ):
        continuation.consumed = True
    recovery = gate_context(state, "round_acceptance")
    if recovery.get("recovery_requires_user"):
        # The explicit answer superseded the user-only recovery presentation;
        # ``recovery_of`` keeps the old context as history.
        recovery["recovery_requires_user"] = False
    return True


def enter_stage2_after_round_continue(state: AnalysisState) -> bool:
    """Apply the durable part of a same-round Continue in the answer transaction."""
    stop = state.round_loop.round_stop_recommendation
    if stop is None or stop.resume_stage != "stage2":
        return False
    if not consume_round_stop_recommendation(state, "continue", stage2_owner_commits=True):
        return False
    state.current_plan = None
    state.final_report_requested = False
    return True


def _record_exists(state: AnalysisState, decision_id: str) -> Optional[GateDecisionRecord]:
    for record in state.gate_decision_records:
        if record.id == decision_id:
            return record
    return None


def _context_terminal_record(
    state: AnalysisState, context: Dict[str, Any],
) -> Optional[GateDecisionRecord]:
    ids = set(str(item) for item in (context.get("record_ids") or []))
    for record in reversed(state.gate_decision_records):
        if record.id in ids and record.actor in ("user", "co_pi", "timer"):
            if context.get("terminal_recorded"):
                return record
    return None


def _record_meta(
    state: AnalysisState,
    gate: str,
    escalation,
    context: Dict[str, Any],
) -> Dict[str, Any]:
    if escalation is not None:
        return {
            "mode": escalation.mode,
            "mandate_version": escalation.mandate_version,
            "escalation_id": escalation.id,
            "gate_instance_id": escalation.gate_instance_id,
        }
    return {
        "mode": effective_gate_mode(state, gate),
        "mandate_version": context.get("mandate_version"),
        "gate_instance_id": context.get("instance_id"),
    }


def _finish_record(
    state: AnalysisState,
    gate: str,
    action: Dict[str, Any],
    *,
    actor: GateActor,
    decision_id: str,
    rationale: str,
    context: Dict[str, Any],
    meta: Dict[str, Any],
    claim_ids: Optional[List[str]] = None,
) -> GateApplyResult:
    record = record_gate_decision(
        state,
        gate=gate,
        actor=actor,
        action=action,
        round_number=context.get("round_number", state.current_round),
        stage=str(context.get("stage") or ""),
        rationale=rationale,
        decision_id=decision_id,
        claim_ids=claim_ids,
        mode=meta.get("mode"),
        mandate_version=meta.get("mandate_version"),
        escalation_id=meta.get("escalation_id"),
        gate_instance_id=meta.get("gate_instance_id"),
    )
    mark_gate_context(
        state, gate,
        terminal_recorded=True,
        presentation_resolved=True,
        decision_id=record.id,
    )
    return GateApplyResult(True, action, record)


def _supplementary_request_for_decision(
    state: AnalysisState, decision_id: str,
) -> Optional[str]:
    sandbox_state = getattr(state, "sandbox_state", None) or {}
    request_map = sandbox_state.get("supplementary_requests_v1")
    if not isinstance(request_map, dict):
        return None
    for request_id, record in request_map.items():
        if not isinstance(record, dict):
            continue
        if str(record.get("decision_id") or "") == str(decision_id):
            return str(request_id)
    return None


def _create_supplementary(
    state: AnalysisState,
    *,
    target: str,
    request_text: str,
    decision_id: Optional[str] = None,
    request_id: Optional[str] = None,
) -> str:
    request_id = request_id or f"supp_{uuid.uuid4().hex[:12]}"
    request_scope_id = f"supp_scope_{uuid.uuid4().hex[:12]}"
    sandbox_state = dict(getattr(state, "sandbox_state", None) or {})
    request_map = dict(sandbox_state.get("supplementary_requests_v1") or {})
    now = datetime.now().isoformat()
    request_map[request_id] = {
        "request_id": request_id,
        "decision_id": decision_id,
        "request_text": str(request_text)[:2000],
        "target": str(target),
        "round_number": int(getattr(state, "current_round", 0) or 0),
        "request_scope_id": request_scope_id,
        "status": "queued",
        "adata_source": None,
        "source_selection_signature": None,
        "adata_source_preparation_id": None,
        "created_at": now,
        "updated_at": now,
        "error_summary": None,
    }
    sandbox_state["supplementary_requests_v1"] = request_map
    state.sandbox_state = sandbox_state
    return request_id


def _supplementary_cleanup(state: AnalysisState, request_id: str) -> None:
    """Drop an unadmitted request record created for a refused proposal."""
    sandbox_state = dict(getattr(state, "sandbox_state", None) or {})
    request_map = dict(sandbox_state.get("supplementary_requests_v1") or {})
    if request_map.pop(str(request_id), None) is not None:
        sandbox_state["supplementary_requests_v1"] = request_map
        state.sandbox_state = sandbox_state


def _apply_supplementary_action(
    state: AnalysisState,
    gate: str,
    *,
    target: str,
    action: Dict[str, Any],
    actor: GateActor,
    rationale: str,
    context: Dict[str, Any],
    meta: Dict[str, Any],
    decision_id: Optional[str] = None,
) -> GateApplyResult:
    # Admission uses the policy frozen when this gate was presented, never the
    # mandate as it happens to read when the answer arrives.
    if gate_context(state, gate).get("supplementary_budget_blocked"):
        raise SupplementaryBudgetError(
            "wall_clock_budget_exhausted",
            "This supplementary run reached its wall-clock limit. Decide with the existing evidence or stop.",
        )
    bind_gate_mandate(state, gate)
    mandate = gate_mandate_policy(state, gate)
    if mandate is None:
        raise SupplementaryBudgetError(
            "supplementary_policy_unavailable",
            "The policy this gate was opened under is unavailable; request the "
            "supplementary analysis again from the original gate so it can be "
            "reauthorized under a frozen policy.",
        )
    source = gate_supplementary_source(state, gate)
    stage_value, scope_value = source["stage"], source["budget_scope"]
    # Admission is the only enforcement boundary: a stale model/timer proposal
    # must never create a request record that later bypasses the budget.
    validate_supplementary_admission(
        state, actor=actor, mandate=mandate,
        budget_scope_value=scope_value,
    )
    request_id = f"supp_{uuid.uuid4().hex[:12]}"
    # A caller that already owns a durable decision id passes it in, which lets
    # apply_gate_action's replay branch collapse a repeated submission onto the
    # one request/charge instead of appending a second charge.
    decision_id = decision_id or gate_decision_id(
        state, gate, f"supplementary:{request_id}",
    )
    request_id = _create_supplementary(
        state, target=target,
        request_text=action["request_text"],
        decision_id=decision_id,
        request_id=request_id,
    )
    request_map = dict(
        (getattr(state, "sandbox_state", None) or {}).get(
            "supplementary_requests_v1"
        ) or {}
    )
    request_scope_id = str(
        (request_map.get(request_id) or {}).get("request_scope_id") or ""
    )
    if request_id in request_map:
        request_map[request_id]["decision_id"] = decision_id
        sandbox_state = dict(getattr(state, "sandbox_state", None) or {})
        sandbox_state["supplementary_requests_v1"] = request_map
        state.sandbox_state = sandbox_state
    charge = admit_supplementary_charge(
        state,
        request_id=request_id,
        gate=gate,
        decision_id=decision_id,
        actor=actor,
        delegated_by=(
            "user" if actor == "user"
            else str(context.get("delegated_by") or "co_pi")
        ),
        gate_instance_id=str(meta.get("gate_instance_id") or ""),
        run_scope_id=request_scope_id,
        settlement_scope_id=request_scope_id,
        source="gate_action",
        mandate=mandate,
        stage=stage_value,
        budget_scope_value=scope_value,
        plan=source.get("plan"),
        dispatch=source.get("dispatch"),
        plan_id=str(source.get("plan_id") or ""),
        plan_version=str(source.get("plan_version") or ""),
        dispatch_id=str(source.get("dispatch_id") or ""),
    )
    request_map = dict(
        (getattr(state, "sandbox_state", None) or {}).get(
            "supplementary_requests_v1"
        ) or {}
    )
    if request_id in request_map:
        request_map[request_id].update({
            "charge_id": charge.id,
            "charge_actor": actor,
            "charge_counts_toward_budget": charge.counts_toward_budget,
            "budget_scope": charge.budget_scope,
            "stage": charge.stage,
            "round_number": charge.round_number,
            "plan_id": charge.plan_id,
            "plan_version": charge.plan_version,
            "dispatch_id": charge.dispatch_id,
        })
        sandbox_state = dict(getattr(state, "sandbox_state", None) or {})
        sandbox_state["supplementary_requests_v1"] = request_map
        state.sandbox_state = sandbox_state
    record = record_gate_decision(
        state, gate=gate, actor=actor,
        action={"action": "supplementary"},
        round_number=context.get("round_number", state.current_round),
        stage=str(context.get("stage") or ""),
        rationale=rationale, decision_id=decision_id,
        mode=meta.get("mode"),
        mandate_version=meta.get("mandate_version"),
        escalation_id=meta.get("escalation_id"),
        gate_instance_id=meta.get("gate_instance_id"),
    )
    return GateApplyResult(
        True, {"action": "supplementary"}, record,
        nonterminal=True, supplementary_request_id=request_id,
    )


def _apply_direction(
    state: AnalysisState,
    gate: str,
    action: Dict[str, Any],
    *,
    actor: GateActor,
    decision_id: str,
    rationale: str,
    context: Dict[str, Any],
    meta: Dict[str, Any],
    legacy_single_direction: Optional[str] = None,
) -> GateApplyResult:
    kind = action["action"]
    if kind == "supplementary":
        return _apply_supplementary_action(
            state, gate, target=gate,
            action=action, actor=actor, rationale=rationale,
            context=context, meta=meta, decision_id=decision_id,
        )
    if kind == "let_pi_decide":
        if gate == "integration":
            rec = resolve_integration_gate(
                state, event_type="open", clear_gate=False,
            )
            state.analysis_phase = AnalysisPhase.INNOVATION
        else:
            rec = get_or_open_direction_record(
                state,
                round_number=int(context.get("round_number", state.current_round)),
                phase="exploration",
            )
            populate_direction_record_from_state(state, rec, "open")
        rec.let_pi_decide = True
        rec.event_type = "open"
        state.user_chosen_direction = "[PI_DECIDE]"
        state.pending_human_input = "[PI_DECIDE]"
        mark_gate_context(
            state, gate, delegated_by="user", presentation_resolved=True,
        )
        context["answer_escalation_id"] = meta.get("escalation_id")
        return GateApplyResult(True, action, None, nonterminal=True)

    selections = list(action.get("selections") or [])
    if gate == "integration":
        rec = resolve_integration_gate(
            state, event_type="select", clear_gate=False,
        )
    else:
        rec = get_or_open_direction_record(
            state,
            round_number=int(context.get("round_number", state.current_round)),
            phase="exploration",
        )
        populate_direction_record_from_state(state, rec, "select")

    if actor == "user":
        rec.selections = map_selections(selections, rec.candidates)
        rec.event_type = "select"
        if gate == "integration":
            state.user_chosen_directions = (
                list(state.user_chosen_directions or []) + selections
            )
            state.analysis_phase = AnalysisPhase.INNOVATION
            state.max_rounds = state.current_round + len(selections)
            state.directions_queue = [dict(item) for item in selections]
            state.active_direction_batch = [dict(item) for item in selections]
            state.pending_integration = False
            state.user_chosen_direction = None
            state.pending_human_input = json.dumps(
                [item.get("direction", "") for item in selections],
                ensure_ascii=False,
            )
            state.integration_gate_candidates = []
            state.integration_gate_literature_evidence = []
        else:
            state.user_chosen_directions = [dict(item) for item in selections]
            state.directions_queue = [dict(item) for item in selections]
            state.active_direction_batch = [dict(item) for item in selections]
            state.pending_integration = False
            state.max_rounds = len(selections) + 1
            if not selections:
                state.final_report_requested = True
                state.user_chosen_directions = []
                state.directions_queue = []
                state.active_direction_batch = []
                state.user_chosen_direction = None
                state.pending_human_input = None
                state.max_rounds = state.current_round
            elif legacy_single_direction is not None:
                # Preserve the pre-Phase-1 single-direction route shape.
                state.user_chosen_direction = legacy_single_direction
                state.pending_human_input = legacy_single_direction
            else:
                state.user_chosen_direction = None
                state.pending_human_input = json.dumps(
                    [item.get("direction", "") for item in selections],
                    ensure_ascii=False,
                )
        record_action = {"selections": [
            entry.model_dump(mode="json") for entry in rec.selections
        ]}
    else:
        rec.pi_selected = [
            {"direction": item["direction"], "notes": item.get("notes", "")}
            for item in selections
        ]
        rec.event_type = "pi_decide"
        rec.let_pi_decide = True
        rec.declined = list(action.get("rejected_directions") or [])
        outcome = action.get("decision_outcome")
        rec.decision_outcome = outcome or (
            "selected" if selections else "none_selected"
        )
        deferred = list(action.get("deferred_directions") or [])
        note = ""
        if deferred:
            names = ", ".join(
                str(item.get("direction") or "") for item in deferred[:20]
            )
            note = f" Deferred by per-gate cap: {names}."
        rec.selection_rationale = (rationale or "") + note
        if gate == "integration":
            state.user_chosen_directions = (
                list(state.user_chosen_directions or []) + selections
            )
            state.analysis_phase = AnalysisPhase.INNOVATION
            state.max_rounds = state.current_round + len(selections)
            state.directions_queue = [dict(item) for item in selections]
            state.active_direction_batch = [dict(item) for item in selections]
            state.pending_integration = False
            state.user_chosen_direction = None
            state.pending_human_input = None
            state.integration_gate_candidates = []
            state.integration_gate_literature_evidence = []
        else:
            state.user_chosen_directions = [dict(item) for item in selections]
            state.directions_queue = [dict(item) for item in selections]
            state.active_direction_batch = [dict(item) for item in selections]
            state.pending_integration = False
            state.max_rounds = len(selections) + 1
            state.user_chosen_direction = None
            state.pending_human_input = None
            if not selections:
                state.final_report_requested = True
                state.user_chosen_directions = []
                state.directions_queue = []
                state.active_direction_batch = []
                state.max_rounds = state.current_round
        record_action = {"pi_selected": list(rec.pi_selected)}
        if rec.decision_outcome:
            record_action["decision_outcome"] = rec.decision_outcome
        if rec.declined:
            record_action["rejected_directions"] = list(rec.declined)

    result = _finish_record(
        state, gate, record_action,
        actor=actor, decision_id=decision_id, rationale=rationale,
        context=context, meta=meta,
    )
    rec.decision_id = result.record.id if result.record else None
    return result


def apply_gate_action(
    state: AnalysisState, gate: str, action: Dict[str, Any], *,
    actor: GateActor, decision_id: Optional[str], rationale: str = "",
    claim_ids: Optional[List[str]] = None, escalation=None,
    effective_context: Optional[Dict[str, Any]] = None,
    record_action: Optional[Dict[str, Any]] = None,
    legacy_single_direction: Optional[str] = None,
) -> GateApplyResult:
    context = effective_context if isinstance(effective_context, dict) else gate_context(state, gate)
    normalized = validate_gate_action(state, gate, action, actor=actor)
    intent = {"gate": gate, "actor": actor, "action": normalized,
              "instance_id": context.get("instance_id")}
    existing = _record_exists(state, decision_id) if decision_id else None
    nonlegacy = effective_gate_mode(state, gate) != "legacy"
    if existing is not None and nonlegacy:
        retained = (context.get("action_intents") or {}).get(existing.id)
        if retained is None:
            # Old records can only be replayed where their retained payload is
            # sufficient to verify the complete action. The HTTP answer cursor
            # independently supplies stable historical results.
            retained_action = dict(existing.action)
            if normalized.get("action") == "supplementary":
                request_id = _supplementary_request_for_decision(state, existing.id)
                request = ((state.sandbox_state or {}).get("supplementary_requests_v1") or {}).get(request_id, {})
                retained_action["request_text"] = request.get("request_text")
            same = (
                existing.gate == gate and existing.actor == actor
                and existing.gate_instance_id == context.get("instance_id")
                and retained_action == (record_action or normalized)
            )
        else:
            same = retained == intent
        if not same:
            _err("decision id already carries a different or unverifiable action")
    # Collect the limitations this timer answer would accept *before* the apply
    # mutates the gate context or the scientific state.  A post-answer read
    # would describe the next question, not the one the user was shown.
    timer_reasons: Optional[List[Dict[str, Any]]] = None
    timer_round_number = 0
    if actor == "timer" and existing is None:
        from backend.services.research_mandate import blocking_reasons

        timer_context = gate_context(state, gate)
        timer_question = escalation if escalation is not None else {
            **timer_context, "gate": gate,
        }
        timer_reasons = blocking_reasons(state, timer_question)
        timer_round_number = (
            int(getattr(escalation, "round_number", 0) or 0)
            if escalation is not None
            else int(
                timer_context.get("round_number")
                or getattr(state, "current_round", 0) or 0
            )
        )
    result = _apply_gate_action_unchecked(
        state, gate, normalized, actor=actor, decision_id=decision_id,
        rationale=rationale, claim_ids=claim_ids, escalation=escalation,
        effective_context=context, record_action=record_action,
        legacy_single_direction=legacy_single_direction,
    )
    if (
        actor == "timer"
        and result.record is not None
        and not result.already_applied
        and timer_reasons is not None
    ):
        from backend.services.conclusion_readiness import record_user_limitation_acceptance

        policy_code = (
            (escalation.result_summary or {}).get("policy_code")
            if escalation is not None else ""
        )
        if policy_code:
            result.record.policy_code = policy_code
        for reason in timer_reasons:
            quality = bool(reason.get("quality"))
            delegated_soft = bool(policy_code) and reason["code"] in {
                "sample_count_conflict", "annotation_low_confidence",
            }
            if not (quality or delegated_soft):
                continue
            record_user_limitation_acceptance(
                state,
                trigger_code=reason["code"],
                trigger_detail=reason["detail"],
                round_number=timer_round_number,
                lineage_id=str(
                    getattr(result.record, "lineage_id", "") or "main"
                ),
                decision_id=result.record.id,
                actor="timer",
                policy_code=policy_code or "ordinary_timer",
            )
    if nonlegacy and result.record is not None and not result.already_applied:
        context.setdefault("action_intents", {})[result.record.id] = intent
    return result


def _apply_gate_action_unchecked(
    state: AnalysisState,
    gate: str,
    action: Dict[str, Any],
    *,
    actor: GateActor,
    decision_id: Optional[str],
    rationale: str = "",
    claim_ids: Optional[List[str]] = None,
    escalation=None,
    effective_context: Optional[Dict[str, Any]] = None,
    record_action: Optional[Dict[str, Any]] = None,
    legacy_single_direction: Optional[str] = None,
) -> GateApplyResult:
    normalized = validate_gate_action(state, gate, action, actor=actor)
    existing = (
        _record_exists(state, decision_id)
        if decision_id is not None else None
    )
    if existing is not None:
        expected = record_action or normalized
        supplementary_replay = (
            existing.action.get("action") == "supplementary"
            and expected.get("action") == "supplementary"
        )
        if (
            effective_gate_mode(state, gate) != "legacy"
            and (
                existing.gate != gate
                or existing.actor != actor
                or (
                    existing.action.get("action")
                    and expected.get("action")
                    and existing.action != expected
                    and not supplementary_replay
                )
            )
        ):
            _err("decision id already carries a different action")
        request_id = (
            _supplementary_request_for_decision(state, existing.id)
            if existing.action.get("action") == "supplementary"
            else None
        )
        # A replay is a read: the original answer consumed the recommendation
        # that existed when it was recorded.  A later recommendation may belong
        # to a different dispatch/review and is left for its own answer owner.
        return GateApplyResult(
            True, dict(existing.action), existing, True,
            nonterminal=existing.action.get("action") == "supplementary",
            supplementary_request_id=request_id,
        )
    context = effective_context if isinstance(effective_context, dict) else gate_context(state, gate)
    if not context:
        _err("no gate context for apply")
    if effective_gate_mode(state, gate) != "legacy" and context.get("terminal_recorded"):
        _err("nonlegacy terminal presentation already resolved")
    kind = normalized["action"]
    if decision_id is None and kind != "supplementary":
        _err("decision id is required for a terminal gate action")
    meta = _record_meta(state, gate, escalation, context)

    if gate in {"plan_review", "plan_revision"}:
        if kind == "modify":
            return GateApplyResult(False, normalized, None, nonterminal=True)
        plan = getattr(state, "current_plan", None)
        if plan is None:
            _err("no plan to apply")
        plan.status = "approved"
        plan.approved_at = datetime.now()
        state.current_plan = plan
        return _finish_record(
            state, gate, record_action or {"action": kind},
            actor=actor, decision_id=decision_id, rationale=rationale,
            context=context, meta=meta, claim_ids=claim_ids,
        )

    if gate == "annotation":
        if kind == "supplementary":
            return _apply_supplementary_action(
                state, "annotation", target="annotation",
                action=normalized, actor=actor, rationale=rationale,
                context=context, meta=meta, decision_id=decision_id,
            )
        if kind == "confirm":
            record = apply_annotation_confirmation(
                state, normalized.get("overrides", []),
                actor=actor, decision_id=decision_id,
                rationale=rationale,
                escalation_id=meta.get("escalation_id"),
                mode=meta.get("mode"),
                mandate_version=meta.get("mandate_version"),
                gate_instance_id=meta.get("gate_instance_id"),
            )
            if record is None:
                _err("annotation state is absent")
            return GateApplyResult(True, dict(record.action), record)
        record = apply_annotation_confirmation(
            state, [], actor=actor, decision_id=decision_id,
            rationale=rationale,
            escalation_id=meta.get("escalation_id"),
            mode=meta.get("mode"),
            mandate_version=meta.get("mandate_version"),
            gate_instance_id=meta.get("gate_instance_id"),
        )
        if record is None:
            _err("annotation state is absent")
        return GateApplyResult(True, dict(record.action), record)

    if gate in ("direction", "integration"):
        if kind == "finalize":
            rec = resolve_integration_gate(state, event_type="finalize")
            state.final_report_requested = True
            result = _finish_record(
                state, "integration", {"action": "finalize"},
                actor=actor, decision_id=decision_id, rationale=rationale,
                context=context, meta=meta,
            )
            rec.decision_id = result.record.id if result.record else None
            return result
        return _apply_direction(
            state, gate, normalized,
            actor=actor, decision_id=decision_id, rationale=rationale,
            context=context, meta=meta,
            legacy_single_direction=legacy_single_direction,
        )

    # round acceptance
    if context.get("recovery_requires_user") and (
        actor != "user" or kind not in {"continue", "stop"}
    ):
        # A gate whose archived answer could not be proven is a dedicated
        # user-only recovery presentation: no timer/co-PI answer and no new
        # supplement may stand in for the user's explicit choice.
        _err("the archived round decision requires an explicit user answer")
    if kind == "supplementary":
        return _apply_supplementary_action(
            state, gate, target="round",
            action=normalized, actor=actor, rationale=rationale,
            context=context, meta=meta, decision_id=decision_id,
        )
    record_action = {"action": kind}
    if kind == "continue" and actor == "user":
        record_action["has_input"] = bool(normalized.get("has_input", False))
    if kind in {"continue", "stop"}:
        consume_round_stop_recommendation(state, kind)
    if kind == "stop":
        if getattr(state, "original_max_rounds", None) is None:
            state.original_max_rounds = state.max_rounds
        state.max_rounds = state.current_round
    result = _finish_record(
        state, gate, record_action,
        actor=actor, decision_id=decision_id, rationale=rationale,
        context=context, meta=meta, claim_ids=claim_ids,
    )
    if context.get("recovery_requires_user"):
        # The explicit user answer superseded the recovery presentation; the
        # old context stays recorded in ``recovery_of`` as history.
        context["recovery_requires_user"] = False
    return result
