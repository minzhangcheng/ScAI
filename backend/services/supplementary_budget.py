"""Typed supplementary admissions and the unified execution-cycle budget.

Ordinary additional dispatches and admitted automatic supplementary requests
share one cycle budget.  A charge records the admission fact; it is not a
dispatch, execution, or request-state record.
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from backend.models.schema_parts.round_loop import SupplementaryCharge
from backend.services.execution_cycles import (
    MAX_ADDITIONAL_EXECUTION_CYCLES,
    additional_cycles_used,
    budget_scope,
)
from backend.services.lineage_visibility import (
    current_lineage_id,
    record_visible_for_state,
)
from backend.services.run_budget import KIND_CYCLES, budget_policy_digest


class SupplementaryBudgetError(RuntimeError):
    """The request cannot be admitted under the current shared budget."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)


TERMINAL_SUPPLEMENTARY_STATUSES = frozenset(
    {"settled", "failed", "budget_blocked"}
)


def is_terminal_supplementary_status(status: Any) -> bool:
    """One terminal test for every supplementary request consumer.

    ``budget_blocked`` is terminal for the same reason ``failed`` is: the run
    stopped with its charge retained, so queue recovery, restart reconstruction,
    stop cancellation, compaction and gate recovery must all treat it as done.
    """
    return str(status or "").strip().lower() in TERMINAL_SUPPLEMENTARY_STATUSES


def supplementary_charges(
    analysis_state: Any,
    *,
    budget_scope_value: Optional[str] = None,
) -> List[SupplementaryCharge]:
    records = list(
        getattr(getattr(analysis_state, "round_loop", None),
                "supplementary_charges", None) or []
    )
    if budget_scope_value is not None:
        records = [
            record for record in records
            if str(record.budget_scope or "") == str(budget_scope_value)
        ]
    return records


def supplementary_cycles_used(analysis_state: Any, *, budget_scope_value: str) -> int:
    return sum(
        1
        for charge in supplementary_charges(
            analysis_state, budget_scope_value=budget_scope_value,
        )
        if bool(charge.counts_toward_budget)
        and record_visible_for_state(charge, analysis_state)
    )


def charge_for_request(
    analysis_state: Any, request_id: Optional[str],
) -> Optional[SupplementaryCharge]:
    target = str(request_id or "").strip()
    if not target:
        return None
    for charge in supplementary_charges(analysis_state):
        if str(charge.request_id or "") == target:
            return charge
    return None


def charge_for_decision(
    analysis_state: Any, decision_id: Optional[str],
) -> Optional[SupplementaryCharge]:
    target = str(decision_id or "").strip()
    if not target:
        return None
    for charge in supplementary_charges(analysis_state):
        if str(charge.decision_id or "") == target:
            return charge
    return None


def _budget(mandate: Any) -> Any:
    return getattr(mandate, "budget", None)


def _cycle_limit(analysis_state: Any, mandate: Any, scope: str) -> int:
    configured = MAX_ADDITIONAL_EXECUTION_CYCLES
    budget = _budget(mandate)
    if budget is not None:
        configured = int(
            getattr(budget, "max_additional_cycles",
                    MAX_ADDITIONAL_EXECUTION_CYCLES)
        )
    from backend.services.execution_cycles import budget_extension_total

    return max(0, configured) + budget_extension_total(analysis_state, scope)


def budget_status(
    analysis_state: Any,
    *,
    mandate: Any = None,
    budget_scope_value: Optional[str] = None,
    now: Optional[datetime] = None,
    admission_identity: Optional[Tuple[str, int]] = None,
) -> Dict[str, Any]:
    """One projection of the shared cycle/wall-clock budget for gate decisions."""
    mandate = mandate or getattr(analysis_state, "research_mandate", None)
    scope = str(budget_scope_value or budget_scope(analysis_state, None))
    used = additional_cycles_used(analysis_state, budget_scope=scope)
    limit = _cycle_limit(analysis_state, mandate, scope)
    remaining = max(0, limit - used)
    wall_issues: List[Dict[str, Any]] = []
    if mandate is not None:
        from backend.services.run_budget import check_run_budget

        wall_issues = [
            issue for issue in check_run_budget(
                analysis_state, mandate=mandate, now=now,
                admission_identity=admission_identity,
            )
            if str(issue.get("limit_kind") or "") == "wall_clock"
        ]
    return {
        "budget_scope": scope,
        "cycles_used": used,
        "cycles_limit": limit,
        "cycles_remaining": remaining,
        "wall_clock_exhausted": bool(wall_issues),
        "wall_clock_issue": wall_issues[0] if wall_issues else None,
        "policy_digest": budget_policy_digest(mandate, KIND_CYCLES),
    }


def resolve_supplementary_scope(
    analysis_state: Any,
    *,
    plan: Any = None,
    dispatch: Any = None,
    stage: Optional[str] = None,
) -> Tuple[str, str, int]:
    """Freeze the true stage/scope of a supplementary admission.

    The gate's own ``stage`` is often a phase name (``exploration``); the
    source plan or dispatch is authoritative.  Unresolved inputs fall back to
    the current round's full scope rather than inventing a fresh free scope.
    """
    source_dispatch = dispatch
    if source_dispatch is None:
        from backend.services.execution_cycles import find_dispatch

        intent = getattr(
            getattr(analysis_state, "round_loop", None),
            "pending_text_revision_dispatch", None,
        )
        source_dispatch = find_dispatch(
            analysis_state, getattr(intent, "dispatch_id", None),
        ) if intent is not None else None
    if dispatch is not None or source_dispatch is not None:
        record = dispatch if dispatch is not None else source_dispatch
        stage_value = str(getattr(record, "stage", "") or "full")
        round_number = int(
            getattr(record, "round_number", 0)
            or getattr(analysis_state, "current_round", 0) or 0
        )
        scope = str(
            getattr(record, "budget_scope", "")
            or budget_scope(analysis_state, stage_value,
                            round_number=round_number)
        )
    else:
        source_plan = plan if plan is not None else getattr(
            analysis_state, "current_plan", None,
        )
        requested_stage = str(stage or "")
        if requested_stage not in {"stage1", "stage2", "full"}:
            requested_stage = ""
        stage_value = str(
            requested_stage or getattr(source_plan, "stage", "") or "full"
        )
        if stage_value not in {"stage1", "stage2", "full"}:
            stage_value = "full"
        round_number = int(getattr(analysis_state, "current_round", 0) or 0)
        scope = budget_scope(analysis_state, stage_value,
                             round_number=round_number)
    return stage_value, scope, round_number


_BUDGET_SCOPE_PATTERN = re.compile(r"^r[0-9]+:(?:stage1|stage2|full)$")
_BUDGET_STAGES = {"stage1", "stage2", "full"}


def is_valid_budget_scope(value: Any) -> bool:
    """Whether ``value`` is one durable ``r{n}:{stage}`` budget identity."""
    return bool(_BUDGET_SCOPE_PATTERN.fullmatch(str(value or "").strip()))


def budget_scope_stage(value: Any) -> str:
    """The stage of a valid budget scope, else an empty string."""
    text = str(value or "").strip()
    if not is_valid_budget_scope(text):
        return ""
    return text.split(":", 1)[1]


def budget_scope_round(value: Any) -> Optional[int]:
    """The round of a valid budget scope, else ``None``."""
    text = str(value or "").strip()
    if not is_valid_budget_scope(text):
        return None
    try:
        return int(text.split(":", 1)[0][1:])
    except ValueError:
        return None


def visible_dispatch(analysis_state: Any, dispatch_id: Any) -> Optional[Any]:
    """The dispatch this branch may read, else ``None``.

    A scope copied from an invisible dispatch proves nothing about this
    request: it belongs to a foreign lineage or round.
    """
    target = str(dispatch_id or "").strip()
    if not target:
        return None
    from backend.services.execution_cycles import find_dispatch

    dispatch = find_dispatch(analysis_state, target)
    if dispatch is None or not record_visible_for_state(
        dispatch, analysis_state,
    ):
        return None
    return dispatch


def gate_supplementary_source(
    analysis_state: Any, gate: str,
) -> Dict[str, Any]:
    """Resolve the plan, dispatch, stage and scope this gate belongs to.

    One owner for admission, the co-PI prompt and the page projection: the
    gate's own plan/dispatch is authoritative, never whatever happens to be
    current when the request later executes.  A gate whose stage is a phase
    name resolves through its dispatch/plan stage instead.
    """
    from backend.services.execution_cycles import TERMINAL_DISPATCH_STATES, dispatch_records
    from backend.services.gate_decisions import gate_context
    from backend.services.plan_versions import plan_version_by_id

    context = gate_context(analysis_state, gate)
    gate_round = int(context.get("round_number", getattr(analysis_state, "current_round", 0)) or 0)
    plan_id = str(context.get("plan_id") or "")
    plan = plan_version_by_id(analysis_state, plan_id) if plan_id else getattr(analysis_state, "current_plan", None)
    plan_id = plan_id or str(getattr(plan, "id", "") or "")
    candidates = [
        record for record in dispatch_records(analysis_state, round_number=gate_round)
        if record_visible_for_state(record, analysis_state)
        and (not plan_id or record.plan_id == plan_id)
    ]
    intent = getattr(getattr(analysis_state, "round_loop", None), "pending_text_revision_dispatch", None)
    dispatch = None
    for identifier in (context.get("dispatch_id"), getattr(intent, "dispatch_id", None)):
        if identifier:
            dispatch = next((item for item in candidates if item.dispatch_id == identifier), None)
            if dispatch:
                break
    if dispatch is None and candidates:
        dispatch = next((item for item in reversed(candidates) if item.state not in TERMINAL_DISPATCH_STATES), candidates[-1])
    if dispatch and not plan_id:
        plan_id = str(dispatch.plan_id or "")
        plan = plan_version_by_id(analysis_state, plan_id)

    stages = (getattr(dispatch, "stage", ""), getattr(plan, "stage", ""), context.get("stage"))
    stage = next((value for value in stages if value in _BUDGET_STAGES), "full")
    scope = str(getattr(dispatch, "budget_scope", "") or "")
    if not is_valid_budget_scope(scope) or budget_scope_round(scope) != gate_round or budget_scope_stage(scope) != stage:
        scope = budget_scope(analysis_state, stage, round_number=gate_round)
    return {
        "plan": plan,
        "dispatch": dispatch,
        "plan_id": plan_id,
        "plan_version": str(getattr(dispatch, "plan_version", "") or plan_id),
        "dispatch_id": str(getattr(dispatch, "dispatch_id", "") or ""),
        "stage": stage,
        "budget_scope": scope,
        "round_number": gate_round,
    }


def gate_supplementary_scope(
    analysis_state: Any, gate: str,
) -> Tuple[str, str, int]:
    """Freeze the budget scope of a supplementary request made at ``gate``."""
    source = gate_supplementary_source(analysis_state, gate)
    return (
        str(source["stage"]),
        str(source["budget_scope"]),
        int(source["round_number"]),
    )


def _wall_clock_budget_error() -> SupplementaryBudgetError:
    """The one wall-clock refusal shared by apply and start admission."""
    return SupplementaryBudgetError(
        "wall_clock_budget_exhausted",
        "The wall-clock budget is exhausted; a supplementary analysis "
        "cannot be started.",
    )


def validate_supplementary_admission(
    analysis_state: Any,
    *,
    actor: str,
    mandate: Any = None,
    budget_scope_value: Optional[str] = None,
    now: Optional[datetime] = None,
    admission_identity: Optional[Tuple[str, int]] = None,
) -> Dict[str, Any]:
    """Reject an automatic supplement that would exceed the shared budget.

    A direct user request is exempt from the cycle count, but never from the
    wall-clock limit; a co-PI/timer automatic request must fit in the remaining
    cycles.  This is the only enforcement boundary for both new requests and
    stale timer/model proposals.
    """
    status = budget_status(
        analysis_state, mandate=mandate,
        budget_scope_value=budget_scope_value, now=now,
        admission_identity=admission_identity,
    )
    if status["wall_clock_exhausted"]:
        raise _wall_clock_budget_error()
    if actor != "user" and int(status["cycles_remaining"]) <= 0:
        raise SupplementaryBudgetError(
            "supplementary_cycle_budget_exhausted",
            "No execution cycles remain; automatic supplementary analysis "
            "requires an explicit user request at the original gate.",
        )
    return status


def admit_supplementary_charge(
    analysis_state: Any,
    *,
    request_id: str,
    gate: str,
    decision_id: str = "",
    actor: str = "co_pi",
    delegated_by: Optional[str] = None,
    gate_instance_id: str = "",
    run_scope_id: str = "",
    settlement_scope_id: str = "",
    plan: Any = None,
    dispatch: Any = None,
    source: str = "gate_action",
    mandate: Any = None,
    stage: Optional[str] = None,
    budget_scope_value: Optional[str] = None,
    plan_id: str = "",
    plan_version: str = "",
    dispatch_id: str = "",
    lineage_id: Optional[str] = None,
) -> SupplementaryCharge:
    """Append the one immutable charge for an admitted request (idempotent).

    ``budget_scope_value`` freezes a recovered request to the scope recorded at
    admission time instead of the current plan/round; ``plan_id``/
    ``plan_version``/``dispatch_id`` likewise record the original source when
    it is known.
    """
    existing = charge_for_request(analysis_state, request_id)
    if existing is not None:
        return existing
    mandate = mandate or getattr(analysis_state, "research_mandate", None)
    stage_value, scope, round_number = resolve_supplementary_scope(
        analysis_state, plan=plan, dispatch=dispatch, stage=stage,
    )
    frozen_scope = str(budget_scope_value or "").strip()
    if frozen_scope and not is_valid_budget_scope(frozen_scope):
        # A scope outside the durable r{n}:{stage} identity is not evidence of
        # where a request belonged.
        frozen_scope = ""
    if frozen_scope:
        scope = frozen_scope
        scope_round, _, scope_stage = frozen_scope.partition(":")
        round_number = int(scope_round[1:])
        stage_value = scope_stage
    if str(source or "") in {"gate_action", "supplementary_route"} and gate:
        # New admissions record the source plan/version/dispatch they were
        # decided under.  Recovery passes them explicitly instead.
        gate_source = gate_supplementary_source(analysis_state, gate)
        plan = plan if plan is not None else gate_source.get("plan")
        plan_id = plan_id or str(gate_source.get("plan_id") or "")
        plan_version = plan_version or str(gate_source.get("plan_version") or "")
        dispatch_id = dispatch_id or str(gate_source.get("dispatch_id") or "")
    source_plan = plan
    if source_plan is None and source != "recovered":
        source_plan = getattr(analysis_state, "current_plan", None)
    resolved_plan_id = str(plan_id or getattr(source_plan, "id", "") or "")
    # Legacy plans have no numeric version field; the plan id is the version
    # identity when no dispatch recorded one.
    resolved_plan_version = str(
        plan_version or resolved_plan_id
    )
    resolved_dispatch_id = str(
        dispatch_id or getattr(dispatch, "dispatch_id", "") or ""
    )
    charge = SupplementaryCharge(
        id=f"supp_charge_{uuid.uuid4().hex[:12]}",
        request_id=str(request_id),
        decision_id=str(decision_id or ""),
        actor=actor if actor in {"user", "co_pi", "timer"} else "co_pi",
        delegated_by=(
            delegated_by if delegated_by in {"user", "co_pi", "timer"}
            else ("user" if actor == "user" else "co_pi")
        ),
        gate=str(gate or ""),
        gate_instance_id=str(gate_instance_id or ""),
        lineage_id=lineage_id or current_lineage_id(analysis_state),
        round_number=round_number,
        stage=stage_value,
        budget_scope=scope,
        plan_id=resolved_plan_id,
        plan_version=resolved_plan_version,
        dispatch_id=resolved_dispatch_id,
        counts_toward_budget=(actor != "user"),
        budget_policy_digest=budget_policy_digest(mandate, KIND_CYCLES),
        mandate_snapshot=(mandate.model_copy(deep=True) if mandate is not None
                          else getattr(analysis_state, "research_mandate", None)),
        run_scope_id=str(run_scope_id or ""),
        settlement_scope_id=str(settlement_scope_id or ""),
        source=str(source or ""),
    )
    loop = getattr(analysis_state, "round_loop", None)
    if loop is not None:
        loop.supplementary_charges.append(charge)
    return charge


_ACTORS = {"user", "co_pi", "timer"}


def _decision_authorizes_supplementary(record: Any) -> bool:
    action = getattr(record, "action", None)
    if not isinstance(action, dict):
        return False
    # Only the explicit action this request needs authorizes execution outside
    # the shared cycle budget.  An empty/compacted payload names no action, so
    # it is not proof that a supplementary request was ever admitted.
    return str(action.get("action") or "").strip() == "supplementary"


def _explicit_round(value: Any) -> Optional[int]:
    """A positive explicit round, else ``None`` (a default is not evidence)."""
    if isinstance(value, bool) or value in (None, ""):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed > 0 else None


def supplementary_target_gate(target: Any) -> str:
    """Request storage calls the round acceptance gate 'round'."""
    return "round_acceptance" if target == "round" else str(target or "")


def supplementary_admission_decision(
    analysis_state: Any,
    request_record: Dict[str, Any],
    *,
    charge: Any = None,
) -> Optional[Any]:
    """The one decision that admitted this exact request, or ``None``.

    The decision must be visible on this lineage, carry the explicit
    supplementary action and a known actor, and agree with every identity the
    request/charge actually recorded: target gate, round and gate instance.
    A mismatch is a foreign decision and grants nothing; missing request
    fields are never filled in from the current session position.
    """
    ids: List[str] = []
    for value in (
        getattr(charge, "decision_id", "") if charge is not None else "",
        request_record.get("decision_id"),
    ):
        text = str(value or "").strip()
        if text and text not in ids:
            ids.append(text)
    records = list(getattr(analysis_state, "gate_decision_records", None) or [])
    matches = []
    if ids:
        for decision_id in ids:
            found = [
                record for record in records
                if str(getattr(record, "id", "") or "") == decision_id
            ]
            if len(found) != 1:
                return None
            matches.append(found[0])
    elif charge is not None:
        gate = str(getattr(charge, "gate", "") or "")
        instance = str(getattr(charge, "gate_instance_id", "") or "")
        if gate and instance:
            matches = [
                record for record in records
                if str(getattr(record, "gate", "") or "") == gate
                and str(getattr(record, "gate_instance_id", "") or "") == instance
                and _decision_authorizes_supplementary(record)
            ]
    unique = {str(getattr(record, "id", "") or ""): record for record in matches}
    if len(unique) != 1:
        return None
    record = next(iter(unique.values()))
    if not _decision_authorizes_supplementary(record):
        return None
    if str(getattr(record, "actor", "") or "") not in _ACTORS:
        return None
    if not record_visible_for_state(record, analysis_state):
        return None
    if str(getattr(record, "reversed_by", "") or "").strip():
        # A reversed decision was superseded; it cannot admit new work.
        return None
    escalation_id = str(getattr(record, "escalation_id", "") or "")
    if escalation_id:
        rows = [
            row for row in (getattr(analysis_state, "escalations", None) or [])
            if str(getattr(row, "id", "") or "") == escalation_id
        ]
        if rows and all(
            str(getattr(row, "status", "") or "") == "withdrawn"
            for row in rows
        ):
            # The question this decision answered was withdrawn; recovering it
            # would resurrect a superseded admission.
            return None

    decision_gate = str(getattr(record, "gate", "") or "")
    decision_instance = str(getattr(record, "gate_instance_id", "") or "")
    decision_round = _explicit_round(getattr(record, "round_number", None))

    for value in (
        supplementary_target_gate(request_record.get("target")),
        getattr(charge, "gate", "") if charge is not None else "",
    ):
        text = str(value or "").strip()
        if text and text != decision_gate:
            return None
    for value in (
        request_record.get("round_number"),
        getattr(charge, "round_number", None) if charge is not None else None,
    ):
        explicit = _explicit_round(value)
        if (
            explicit is not None
            and decision_round is not None
            and explicit != decision_round
        ):
            return None
    for value in (
        request_record.get("gate_instance_id"),
        getattr(charge, "gate_instance_id", "") if charge is not None else "",
    ):
        text = str(value or "").strip()
        if text and (not decision_instance or text != decision_instance):
            return None
    if charge is not None:
        charge_lineage = str(getattr(charge, "lineage_id", "") or "")
        decision_lineage = str(
            getattr(record, "lineage_id", "main") or "main"
        )
        if charge_lineage and charge_lineage != decision_lineage:
            return None
    return record


def _unique_gate_policy(
    analysis_state: Any,
    gate: str,
    instance_id: str,
    escalation_id: str = "",
) -> Optional[Any]:
    """The one policy snapshot this exact gate instance was presented under.

    Evidence is the gate context's frozen snapshot or this gate instance's own
    escalation rows.  Different snapshots for one instance are ambiguous and
    grant no authority; the session's current mandate is never evidence.
    """
    import json as _json

    from backend.models.schemas import ResearchMandate
    from backend.services.gate_decisions import gate_context

    snapshots: Dict[str, Any] = {}
    target_gate = str(gate or "")
    target_instance = str(instance_id or "").strip()
    context = gate_context(analysis_state, target_gate)
    if (
        target_instance
        and str(context.get("instance_id") or "") == target_instance
        and isinstance(context.get("mandate_snapshot"), dict)
    ):
        try:
            mandate = ResearchMandate.model_validate(
                context["mandate_snapshot"],
            )
        except (TypeError, ValueError):
            mandate = None
        if mandate is not None and set(ResearchMandate.model_fields) <= set(
            context["mandate_snapshot"].keys()
        ):
            snapshots[_json.dumps(
                mandate.model_dump(mode="json"), sort_keys=True,
            )] = mandate
    target_escalation = str(escalation_id or "").strip()
    for row in getattr(analysis_state, "escalations", None) or []:
        row_gate = str(getattr(row, "gate", "") or "")
        if target_gate and row_gate and row_gate != target_gate:
            continue
        row_instance = str(
            getattr(row, "gate_instance_id", "") or ""
        ).strip()
        if target_escalation:
            # The decision names one exact question.  Its row may only prove
            # this gate instance when that instance is the one asked about;
            # an escalation from a different instance is not this policy.
            if str(getattr(row, "id", "") or "") != target_escalation:
                continue
            if (
                target_instance
                and row_instance
                and row_instance != target_instance
            ):
                continue
        else:
            if not target_instance or row_instance != target_instance:
                continue
        if str(getattr(row, "status", "") or "") == "withdrawn":
            continue
        snapshot = getattr(row, "mandate_snapshot", None)
        if snapshot is None:
            continue
        snapshots[_json.dumps(
            snapshot.model_dump(mode="json"), sort_keys=True,
        )] = snapshot
    if len(snapshots) != 1:
        return None
    return next(iter(snapshots.values()))


def _refuse_uncertain_admission(
    request_record: Dict[str, Any], missing: List[str],
) -> None:
    request_record["admission_uncertain"] = True
    request_record["admission_source"] = "unknown"
    request_record["admission_missing"] = sorted(
        {str(name) for name in missing if name}
    )
    raise SupplementaryBudgetError(
        "supplementary_admission_unknown",
        "The supplementary request provenance could not be verified "
        f"({', '.join(request_record['admission_missing']) or 'unknown'}), so it "
        "cannot run outside the shared execution-cycle budget. The uncertainty "
        "is retained and the decision returns to the original gate; request the "
        "supplementary analysis again from a gate action.",
    )


def _repair_charge_provenance(
    analysis_state: Any,
    charge: SupplementaryCharge,
    request_record: Dict[str, Any],
) -> List[str]:
    """Fill an incomplete charge from uniquely matching evidence.

    Repairs are staged and applied only when every gap is proven, so a failed
    repair never rewrites the actor, counter or policy of the charge.  Nothing
    is inferred from the session's current scope or mandate, and a field that
    was actually recorded is never rewritten.
    """
    missing = {str(name) for name in (charge.provenance_missing or [])}
    unresolved = sorted(missing - {"actor", "mandate_snapshot", "budget_scope"})
    repairs: Dict[str, Any] = {}

    gate_value = str(charge.gate or "")
    instance_value = str(charge.gate_instance_id or "")
    needs_actor = "actor" in missing or str(charge.actor or "") not in _ACTORS
    needs_policy = "mandate_snapshot" in missing
    needs_identity = not gate_value or not instance_value
    # A complete charge is evidence by itself; do not consult unrelated
    # decision history just because this request has one.
    decision = (
        supplementary_admission_decision(analysis_state, request_record, charge=charge)
        if needs_actor or needs_policy or needs_identity
        else None
    )
    if decision is not None:
        if not gate_value:
            gate_value = str(getattr(decision, "gate", "") or "")
            if gate_value:
                repairs["gate"] = gate_value
        if not instance_value:
            instance_value = str(
                getattr(decision, "gate_instance_id", "") or ""
            )
            if instance_value:
                repairs["gate_instance_id"] = instance_value

    if needs_actor:
        actor = str(getattr(decision, "actor", "") or "") if decision else ""
        if actor in _ACTORS:
            repairs["actor"] = actor
            delegated = str(getattr(decision, "delegated_by", "") or "")
            if delegated in _ACTORS:
                repairs["delegated_by"] = delegated
        else:
            unresolved.append("actor")

    if needs_policy:
        mandate = _unique_gate_policy(
            analysis_state, gate_value, instance_value,
            str(getattr(decision, "escalation_id", "") or "") if decision else "",
        )
        if mandate is not None:
            repairs["mandate_snapshot"] = mandate.model_copy(deep=True)
            repairs["budget_policy_digest"] = budget_policy_digest(
                mandate, KIND_CYCLES,
            )
        else:
            unresolved.append("mandate_snapshot")

    scope = (
        str(charge.budget_scope or "").strip()
        if is_valid_budget_scope(charge.budget_scope) else ""
    )
    if not scope:
        recorded = str(request_record.get("budget_scope") or "").strip()
        if is_valid_budget_scope(recorded):
            scope = recorded
    if not scope:
        dispatch = visible_dispatch(
            analysis_state,
            str(charge.dispatch_id or request_record.get("dispatch_id") or ""),
        )
        if dispatch is not None and is_valid_budget_scope(
            dispatch.budget_scope,
        ):
            scope = str(dispatch.budget_scope)
    if not scope:
        unresolved.append("budget_scope")
    else:
        repairs["budget_scope"] = scope
        repairs["stage"] = budget_scope_stage(scope)
        scope_round = budget_scope_round(scope)
        if scope_round is not None:
            repairs["round_number"] = scope_round

    unresolved = sorted(set(unresolved))
    if unresolved:
        # Keep the durable "these fields were never recorded" fact; do not
        # commit the staged repairs.
        charge.provenance_missing = [
            str(name) for name in (charge.provenance_missing or [])
            if str(name) in set(unresolved)
        ]
        return unresolved
    for name, value in repairs.items():
        setattr(charge, name, value)
    charge.provenance_missing = []
    return []


def _recover_missing_charge(
    analysis_state: Any,
    request_record: Dict[str, Any],
) -> SupplementaryCharge:
    """Rebuild a historical request's charge from proven decision evidence."""
    decision = supplementary_admission_decision(analysis_state, request_record)
    missing: List[str] = []
    if decision is None:
        _refuse_uncertain_admission(
            request_record, ["decision", "actor", "gate_instance_id"],
        )
    actor = str(getattr(decision, "actor", "") or "")
    if actor not in _ACTORS:
        missing.append("actor")
    gate = str(getattr(decision, "gate", "") or "")
    instance_id = str(
        getattr(decision, "gate_instance_id", "") or ""
    )
    escalation_id = str(getattr(decision, "escalation_id", "") or "")
    if not instance_id and not escalation_id:
        missing.append("gate_instance_id")
    mandate = _unique_gate_policy(
        analysis_state, gate, instance_id, escalation_id,
    )
    if mandate is None:
        missing.append("mandate_snapshot")
    scope = str(request_record.get("budget_scope") or "").strip()
    scope_source = "recorded"
    if not is_valid_budget_scope(scope):
        scope = ""
    dispatch = visible_dispatch(
        analysis_state,
        str(
            request_record.get("dispatch_id")
            or getattr(decision, "dispatch_id", "") or ""
        ),
    )
    if not scope and dispatch is not None and is_valid_budget_scope(
        dispatch.budget_scope,
    ):
        # A dispatch from another lineage or round proves nothing here.
        scope = str(dispatch.budget_scope)
        scope_source = "dispatch"
    if not scope:
        missing.append("budget_scope")
    decision_round = _explicit_round(getattr(decision, "round_number", None))
    scope_round = budget_scope_round(scope)
    if (
        decision_round is not None
        and scope_round is not None
        and decision_round != scope_round
    ):
        # The recorded scope belongs to a different round than the decision
        # that authorized this request.
        missing.append("round_number")
    if missing:
        _refuse_uncertain_admission(request_record, missing)
    request_record["budget_scope_source"] = scope_source
    identity = (
        str(getattr(decision, "lineage_id", "main") or "main"),
        int(decision_round or scope_round or 0),
    )
    validate_supplementary_admission(
        analysis_state, actor=actor, mandate=mandate,
        budget_scope_value=scope, admission_identity=identity,
    )
    plan_id_value = str(
        request_record.get("plan_id")
        or (getattr(dispatch, "plan_id", "") if dispatch is not None else "")
        or ""
    )
    charge = admit_supplementary_charge(
        analysis_state,
        request_id=str(request_record.get("request_id") or ""),
        gate=gate,
        decision_id=str(getattr(decision, "id", "") or ""),
        actor=actor,
        delegated_by=(
            "user" if actor == "user" else
            str(getattr(decision, "delegated_by", "") or "co_pi")
        ),
        gate_instance_id=instance_id,
        run_scope_id=str(request_record.get("request_scope_id") or ""),
        settlement_scope_id=str(request_record.get("request_scope_id") or ""),
        source="recovered",
        lineage_id=identity[0],
        mandate=mandate,
        stage=budget_scope_stage(scope) or None,
        budget_scope_value=scope,
        plan_id=plan_id_value,
        # Legacy plans have no numeric version; their version identity is the
        # plan id recorded on the request or dispatch.
        plan_version=str(
            request_record.get("plan_version")
            or (getattr(dispatch, "plan_version", "") if dispatch is not None else "")
            or plan_id_value
        ),
        dispatch_id=str(
            request_record.get("dispatch_id")
            or (getattr(dispatch, "dispatch_id", "") if dispatch is not None else "")
            or ""
        ),
    )
    if identity[0] != current_lineage_id(analysis_state) and not record_visible_for_state(charge, analysis_state):
        # A restored branch can inherit just the decision. Bind the charge
        # reconstructed from it to that same historic round for future loads.
        analysis_state.inherited_record_bindings.append({
            "kind": "supplementary_charge", "id": charge.id, "lineage_id": identity[0],
            "round_number": charge.round_number, "budget_scope": charge.budget_scope, "plan_id": charge.plan_id,
        })
    request_record.update({
        "charge_id": charge.id,
        "charge_actor": actor,
        "charge_counts_toward_budget": charge.counts_toward_budget,
        "budget_scope": charge.budget_scope,
        "stage": charge.stage,
        "admission_source": "recovered",
    })
    request_record.pop("admission_uncertain", None)
    request_record.pop("admission_missing", None)
    return charge


def ensure_request_admission(
    analysis_state: Any,
    request_record: Dict[str, Any],
    *,
    mandate: Any = None,
) -> SupplementaryCharge:
    """Bind an executing request to its one proven charge before any work.

    Requests created by this version carry ``charge_id`` and a complete charge.
    A historical request is accepted only from its own charge (complete, or
    repaired in place from uniquely matching decision/gate-instance/policy
    evidence) or rebuilt from a unique decision whose gate instance saved the
    policy it was asked under.  When authorization, scope or policy cannot be
    proven, nothing executes: the uncertainty is retained and the caller must
    return to the original gate.  The session's current mandate and scope are
    never substituted for missing evidence, and an admitted charge is rechecked
    against its own frozen wall-clock policy (``mandate`` here is ignored).
    """
    request_id = str(request_record.get("request_id") or "")
    all_charges = [
        charge for charge in supplementary_charges(analysis_state)
        if str(charge.request_id or "") == request_id
    ]
    visible = [
        charge for charge in all_charges
        if record_visible_for_state(charge, analysis_state)
    ]
    if len(all_charges) > 1 or (all_charges and len(visible) != 1):
        # Duplicate or out-of-lineage charges would let one request execute for
        # free while the shared counter sees a different record.
        _refuse_uncertain_admission(
            request_record, ["charge"],
        )
    existing = visible[0] if visible else None
    if existing is not None:
        recorded_charge_id = str(request_record.get("charge_id") or "")
        if recorded_charge_id and recorded_charge_id != existing.id:
            _refuse_uncertain_admission(request_record, ["charge"])
        request_record["charge_id"] = existing.id
        unresolved = _repair_charge_provenance(
            analysis_state, existing, request_record,
        )
        if unresolved:
            _refuse_uncertain_admission(request_record, unresolved)
        # An admitted charge is exempt from the cycle counter (its own usage
        # must not reject it), but the wall-clock limit is independent and is
        # re-checked against this charge's own frozen policy and lineage.
        identity = (
            str(existing.lineage_id or current_lineage_id(analysis_state)),
            int(existing.round_number or 0),
        )
        status = budget_status(
            analysis_state, mandate=existing.mandate_snapshot,
            budget_scope_value=existing.budget_scope,
            admission_identity=identity,
        )
        if status["wall_clock_exhausted"]:
            raise _wall_clock_budget_error()
        request_record.update({
            "charge_actor": existing.actor,
            "charge_counts_toward_budget": existing.counts_toward_budget,
            "budget_scope": existing.budget_scope,
            "stage": existing.stage,
            "admission_source": "charge",
        })
        request_record.pop("admission_uncertain", None)
        request_record.pop("admission_missing", None)
        return existing
    return _recover_missing_charge(analysis_state, request_record)
