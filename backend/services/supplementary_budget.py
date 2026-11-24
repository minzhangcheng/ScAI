"""Typed supplementary admissions and the unified execution-cycle budget.

Ordinary additional dispatches and admitted automatic supplementary requests
share one cycle budget.  A charge records the admission fact; it is not a
dispatch, execution, or request-state record.
"""
from __future__ import annotations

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
            issue for issue in check_run_budget(analysis_state, mandate=mandate, now=now)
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
    if frozen_scope:
        scope = frozen_scope
        scope_round, _, scope_stage = frozen_scope.partition(":")
        try:
            round_number = int(scope_round[1:]) if scope_round.startswith("r") \
                else int(scope_round)
        except ValueError:
            pass
        if scope_stage in {"stage1", "stage2", "full"}:
            stage_value = scope_stage
    source_plan = plan if plan is not None else getattr(
        analysis_state, "current_plan", None,
    )
    resolved_plan_id = str(plan_id or getattr(source_plan, "id", "") or "")
    resolved_plan_version = str(
        plan_version
        or getattr(source_plan, "version", "")
        or getattr(source_plan, "revision", "") or ""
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
        lineage_id=current_lineage_id(analysis_state),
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


def _decision_record(analysis_state: Any, decision_id: str) -> Any:
    target = str(decision_id or "").strip()
    if not target:
        return None
    for record in getattr(analysis_state, "gate_decision_records", None) or []:
        if str(getattr(record, "id", "") or "") == target:
            return record
    return None


def ensure_request_admission(
    analysis_state: Any,
    request_record: Dict[str, Any],
    *,
    mandate: Any = None,
) -> SupplementaryCharge:
    """Bind an executing request to its one charge before any work starts.

    Requests created by this version already carry ``charge_id``.  Historical
    requests are recovered from their decision evidence.  When the provenance is
    genuinely unknown the uncertainty is recorded and the request is refused,
    because executing it would grant a free supplementary cycle.  An automatic
    request that no longer fits the budget raises as well, and the caller must
    return to the original gate instead of executing.
    """
    request_id = str(request_record.get("request_id") or "")
    existing = charge_for_request(analysis_state, request_id)
    if existing is not None:
        request_record["charge_id"] = existing.id
        # An admitted charge is exempt from the cycle counter (its own usage
        # must not reject it), but the wall-clock limit is independent and is
        # re-checked here against the frozen scope before any work restarts.
        mandate = mandate or getattr(analysis_state, "research_mandate", None)
        status = budget_status(
            analysis_state, mandate=mandate,
            budget_scope_value=str(existing.budget_scope or "") or None,
        )
        if status["wall_clock_exhausted"]:
            raise _wall_clock_budget_error()
        return existing
    decision = _decision_record(
        analysis_state, str(request_record.get("decision_id") or ""),
    )
    actor = ""
    if decision is not None:
        actor = str(getattr(decision, "actor", "") or "")
    if not actor:
        actor = str(request_record.get("charge_actor") or "")
    if actor not in {"user", "co_pi", "timer"}:
        request_record["admission_uncertain"] = True
        request_record["admission_source"] = "unknown"
        raise SupplementaryBudgetError(
            "supplementary_admission_unknown",
            "The supplementary request provenance could not be verified, so it "
            "cannot run outside the shared execution-cycle budget. The "
            "uncertainty is retained and the decision returns to the original "
            "gate; request the supplementary analysis again from a gate action.",
        )
    mandate = mandate or getattr(analysis_state, "research_mandate", None)
    # Freeze the recovered charge to the budget scope recorded when the request
    # was admitted. Recovery used to re-resolve against the *current* plan, so
    # a request made in ``r1:stage1`` was charged to ``r2:stage2``. Old records
    # without a recorded scope keep the historical fallback and say so.
    recorded_scope = str(request_record.get("budget_scope") or "").strip()
    if recorded_scope:
        request_record["budget_scope_source"] = "recorded"
    else:
        request_record["budget_scope_source"] = "current"
    validate_supplementary_admission(
        analysis_state, actor=actor, mandate=mandate,
        budget_scope_value=recorded_scope or None,
    )
    charge = admit_supplementary_charge(
        analysis_state,
        request_id=request_id,
        gate=str(
            getattr(decision, "gate", "")
            or request_record.get("target") or ""
        ),
        decision_id=str(getattr(decision, "id", "") or ""),
        actor=actor,
        delegated_by=(
            "user" if actor == "user" else
            str(getattr(decision, "delegated_by", "") or "co_pi")
        ),
        gate_instance_id=str(
            getattr(decision, "gate_instance_id", "") or ""
        ),
        run_scope_id=str(request_record.get("request_scope_id") or ""),
        settlement_scope_id=str(request_record.get("request_scope_id") or ""),
        source="recovered",
        mandate=mandate,
        stage=str(request_record.get("stage") or "") or None,
        budget_scope_value=recorded_scope or None,
        plan_id=str(request_record.get("plan_id") or ""),
        plan_version=str(request_record.get("plan_version") or ""),
        dispatch_id=str(request_record.get("dispatch_id") or ""),
    )
    request_record["charge_id"] = charge.id
    request_record["charge_actor"] = actor
    request_record["charge_counts_toward_budget"] = charge.counts_toward_budget
    return charge
