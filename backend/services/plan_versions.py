"""Immutable plan versions and the single host-owned cohort declaration writer."""
from __future__ import annotations

from typing import Any, Optional

from backend.models.schema_parts.cohort import CohortDeclaration
from backend.services.cohort_design import (
    declaration_signature,
    label_source_for_plan,
    labels_basis_changed,
    sample_label_universe,
    validate_declaration,
)


class PlanVersionError(ValueError):
    """A plan version or declaration violates the durable identity contract."""


def _plan_id(plan: Any) -> str:
    return str(getattr(plan, "id", "") or "")


def plan_version_by_id(analysis_state: Any, plan_id: Optional[str]) -> Any:
    target = str(plan_id or "").strip()
    if not target:
        return None
    current = getattr(analysis_state, "current_plan", None)
    if _plan_id(current) == target:
        return current
    for entry in getattr(analysis_state, "plan_versions", None) or []:
        if _plan_id(entry) == target:
            return entry
    return None


def _append_version(analysis_state: Any, candidate: Any) -> None:
    candidate_id = _plan_id(candidate)
    if not candidate_id:
        return
    if str(getattr(candidate, "status", "") or "") != "approved":
        return
    history = list(getattr(analysis_state, "plan_versions", None) or [])
    if any(_plan_id(item) == candidate_id for item in history):
        return
    history.append(candidate.model_copy(deep=True))
    analysis_state.plan_versions = history


def record_approved_version(
    analysis_state: Any,
    plan: Any,
    *,
    previous: Any = None,
) -> None:
    """Append approved versions exactly once, without truncating history."""
    current = getattr(analysis_state, "current_plan", None)
    if plan is not None and _plan_id(plan) != _plan_id(previous):
        _append_version(analysis_state, plan)
    if previous is not None:
        _append_version(analysis_state, previous)
    elif current is not None and current is not plan:
        _append_version(analysis_state, current)


def install_revision(analysis_state: Any, new_plan: Any) -> Any:
    """Make a revised plan current while preserving its predecessor."""
    if new_plan is None:
        raise PlanVersionError("no revised plan to install")
    if not _plan_id(new_plan):
        raise PlanVersionError("revised plan has no identity")
    if _plan_id(new_plan) == _plan_id(getattr(analysis_state, "current_plan", None)):
        raise PlanVersionError("a revision must have a new plan identity")
    if not str(getattr(new_plan, "revision_of", None) or ""):
        raise PlanVersionError("a revision must record revision_of")
    if not str(getattr(new_plan, "change_explanation", None) or "").strip():
        raise PlanVersionError("a revision must record change_explanation")
    previous = getattr(analysis_state, "current_plan", None)
    record_approved_version(analysis_state, None, previous=previous)
    analysis_state.current_plan = new_plan
    return new_plan


def archive_current_plan(analysis_state: Any) -> None:
    record_approved_version(
        analysis_state, None, previous=getattr(analysis_state, "current_plan", None),
    )


def cohort_declaration_for_plan(
    state: Any,
    plan: Any,
) -> Optional[CohortDeclaration]:
    plan_id = _plan_id(plan)
    if not plan_id:
        return None
    matches = [
        item for item in (getattr(state, "cohort_declarations", None) or [])
        if str(item.plan_id) == plan_id
        and str(item.plan_version) == plan_id
    ]
    if len(matches) > 1:
        raise PlanVersionError("multiple cohort declarations exist for this plan version")
    return matches[0] if matches else None


def bind_cohort_declaration(
    state: Any,
    plan: Any,
    raw_declaration: Any,
    *,
    actor: Optional[str],
    decision_id: Optional[str],
    escalation_id: Optional[str] = None,
    mandate: Any = None,
) -> CohortDeclaration:
    """Validate and bind exactly one declaration to the host plan version."""
    plan_id = _plan_id(plan)
    if not plan_id:
        raise PlanVersionError("a plan must exist before its declaration can bind")
    if raw_declaration is None:
        raise PlanVersionError("a cohort declaration is required for every plan version")
    existing = cohort_declaration_for_plan(state, plan)
    replaying_accepted = bool(existing is not None and existing.accepted_by)
    if replaying_accepted:
        # An accepted declaration is frozen evidence.  Replay compares the
        # incoming scientific content against it without re-checking historical
        # sample names against today's maps, and never rewrites its label basis.
        universe = {
            "verified": None, "labels": None, "label_digest": None,
            "maps": [], "conflicts": [], "source": {},
        }
    else:
        # New or still-unaccepted drafts validate against today's selected source.
        universe = sample_label_universe(state, label_source_for_plan(state, plan))
    payload = validate_declaration(
        state, plan, raw_declaration, universe=universe,
    )
    prospective = {
        "scope": payload["scope"],
        "excluded_samples": payload["excluded_samples"],
        "excluded_groups": payload["excluded_groups"],
        "regrouping": payload["regrouping"],
        "subset_rule": payload["subset_rule"],
    }
    if existing is not None:
        if declaration_signature(existing) != declaration_signature(prospective):
            raise PlanVersionError(
                "a different cohort declaration already exists for this plan version"
            )
        if replaying_accepted:
            # The accepted declaration is immutable evidence; only restore its
            # host link when a recovered plan lost it.
            plan.cohort_declaration_id = existing.id
            return existing
        if actor and not existing.accepted_by:
            existing.accepted_by = actor  # type: ignore[assignment]
            existing.accepted_decision_id = decision_id
            existing.accepted_escalation_id = escalation_id
            existing.mandate_version = int(
                getattr(mandate, "version", 0) or 0
            ) or existing.mandate_version
            plan.cohort_declaration_id = existing.id
        existing.labels_verified = universe.get("verified")
        existing.labels_source_changed = labels_basis_changed(
            getattr(plan, "cohort_label_snapshot", None), universe,
        )
        existing.label_source_maps = list(universe.get("maps") or [])
        existing.label_universe_digest = universe.get("label_digest")
        plan.cohort_declaration_id = existing.id
        return existing
    mandate_version = (
        int(getattr(mandate, "version", 0) or 0)
        if mandate is not None else None
    )
    declaration = CohortDeclaration(
        plan_id=plan_id,
        plan_version=plan_id,
        scope=payload["scope"],
        excluded_samples=payload["excluded_samples"],
        excluded_groups=payload["excluded_groups"],
        regrouping=payload["regrouping"],
        subset_rule=payload["subset_rule"],
        labels_verified=universe.get("verified"),
        labels_source_changed=labels_basis_changed(
            getattr(plan, "cohort_label_snapshot", None), universe,
        ),
        label_source_maps=[dict(item) for item in universe.get("maps") or []],
        label_universe_digest=universe.get("label_digest"),
        mandate_version=mandate_version,
        accepted_by=actor if actor in {"user", "co_pi", "timer"} else None,
        accepted_decision_id=decision_id,
        accepted_escalation_id=escalation_id,
    )
    state.cohort_declarations.append(declaration)
    plan.cohort_declaration_id = declaration.id
    return declaration


def consume_stage2_planning_continuation(state: Any, plan: Any) -> bool:
    """Consume the Stage 1 close continuation once Stage 2 is truly admitted.

    The continuation must survive synthesis, planning and the approval
    transaction; only an approved Stage 2 plan with its durable dispatch intent
    proves the transition happened.  Callers invoke this inside the approval
    transaction so a failed save cannot consume it without the plan.
    """
    loop = getattr(state, "round_loop", None)
    if loop is None:
        return False
    continuation = getattr(loop, "execution_review_continuation", None)
    intent = getattr(loop, "pending_text_revision_dispatch", None)
    if (
        continuation is None
        or str(getattr(continuation, "action", "") or "") != "stage2_planning"
        or bool(getattr(continuation, "consumed", False))
    ):
        return False
    if str(getattr(plan, "stage", "") or "") != "stage2":
        return False
    if str(getattr(plan, "status", "") or "") != "approved":
        return False
    if intent is None or str(getattr(intent, "plan_id", "") or "") != _plan_id(plan):
        return False
    continuation.consumed = True
    return True


def record_revision_decision(
    state: Any,
    plan: Any,
    *,
    actor: str,
    rationale: str,
    review_id: str,
    dispatch_id: str,
    mandate_version: Optional[int],
) -> Any:
    from backend.models.schemas import GateDecisionRecord

    plan_id = _plan_id(plan)
    decision_id = f"plan_revision:{plan_id}"
    for record in getattr(state, "gate_decision_records", None) or []:
        if record.id == decision_id:
            return record
    record = GateDecisionRecord(
        id=decision_id,
        lineage_id=str(getattr(state, "restore_branch_id", None) or "main"),
        gate="plan_revision",
        round_number=int(getattr(state, "current_round", 0) or 0),
        stage=str(getattr(plan, "stage", "") or ""),
        actor=actor if actor in {"user", "co_pi", "timer"} else "co_pi",
        action={
            "action": "approve_revision",
            "plan_id": plan_id,
            "review_id": str(review_id or ""),
            "dispatch_id": str(dispatch_id or ""),
        },
        rationale=str(rationale or "")[:4000],
        dispatch_id=str(dispatch_id or "") or None,
        escalation_id=None,
        mandate_version=mandate_version,
    )
    state.gate_decision_records.append(record)
    return record
