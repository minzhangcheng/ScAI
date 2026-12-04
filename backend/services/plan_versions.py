"""Immutable plan versions and the single host-owned cohort declaration writer."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from backend.models.schema_parts.cohort import CohortDeclaration
from backend.services.cohort_design import (
    declaration_signature,
    label_source_for_plan,
    labels_basis_changed,
    sample_label_universe,
    validate_declaration,
)

logger = logging.getLogger(__name__)


class PlanVersionError(ValueError):
    """A plan version or declaration violates the durable identity contract."""


@dataclass(frozen=True)
class LineageResolution:
    """Where a plan's revision lineage lands.

    ``kind`` is ``committed`` (a real approved ancestor was found), ``root``
    (the chain reaches a plan with no predecessor) or ``unresolved`` (the chain
    references an id this session does not hold).  ``step`` records which
    resolution rule produced the answer so tests can distinguish the paths.
    """

    kind: str
    plan_id: Optional[str]
    step: str
    chain_ids: Tuple[str, ...] = ()


def _plan_id(plan: Any) -> str:
    return str(getattr(plan, "id", "") or "")


def _plan_field(plan: Any, name: str) -> Any:
    if isinstance(plan, dict):
        return plan.get(name)
    return getattr(plan, name, None)


def committed_plan_version(state: Any, plan_id: Optional[str]) -> Any:
    """Return the approved version with this id, if any.

    ``plan_version_by_id`` intentionally ignores status because approval needs
    to inspect a draft predecessor; lineage decisions must not, so this helper
    only ever returns a version the host has committed.
    """
    target = str(plan_id or "").strip()
    if not target:
        return None
    current = getattr(state, "current_plan", None)
    if _plan_id(current) == target and str(
        getattr(current, "status", "") or ""
    ) == "approved":
        return current
    for entry in getattr(state, "plan_versions", None) or []:
        if _plan_id(entry) == target and str(
            getattr(entry, "status", "") or ""
        ) == "approved":
            return entry
    return None


def _lineage_hop_limit() -> int:
    try:
        from backend.workflow.planning_parts.shared import MAX_PLANNING_ROUNDS

        return max(1, int(MAX_PLANNING_ROUNDS))
    except Exception:  # pragma: no cover - defensive import boundary
        return 5


def _lineage_lookup(state: Any) -> dict[str, Any]:
    """id -> plan snapshot for the current plan, committed versions and history."""
    plans: dict[str, Any] = {}
    current = getattr(state, "current_plan", None)
    if current is not None and _plan_id(current):
        plans[_plan_id(current)] = current
    for entry in getattr(state, "plan_versions", None) or []:
        plan_id = _plan_id(entry)
        if plan_id:
            plans.setdefault(plan_id, entry)
    for entry in getattr(state, "plan_dialogue_history", None) or []:
        if not isinstance(entry, dict):
            continue
        snapshot = entry.get("plan")
        if snapshot is None:
            continue
        plan_id = str(_plan_field(snapshot, "id") or "")
        if plan_id:
            plans.setdefault(plan_id, snapshot)
    return plans


def resolve_lineage(
    state: Any,
    start_id: Optional[str],
    *,
    plan_stage: Optional[str] = None,
) -> LineageResolution:
    """Walk ``revision_of`` links from ``start_id`` to a committed version.

    This is the single lineage resolver shared by plan generation (A1) and
    approval (A2).  It never treats a draft as committed and never guesses past
    an id that the session does not hold.

    ``plan_stage`` is accepted for callers that already know their stage but is
    deliberately not a filter: a planning-dialogue revision may legitimately
    revise a committed plan from a different stage (for example an Innovation
    round planned as ``full`` after a ``stage2`` commit).  Stage identity only
    disambiguates the execution-review fallback in
    :func:`backend.services.plan_approval.resolve_revision_predecessor`.
    """
    del plan_stage  # stage is not part of lineage identity
    current_id = str(start_id or "").strip()
    if not current_id:
        return LineageResolution("root", None, "root")
    plans = _lineage_lookup(state)
    chain: list[str] = []
    seen: set[str] = set()
    for _ in range(_lineage_hop_limit()):
        if not current_id or current_id in seen:
            return LineageResolution("unresolved", None, "unresolved", tuple(chain))
        seen.add(current_id)
        committed = committed_plan_version(state, current_id)
        if committed is not None:
            return LineageResolution(
                "committed", current_id, "committed", tuple(chain),
            )
        snapshot = plans.get(current_id)
        if snapshot is None:
            return LineageResolution("unresolved", None, "unresolved", tuple(chain))
        parent = str(_plan_field(snapshot, "revision_of") or "").strip()
        if not parent:
            return LineageResolution("root", None, "root", tuple(chain))
        chain.append(current_id)
        current_id = parent
    return LineageResolution("unresolved", None, "unresolved", tuple(chain))


def lineage_parent_for(state: Any, previous: Any) -> Optional[str]:
    """The parent a new plan should declare, or ``None`` for first planning.

    A committed predecessor is used as-is.  A draft predecessor resolves to its
    first committed ancestor.  A broken chain keeps the declared predecessor:
    swallowing it here would make approval silently treat the plan as fresh,
    exactly the failure 0.68.7 introduced.
    """
    if previous is None:
        return None
    previous_id = _plan_id(previous)
    if not previous_id:
        return None
    if committed_plan_version(state, previous_id) is not None:
        return previous_id
    parent_id = str(getattr(previous, "revision_of", None) or "").strip()
    if not parent_id:
        return None
    resolution = resolve_lineage(state, parent_id)
    if resolution.kind == "committed":
        return resolution.plan_id
    if resolution.kind == "root":
        return None
    logger.warning(
        "Plan %s declares revision_of=%s with an unresolved lineage; keeping "
        "the declared predecessor so approval reports it instead of silently "
        "approving a fresh plan",
        previous_id,
        parent_id,
    )
    return previous_id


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
