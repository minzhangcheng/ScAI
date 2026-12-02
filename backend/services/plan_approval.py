"""Pure technical preparation shared by cold and live plan approval."""
from __future__ import annotations

import logging
import uuid
from typing import Any, Optional

logger = logging.getLogger(__name__)


class PlanPreparationError(ValueError):
    pass


class PlanCohortTriggerError(PlanPreparationError):
    """Approval would accept a cohort change that requires the user gate."""

    def __init__(self, trigger: dict[str, Any]) -> None:
        self.trigger = dict(trigger)
        super().__init__(
            str(trigger.get("detail") or "cohort declaration requires user review")
        )


class PlanScopeApprovalError(PlanPreparationError):
    """The shared approval boundary refused the plan's Host scope contract."""

    def __init__(self, decision: Any) -> None:
        self.decision = decision
        self.code = (
            "plan_scope_evidence_missing"
            if getattr(decision, "evidence_missing", False)
            else "plan_scope_invalid"
        )
        super().__init__(
            str(
                getattr(decision, "detail", "")
                or "\n".join(getattr(decision, "errors", None) or [])
                or "the Innovation plan scope is invalid"
            )[:1200]
        )


def prepare_plan_approval(
    state: Any,
    plan: Any,
    *,
    allow_legacy_approved: bool = False,
) -> Any:
    from backend.models.plan_text import plan_body
    from backend.services.plan_format import ensure_plan_writable
    from backend.services.plan_versions import cohort_declaration_for_plan

    # ensure_plan_writable rejects every structured/read-only session, so only
    # the canonical text-plan path below is executable.
    ensure_plan_writable(state)
    if plan is None:
        raise PlanPreparationError("no plan to approve")
    if not plan_body(plan):
        raise PlanPreparationError("the text plan body is empty")
    declaration = cohort_declaration_for_plan(state, plan)
    if declaration is None and not isinstance(
        getattr(plan, "cohort_declaration_draft", None), dict,
    ):
        raise PlanPreparationError(
            "the plan version has no cohort declaration"
        )

    from backend.workflow.direction_coverage import (
        current_lineage_id,
        normalize_direction_key,
    )
    from backend.workflow.provenance import restore_provenance_id

    direction = state.current_round_direction or ""
    plan.round_number = state.current_round
    plan.direction = direction
    plan.direction_key = normalize_direction_key(direction)
    lineage_id = current_lineage_id(state)
    plan.branch_id = None if lineage_id == "main" else lineage_id
    plan.created_from_snapshot_id = restore_provenance_id(state)

    if not getattr(plan, "bioinformatics_run_scope_id", None):
        plan.bioinformatics_run_scope_id = f"run_scope_{uuid.uuid4().hex}"
    if not getattr(plan, "bioinformatics_settlement_scope_id", None):
        plan.bioinformatics_settlement_scope_id = (
            f"settle_scope_{uuid.uuid4().hex}"
        )
    state.bioinformatics_settlement_attempt_ids.setdefault(
        plan.bioinformatics_settlement_scope_id, []
    )
    return plan


def complete_text_plan_approval(
    state: Any,
    plan: Any,
    *,
    actor: str,
    decision_id: str,
    mandate: Any,
    planning_stage: str,
    escalation_id: Optional[str] = None,
    allow_legacy_approved: bool = False,
) -> Any:
    """Shared live/cold text approval after ``prepare_plan_approval``.

    Validates the declaration, cohort trigger and Host plan scope before any
    approval write, installs a revision through the sole installer, accepts the
    declaration, records the version/revision decision, creates the dispatch
    intent and consumes a Stage 2 continuation exactly once.
    """
    from backend.models.plan_text import plan_body
    from backend.services.cohort_design import (
        accepted_declaration_baseline,
        evaluate_plan_cohort_trigger,
        validate_declaration,
    )
    from backend.services.plan_versions import (
        PlanVersionError,
        bind_cohort_declaration,
        cohort_declaration_for_plan,
        consume_stage2_planning_continuation,
        install_revision,
        plan_version_by_id,
        record_approved_version,
        record_revision_decision,
    )
    from backend.workflow.agent_nodes.bioinformatics_dispatch import _intent_for_plan

    if str(getattr(state, "plan_format", "structured")) != "text":
        return None
    if plan is None or not plan_body(plan):
        raise PlanPreparationError("the text plan body is empty")
    approval_actor = actor if actor in {"user", "co_pi", "timer"} else "user"
    declaration = cohort_declaration_for_plan(state, plan)
    declaration_source = (
        declaration
        if declaration is not None
        else getattr(plan, "cohort_declaration_draft", None)
    )
    try:
        preview = (
            declaration
            if declaration is not None
            else validate_declaration(state, plan, declaration_source)
        )
    except (PlanVersionError, ValueError, TypeError) as exc:
        raise PlanPreparationError(str(exc)) from exc
    baseline = accepted_declaration_baseline(
        state,
        stage=str(getattr(plan, "stage", "") or ""),
        lineage_id=str(getattr(state, "restore_branch_id", None) or "main"),
        mandate_version=int(getattr(mandate, "version", 0) or 0),
    )
    trigger = evaluate_plan_cohort_trigger(
        state, plan, preview, baseline=baseline, mandate=mandate,
    )
    if trigger is not None and approval_actor != "user":
        raise PlanCohortTriggerError(trigger)

    # The same Host scope decision guards every approval entry point, including
    # cold and Co-PI approval. It runs before install_revision/bind/approved so
    # a rejected plan cannot leave an approved or dispatchable record behind.
    from backend.services.plan_scope import validate_plan_scope_for_approval

    scope_decision = validate_plan_scope_for_approval(
        state,
        plan,
        allow_legacy_approved=allow_legacy_approved,
    )
    if not scope_decision.valid:
        raise PlanScopeApprovalError(scope_decision)

    previous = (
        plan_version_by_id(state, getattr(plan, "revision_of", None))
        if getattr(plan, "revision_of", None) else None
    )
    if getattr(plan, "revision_of", None) and previous is None:
        # A revision whose predecessor was never committed as a plan version
        # (the usual cause: the predecessor was rejected by this same boundary)
        # could never be approved: every retry produced another revision of an
        # unapproved plan, so the review gate republished itself forever.  The
        # revised plan carries its whole document, so approve it as a fresh
        # version instead of raising, and keep the old id as a soft note.
        logger.warning(
            "Plan %s declares revision_of=%s which is not a committed plan "
            "version; approving it as a fresh version",
            getattr(plan, "id", ""), getattr(plan, "revision_of", None),
        )
        plan.revision_of = None
    try:
        if getattr(plan, "revision_of", None):
            if previous is None:
                raise PlanVersionError(
                    "the revision predecessor is not an approved plan version"
                )
            current = getattr(state, "current_plan", None)
            if current is plan:
                state.current_plan = previous
            elif current is not previous:
                raise PlanVersionError(
                    "the current plan is not the revision predecessor"
                )
            install_revision(state, plan)
        else:
            state.current_plan = plan
        declaration = bind_cohort_declaration(
            state,
            plan,
            declaration_source,
            actor=approval_actor,
            decision_id=decision_id,
            escalation_id=escalation_id,
            mandate=mandate,
        )
    except (PlanVersionError, ValueError, TypeError) as exc:
        raise PlanPreparationError(str(exc)) from exc
    plan.status = "approved"
    plan.approved_by = approval_actor
    if getattr(plan, "approved_at", None) is None:
        from datetime import datetime

        plan.approved_at = datetime.now()
    state.current_plan = plan
    record_approved_version(state, plan, previous=previous)
    intent = _intent_for_plan(
        state,
        plan,
        str(planning_stage or getattr(plan, "stage", "") or "full"),
        mandate=mandate,
    )
    pending_review = state.round_loop.pending_execution_review
    if getattr(plan, "revision_of", None) and pending_review is not None:
        record_revision_decision(
            state,
            plan,
            actor=approval_actor,
            rationale=str(
                (pending_review.review or {}).get("reasoning")
                or "Execution-requested text plan revision approved."
            ),
            review_id=str(pending_review.review_id or ""),
            dispatch_id=intent.dispatch_id,
            mandate_version=int(getattr(mandate, "version", 0) or 0),
        )
        state.round_loop.pending_execution_review = None
        state.round_loop.phase = "executing"
    consume_stage2_planning_continuation(state, plan)
    return intent
