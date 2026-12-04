"""Pure technical preparation shared by cold and live plan approval."""
from __future__ import annotations

import logging
import uuid
from typing import Any, Optional

logger = logging.getLogger(__name__)


class PlanPreparationError(ValueError):
    pass


class PlanHostIntegrityError(PlanPreparationError):
    """The Host's own plan identity/lineage contract is broken.

    The model cannot repair this by rewriting the plan: retrying the same
    approval raises the same error.  The gate must ask the user instead of
    feeding the message back as planner feedback.
    """

    def __init__(self, message: str, *, code: str = "plan_host_integrity") -> None:
        self.code = code
        super().__init__(message)


class PlanDeclarationError(PlanPreparationError):
    """The plan's cohort declaration is malformed and the model can fix it."""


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


def _cohort_declaration_or_host_error(state: Any, plan: Any) -> Any:
    from backend.services.plan_versions import (
        PlanVersionError,
        cohort_declaration_for_plan,
    )

    try:
        return cohort_declaration_for_plan(state, plan)
    except PlanVersionError as exc:
        raise PlanHostIntegrityError(str(exc)) from exc


def _classify_approval_error(exc: BaseException) -> PlanPreparationError:
    """Map one low-level approval failure onto the two routed categories."""
    from backend.services.plan_versions import PlanVersionError

    if isinstance(exc, PlanPreparationError):
        return exc
    if isinstance(exc, PlanVersionError):
        return PlanHostIntegrityError(str(exc))
    if isinstance(exc, (ValueError, TypeError)):
        return PlanDeclarationError(str(exc))
    return PlanHostIntegrityError(str(exc))


def resolve_revision_predecessor(
    state: Any,
    plan: Any,
    *,
    lineage_override: Optional[str] = None,
) -> Any:
    """Resolve which committed version this plan revises (A2 order).

    Called before any approval ``try`` so the typed result cannot be rewritten
    by a generic exception handler.
    """
    from backend.services.plan_versions import (
        LineageResolution,
        committed_plan_version,
        resolve_lineage,
    )

    revision_of = str(getattr(plan, "revision_of", None) or "").strip()
    lineage_contract = getattr(plan, "lineage_contract", None)
    pending_review = getattr(
        getattr(state, "round_loop", None), "pending_execution_review", None,
    )
    plan_stage = str(getattr(plan, "stage", "") or "")

    if lineage_override == "fresh":
        if pending_review is not None:
            raise PlanHostIntegrityError(
                "a fresh approval is not allowed while an execution review is "
                "pending",
                code="plan_lineage_unresolved",
            )
        return LineageResolution("root", None, "lineage_override")

    if not revision_of:
        return LineageResolution("root", None, "fresh")

    committed = committed_plan_version(state, revision_of)
    if committed is not None:
        # Stage is not part of lineage identity: the generation side does not
        # consider it, and a planning-dialogue revision may legitimately revise
        # a committed plan from another stage.  Only the execution-review
        # fallback below compares stages.
        return LineageResolution("committed", revision_of, "committed")

    walked = resolve_lineage(state, revision_of)
    if walked.kind == "committed":
        return LineageResolution(
            "committed", walked.plan_id, "dialogue_chain", walked.chain_ids,
        )

    if pending_review is not None:
        review = getattr(pending_review, "review", None)
        control_action = (
            review.get("control_action") if isinstance(review, dict) else None
        )
        pending_plan_id = str(getattr(pending_review, "plan_id", "") or "")
        committed_pending = committed_plan_version(state, pending_plan_id)
        if (
            control_action == "request_changes"
            and int(getattr(pending_review, "round_number", -1) or 0)
            == int(getattr(state, "current_round", -2) or 0)
            and committed_pending is not None
            and (
                not plan_stage
                or str(getattr(committed_pending, "stage", "") or "") == plan_stage
            )
        ):
            return LineageResolution(
                "committed", pending_plan_id, "execution_review",
            )

    if lineage_contract is None and pending_review is None:
        logger.warning(
            "Plan %s declares legacy revision_of=%s with no committed ancestor "
            "(%s); treating it as first planning",
            getattr(plan, "id", ""),
            revision_of,
            walked.kind,
        )
        return LineageResolution("root", None, "legacy_fresh", walked.chain_ids)

    raise PlanHostIntegrityError(
        "the plan revision lineage cannot be resolved to a committed version",
        code="plan_lineage_unresolved",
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
    declaration = _cohort_declaration_or_host_error(state, plan)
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
    lineage_override: Optional[str] = None,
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
        consume_stage2_planning_continuation,
        install_revision,
        record_approved_version,
        record_revision_decision,
    )
    from backend.workflow.agent_nodes.bioinformatics_dispatch import _intent_for_plan

    if str(getattr(state, "plan_format", "structured")) != "text":
        return None
    if plan is None or not plan_body(plan):
        raise PlanPreparationError("the text plan body is empty")
    approval_actor = actor if actor in {"user", "co_pi", "timer"} else "user"
    declaration = _cohort_declaration_or_host_error(state, plan)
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
        raise _classify_approval_error(exc) from exc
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

    resolution = resolve_revision_predecessor(
        state, plan, lineage_override=lineage_override,
    )
    previous = None
    if resolution.kind == "committed":
        from backend.services.plan_versions import committed_plan_version

        previous = committed_plan_version(state, resolution.plan_id)
        if previous is None:
            raise PlanHostIntegrityError(
                "the resolved revision predecessor is not a committed plan version",
                code="plan_lineage_unresolved",
            )
        if str(getattr(plan, "revision_of", None) or "") != resolution.plan_id:
            # The chain pointed at a draft; the approval must install against
            # the real committed ancestor.  This rewrite rolls back with the
            # approval transaction if anything below fails.
            plan.revision_of = resolution.plan_id
    elif resolution.kind == "root":
        plan.revision_of = None
    else:
        raise PlanHostIntegrityError(
            "the plan revision lineage cannot be resolved",
            code="plan_lineage_unresolved",
        )

    pending_review = state.round_loop.pending_execution_review
    pending_control = (
        (pending_review.review or {}).get("control_action")
        if pending_review is not None else None
    )
    if (
        pending_control == "request_changes"
        and resolution.kind != "committed"
    ):
        # An execution-requested revision must resolve its executed plan;
        # approving it as fresh would leave the review hanging.
        raise PlanHostIntegrityError(
            "an execution review is pending but the revision has no committed "
            "predecessor",
            code="plan_lineage_unresolved",
        )
    try:
        if getattr(plan, "revision_of", None):
            current = getattr(state, "current_plan", None)
            if current is plan:
                state.current_plan = previous
            elif current is not previous:
                current_id = str(getattr(current, "id", "") or "")
                uncommitted = bool(current_id) and committed_plan_version(
                    state, current_id
                ) is None
                if uncommitted and current_id in resolution.chain_ids:
                    # A draft on this revision's own chain.
                    draft_on_chain = True
                else:
                    # A sibling draft: another uncommitted revision of the same
                    # committed plan.  It is not this plan's ancestor, but
                    # restoring the shared committed predecessor is correct and
                    # the dialogue legitimately leaves it current.
                    draft_on_chain = False
                    if uncommitted:
                        from backend.services.plan_versions import resolve_lineage

                        sibling = resolve_lineage(state, current_id)
                        draft_on_chain = (
                            sibling.kind == "committed"
                            and sibling.plan_id == str(resolution.plan_id or "")
                        )
                if not draft_on_chain:
                    raise PlanVersionError(
                        "the current plan is not on the revision lineage"
                    )
                state.current_plan = previous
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
        raise _classify_approval_error(exc) from exc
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
