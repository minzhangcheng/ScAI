"""Text-plan batch review, escalation parking, and review-derived continuations."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import uuid
from typing import Any, Callable, Dict, List, Optional

from backend.models.schema_parts.cohort import CohortDeclaration
from backend.models.schema_parts.gate_decisions import (
    EscalationOption,
    EscalationQuestion,
)
from backend.models.schema_parts.round_loop import (
    BatchReview,
    PendingBatchReview,
    ReviewContinuation,
)
from backend.models.schemas import (
    AgentType,
    DEFAULT_ROUND_WAIT_SECONDS,
    MessageRole,
    ResearchMandate,
    TaskStatus,
)
from backend.services.batch_answer_validation import (
    AUTHORIZATION_FIELDS,
    BatchAnswerError,
    validate_batch_answer,
)
from backend.services.batch_dossier import build_batch_dossier
from backend.services.cohort_design import (
    accepted_declaration_baseline,
    accepted_design_baseline,
    evaluate_plan_cohort_trigger,
    exact_design_consent,
)
from backend.services.escalations import (
    answer_digest,
    batch_review_context_key,
    batch_review_row_for_pending,
    build_batch_review_escalation,
    enqueue_escalation,
    open_escalation,
    next_promotable_escalation,
    promote_next_queued_escalation,
    rearm_paused_timer,
    record_resolution,
    timer_remaining_seconds,
    withdraw_escalations,
)
from backend.services.execution_cycles import (
    additional_cycles_remaining,
    additional_cycles_used,
    budget_scope,
    find_dispatch,
    record_budget_extension,
    update_dispatch,
)
from backend.services.execution_readiness import (
    assess_batch_close_readiness,
    prepare_direction_discovery,
)
from backend.services.execution_status import (
    normalize_round_status_decision,
    round_execution_status,
)
from backend.services.finding_evidence import bind_result_finding_evidence
from backend.services.plan_versions import cohort_declaration_for_plan, record_revision_decision
from backend.services.review_serialization import serialize_review_record
from backend.services.state_transaction import StateTransaction
from backend.services.working_memory.design import (
    aggregate_design_observations,
    design_observation_trigger,
)
from backend.workflow.gate_protocol import (
    pause_in_progress,
    wait_until_resumed,
)
from backend.workflow.helpers import cache_invalidate, cache_store
from backend.workflow.synthesis_parts.support import build_provisional_round_result
from backend.utils.llm_client import UpstreamExhaustedError

logger = logging.getLogger(__name__)


class ReviewConsultationBusy(RuntimeError):
    """A duplicate live review entry may not mutate or settle the attempt."""


def _utcnow_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _lineage(state: Any) -> str:
    return str(getattr(state, "restore_branch_id", None) or "main")


def _stage_plan(state: Any) -> Any:
    return getattr(state, "current_plan", None)


def _deliverable_result(state, pending, review):
    from backend.services.deliverable_coverage import build_deliverable_coverage
    from backend.services.plan_versions import plan_version_by_id

    plan = plan_version_by_id(state, pending.plan_id)
    return build_deliverable_coverage(state, plan, pending.dispatch_id, review.get("deliverable_coverage"))


def _review_mandate_snapshot(state: Any) -> ResearchMandate:
    """Capture the full then-effective policy for a new batch review.

    The approved plan freezes review policy at the review boundary, not at the
    earlier dispatch admission boundary.  Dispatch snapshots authorize budget
    admission only and are never reused as this review's policy.
    """
    return getattr(state, "research_mandate", ResearchMandate()).model_copy(
        deep=True
    )


def _capture_review_round_wait(
    pending: PendingBatchReview, state: Any,
) -> int:
    """Freeze the effective round wait once, at the review boundary.

    Legacy batch-review timers inherit this value, so a later session edit
    cannot change the inherited wait of this review's later questions.  Older
    persisted rows carry ``None`` and migrate exactly once from the
    then-effective state.
    """
    if pending.round_wait_seconds is None:
        pending.round_wait_seconds = int(
            getattr(state, "round_wait_seconds", DEFAULT_ROUND_WAIT_SECONDS)
        )
    return int(pending.round_wait_seconds)


def _legal_continuation(stage: str, continuation: Any) -> Optional[str]:
    value = str(continuation or "")
    legal = (
        {"stage2_planning", "end_analysis"}
        if stage == "stage1"
        else {"continue_workflow", "end_analysis"}
    )
    if stage == "stage1" and value == "continue_workflow":
        return "stage2_planning"
    return value if value in legal else None


PROPOSAL_REWRITE_ORIGIN = "proposal_rewrite"


def _canonical_control_action(value: Any) -> str:
    control = str(value or "").strip()
    if control in {"continue", "close_with_limitations", "stop", "end_analysis"}:
        return "close_review"
    return control


# These fields alter the decision executed by the batch consumer. Derived host
# assessments and transport metadata must not change the published identity.
_BATCH_DECISION_FIELDS = (
    "extension_cycles", "extension_direction_rounds", "extension_wall_clock_minutes",
    "accept_design", "round_status", "round_status_reason", "remaining_limitations",
    "withdrawal_reason",
)

# The only fields a published option may add to the co-PI's decision without
# making it a different proposal are the existing, already validated
# ``AUTHORIZATION_FIELDS``: host-issued authority grants for observed design
# changes or an explicit budget extension.  Guidance, continuation, status and
# scientific limitations stay part of the adopted identity.


def _decision_body(action: Dict[str, Any], *, stage: str) -> Dict[str, Any]:
    raw = action.get("control_action") or action.get("action")
    continuation = str(action.get("continuation") or "").strip()
    if raw in {"stop", "end_analysis"}:
        continuation = "end_analysis"
    body = {
        "control_action": _canonical_control_action(raw),
        "continuation": _legal_continuation(stage, continuation) or continuation,
        "requested_change": str(
            action.get("requested_change") or action.get("requested_changes") or ""
        ).strip(),
    }
    for name in _BATCH_DECISION_FIELDS:
        value = action.get(name)
        if value not in (None, "", False, [], {}):
            body[name] = value
    return body


def _summary_from_action(action: Dict[str, Any], *, stage: str, revision: int) -> Dict[str, Any]:
    body = _decision_body(action, stage=stage)
    return {**body, "revision": revision, "digest": answer_digest(body)}


def proposal_digest_from_action(action: Dict[str, Any], *, stage: str) -> str:
    return _summary_from_action(action, stage=stage, revision=0)["digest"]


def _publish_option_proposal_map(
    state: Any,
    pending: PendingBatchReview,
    row: Any,
) -> Dict[str, Dict[str, Any]]:
    """Bind every final published option index to the displayed revision."""
    stage = str(getattr(_stage_plan(state), "stage", "") or "")
    revision = int(pending.proposal_revision or 0)
    mapping: Dict[str, Dict[str, Any]] = {}
    for index, option in enumerate(getattr(row.question, "options", None) or []):
        entry = _summary_from_action(
            getattr(option, "action", None), stage=stage, revision=revision,
        )
        # The digest is the binding; do not duplicate full guidance bodies in
        # every published option (``proposal_summary`` already retains them).
        mapping[str(index)] = {
            "revision": entry["revision"],
            "control_action": entry["control_action"],
            "continuation": entry["continuation"],
            "digest": entry["digest"],
            "option_index": index,
        }
    return mapping


def _scope_for(state: Any, plan: Any) -> str:
    return budget_scope(state, getattr(plan, "stage", None))


async def persist_review_state(self: Any, state: Any) -> bool:
    """Force-save one loop transition before work or routing may continue."""
    try:
        callback = getattr(self, "state_callback", None)
        if callback is not None:
            try:
                supports_force = "force" in inspect.signature(callback).parameters
            except (TypeError, ValueError):
                supports_force = False
            outcome = (
                callback(state, force=True)
                if supports_force else callback(state)
            )
            if inspect.isawaitable(outcome):
                outcome = await outcome
            return outcome is True
        from backend.services.session_store import async_save_session

        outcome = await async_save_session(
            str(getattr(state, "id", "")), state, force=True,
        )
        return outcome is True
    except Exception:
        logger.warning("Could not force-save loop review state", exc_info=True)
        return False


def _review_action_id(
    review_id: str,
    control_action: str,
    suffix: str = "",
    *,
    revision: Optional[int] = None,
) -> str:
    base = f"{review_id}:{control_action}"
    if revision is not None:
        # Only revision-scoped audit actions carry this segment.  Final action
        # ids stay byte-for-byte compatible with existing durable records.
        base = f"{base}:r{int(revision)}"
    return f"{base}:{suffix}" if suffix else base


async def _commit_review_state(self, state, transaction, message):
    try:
        if not await persist_review_state(self, state):
            raise RuntimeError(message)
    except BaseException as exc:
        transaction.rollback(exc)
        raise


def _mark_promoted_gate_ready(
    state: Any, promoted: Any, transaction: StateTransaction,
) -> None:
    """Point the promoted gate's protocol projection at its now-open row.

    The row was published once by its owning node; a cross-owner promotion only
    needs to re-point the gate protocol at that durable row.  When the gate has
    no usable context the promotion would leave a question nobody can answer,
    so the caller's transaction is rolled back and the failure is explicit.
    """
    from backend.services.gate_decisions import (
        gate_context,
        mark_gate_protocol_ready,
    )

    gate = str(getattr(promoted, "gate", "") or "")
    context = gate_context(state, gate) if gate else {}
    instance_id = str(getattr(promoted, "gate_instance_id", "") or "")
    expected_instance = str(context.get("instance_id") or "")
    mismatch = (
        bool(instance_id)
        and bool(expected_instance)
        and instance_id != expected_instance
    )
    if not gate or not context or mismatch:
        logger.error(
            "Cannot publish promoted question %s: gate=%r context=%r "
            "instance=%r expected=%r",
            getattr(promoted, "id", ""), gate, bool(context), instance_id,
            expected_instance,
        )
        transaction.rollback()
        raise RuntimeError(
            "The promoted gate question has no usable gate context; it was "
            "not published."
        )
    mark_gate_protocol_ready(
        state,
        gate,
        ready=True,
        escalation_id=str(getattr(promoted, "id", "") or ""),
        question_revision=int(getattr(promoted, "question_revision", 1) or 1),
        instance_id=instance_id or expected_instance or None,
    )


def prepare_promoted_question(
    state: Any,
    promoted: Any,
    transaction: Optional[StateTransaction] = None,
) -> None:
    """Apply one promoted question's owner-specific readiness projection.

    This is a durable mutation only: the caller must save it in the same
    transaction that opened the row and applied the preceding answer, and must
    not push anything before that save succeeds.  It never saves or notifies on
    its own, so callers inside an existing forced-save boundary do not nest a
    second transaction.
    """
    from backend.services.escalations import (
        acknowledge_host_questions,
        batch_review_context_key,
        batch_review_row_for_pending,
        host_question_ready,
    )

    context = str(getattr(promoted, "context", "") or "")
    if context == "batch_review":
        review = getattr(
            getattr(state, "round_loop", None),
            "pending_execution_review",
            None,
        )
        if (
            review is None
            or str(getattr(promoted, "dispatch_id", "") or "")
            != str(getattr(review, "dispatch_id", "") or "")
            or str(getattr(promoted, "review_id", "") or "")
            != str(getattr(review, "review_id", "") or "")
        ):
            if transaction is not None:
                transaction.rollback()
            raise RuntimeError(
                "The promoted batch question is not owned by the current "
                "execution review; it was not published."
            )
        owner = batch_review_row_for_pending(state)
        if owner is not None and str(owner.id) != str(
            getattr(promoted, "id", "") or ""
        ):
            if transaction is not None:
                transaction.rollback()
            raise RuntimeError(
                "The promoted batch question was superseded by a later row "
                "for the same review; it was not published."
            )
        pending = (state.pending_gate_context or {}).get(
            batch_review_context_key(
                str(getattr(promoted, "dispatch_id", "") or ""),
                str(getattr(promoted, "review_id", "") or ""),
            )
        )
        if not isinstance(pending, dict):
            if transaction is not None:
                transaction.rollback()
            raise RuntimeError(
                "The promoted batch question has no usable pending context; "
                "it was not published."
            )
        pending["ready"] = True
        return
    if context == "mid_batch":
        # Only the currently pending mid-batch park can be promoted by the
        # shared queue; mark its durable row ready before the commit, exactly
        # like the mid-batch owner itself would.
        from .mid_batch import republish_mid_batch_readiness

        if republish_mid_batch_readiness(state):
            return
        summary = getattr(promoted, "result_summary", None) or {}
        if str(summary.get("phase") or "") == "ready":
            # Idempotent re-publication of an already acknowledged row.
            return
        if transaction is not None:
            transaction.rollback()
        raise RuntimeError(
            "The promoted mid-batch question has no live pending park; it was "
            "not published."
        )
    if context == "gate":
        subcontext = str(
            (getattr(promoted, "result_summary", None) or {}).get("subcontext")
            or ""
        )
        if subcontext in {"run_budget", "integration_conclusion_readiness"}:
            # Host-question acknowledgements own their readiness projection;
            # the row itself carries the published question identity.
            acknowledge_host_questions(state)
            if not host_question_ready(promoted):
                if transaction is not None:
                    transaction.rollback()
                raise RuntimeError(
                    "The promoted host question could not be acknowledged; it "
                    "was not published."
                )
            return
        if transaction is None:
            transaction = StateTransaction(state)
        _mark_promoted_gate_ready(state, promoted, transaction)
        return
    if transaction is not None:
        transaction.rollback()
    logger.error(
        "Cannot publish promoted question %s: unknown context %r",
        getattr(promoted, "id", ""), context,
    )
    raise RuntimeError(
        "The promoted question has an unknown context; it was not published."
    )


async def publish_promoted_question(
    self: Any,
    state: Any,
    promoted: Any,
    transaction: Optional[StateTransaction] = None,
) -> None:
    """Durably commit one promoted question and expose it to the UI.

    ``promote_next_queued_escalation`` can select a queued row owned by a
    different gate node, so a promotion is not only a local batch-review
    event.  Persist the open row together with its ready projection before the
    question is published; a refused save rolls the promotion back instead of
    leaving an in-memory question that the database never received.
    """
    if transaction is None:
        transaction = StateTransaction(state)
    with promoted.publishing():
        prepare_promoted_question(state, promoted, transaction)
        await _commit_review_state(
            self, state, transaction, "The promoted question could not be saved",
        )
    send_sync = getattr(self, "_send_state_sync", None)
    if callable(send_sync):
        await send_sync(state, "gate_protocol_ready", persist=False)


def _bounded_review_diagnostics(value: Any) -> Dict[str, Any]:
    """Keep the durable diagnostic compact while preserving its meaning."""
    if not isinstance(value, dict):
        return {}
    bounded: Dict[str, Any] = {}
    disabled = value.get("recommended_disabled")
    if isinstance(disabled, bool):
        bounded["recommended_disabled"] = disabled
    if isinstance(value.get("original_proposal_unavailable"), bool):
        bounded["original_proposal_unavailable"] = bool(
            value["original_proposal_unavailable"]
        )
    raw = value.get("question_options_filtered")
    if isinstance(raw, list):
        items: List[Dict[str, Any]] = []
        for item in raw:
            if len(items) >= 8:
                break
            if not isinstance(item, dict):
                continue
            try:
                index = int(item.get("index") or 0)
            except (TypeError, ValueError):
                index = 0
            entry: Dict[str, Any] = {
                "index": index,
                "reason": str(item.get("reason") or "")[:80],
            }
            label = str(item.get("label") or "")[:80]
            if label:
                entry["label"] = label
            items.append(entry)
        if items:
            bounded["question_options_filtered"] = items
        omitted = len(raw) - len(items)
        if omitted > 0:
            bounded["question_options_omitted"] = omitted
    try:
        omitted = int(value.get("question_options_omitted") or 0)
    except (TypeError, ValueError):
        omitted = 0
    if omitted > 0:
        bounded["question_options_omitted"] = (
            int(bounded.get("question_options_omitted") or 0) + omitted
        )
    return bounded


def append_batch_review(
    state: Any,
    *,
    pending: PendingBatchReview,
    review: Dict[str, Any],
    actor: str,
    control_action: str,
    review_status: str = "completed",
    accepted_design: Optional[Dict[str, Any]] = None,
    suffix: str = "",
    proposed_claims: Optional[List[Dict[str, Any]]] = None,
    claim_ids: Optional[List[str]] = None,
    claim_relations: Optional[List[Dict[str, Any]]] = None,
    ledger_warnings: Optional[List[str]] = None,
    literature_query: Optional[str] = None,
    literature_consultation_id: Optional[str] = None,
    proposal_revision: Optional[int] = None,
    rewrite_reason: str = "",
) -> BatchReview:
    """Append one auditable action without duplicating an idempotent retry."""
    review_id = str(pending.review_id or f"review_{uuid.uuid4().hex}")
    action_id = _review_action_id(
        review_id, control_action, suffix, revision=proposal_revision,
    )
    for existing in getattr(state, "batch_reviews", None) or []:
        if existing.id == action_id:
            if accepted_design and not existing.accepted_design:
                existing.accepted_design = dict(accepted_design)
            if not existing.review_diagnostics:
                existing.review_diagnostics = _bounded_review_diagnostics(
                    review.get("review_diagnostics"),
                )
            return existing
    mandate = pending.mandate_snapshot
    decision = review.get("round_status_decision")
    if not isinstance(decision, dict):
        decision = {}
    disposition = str(decision.get("decided") or "")
    record = BatchReview(
        id=action_id,
        review_attempt_id=str(pending.batch_id),
        dispatch_id=str(pending.dispatch_id),
        round_number=int(pending.round_number),
        budget_scope=str(pending.budget_scope),
        plan_id=str(pending.plan_id),
        plan_version=str(pending.plan_id),
        actor=actor if actor in {"co_pi", "user", "timer"} else "co_pi",
        control_action=control_action,
        reasoning=str(review.get("reasoning") or "")[:6000],
        requested_changes=(
            str(review.get("requested_change") or "")[:4000] or None
        ),
        inspect_ids=list(review.get("inspect_ids") or [])[:16],
        inspected_figure_ids=list(review.get("inspected_figure_ids") or [])[:8],
        inspection_rounds=int(review.get("inspection_rounds") or 0),
        continuation=review.get("continuation"),
        round_status=str(review.get("round_status") or "") or None,
        round_status_reason=str(review.get("round_status_reason") or "")[:2000],
        round_status_decision=dict(review.get("round_status_decision") or {}),
        escalation_id=(
            str(review.get("escalation_id") or "")
            or pending.escalation_id
            or None
        ),
        mandate_snapshot=mandate.model_copy(deep=True),
        mandate_version=int(getattr(mandate, "version", 1) or 1),
        work_done=list(review.get("work_done") or [])[:40],
        accepted_design=accepted_design,
        deliverable_coverage=_deliverable_result(state, pending, review) if control_action == "close_review" else {},
        literature_query=(
            str(literature_query or review.get("literature_query") or "")[:2000]
            or None
        ),
        literature_consultation_id=(
            str(literature_consultation_id or "") or None
        ),
        independent_review_id=(
            str(review.get("independent_review_id") or "")
            or pending.independent_review_id
            or None
        ),
        reviewer_verdict=(
            str(review.get("reviewer_verdict") or "")
            or pending.reviewer_verdict
            or None
        ),
        remaining_limitations=list(
            review.get("remaining_limitations") or []
        )[:20],
        withdrawal_reason=str(review.get("withdrawal_reason") or "")[:2000],
        proposed_claims=list(
            proposed_claims
            if proposed_claims is not None
            else (review.get("proposed_claims") or [])
        )[:40],
        claim_ids=list(
            claim_ids if claim_ids is not None else (review.get("claim_ids") or [])
        )[:40],
        claim_relations=list(
            claim_relations
            if claim_relations is not None
            else (review.get("claim_relations") or [])
        )[:100],
        ledger_warnings=list(
            ledger_warnings
            if ledger_warnings is not None
            else (review.get("ledger_warnings") or [])
        )[:80],
        review_status=(
            review_status
            if review_status in {"completed", "failed", "technical_failure"}
            else "completed"
        ),
        review_available=bool(review.get("review_available", True)),
        review_diagnostics=_bounded_review_diagnostics(
            review.get("review_diagnostics"),
        ),
        proposal_revision=int(proposal_revision or 0),
        rewrite_reason=str(rewrite_reason or "")[:2000],
        origin=str(review.get("origin") or ("user" if actor == "user" else "co_pi")),
        policy_code=review.get("policy_code"),
        lineage_id=_lineage(state),
    )
    state.batch_reviews.append(record)
    return record


def _option(label: str, action: Dict[str, Any], description: str = "") -> EscalationOption:
    return EscalationOption(
        label=label[:200], description=str(description or "")[:2000],
        action=action,
    )


def _question(
    text: str,
    options: List[EscalationOption],
    *,
    why: str,
    impact: str,
    recommended: Optional[int] = None,
) -> EscalationQuestion:
    return EscalationQuestion(
        text=text[:2000],
        options=options[:4],
        recommended=recommended,
        why_asking=why[:2000],
        impact_if_wrong=impact[:2000],
    )


def _timer_batch_action(
    state: Any,
    pending: PendingBatchReview,
    row: Any,
) -> Optional[Dict[str, Any]]:
    """Validate the captured soft-timer recommendation for a batch row.

    A timer may apply only the exact recommended judgement action.  It can
    never mint cohort consent, a budget extension, or an authority decision.
    The recommendation is re-read from the durable question, so a saved row
    whose index no longer identifies that action arms no timer.
    """
    if (row.result_summary or {}).get("unattended_policy"):
        from backend.services.unattended_policy import due_choice
        selected = due_choice(state, row)
        if selected is None:
            return None
        try:
            validate_batch_answer(selected["action"], plan_stage=state.current_plan.stage,
                                  published_options=row.question.options, trigger=row.hard_trigger,
                                  actor="timer", custom=False)
        except BatchAnswerError:
            return None
        return selected["action"]
    if str(getattr(row, "category", "") or "") != "judgement":
        return None
    from backend.services.escalations import (
        _batch_recommended_action, human_only_reason,
    )

    if human_only_reason(state, row):
        # A human-only blocking reason never lets a timer answer this row.
        return None

    action = _batch_recommended_action(row.question)
    if action is None:
        return None
    control = str(action.get("control_action") or action.get("action") or "")
    if control in {"continue", "close_with_limitations"}:
        control = "close_review"
    elif control in {"stop", "end_analysis"}:
        provided = str(action.get("continuation") or "")
        if provided and provided != "end_analysis":
            # The option contradicts its own terminal control.  A timer must
            # not choose one interpretation on the user's behalf.
            return None
        control = "close_review"
        action = {**action, "continuation": "end_analysis"}
    plan = _stage_plan(state)
    stage = str(getattr(plan, "stage", "") or "")
    if control == "close_review":
        continuation = _legal_continuation(
            stage, action.get("continuation"),
        )
        if continuation is None:
            return None
        return {
            **action,
            "control_action": "close_review",
            "continuation": continuation,
        }
    if control == "request_changes":
        if not str(
            action.get("requested_change")
            or action.get("requested_changes")
            or ""
        ).strip():
            return None
        if additional_cycles_remaining(
            state,
            budget_scope=pending.budget_scope,
            mandate=pending.mandate_snapshot,
        ) <= 0:
            return None
        return {**action, "control_action": "request_changes"}
    return None


def _mark_timer_answer(
    state: Any,
    pending: PendingBatchReview,
    row: Any,
    action: Dict[str, Any],
) -> None:
    from datetime import datetime, timezone

    row.status = "timed_out"
    row.answered_by = "timer"
    row.answered_at = datetime.now(timezone.utc)
    row.answer = dict(action)
    row.resolution_phase = "received"
    row.deadline_at = None
    row.paused_remaining_seconds = None
    row.result_summary = {
        **(row.result_summary or {}),
        "escalation_id": row.id,
        "status": "timed_out",
        "context": "batch_review",
        "dispatch_id": row.dispatch_id,
        "review_id": row.review_id,
        "actor": "timer",
        "action": dict(action),
        "applied": False,
    }


def _park_batch_wait(state: Any, row: Any) -> None:
    if str(getattr(row, "status", "") or "") not in {"open", "queued"}:
        return
    from backend.services.run_budget import park as budget_park

    budget_park(state, "escalation", str(getattr(row, "id", "") or ""))
    budget_park(
        state, "native_gate",
        f"batch:{getattr(row, 'dispatch_id', '')}:{getattr(row, 'review_id', '')}",
    )


def _resume_batch_wait(state: Any, row: Any) -> None:
    from backend.services.run_budget import resume as budget_resume

    budget_resume(state, "escalation", str(getattr(row, "id", "") or ""))
    budget_resume(
        state, "native_gate",
        f"batch:{getattr(row, 'dispatch_id', '')}:{getattr(row, 'review_id', '')}",
    )


def _live_batch_row(state: Any, row: Any) -> Any:
    """Return the row currently in ``state`` by identity, never a stale copy."""
    identity = str(getattr(row, "id", "") or "")
    for item in getattr(state, "escalations", None) or []:
        if item is row:
            return item
        if identity and str(getattr(item, "id", "") or "") == identity:
            return item
    return None


async def _apply_batch_timer_expiry(
    self: Any,
    state: Any,
    row: Any,
    pending: Optional[PendingBatchReview],
    observed_revision: int,
) -> str:
    """Commit at most one batch timer transition under the receipt lock.

    The lock is the same one ``/escalations/{id}/answer`` and the Pause route
    hold, so the re-read, the mutation and the forced save are one transaction
    against every competing answer.  Returns ``"resolved"`` when this wait must
    stop, and ``"wait"`` when the row changed or a Pause landed and the loop
    must re-read.
    """
    from backend.state import get_receipt_lock

    session_id = str(getattr(state, "id", "") or "")
    async with get_receipt_lock(session_id):
        from backend.state import sessions

        current = sessions.get(session_id)
        if current is not None and current is not state:
            # A restored/replaced owner is the only authority now.  A stale
            # graph copy must not write its timer decision over it.
            return "resolved"
        if pause_in_progress(self, state):
            # Pause owns the row.  Leave the lock before waiting/re-arming.
            return "wait"
        live = _live_batch_row(state, row)
        if live is None:
            # Headless/test owners may pass a row that was never enqueued; the
            # row they handed us is then the only authority available.
            live = row
        if live.status != "open":
            # A user answer, withdrawal or another timer already decided this
            # exact row.  Never overwrite it.
            return "resolved"
        if int(getattr(live, "question_revision", 0) or 0) != int(
            observed_revision
        ):
            # The displayed question changed while this timer waited for the
            # lock; the new revision owns its own answer window.
            return "wait"
        current_remaining = timer_remaining_seconds(live)
        if current_remaining is None or current_remaining > 0:
            # Another owner removed or re-armed the clock (for example Resume
            # after the frozen remainder); the expiry decision is stale.
            return "wait"
        transaction = StateTransaction(state)
        action = (
            _timer_batch_action(state, pending, live)
            if pending is not None else None
        )
        if action is None:
            # A judgement option that cannot legally be applied (or a
            # human-only row) disables its own timer; the durable question
            # remains open for the user.
            from backend.services.escalations import reject_stale_timer_deadline

            if not reject_stale_timer_deadline(state, live):
                live.deadline_at = None
                live.paused_remaining_seconds = None
            await _commit_review_state(
                self, state, transaction,
                "The disabled batch-review timer could not be saved",
            )
            return "wait"
        binding = (live.result_summary or {}).get("unattended_policy")
        if binding:
            live.result_summary = {**live.result_summary, "policy_code": binding["policy_code"]}
        _mark_timer_answer(state, pending, live, action)
        await _commit_review_state(
            self, state, transaction,
            "The batch-review timer answer could not be saved",
        )
        return "resolved"


async def promote_next_queued_question(
    self: Any,
    state: Any,
) -> Optional[Any]:
    """Promote and durably publish one queued question under the receipt lock.

    The side-effect-free ``next_promotable_escalation`` pre-check in the wait
    loop stays outside the lock.  This function re-reads inside the lock, so
    two owners that race to promote the same queue commit exactly once: the
    loser sees the row already open and performs no write.
    """
    from backend.state import get_receipt_lock

    session_id = str(getattr(state, "id", "") or "")
    async with get_receipt_lock(session_id):
        if pause_in_progress(self, state):
            return None
        if next_promotable_escalation(state) is None:
            return None
        transaction = StateTransaction(state)
        promoted = promote_next_queued_escalation(state)
        await publish_promoted_question(self, state, promoted, transaction)
        return promoted


async def _wait_for_batch_answer(
    self: Any,
    state: Any,
    row: Any,
    pending: Optional[PendingBatchReview] = None,
) -> None:
    from backend.workflow.tail_lock import release_tail_for_wait

    async with release_tail_for_wait(self, state):
        await _wait_for_batch_answer_unyielded(self, state, row, pending)


async def _wait_for_batch_answer_unyielded(
    self: Any,
    state: Any,
    row: Any,
    pending: Optional[PendingBatchReview] = None,
) -> None:
    """Wait cooperatively for the answer route and honour soft judgement timers."""
    while row.status in {"queued", "open"}:
        if state.round_loop.summary_requested:
            return
        if row.status == "queued":
            from backend.services.escalations import (
                next_promotable_escalation,
            )

            # Idle behind another open question: deciding whether anything may
            # be promoted is a pure read.  Only a real promotion snapshots the
            # session, so an ownerless queue no longer copies state every poll.
            if next_promotable_escalation(state) is None:
                event = getattr(self, "_batch_review_event", None)
                if event is not None:
                    try:
                        await asyncio.wait_for(event.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
                    else:
                        event.clear()
                        answer = getattr(self, "_batch_review_answer", None)
                        if (
                            isinstance(answer, dict)
                            and str(answer.get("escalation_id") or "")
                            == str(row.id)
                        ):
                            self._batch_review_answer = None
                else:
                    await asyncio.sleep(0.5)
                if pause_in_progress(self, state):
                    await wait_until_resumed(self, state)
                continue
            promoted = await promote_next_queued_question(self, state)
            if promoted is None:
                # Another owner promoted first or a Pause owns the queue;
                # re-read the queue after the fallback interval.
                if pause_in_progress(self, state):
                    await wait_until_resumed(self, state)
                else:
                    await asyncio.sleep(0.5)
                continue
            if pause_in_progress(self, state):
                await wait_until_resumed(self, state)
            continue
        if row.status != "open":
            return
        # A Pause owns the row for its entire landing/rollback window, with or
        # without a frozen remainder.  A frozen 0.0 means "expires the moment
        # Resume is durable", never "may expire while paused".
        if pause_in_progress(self, state):
            await wait_until_resumed(self, state)
            if getattr(row, "paused_remaining_seconds", None) is not None:
                rearm_paused_timer(row, state)
            continue
        if (
            getattr(row, "paused_remaining_seconds", None) is not None
            and getattr(row, "deadline_at", None) is None
        ):
            # A hydrated row from an older build can reach this wait after its
            # Resume without the lifecycle route's re-arm.  With no deadline
            # the frozen value would never count down; re-arm it exactly once.
            rearm_paused_timer(row, state)
        remaining = timer_remaining_seconds(row)
        if remaining is not None and remaining <= 0:
            observed_revision = int(getattr(row, "question_revision", 0) or 0)
            outcome = await _apply_batch_timer_expiry(
                self, state, row, pending, observed_revision,
            )
            if outcome == "resolved":
                return
            continue
        event = getattr(self, "_batch_review_event", None)
        if event is None:
            # Headless/test owners may have pre-answered the row before calling
            # the review; never spin forever without a signalling channel.
            return
        try:
            await asyncio.wait_for(
                event.wait(),
                timeout=(
                    min(1.0, max(0.01, remaining))
                    if remaining is not None else 1.0
                ),
            )
        except asyncio.TimeoutError:
            continue
        event.clear()
        answer = getattr(self, "_batch_review_answer", None)
        if isinstance(answer, dict) and str(answer.get("escalation_id") or "") == row.id:
            self._batch_review_answer = None


async def ask_batch_review_question(
    self: Any,
    state: Any,
    pending: PendingBatchReview,
    *,
    question: EscalationQuestion,
    mandate: Any,
    hard_trigger: Optional[str] = None,
    proposed_category: Optional[str] = None,
    row_extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Publish one batch question, park, and return its user answer action."""
    transaction = StateTransaction(state)
    loop = state.round_loop
    round_wait_seconds = _capture_review_round_wait(pending, state)
    row = build_batch_review_escalation(
        state,
        dispatch_id=pending.dispatch_id,
        review_id=pending.review_id,
        batch_id=pending.batch_id,
        question=question,
        mandate=mandate,
        hard_trigger=hard_trigger,
        proposed_category=proposed_category,
        context_extra={
            **(row_extra or {}),
            "batch_scope": pending.budget_scope,
            "stage": str(getattr(_stage_plan(state), "stage", "") or ""),
        },
        round_number=pending.round_number,
        stage=str(getattr(_stage_plan(state), "stage", "") or ""),
        round_wait_seconds=round_wait_seconds,
    )
    context_key = batch_review_context_key(
        pending.dispatch_id, pending.review_id,
    )
    contexts = state.pending_gate_context
    # The pending context is the row's exact owner.  Create it before enqueue
    # so the question opens (and starts its captured clock) only with a live
    # pending review; a duplicate/restart row stays queued until this context
    # publishes it.
    contexts[context_key] = {
        "instance_id": row.gate_instance_id,
        "batch_id": pending.batch_id,
        "dispatch_id": pending.dispatch_id,
        "review_id": pending.review_id,
        "ready": False,
        "terminal_recorded": False,
        "stop_recorded": False,
    }
    # Bind the FINAL published options (post-filtering, index-addressed) to the
    # displayed proposal revision.  The row carries its own copy so a question
    # remains self-describing after ``pending_execution_review`` is cleared or
    # rebuilt.  An already-published duplicate row keeps the map from its own
    # publication.
    row.result_summary = {
        **(row.result_summary or {}),
        "option_proposal_map": _publish_option_proposal_map(state, pending, row),
        "proposal_revision": pending.proposal_revision,
    }
    row = enqueue_escalation(state, row)
    pending.escalation_id = row.id
    state.status = TaskStatus.WAITING_INPUT
    loop.phase = "reviewing"
    with row.publishing():
        contexts[context_key]["ready"] = row.status == "open"
        await _commit_review_state(self, state, transaction, "Batch-review question could not be force-saved; it was not published")
        await _check_review_owner(self, state, pending)
    send_sync = getattr(self, "_send_state_sync", None)
    if row.status == "open" and callable(send_sync):
        await send_sync(state, "gate_protocol_ready", persist=False)
    _park_batch_wait(state, row)
    try:
        await _wait_for_batch_answer(self, state, row, pending)
    finally:
        _resume_batch_wait(state, row)
    if row.status == "withdrawn" or state.round_loop.summary_requested:
        return {
            "control_action": "review_failed",
            "origin": "user",
            "reasoning": "User stopped before answering the batch-review question.",
            "review_available": False,
            "escalation_id": row.id,
        }
    if row.status not in {"answered", "timed_out"}:
        return {
            "control_action": "review_failed",
            "origin": "runtime_unavailable",
            "reasoning": "The batch-review question was not answered.",
            "review_available": False,
            "escalation_id": row.id,
        }
    answer = dict(row.answer or {})
    if not answer:
        return {
            "control_action": "review_failed",
            "origin": "technical",
            "reasoning": "The stored batch-review answer is empty.",
            "review_available": False,
            "escalation_id": row.id,
        }
    answer["escalation_id"] = row.id
    answer["answered_by"] = row.answered_by or "user"
    return answer


def _user_answer_review(
    state: Any,
    pending: PendingBatchReview,
    answer: Dict[str, Any],
    *,
    fallback_continuation: Optional[str],
) -> Dict[str, Any]:
    plan = _stage_plan(state)
    stage = str(getattr(plan, "stage", "") or "")
    control = str(answer.get("control_action") or answer.get("action") or "")
    if control in {"stop", "end_analysis"}:
        control = "close_review"
        continuation = "end_analysis"
    elif control in {"continue", "close_with_limitations"}:
        control = "close_review"
        continuation = _legal_continuation(
            stage, answer.get("continuation") or fallback_continuation,
        )
    else:
        continuation = _legal_continuation(stage, answer.get("continuation"))
    requested_change = str(
        answer.get("requested_change")
        or answer.get("requested_changes")
        or ""
    ).strip()
    if control == "close_review" and not continuation:
        raise ValueError("the user's close choice has no legal continuation")
    if control == "request_changes" and not requested_change:
        raise ValueError("the user's revision choice has no requested change")
    actor = str(answer.get("answered_by") or "user")
    if actor not in {"user", "timer"}:
        actor = "user"
    review = {
        "control_action": control,
        "reasoning": str(
            answer.get("reasoning")
            or (
                f"The unattended policy applied the published option ({answer['policy_code']})."
                if actor == "timer" and answer.get("policy_code")
                else "The soft judgement timer applied the recommended option."
                if actor == "timer"
                else "User answered the batch review."
            )
        )[:6000],
        "issues": str(answer.get("issues") or "")[:4000],
        "requested_change": requested_change[:4000],
        "continuation": continuation if control == "close_review" else "",
        "reviewed_plan_version": str(getattr(plan, "id", "") or ""),
        "batch_id": pending.batch_id,
        "dispatch_id": pending.dispatch_id,
        "inspect_ids": list(answer.get("inspect_ids") or [])[:16],
        "inspected_figure_ids": list(answer.get("inspected_figure_ids") or [])[:8],
        "inspection_rounds": int(pending.inspection_rounds or 0),
        "inspection_evidence": list(pending.inspection_evidence or [])[:40],
        "work_done": list(pending.review.get("work_done") or [])[:40],
        "deliverable_coverage": list(pending.review.get("deliverable_coverage") or []),
        "remaining_limitations": list(
            answer.get("remaining_limitations")
            or pending.review.get("remaining_limitations")
            or []
        )[:20],
        "withdrawal_reason": str(
            answer.get("withdrawal_reason")
            or pending.review.get("withdrawal_reason")
            or ""
        )[:2000],
        "review_available": True,
        "escalation_id": answer.get("escalation_id"),
        "review_diagnostics": dict(
            (pending.review or {}).get("review_diagnostics") or {}
        ),
        "origin": actor,
        "policy_code": answer.get("policy_code") if actor == "timer" else None,
        "round_status": answer.get("round_status"),
        "round_status_reason": answer.get("round_status_reason") or "",
    }
    return review


def _answer_actor(answer: Dict[str, Any]) -> str:
    actor = str(answer.get("answered_by") or "user")
    return actor if actor in {"user", "timer"} else "user"


def _proposal_fields_for_grant(proposed: Dict[str, Any], control: str) -> Dict[str, Any]:
    """Copy the scientific terms the PI is authorizing in this published option."""
    if _canonical_control_action(proposed.get("control_action") or proposed.get("action")) != control:
        return {}
    fields = ("requested_change", "continuation", *_BATCH_DECISION_FIELDS)
    return {key: proposed[key] for key in fields if key not in AUTHORIZATION_FIELDS and key in proposed}


def _design_escalation_question(
    trigger: Dict[str, Any],
    proposed: Dict[str, Any],
) -> EscalationQuestion:
    continuation = proposed.get("continuation") or "continue_workflow"
    changes = json.dumps(
        trigger.get("policy_changes") or trigger.get("undeclared_changes") or [],
        ensure_ascii=False,
    )[:2_000]
    return _question(
        "The batch changed the observed study design in a way that is not "
        "covered by the plan's cohort declaration. How should the review proceed?",
        [
            _option(
                "Accept the observed design on this batch",
                {
                    **_proposal_fields_for_grant(proposed, "close_review"),
                    "control_action": "close_review",
                    "continuation": continuation,
                    "accept_design": True,
                    "reasoning": "User accepted the exact observed design change.",
                },
                description=(
                    "Records exact user-only consent for these observations; it "
                    "does not create a second cohort declaration."
                ),
            ),
            _option(
                "Request a revised plan matching the declaration",
                {
                    "control_action": "request_changes",
                    "requested_change": proposed.get("requested_change")
                    or "Revise the plan so the observed design matches the cohort declaration.",
                },
            ),
            _option(
                "Stop and report with the design limitation",
                {"control_action": "close_review", "continuation": "end_analysis"},
            ),
        ],
        why=(
            "The host compared verified before/after design views with the "
            f"declaration. Undeclared observations: {changes}"
        ),
        impact=(
            "Accepting changes the technical baseline for later work; requesting "
            "changes spends an additional execution cycle."
        ),
    )


def _readiness_escalation_question(
    missing: List[str],
    proposed: Dict[str, Any],
    *,
    stage: str,
) -> EscalationQuestion:
    return _question(
        "Execution readiness is incomplete for this batch. The co-PI's close "
        "cannot be applied without your scope decision.",
        [
            _option(
                "Continue with the missing facts recorded as limitations",
                {
                    "control_action": "close_review",
                    "continuation": proposed.get("continuation") or "continue_workflow",
                    "reasoning": (
                        "User accepted the missing execution-readiness facts as "
                        "limitations. " + "; ".join(missing[:8])
                    ),
                },
            ),
            _option(
                "Grant one additional cycle and revise the plan",
                {
                    "control_action": "request_changes",
                    "extension_cycles": 1,
                    "requested_change": proposed.get("requested_change")
                    or "Address the missing execution-readiness facts: "
                    + "; ".join(missing[:8]),
                },
            ),
            _option(
                "Stop and report stored results",
                {"control_action": "close_review", "continuation": "end_analysis"},
            ),
        ],
        why="Host-observed work-done facts are incomplete: " + "; ".join(missing[:8]),
        impact="Continuing accepts a disclosed limitation; a cycle grant spends real execution budget.",
    )


def _batch_budget_issues(
    state: Any, pending: PendingBatchReview,
) -> tuple[int, List[Dict[str, Any]]]:
    from backend.services.run_budget import check_run_budget
    from backend.services.lineage_visibility import current_lineage_id

    remaining = additional_cycles_remaining(
        state, budget_scope=pending.budget_scope,
        mandate=pending.mandate_snapshot,
    )
    issues: List[Dict[str, Any]] = []
    if remaining <= 0:
        issues.append({
            "limit_kind": "cycles",
            "code": "execution_cycle_budget_exhausted",
            "remaining": remaining,
        })
    issues.extend(check_run_budget(
        state,
        mandate=pending.mandate_snapshot,
        admission_identity=(
            current_lineage_id(state), int(pending.round_number or 0),
        ),
        new_direction=False,
    ))
    return remaining, issues


def _budget_escalation_question(
    proposed: Dict[str, Any],
    *,
    scope: str,
    issues: List[Dict[str, Any]],
) -> EscalationQuestion:
    requested = proposed.get("requested_change") or (
        "Address the review findings in one revised plan."
    )
    continuations = proposed.get("continuation") or "continue_workflow"
    grant_terms = _proposal_fields_for_grant(proposed, "request_changes")
    options = []
    for issue in issues[:2]:
        kind = str(issue.get("limit_kind") or "")
        if kind == "cycles":
            options.append(_option(
                "Extend by one execution cycle and start the revision",
                {
                    **grant_terms,
                    "control_action": "request_changes",
                    "extension_cycles": 1,
                    "requested_change": requested,
                },
            ))
        elif kind == "direction_rounds":
            options.append(_option(
                "Extend direction rounds by one and start the revision",
                {
                    **grant_terms,
                    "control_action": "request_changes",
                    "extension_direction_rounds": 1,
                    "requested_change": requested,
                },
            ))
        elif kind == "wall_clock":
            options.append(_option(
                "Extend wall-clock time by 30 minutes and start the revision",
                {
                    **grant_terms,
                    "control_action": "request_changes",
                    "extension_wall_clock_minutes": 30,
                    "requested_change": requested,
                },
            ))
    limitations = [
        f"{issue.get('limit_kind')}:{issue.get('code') or 'exhausted'}"
        for issue in issues
    ]
    options.extend([
        _option(
            "Accept with limitations and close",
            {
                "control_action": "close_review",
                "continuation": continuations,
                "remaining_limitations": limitations[:20],
            },
            description=(
                "Records the exhausted budget/unfinished scope as explicit "
                "user-accepted limitations without inventing completion."
            ),
        ),
        _option(
            "Stop and report stored results",
            {
                "control_action": "close_review",
                "continuation": "end_analysis",
                "remaining_limitations": limitations[:20],
            },
        ),
    ])
    return _question(
        f"The execution budget for scope {scope} is exhausted, but the co-PI "
        "still requires a changed plan.",
        options[:4],
        why=(
            "No uncharged dispatch is allowed. The requested change cannot run "
            "without a durable extension of the exhausted kind."
        ),
        impact=(
            "An extension is durable for its exact kind; accepting records the "
            "unfinished work as a limitation."
        ),
    )


def _model_question(review: Dict[str, Any]) -> Optional[EscalationQuestion]:
    raw = review.get("question")
    if not isinstance(raw, dict):
        return None
    options = []
    for item in raw.get("options") or []:
        if not isinstance(item, dict):
            continue
        action = item.get("action")
        if not isinstance(action, dict):
            continue
        options.append(_option(
            str(item.get("label") or "Choose"),
            dict(action),
            str(item.get("description") or ""),
        ))
    if len(options) < 2:
        return None
    recommended = raw.get("recommended")
    if not isinstance(recommended, int) or not (0 <= recommended < len(options)):
        recommended = None
    return _question(
        str(raw.get("text") or "The batch review needs a decision."),
        options,
        why=str(raw.get("why_asking") or ""),
        impact=str(raw.get("impact_if_wrong") or ""),
        recommended=recommended,
    )


async def _reopen_invalid_stored_answer(self, state, pending, row, reason):
    """Invalidate the old receipt and publish the replacement in one write."""
    old = row.result_summary or {}
    tx = StateTransaction(state)
    try:
        invalidated = dict(old.get("invalidated_answers") or {})
        invalidated[str(row.question_revision)] = {
            "reason": reason, "request_id": old.get("client_request_id"),
            "digest": row.answer_digest, "answer": row.answer,
            "actor": row.answered_by, "at": _utcnow_iso(),
        }
        row.question_revision += 1
        row.result_summary = {
            **{k: v for k, v in old.items() if k not in (
                "answer", "action", "actor", "client_request_id", "applied",
            )},
            "status": "open", "invalidated_answers": invalidated,
        }
        row.status = "open"
        row.answered_by = None
        row.answered_at = None
        row.answer = None
        row.answer_digest = None
        row.resolution_phase = None
        row.deadline_at = row.soft_timeout_seconds = row.paused_remaining_seconds = None
        row.timeout_seconds = row.timeout_source = None
        row.question.recommended = None
        row.last_free_text_digest = row.followup_question = None
        row.free_text_followup_count = 0
        state.status = TaskStatus.WAITING_INPUT
        context = state.pending_gate_context.get(batch_review_context_key(pending.dispatch_id, pending.review_id))
        if isinstance(context, dict):
            context.update(ready=True, terminal_recorded=False)
        state.round_loop.phase = "reviewing"
        _park_batch_wait(state, row)
        with row.publishing():
            if not await persist_review_state(self, state):
                raise RuntimeError("The reopened batch question could not be saved")
    except BaseException as exc:
        tx.rollback(exc)
        raise
    send_sync = getattr(self, "_send_state_sync", None)
    if callable(send_sync):
        await send_sync(state, "gate_protocol_ready", persist=False)


def _record_extension_from_answer(
    state: Any,
    pending: PendingBatchReview,
    answer: Dict[str, Any],
) -> None:
    if str(answer.get("answered_by") or "user") == "timer":
        # A soft timer can apply the recommended scientific action only; it
        # never grants execution budget.
        return
    from backend.services.run_budget import budget_policy_digest

    cycles = int(answer.get("extension_cycles") or 0)
    direction_rounds = int(answer.get("extension_direction_rounds") or 0)
    wall_minutes = int(answer.get("extension_wall_clock_minutes") or 0)
    if cycles <= 0 and direction_rounds <= 0 and wall_minutes <= 0:
        return
    budget = getattr(pending.mandate_snapshot, "budget", None)
    if sum(1 for value in (cycles, direction_rounds, wall_minutes) if value > 0) != 1:
        raise RuntimeError(
            "A batch-review answer may grant exactly one budget limit kind."
        )
    from backend.services.run_budget import (
        KIND_DIRECTION_ROUNDS, KIND_WALL_CLOCK,
    )

    limit_kind = (
        "cycles" if cycles > 0
        else KIND_DIRECTION_ROUNDS if direction_rounds > 0
        else KIND_WALL_CLOCK
    )
    base_limit = None
    if direction_rounds > 0:
        base_limit = (
            int(getattr(budget, "max_direction_rounds", 0) or 0)
            if budget is not None
            and getattr(budget, "max_direction_rounds", None) is not None
            else None
        )
    elif wall_minutes > 0:
        base_limit = (
            int(getattr(budget, "max_wall_clock_minutes", 0) or 0)
            if budget is not None
            and getattr(budget, "max_wall_clock_minutes", None) is not None
            else None
        )
    record_budget_extension(
        state,
        budget_scope=pending.budget_scope,
        extra_cycles=cycles,
        extra_direction_rounds=direction_rounds,
        extra_wall_clock_minutes=wall_minutes,
        limit_kind=limit_kind,
        mandate_version=int(
            getattr(pending.mandate_snapshot, "version", 1) or 1
        ),
        budget_policy_digest_value=(
            budget_policy_digest(pending.mandate_snapshot, limit_kind)
            if limit_kind != "cycles" else ""
        ),
        captured_base_limit=base_limit,
        escalation_id=str(answer.get("escalation_id") or "") or None,
        review_id=str(pending.review_id or "") or None,
        reason=str(answer.get("reasoning") or "User granted budget extension."),
    )


async def _maybe_review_readiness(
    self: Any,
    state: Any,
    pending: PendingBatchReview,
    review: Dict[str, Any],
    *,
    result: Dict[str, Any],
    mandate: Any,
    proposed_continuation: str,
    projected_round_status: str,
    graph_state: Any,
    allow_model_retry: bool = True,
) -> Dict[str, Any]:
    """Apply close-readiness gates before a close can be persisted."""
    plan = _stage_plan(state)
    stage = str(getattr(plan, "stage", "") or "")
    additional_cycles_used_now = additional_cycles_used(
        state, budget_scope=pending.budget_scope,
    )
    remaining = additional_cycles_remaining(
        state, budget_scope=pending.budget_scope, mandate=mandate,
    )
    missing: List[str] = []
    readiness = assess_batch_close_readiness(
        state, plan=plan, stage=stage, round_number=pending.round_number,
    )
    missing.extend(readiness.missing)
    if not missing and stage == "stage2":
        provisional = build_provisional_round_result(state, result)
        direction = await prepare_direction_discovery(
            self, state, provisional_result=provisional, graph_state=graph_state,
        )
        await _check_review_owner(self, state, pending)
        missing.extend(direction.missing)
        pending.batch["readiness"] = {
            "stage2_direction": {
                "ready": direction.ready,
                "missing": list(direction.missing),
                "assessed_empty": direction.assessed_empty,
                "fingerprint": direction.fingerprint,
            },
        }
    from backend.services.deliverable_coverage import missing_deliverables

    coverage = _deliverable_result(state, pending, review)
    checklist_missing = missing_deliverables(coverage)
    limitations = review.get("remaining_limitations") or []
    unacknowledged = missing_deliverables(coverage, limitations)
    if not missing and not unacknowledged:
        return review
    key = coverage.get("review_key") if unacknowledged else None
    repeated = bool(key and key == pending.deliverable_rereview_key)
    if repeated and review.get("_readiness_retry") and not missing:
        review["remaining_limitations"] = list(dict.fromkeys([*limitations, *checklist_missing]))
        return review
    checklist_only = bool(unacknowledged and not missing)
    missing.extend(unacknowledged)
    if (remaining > 0 or checklist_only) and allow_model_retry and not repeated and not review.get("_readiness_retry"):
        if key:
            transaction = StateTransaction(state)
            pending.deliverable_rereview_key = key
            await _commit_review_state(self, state, transaction, "The deliverable readiness attempt could not be saved")
        pending.batch["readiness"] = {
            "missing": list(missing),
            "instruction": (
                "Review the missing deliverables. You may close and disclose each missing item as a limitation, "
                "or request a targeted change within the authorized budget."
                if checklist_only else
                "The host found missing work-done/readiness facts. Request a changed plan or close "
                "with limitations; a close on these facts is escalated to the user."
            ),
        }
        from backend.services.literature_ledger import (
            consultation_available,
            consultation_projection,
            consultation_rows,
        )
        consult_rows = consultation_rows(
            state, review_attempt_id=str(pending.batch_id),
        )
        retry = await self.pi_agent.review_execution_batch(
            state,
            plan=plan,
            batch={**pending.batch, "readiness": pending.batch["readiness"]},
            additional_cycles_used=additional_cycles_used_now,
            additional_cycles_remaining=remaining,
            direction=str(pending.batch.get("direction") or ""),
            projected_round_status=projected_round_status,
            readiness_missing=list(missing),
            literature_available=consultation_available(self, state),
            consultations_used=len(consult_rows),
            consultation_context=(
                consultation_projection(state, consult_rows)
                if consult_rows else None
            ),
        )
        await _check_review_owner(self, state, pending)
        if not retry or retry.get("control_action") == "review_failed":
            raise UpstreamExhaustedError("Readiness re-review returned no usable decision",
                agent_name="pi", model=str(getattr(self.pi_agent, "model", "pi")), failure_kind="parse_error")
        if retry:
            retry["_readiness_retry"] = True
            transaction = StateTransaction(state)
            _stored_review_proposal(state, pending, retry)
            await _commit_review_state(self, state, transaction, "The readiness review proposal could not be saved")
            if retry.get("control_action") in {
                "request_changes", "escalate", "consult_literature",
            }:
                return retry
            review = retry
            if checklist_only and review.get("control_action") == "close_review":
                gaps = missing_deliverables(_deliverable_result(state, pending, review))
                review["remaining_limitations"] = list(dict.fromkeys([*(review.get("remaining_limitations") or []), *gaps]))
                return review

    question = _readiness_escalation_question(
        missing, review, stage=stage,
    )
    answer = await ask_batch_review_question(
        self,
        state,
        pending,
        question=question,
        mandate=mandate,
        hard_trigger="execution_readiness",
        proposed_category="judgement",
        row_extra={
            "trigger": "execution_readiness",
            "validation_stage": "readiness",
            "missing": missing[:40],
            "proposed_continuation": (
                review.get("continuation") or proposed_continuation
            ),
            "proposed_requested_change": review.get("requested_change") or "",
        },
    )
    if answer.get("control_action") == "review_failed":
        return answer
    return {**review, "_received_answer": answer}


async def _check_review_owner(self, state, pending):
    from backend.services.lineage_visibility import record_visible_for_state
    from backend.workflow.helpers import WorkflowTerminatedError, WorkflowSupersededError

    if getattr(self, "_restore_superseded", False) is True:
        raise WorkflowSupersededError("Batch review workflow was replaced")
    # ``round_loop.phase`` is a *computed* value: it also reads "stopped" when a
    # finished batch left nothing pending (no review, no revision, no live
    # runtime). Treating that neutral state as an explicit stop terminated the
    # workflow right after the executor's report_findings, with no user stop
    # recorded and no final report. Only a recorded stop intent ends the batch.
    loop = state.round_loop
    stop_requested = bool(
        getattr(loop, "user_summary_requested", False)
        or getattr(loop, "summary_request_origin", None)
        or getattr(loop, "summary_requested", None)
    )
    if stop_requested:
        raise WorkflowTerminatedError("User stopped the batch review")
    pause = getattr(self, "_pause_event", None)
    if pause is not None and not pause.is_set():
        from backend.workflow.tail_lock import release_tail_for_wait

        async with release_tail_for_wait(self, state):
            await pause.wait()
    from backend.state import sessions

    current = sessions.get(str(state.id))
    if current is not None and current is not state:
        # Same lineage/generation/IDs are not enough: this graph copy may have
        # missed a user answer, Pause, proposal edit, or material update. Never
        # apply or save the stale copy.
        if current.round_loop.user_summary_requested or current.status == TaskStatus.STOPPED:
            raise WorkflowTerminatedError("The current session stopped the review")
        raise WorkflowSupersededError("The current session replaced the review owner")
    if state.status in {TaskStatus.PAUSED, TaskStatus.STOPPED, TaskStatus.GENERATING_REPORT, TaskStatus.COMPLETED, TaskStatus.FAILED}:
        raise WorkflowSupersededError("Batch review is no longer running")
    dispatch = find_dispatch(state, pending.dispatch_id)
    if (
        state.round_loop.pending_execution_review is not pending
        or str(getattr(state.current_plan, "id", "")) != str(pending.plan_id)
        or int(state.current_round) != int(pending.round_number)
        or dispatch is None
        or dispatch.plan_id != pending.plan_id
        or dispatch.round_number != pending.round_number
        or dispatch.budget_scope != pending.budget_scope
        or dispatch.stage != state.current_plan.stage
        or not record_visible_for_state(dispatch, state)
        or state.round_loop.user_summary_requested
    ):
        raise WorkflowSupersededError("Batch review owner changed")


def _int_or(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _proposal_needs_adjudication(pending: PendingBatchReview) -> bool:
    """Whether this pending review still holds claims an answer may adopt.

    A proposal that already matched an earlier question is still adjudicated
    on later answers: a later answer can replace it, which must clear the
    claims.  Once a rewrite has cleared them there is nothing left to adopt.
    """
    if not (pending.proposed_claims or pending.claim_relations):
        return False
    return int(pending.rewritten_proposal_revision) != int(
        pending.proposal_revision or 0
    )


def _consumed_proposal_unsettled(pending: PendingBatchReview) -> bool:
    """Whether a consumed row still needs its legacy receipt adjudicated."""
    revision = int(pending.proposal_revision or 0)
    return (
        bool(pending.proposed_claims or pending.claim_relations)
        and int(pending.rewritten_proposal_revision) != revision
        and int(pending.accepted_proposal_revision) != revision
    )


def _consumed_row_is_current_receipt(
    pending: PendingBatchReview, row: Any,
) -> bool:
    """Whether a consumed row produced the current pending review body.

    A proposal stored by ``_stored_review_proposal`` carries its own
    ``proposal_revision``.  A pending body without it was overwritten by the
    old ``_user_answer_review`` receipt, so that consumed row is the legacy
    receipt this review must settle.  When the body is a fresher model
    proposal, the consumed row is older history and must not be re-adjudicated
    against it.
    """
    proposal = pending.review if isinstance(pending.review, dict) else {}
    # A body written by ``_stored_review_proposal`` carries its own revision,
    # so a consumed row is older history and must not be re-adjudicated
    # against it.  Only an overwritten body (no revision marker) is the legacy
    # receipt this pending review still has to settle.
    return proposal.get("proposal_revision") is None


def _published_option_for_answer(
    state: Any,
    pending: PendingBatchReview,
    row: Any,
    answer: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Strictly identify the one published option this answer selected.

    The answer must match the complete decision digest of exactly one option
    published under the review's current revision.  The returned mapping is
    that option's durable action.  ``None`` means the answer is not provably a
    published option of this revision; ambiguous duplicates are never proof.
    """
    revision = int(pending.proposal_revision or 0)
    # An old row may only be used when its own publication identity names this
    # review; a row carried over from another dispatch/review is not evidence.
    if (
        str(getattr(row, "dispatch_id", "") or "")
        not in {"", str(pending.dispatch_id or "")}
        or str(getattr(row, "review_id", "") or "")
        not in {"", str(pending.review_id or "")}
    ):
        return None
    row_summary = row.result_summary or {}
    if (
        "proposal_revision" in row_summary
        and _int_or(row_summary["proposal_revision"], -1) != revision
    ):
        # The option map belongs to a different displayed revision; its
        # answers cannot adopt claims stored under the current revision.
        return None
    stage = str(getattr(_stage_plan(state), "stage", "") or "")
    submitted = proposal_digest_from_action(answer, stage=stage)
    options = getattr(getattr(row, "question", None), "options", None) or []
    published = row_summary.get("option_proposal_map")
    if "option_proposal_map" in row_summary:
        # An existing map is authoritative for this row.  It may be missing
        # the current revision (the question was published for another one),
        # in which case no published option can prove this answer.
        if not isinstance(published, dict) or not published:
            return None
        entries = {}
        for key, entry in published.items():
            if not isinstance(entry, dict):
                continue
            try:
                key_index = int(key)
            except (TypeError, ValueError):
                continue
            # A map entry is only usable where its own index and the displayed
            # revision agree with the key it was stored under.
            if (
                _int_or(entry.get("revision"), -1) != revision
                or _int_or(entry.get("option_index"), -1) != key_index
            ):
                continue
            entries[str(key)] = entry
        if not entries:
            return None
        matches = [
            key for key, entry in entries.items()
            if str(entry.get("digest") or "") == submitted
        ]
    else:
        # Rows persisted before the option map still carry their final
        # published options; the complete digest is the same binding.
        matches = [
            str(index) for index, option in enumerate(options)
            if isinstance(getattr(option, "action", None), dict)
            and proposal_digest_from_action(
                option.action, stage=stage,
            ) == submitted
        ]
    if len(matches) != 1:
        return None
    selected = answer.get("option_index")
    if selected is not None and str(_int_or(selected, -1)) != matches[0]:
        return None
    index = _int_or(matches[0], -1)
    if not (0 <= index < len(options)):
        return None
    action = getattr(options[index], "action", None)
    if (
        not isinstance(action, dict)
        or proposal_digest_from_action(action, stage=stage) != submitted
    ):
        # The retained question no longer carries the option the map names.
        # Without the actual option there is no published proof, and an answer
        # is never adopted from unproven data.
        return None
    return action


def _matches_proposal_adoption(
    proposal: Dict[str, Any],
    option: Dict[str, Any],
    *,
    stage: str,
) -> bool:
    """Whether a published option keeps the proposal's scientific decision.

    A published design-consent or budget-grant option may add its host-issued
    authority field.  A grant the proposal already carries must be retained
    unchanged: dropping or replacing it is not adoption.  Every other decision
    field (guidance, continuation, limitations, status) must match exactly.
    """
    proposed = _decision_body(proposal, stage=stage)
    selected = _decision_body(option, stage=stage)
    proposed_grants = {
        name for name in AUTHORIZATION_FIELDS if name in proposed
    }
    selected_grants = {
        name for name in AUTHORIZATION_FIELDS if name in selected
    }
    if len(proposed_grants | selected_grants) > 1:
        # The answer route allows exactly one authority field per decision.
        return False
    for name in proposed_grants:
        if selected.get(name) != proposed.get(name):
            return False
    for name in AUTHORIZATION_FIELDS:
        proposed.pop(name, None)
        selected.pop(name, None)
    return answer_digest(proposed) == answer_digest(selected)


def _legacy_answer_proves_adoption(
    state: Any,
    pending: PendingBatchReview,
    row: Any,
    answer: Dict[str, Any],
    *,
    option: Optional[Dict[str, Any]] = None,
) -> bool:
    """Compatibility proof for rows saved before proposal summaries existed.

    Booking requires all of: the original proposal still being present (a
    prior answer did not overwrite it), exactly one final published option
    mapping to the whole answer, and that option keeping the proposal's
    decision (host design/budget grants aside).
    """
    if str(getattr(pending, "validation_actor", "co_pi")) != "co_pi":
        return False
    proposal = pending.review if isinstance(pending.review, dict) else {}
    if not proposal:
        return False
    stage = str(getattr(_stage_plan(state), "stage", "") or "")
    control = _canonical_control_action(
        proposal.get("control_action") or proposal.get("action")
    )
    if control not in {"close_review", "request_changes"}:
        return False
    if option is None:
        option = _published_option_for_answer(state, pending, row, answer)
    if option is None:
        return False
    return _matches_proposal_adoption(proposal, option, stage=stage)


def _received_answer_adopts_proposal(
    state: Any,
    pending: PendingBatchReview,
    row: Any,
    answer: Dict[str, Any],
) -> bool:
    """Whether the durable answer selected the displayed proposal itself.

    First prove the answer is exactly one option published under the current
    revision through its complete decision digest.  Only then compare that
    option with the stored proposal under the separate adoption identity,
    which excludes just the host design/budget authority additions.
    """
    revision = int(pending.proposal_revision or 0)
    option = _published_option_for_answer(state, pending, row, answer)
    if option is None:
        return False
    stage = str(getattr(_stage_plan(state), "stage", "") or "")
    summaries = pending.proposal_summary or {}
    summary = summaries.get(str(revision))
    if isinstance(summary, dict) and summary:
        return _matches_proposal_adoption(summary, option, stage=stage)
    if summaries:
        # This review recorded proposal summaries, but none for the displayed
        # revision.  The body in ``pending.review`` then belongs to a different
        # proposal and cannot stand in as proof for this one.
        return False
    # Only a review that predates summaries has its still-present proposal body
    # as verifiable identity; it must also be the co-PI's unoverwritten body.
    return _legacy_answer_proves_adoption(
        state, pending, row, answer, option=option,
    )


def _archivable_proposal(
    pending: PendingBatchReview, row: Any, revision: int,
) -> Dict[str, Any]:
    """Return the best available original proposal material, never invented.

    The stored model proposal is authoritative while ``pending.review`` still
    points at it (it carries this revision).  After an earlier answer replaced
    it, the durable summary or the row's host-written proposed-continuation
    facts are used; when neither exists the available body is preserved and
    the rewrite reason says the original text was unavailable.
    """
    review = pending.review if isinstance(pending.review, dict) else {}
    if _int_or(review.get("proposal_revision"), -1) == revision:
        return dict(review)
    summary = (pending.proposal_summary or {}).get(str(revision))
    if isinstance(summary, dict) and summary:
        # The summary is the durable copy of the whole decision body.  Keep
        # every scientific field it carries (status, limitations, grants), not
        # just the control action, so the archive never drops the disclosed
        # limitations of a replaced proposal.
        archived = {
            name: summary[name]
            for name in (
                "control_action", "continuation", "requested_change",
                *_BATCH_DECISION_FIELDS,
            )
            if name in summary
        }
        archived["proposal_revision"] = revision
        return archived
    row_summary = getattr(row, "result_summary", None)
    if isinstance(row_summary, dict):
        continuation = row_summary.get("proposed_continuation")
        requested = row_summary.get("proposed_requested_change")
        if continuation or requested:
            return {
                "control_action": (
                    "request_changes" if str(requested or "").strip()
                    else "close_review"
                ),
                "continuation": continuation,
                "requested_change": requested,
                "proposal_revision": revision,
                "_reconstructed": True,
            }
    # The original model proposal was overwritten and no host-recorded action
    # facts remain.  Preserve the available body as audit, but say so instead
    # of presenting it as the lost proposal.
    return {**review, "_original_unavailable": True}


def _archive_rewritten_proposal(
    state: Any,
    pending: PendingBatchReview,
    row: Any,
    answer: Dict[str, Any],
    *,
    revision: int,
) -> BatchReview:
    """Preserve the original proposal the received answer replaced."""
    proposal = _archivable_proposal(pending, row, revision)
    control = _canonical_control_action(
        proposal.get("control_action") or proposal.get("action")
    )
    if control not in {
        "close_review", "request_changes", "inspect", "escalate",
        "review_failed", "consult_literature",
    }:
        control = "review_failed"
    actor = _answer_actor(answer)
    reason = str(answer.get("reasoning") or "").strip()
    reason = (
        "The received answer replaced the displayed co-PI proposal"
        + (f": {reason}" if reason else ".")
    )
    diagnostics = dict(proposal.get("review_diagnostics") or {})
    if proposal.pop("_reconstructed", False):
        reason += (
            " The original proposal text was no longer stored; only the"
            " host-recorded action facts are preserved."
        )
    if proposal.pop("_original_unavailable", False):
        diagnostics["original_proposal_unavailable"] = True
        reason += (
            " The original proposal text was already overwritten; the"
            " available pending body and claims are preserved as audit only."
        )
    reason = reason[:2000]
    review = {
        **proposal,
        "control_action": control,
        "origin": PROPOSAL_REWRITE_ORIGIN,
        "review_available": False,
        "review_diagnostics": diagnostics,
        "escalation_id": str(
            getattr(row, "id", "") or proposal.get("escalation_id") or ""
        ),
    }
    return append_batch_review(
        state,
        pending=pending,
        review=review,
        actor=actor,
        control_action=control,
        review_status="completed",
        suffix="rewrite",
        proposal_revision=revision,
        rewrite_reason=reason,
        proposed_claims=list(pending.proposed_claims or []),
        claim_ids=[],
        claim_relations=list(pending.claim_relations or []),
        ledger_warnings=[],
    )


def _matches_accepted_batch_receipt(
    pending: PendingBatchReview, row: Any, answer: Dict[str, Any], *, stage: str,
) -> bool:
    """Check the applied receipt, including its exact authorization terms."""
    review = pending.review or {}
    summary = row.result_summary or {}
    revision = int(pending.proposal_revision or 0)
    for stored in (review, summary):
        if "proposal_revision" in stored and _int_or(stored["proposal_revision"], -1) != revision:
            return False
    if row.dispatch_id and row.dispatch_id != pending.dispatch_id:
        return False
    if row.review_id and row.review_id != pending.review_id:
        return False

    # Legacy rows may only retain the applied review. A modern applied
    # receipt keeps the original grant even when the review projection omits it.
    prior = review
    if "answer" in summary:
        if summary.get("applied") is not True and row.resolution_phase != "consumed":
            return False
        prior = summary["answer"]
    return bool(isinstance(prior, dict) and prior) and (
        proposal_digest_from_action(prior, stage=stage) == proposal_digest_from_action(answer, stage=stage)
    )


def _adjudicate_received_proposal(
    state: Any,
    pending: PendingBatchReview,
    row: Any,
    answer: Dict[str, Any],
) -> bool:
    """Book claims only for the exact displayed proposal revision.

    Returns whether an adjudication was performed.  A rewrite is archived in
    the same transaction before the pending claims are cleared, so clearing or
    rebuilding ``pending_execution_review`` never discards the original
    proposal.
    """
    if not _proposal_needs_adjudication(pending):
        return False
    revision = int(pending.proposal_revision or 0)
    if (
        int(pending.accepted_proposal_revision) == revision
        and (pending.review or {}).get("escalation_id") == row.id
    ):
        # The same question was already answered. A different published option
        # may also adopt the proposal, but cannot stand in for the actual receipt.
        stage = str(getattr(_stage_plan(state), "stage", "") or "")
        if _matches_accepted_batch_receipt(pending, row, answer, stage=stage):
            return True
    elif _received_answer_adopts_proposal(state, pending, row, answer):
        pending.accepted_proposal_revision = revision
        return True
    _archive_rewritten_proposal(
        state, pending, row, answer, revision=revision,
    )
    pending.rewritten_proposal_revision = revision
    if int(pending.accepted_proposal_revision) == revision:
        pending.accepted_proposal_revision = -1
    pending.proposed_claims = []
    pending.claim_relations = []
    return True


def _question_validation_stage(row):
    summary = row.result_summary or {}
    stage = summary.get("validation_stage")
    if stage in {"model", "budget", "design", "readiness"}:
        return stage
    trigger = str(row.hard_trigger or summary.get("trigger") or "")
    return {
        "execution_cycle_budget_exhausted": "budget",
        "design_change_observed": "design",
        "cohort_change_declared": "design",
        "execution_readiness": "readiness",
    }.get(trigger, "model")


async def _commit_received_batch_answer(self, state, pending, row):
    """Apply one durable receipt and its validation cursor in the same write."""
    await _check_review_owner(self, state, pending)
    while True:
        if row.status not in {"answered", "timed_out"}:
            raise RuntimeError("The batch question has no durable answer")
        receipt = row.answer or {}
        durable = {k: v for k, v in receipt.items() if k not in (
            "text", "interpreted_by", "last_free_text_digest", "confirmed_proposal",
            "confirmed_proposal_token", "confirmation_request_id",
        )}
        actor = row.answered_by or "user"
        if receipt.get("interpreted_by"):
            from backend.services.text_answer_proposal import proposal_scope
            proposal = receipt.get("confirmed_proposal") or {}
            confirmed = (
                actor == "user" and bool(receipt.get("confirmation_request_id"))
                and bool(proposal.get("token")) and receipt.get("confirmed_proposal_token") == proposal["token"]
                and proposal.get("text") == receipt.get("text")
                and proposal.get("scope") == proposal_scope(state, row, answer_digest({"text": receipt.get("text")}))
                and proposal.get("action_digest") == answer_digest(proposal.get("action")) == answer_digest(durable)
            )
            if not confirmed:
                actor = "interpreted"
        try:
            if row.answered_by == "timer" and (row.result_summary or {}).get("unattended_policy"):
                from backend.services.unattended_policy import receipt_matches
                if not receipt_matches(state, row):
                    raise BatchAnswerError("The saved policy no longer matches the published batch question")
            validate_batch_answer(
                durable, plan_stage=state.current_plan.stage, published_options=row.question.options,
                trigger=row.hard_trigger or (row.result_summary or {}).get("trigger"),
                actor=actor, custom=actor != "timer",
            )
            break
        except BatchAnswerError as exc:
            await _reopen_invalid_stored_answer(self, state, pending, row, str(exc))
        try:
            await _wait_for_batch_answer(self, state, row, pending)
        finally:
            _resume_batch_wait(state, row)
        await _check_review_owner(self, state, pending)
    transaction = StateTransaction(state)
    try:
        # A restored received row skipped the live waiter's finally block.
        # Release its exact keys in the same durable write as consumption.
        _resume_batch_wait(state, row)
        answer = {**row.answer, "escalation_id": row.id, "answered_by": row.answered_by or "user"}
        if row.answered_by == "timer" and (row.result_summary or {}).get("policy_code"):
            answer["policy_code"] = row.result_summary["policy_code"]
        # Adjudicate before ``pending.review`` is replaced: only an answer that
        # matches the displayed proposal revision may keep its claims.  A
        # rewrite is archived durably here, inside the receipt transaction.
        _adjudicate_received_proposal(state, pending, row, answer)
        _record_extension_from_answer(state, pending, answer)
        fallback = str((row.result_summary or {}).get("proposed_continuation") or pending.review.get("continuation") or "")
        if not fallback:
            fallback = "stage2_planning" if state.current_plan.stage == "stage1" else "continue_workflow"
        pending.review = _user_answer_review(state, pending, answer, fallback_continuation=fallback)
        pending.validation_actor = _answer_actor(answer)
        stage = _question_validation_stage(row)
        if stage not in pending.validated_stages:
            pending.validated_stages.append(stage)
        if stage == "design" and pending.validation_actor == "user" and answer.get("accept_design"):
            observations = [
                observation
                for receipt in state.code_history
                if str(receipt.dispatch_id or "") == str(pending.dispatch_id)
                for observation in (receipt.design_observations or [])
            ]
            declaration = cohort_declaration_for_plan(state, state.current_plan)
            if declaration is not None:
                pending.accepted_design = exact_design_consent(
                    observations, declaration=declaration,
                    dispatch_id=pending.dispatch_id, review_id=pending.review_id,
                    stage=state.current_plan.stage, lineage_id=_lineage(state),
                    mandate_version=pending.mandate_snapshot.version,
                )
                pending.review["accepted_design"] = True
        pending.proposal_recorded = True
        record_resolution(row, "consumed", {**(row.result_summary or {}), "answer": answer, "applied": True})
        context = state.pending_gate_context.get(batch_review_context_key(pending.dispatch_id, pending.review_id))
        if isinstance(context, dict):
            context["terminal_recorded"] = True
            context["ready"] = False
        state.status = TaskStatus.RUNNING
        if not await persist_review_state(self, state):
            raise RuntimeError("The batch answer and validation cursor could not be saved")
    except BaseException as exc:
        transaction.rollback(exc)
        raise


def _stored_review_proposal(
    state: Any,
    pending: PendingBatchReview,
    review: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply one newly returned model proposal and advance its durable revision."""
    review["round_status_decision"] = normalize_round_status_decision(
        str(pending.projected_round_status or "completed"),
        requested=review.get("round_status"),
        reason=review.get("round_status_reason"),
        closing=review.get("control_action") == "close_review",
    )
    review["review_available"] = (
        review.get("control_action") != "review_failed"
    )
    review["origin"] = "co_pi"
    pending.inspection_rounds = int(review.get("inspection_rounds") or 0)
    pending.inspection_ids = list(review.get("inspect_ids") or [])
    pending.inspection_evidence = list(review.get("inspection_evidence") or [])
    pending.inspected_figure_ids = list(review.get("inspected_figure_ids") or [])
    pending.proposed_claims = list(review.get("proposed_claims") or [])[:40]
    pending.claim_relations = list(review.get("claim_relations") or [])[:100]
    pending.proposal_revision = int(pending.proposal_revision or 0) + 1
    revision = int(pending.proposal_revision)
    # The durable body carries its own revision marker.  Write it before the
    # assignment: ``PendingBatchReview`` validates (and copies) dict fields on
    # assignment, so setting it on the caller's dict afterwards would leave the
    # stored body without the identity its archive/adoption readers require.
    review["proposal_revision"] = revision
    pending.review = review
    # A map binds one published question and its revision; a newly stored
    # proposal invalidates it.  The durable escalation row keeps its own copy.
    stage = str(getattr(_stage_plan(state), "stage", "") or "")
    summary = _summary_from_action(review, stage=stage, revision=revision)
    summaries = {
        str(key): dict(value)
        for key, value in (pending.proposal_summary or {}).items()
        if isinstance(value, dict)
    }
    summaries[str(revision)] = summary
    # A review can revise its own proposal a handful of times (readiness retry,
    # post-consultation).  Keep a bounded revision history so an answer that
    # was published under a slightly older revision is still decidable.
    ordered = sorted(summaries, key=lambda key: _int_or(key, -1))
    pending.proposal_summary = {key: summaries[key] for key in ordered[-8:]}
    pending.proposal_recorded = True
    return review


def _review_consultation_scope(state: Any, pending: PendingBatchReview) -> Any:
    from backend.services.literature_ledger import consultation_rows

    return consultation_rows(state, review_attempt_id=str(pending.batch_id))


async def _settle_exact_pending_consultation(
    self: Any,
    state: Any,
    row: Any,
    *,
    note: str,
) -> None:
    """Settle only this exact attempt in the current authoritative state.

    Resolve the attempt in the session store, not the caller's graph copy.
    A restore may have replaced that copy while the provider was running.
    """
    from backend.services.literature_ledger import settle_pending_consultation
    from backend.services.session_store import async_save_session
    from backend.state import get_session_lock, sessions

    if row is None:
        return
    session_id = str(state.id)
    identity_fields = (
        "id", "review_id", "review_attempt_id", "dispatch_id", "plan_id",
        "round_number", "lineage_id", "proposal_revision", "attempt_index",
    )
    async with get_session_lock(session_id):
        current = sessions.get(session_id)
        if current is None:
            # Never resurrect an evicted/deleted session from a stale run.
            return
        target = next((
            item for item in current.literature_consultations
            if all(getattr(item, key) == getattr(row, key) for key in identity_fields)
        ), None)
        if target is None or target.status != "pending":
            return
        transaction = StateTransaction(target)
        try:
            settle_pending_consultation(
                current, target, cancelled=True, note=note,
            )
            if await async_save_session(session_id, current, force=True) is not True:
                raise RuntimeError("The consultation disposition could not be saved")
        except BaseException as exc:
            transaction.rollback(exc)
            raise


async def _review_after_consultation(
    self: Any,
    state: Any,
    pending: PendingBatchReview,
    *,
    plan: Any,
    direction: str,
    consultation_context: List[Dict[str, Any]],
) -> Dict[str, Any]:
    from backend.services.literature_ledger import (
        consultation_available,
        consultation_rows,
    )

    rows = consultation_rows(state, review_attempt_id=str(pending.batch_id))
    review = await self.pi_agent.review_execution_batch(
        state,
        plan=plan,
        batch={
            **pending.batch,
            "inspection_rounds": pending.inspection_rounds,
            "inspection_ids": pending.inspection_ids,
            "inspection_evidence": pending.inspection_evidence,
            "inspected_figure_ids": pending.inspected_figure_ids,
        },
        additional_cycles_used=additional_cycles_used(
            state, budget_scope=pending.budget_scope,
        ),
        additional_cycles_remaining=additional_cycles_remaining(
            state,
            budget_scope=pending.budget_scope,
            mandate=pending.mandate_snapshot,
        ),
        direction=direction,
        projected_round_status=str(pending.projected_round_status or ""),
        literature_available=consultation_available(self, state),
        consultations_used=len(rows),
        consultation_context=consultation_context,
    )
    await _check_review_owner(self, state, pending)
    transaction = StateTransaction(state)
    try:
        if not review:
            review = {"control_action": "review_failed"}
        _stored_review_proposal(state, pending, review)
        if not await persist_review_state(self, state):
            raise RuntimeError("The post-consultation proposal could not be saved")
    except BaseException as exc:
        transaction.rollback(exc)
        raise
    return review


async def _execute_or_reuse_review_consultation(
    self: Any,
    state: Any,
    pending: PendingBatchReview,
    *,
    plan: Any,
    dispatch: Any,
    review: Dict[str, Any],
) -> Optional[List[Dict[str, Any]]]:
    """Return bounded consultation context, or None when no attempt is legal."""
    from backend.services.literature_ledger import (
        allocate_consultation,
        consultation_available,
        consultation_projection,
        consultation_rows,
        finish_consultation,
        settle_pending_consultation,
    )

    rows = consultation_rows(state, review_attempt_id=str(pending.batch_id))
    revision = int(pending.proposal_revision or 0)
    matching = [row for row in rows if int(row.proposal_revision) == revision]
    if matching:
        row = matching[-1]
        if str(row.status) == "pending":
            inflight = getattr(self, "_phase3_consultation_inflight", None)
            inflight_key = f"{pending.batch_id}:{revision}"
            if inflight and inflight_key in inflight:
                # Distinct busy control: duplicate entry must not mutate the
                # review or settle the live attempt.
                raise ReviewConsultationBusy(
                    "The literature consultation attempt is already running"
                )
            transaction = StateTransaction(state)
            try:
                cancelled = (
                    state.round_loop.user_summary_requested
                    or state.round_loop.phase == "stopped"
                )
                settle_pending_consultation(
                    state,
                    row,
                    cancelled=cancelled,
                    note=(
                        "Review owner re-entered before the consultation "
                        "completed; the provider was not called again."
                    ),
                )
                if not await persist_review_state(self, state):
                    raise RuntimeError(
                        "The consultation uncertainty could not be saved"
                    )
            except BaseException as exc:
                transaction.rollback(exc)
                raise
        return consultation_projection(state, rows)
    if len(rows) >= 2:
        return None
    if not consultation_available(self, state):
        return None

    query = str(review.get("literature_query") or "").strip()
    if not query:
        return None
    inflight = getattr(self, "_phase3_consultation_inflight", None)
    if inflight is None:
        inflight = set()
        self._phase3_consultation_inflight = inflight
    inflight_key = f"{pending.batch_id}:{revision}"
    if inflight_key in inflight:
        raise ReviewConsultationBusy(
            "The literature consultation attempt is already running"
        )
    inflight.add(inflight_key)
    transaction = StateTransaction(state)
    row, allocation = allocate_consultation(
        state,
        review_id=str(pending.review_id),
        review_attempt_id=str(pending.batch_id),
        dispatch_id=str(pending.dispatch_id),
        plan_id=str(pending.plan_id),
        round_number=int(pending.round_number),
        stage=str(getattr(plan, "stage", "") or ""),
        lineage_id=_lineage(state),
        proposal_revision=revision,
        query=query,
    )
    if row is None or allocation != "allocated":
        transaction.rollback()
        inflight.discard(inflight_key)
        return None
    pending.consultation_ids = [
        *list(pending.consultation_ids or []), str(row.id),
    ][-2:]
    pending.last_consultation_id = str(row.id)
    try:
        await _commit_review_state(
            self,
            state,
            transaction,
            "The pending literature consultation could not be force-saved; "
            "the provider was not called.",
        )
    except BaseException:
        inflight.discard(inflight_key)
        raise

    try:
        await _check_review_owner(self, state, pending)
    except BaseException:
        try:
            await _settle_exact_pending_consultation(
                self, state, row,
                note="The review owner changed before the provider call.",
            )
        except Exception as settle_exc:
            inflight.discard(inflight_key)
            raise RuntimeError(
                "The consultation could not be settled before aborting"
            ) from settle_exc
        inflight.discard(inflight_key)
        raise

    try:
        result = await self.literature_agent.consult_evidence(
            query,
            state,
            max_results=8,
            timeout_seconds=180.0,
        )
    except BaseException as exc:
        from backend.workflow.helpers import (
            WorkflowSupersededError,
            WorkflowTerminatedError,
        )

        if (
            not isinstance(exc, Exception)
            or isinstance(exc, (
                asyncio.CancelledError,
                GeneratorExit,
                WorkflowTerminatedError,
                WorkflowSupersededError,
            ))
        ):
            try:
                await _settle_exact_pending_consultation(
                    self, state, row,
                    note="The review was stopped or superseded during the consultation.",
                )
            except Exception:
                logger.warning(
                    "Could not persist the exact consultation disposition "
                    "before propagating control",
                    exc_info=True,
                )
            inflight.discard(inflight_key)
            raise
        result = {
            "status": "failed",
            "summary": "",
            "references": [],
            "error": f"provider_failed:{type(exc).__name__}",
        }

    try:
        await _check_review_owner(self, state, pending)
    except BaseException:
        try:
            await _settle_exact_pending_consultation(
                self, state, row,
                note="The review owner changed while the consultation was running.",
            )
        except Exception:
            logger.warning(
                "Could not persist the exact consultation disposition after "
                "the review owner changed",
                exc_info=True,
            )
        inflight.discard(inflight_key)
        raise
    if str(getattr(row, "status", "")) != "pending":
        # Another owner settled this exact attempt while the provider ran; do
        # not overwrite its disposition with this stale result.
        inflight.discard(inflight_key)
        return consultation_projection(
            state,
            consultation_rows(state, review_attempt_id=str(pending.batch_id)),
        )

    transaction = StateTransaction(state)
    try:
        finish_consultation(state, row, result if isinstance(result, dict) else {})
        pending.consultation_ids = [
            *list(pending.consultation_ids or []), str(row.id),
        ][-2:]
        pending.last_consultation_id = str(row.id)
        append_batch_review(
            state,
            pending=pending,
            review={
                "reasoning": (
                    f"Literature consultation {row.status}: "
                    f"{row.error or row.summary[:300]}"
                ),
                "literature_query": row.query,
            },
            actor="co_pi",
            control_action="consult_literature",
            suffix=f"consult:{int(row.attempt_index)}",
            literature_query=row.query,
            literature_consultation_id=row.id,
        )
        if not await persist_review_state(self, state):
            raise RuntimeError("The consultation result could not be saved")
    except BaseException as exc:
        transaction.rollback(exc)
        inflight.discard(inflight_key)
        raise
    inflight.discard(inflight_key)
    return consultation_projection(
        state,
        consultation_rows(state, review_attempt_id=str(pending.batch_id)),
    )


def _effective_proposed_core(state: Any, pending: PendingBatchReview) -> bool:
    claims = {
        str(getattr(claim, "id", "") or ""): claim
        for claim in (getattr(state, "claims", None) or [])
    }
    for raw in pending.proposed_claims or []:
        if not isinstance(raw, dict):
            continue
        existing_id = str(raw.get("claim_id") or "")
        explicit = raw.get("core")
        if isinstance(explicit, bool):
            if explicit:
                return True
            continue
        if existing_id:
            claim = claims.get(existing_id)
            if claim is not None and bool(getattr(claim, "core", False)):
                return True
        elif bool(raw.get("core", False)):
            return True
    return False


def _independent_review_batch_question(
    record: Any,
    proposed: Dict[str, Any],
    *,
    stage: str,
) -> EscalationQuestion:
    from backend.services.independent_review import review_disclosure

    continuation = proposed.get("continuation") or (
        "stage2_planning" if stage == "stage1" else "continue_workflow"
    )
    requested = str(
        proposed.get("requested_change")
        or "Address the reviewer's issues before closing this batch."
    )
    return _question(
        "The independent reviewer did not agree with the co-PI's final batch "
        "decision. The batch cannot be closed autonomously.",
        [
            _option(
                "Close with the reviewer issues recorded as limitations",
                {
                    "control_action": "close_review",
                    "continuation": continuation,
                    "reasoning": (
                        "User accepted the reviewer issues as limitations. "
                        + review_disclosure(record)[:1200]
                    ),
                    "remaining_limitations": list(record.issues or [])[:20]
                    if record is not None else [],
                },
                description=(
                    "Uses the user's authority to close; readiness and claim "
                    "status are not rewritten."
                ),
            ),
            _option(
                "Request a revised plan",
                {
                    "control_action": "request_changes",
                    "requested_change": requested[:4000],
                },
                description=(
                    "Spends an additional execution cycle only if the existing "
                    "budget owner grants one."
                ),
            ),
            _option(
                "Stop and report stored results",
                {
                    "control_action": "close_review",
                    "continuation": "end_analysis",
                    "remaining_limitations": list(record.issues or [])[:20]
                    if record is not None else [],
                },
            ),
        ],
        why=(
            "Independent reviewer outcome: "
            + review_disclosure(record)
        ),
        impact=(
            "Closing accepts disclosed limitations; requesting changes spends "
            "real execution budget; stopping retains stored work."
        ),
    )


def _independent_batch_material(state, pending, review):
    from backend.services.independent_review import consultation_summary, ledger_summary

    required = [
        str(item.get("claim_id") or "")
        for item in (pending.proposed_claims or []) if isinstance(item, dict)
    ]
    return {
        "review": {key: value for key, value in review.items() if key not in {
            "independent_review_id", "reviewer_verdict", "independent_review_applied",
        }},
        "pending_review": {
            key: value for key, value in (pending.review or {}).items()
            if key not in {"independent_review_id", "reviewer_verdict", "independent_review_applied"}
        },
        "proposal_revision": int(pending.proposal_revision or 0),
        "review_id": str(pending.review_id or ""),
        "dispatch_id": str(pending.dispatch_id or ""),
        "proposed_claims": list(pending.proposed_claims or []),
        "claim_relations": list(pending.claim_relations or []),
        "ledger": ledger_summary(state, required_claim_ids=required),
        "consultations": consultation_summary(state),
        "batch": dict(pending.batch or {}),
        "mandate": pending.mandate_snapshot.model_dump(mode="json"),
        "actor": pending.validation_actor,
    }


async def _review_final_batch_proposal(
    self: Any,
    state: Any,
    pending: PendingBatchReview,
    *,
    plan: Any,
    dispatch: Any,
    review: Dict[str, Any],
    result: Dict[str, Any],
    graph_state: Any = None,
) -> Dict[str, Any]:
    """Review a co-PI Stage-1 close or core-claim proposal before final apply."""
    if pending.validation_actor != "co_pi":
        return review
    stage = str(getattr(plan, "stage", "") or "")
    control = str(review.get("control_action") or "")
    continuation = str(review.get("continuation") or "")
    kind = None
    if (
        control == "close_review"
        and stage == "stage1"
        and continuation in {"stage2_planning", "end_analysis"}
    ):
        kind = "stage1_close"
    elif _effective_proposed_core(state, pending):
        kind = "core_claim"
    if kind is None:
        return review

    from backend.services.independent_review import (
        consultation_summary, ledger_summary, review_decision,
        review_is_agreement,
    )

    final_action_id = _review_action_id(
        str(pending.review_id), control,
    )
    proposal = {
        "control_action": control,
        "continuation": continuation,
        "requested_change": review.get("requested_change") or "",
        "reasoning": review.get("reasoning") or "",
        "round_status": review.get("round_status"),
        "round_status_reason": review.get("round_status_reason") or "",
        "proposed_claims": list(pending.proposed_claims or []),
        "claim_relations": list(pending.claim_relations or []),
        "work_done": list(review.get("work_done") or []),
    }
    record = await review_decision(
        self,
        state,
        kind=kind,
        proposal=proposal,
        rationale=str(review.get("reasoning") or ""),
        dispatch_id=str(pending.dispatch_id or ""),
        review_id=str(pending.review_id or ""),
        proposal_revision=int(pending.proposal_revision or 0),
        round_number=int(pending.round_number or 0),
        stage=stage,
        mandate=pending.mandate_snapshot,
        source_record_ids=[
            str(pending.review_id or ""),
            str(pending.dispatch_id or ""),
            final_action_id,
        ],
        ledger_summary=_independent_batch_material(state, pending, review)["ledger"],
        consultations=consultation_summary(state),
        batch={**dict(pending.batch or {}), "review": review},
        gate_context={
            "gate": "round_acceptance",
            "instance_id": str(pending.review_id or ""),
            "round_number": int(pending.round_number or 0),
            "stage": stage,
            "mode": str(getattr(pending.mandate_snapshot, "autonomy", "") or ""),
            "mandate_version": int(
                getattr(pending.mandate_snapshot, "version", 1) or 1
            ),
            "question_revision": int(pending.proposal_revision or 0),
        },
        extra={
            "proposed_claims": list(pending.proposed_claims or []),
            "claim_relations": list(pending.claim_relations or []),
        },
        owner_cursor=_independent_batch_material(state, pending, review),
    )
    if record is None:
        return review
    if review_is_agreement(record):
        pending.independent_review_id = record.id
        pending.reviewer_verdict = str(record.outcome or "agree")
        review["independent_review_id"] = record.id
        review["reviewer_verdict"] = str(record.outcome or "agree")
        review["independent_review_applied"] = True
        return review

    question = _independent_review_batch_question(
        record, review, stage=stage,
    )
    answer = await ask_batch_review_question(
        self,
        state,
        pending,
        question=question,
        mandate=pending.mandate_snapshot,
        hard_trigger=None,
        proposed_category="judgement",
        row_extra={
            "trigger": "independent_review_disagreement",
            "validation_stage": "model",
            "proposed_continuation": review.get("continuation") or (
                "stage2_planning" if stage == "stage1" else "continue_workflow"
            ),
            "proposed_requested_change": review.get("requested_change") or "",
            "independent_review_id": record.id,
            "reviewer_verdict": record.outcome,
        },
    )
    if answer.get("control_action") == "review_failed":
        await _check_review_owner(self, state, pending)
        raise RuntimeError(
            "The independent-review batch question did not produce an answer"
        )
    record.escalation_id = str(
        answer.get("escalation_id") or pending.escalation_id or ""
    ) or None
    current = batch_review_row_for_pending(state)
    if current is None:
        raise RuntimeError("The independent-review batch question disappeared")
    await _commit_received_batch_answer(self, state, pending, current)
    pending.independent_review_id = record.id
    pending.reviewer_verdict = str(record.outcome or "unavailable")
    pending.review["independent_review_id"] = record.id
    pending.review["reviewer_verdict"] = str(record.outcome or "unavailable")
    pending.review.setdefault(
        "remaining_limitations", list(record.issues or [])[:20],
    )
    # The user's answered disagreement changes the action after the shared
    # validation loop already ran. Re-enter that exact loop as actor=user:
    # a changed close must pass design/readiness, and a changed
    # request_changes must pass the real budget owner. The reviewer is not
    # called again because pending.validation_actor is no longer co_pi.
    finalized = await _resume_saved_batch_question(
        self,
        state,
        pending,
        None,
        plan=plan,
        dispatch=dispatch,
        result=result,
        graph_state=graph_state or {},
    )
    return {"_batch_review_finalized": True, "_result": finalized}


async def _resume_saved_batch_question(
    self, analysis_state, pending, row, *, plan, dispatch, result, graph_state,
):
    """One post-proposal owner for both live and restored batch decisions."""
    state = analysis_state
    if row is not None and row.resolution_phase != "consumed":
        if row.status in {"open", "queued"}:
            _park_batch_wait(state, row)
            try:
                await _wait_for_batch_answer(self, state, row, pending)
            finally:
                _resume_batch_wait(state, row)
        await _commit_received_batch_answer(self, state, pending, row)
    elif (
        row is not None
        and row.resolution_phase == "consumed"
        and row.status in {"answered", "timed_out"}
        and isinstance(row.answer, dict)
        and row.answer
        and _consumed_row_is_current_receipt(pending, row)
        and _consumed_proposal_unsettled(pending)
    ):
        # A 0.65.92 answer may already be consumed without carrying the new
        # adjudication fields.  Settle it now, and persist the audit before the
        # final apply so a later crash cannot lose it.
        await _check_review_owner(self, state, pending)
        transaction = StateTransaction(state)
        try:
            _adjudicate_received_proposal(
                state,
                pending,
                row,
                {
                    **dict(row.answer),
                    "escalation_id": row.id,
                    "answered_by": row.answered_by or "user",
                },
            )
            if not await persist_review_state(self, state):
                raise RuntimeError(
                    "The consumed batch answer adjudication could not be saved"
                )
        except BaseException as exc:
            transaction.rollback(exc)
            raise

    async def question(stage, value, trigger=None, extra=None):
        await ask_batch_review_question(
            self, state, pending, question=value,
            mandate=pending.mandate_snapshot, hard_trigger=trigger,
            proposed_category=pending.review.get("category") or "judgement",
            row_extra={
                "validation_stage": stage,
                "trigger": trigger,
                "proposed_continuation": pending.review.get("continuation") or (
                    "stage2_planning" if plan.stage == "stage1" else "continue_workflow"
                ),
                **(extra or {}),
            },
        )
        current = batch_review_row_for_pending(state)
        if current is None:
            raise RuntimeError("The saved batch question disappeared")
        await _commit_received_batch_answer(self, state, pending, current)

    while True:
        await _check_review_owner(self, state, pending)
        review = dict(pending.review)
        action = str(review.get("control_action") or "")
        if action == "consult_literature":
            context = await _execute_or_reuse_review_consultation(
                self,
                state,
                pending,
                plan=plan,
                dispatch=dispatch,
                review=review,
            )
            if context is None:
                # An unsolicited or exhausted consult is invalid; never an
                # approval and never a provider call.
                review = {
                    "control_action": "review_failed",
                    "reasoning": (
                        "The co-PI requested an unavailable or exhausted "
                        "literature consultation."
                    ),
                    "review_available": False,
                    "origin": "co_pi",
                }
                transaction = StateTransaction(state)
                try:
                    pending.review = review
                    if not await persist_review_state(self, state):
                        raise RuntimeError(
                            "The unavailable-consultation disposition could not be saved"
                        )
                except BaseException as exc:
                    transaction.rollback(exc)
                    raise
                raise UpstreamExhaustedError(
                    "PI execution review requested an unavailable literature consultation",
                    agent_name="pi",
                    model=str(getattr(self.pi_agent, "model", "pi")),
                    failure_kind="parse_error",
                )
            reviewed = await _review_after_consultation(
                self,
                state,
                pending,
                plan=plan,
                direction=str(pending.batch.get("direction") or ""),
                consultation_context=context,
            )
            if reviewed.get("control_action") == "review_failed":
                raise UpstreamExhaustedError(
                    "PI execution review failed after a literature consultation",
                    agent_name="pi",
                    model=str(getattr(self.pi_agent, "model", "pi")),
                    failure_kind="parse_error",
                )
            continue
        if action == "escalate":
            value = _model_question(review)
            if value is None:
                raise UpstreamExhaustedError(
                    "PI execution review produced an invalid escalation question",
                    agent_name="pi", model=str(getattr(self.pi_agent, "model", "pi")),
                    failure_kind="parse_error",
                )
            await question("model", value)
            continue
        if action not in {"request_changes", "close_review"}:
            raise UpstreamExhaustedError(
                "PI execution review has no legal final action",
                agent_name="pi", model=str(getattr(self.pi_agent, "model", "pi")),
                failure_kind="parse_error",
            )
        if action == "request_changes":
            _remaining, budget_issues = _batch_budget_issues(state, pending)
            if budget_issues:
                hard_trigger = (
                    "execution_cycle_budget_exhausted"
                    if any(
                        str(issue.get("limit_kind")) == "cycles"
                        for issue in budget_issues
                    )
                    else "run_budget_exhausted"
                )
                await question(
                    "budget",
                    _budget_escalation_question(
                        review, scope=pending.budget_scope,
                        issues=budget_issues,
                    ),
                    hard_trigger,
                )
                continue
            break
        design = dict(pending.batch.get("design_change") or {})
        trigger = design.get("trigger") or pending.batch.get("cohort_trigger")
        if trigger and "design" not in pending.validated_stages:
            await question("design", _design_escalation_question(design, review), "design_change_observed", {"design_change": design})
            continue
        if "readiness" not in pending.validated_stages:
            checked = await _maybe_review_readiness(
                self, state, pending, review, result=result,
                mandate=pending.mandate_snapshot,
                proposed_continuation=review.get("continuation") or (
                    "stage2_planning" if plan.stage == "stage1" else "continue_workflow"
                ),
                projected_round_status=str(pending.projected_round_status or ""),
                graph_state=graph_state,
                allow_model_retry=pending.validation_actor == "co_pi",
            )
            answer = checked.pop("_received_answer", None)
            if answer is not None:
                current = batch_review_row_for_pending(state)
                await _commit_received_batch_answer(self, state, pending, current)
                continue
            if checked.get("control_action") in {
                "request_changes", "escalate", "consult_literature",
            }:
                # The retry proposal is already durable, including its one-shot
                # marker; the same budget owner handles it after restart.
                continue
            if checked.get("control_action") != "close_review":
                await _check_review_owner(self, state, pending)
                raise RuntimeError("The readiness question did not produce a durable close")
            review = checked
        break

    await _check_review_owner(self, state, pending)
    review = await _review_final_batch_proposal(
        self,
        state,
        pending,
        plan=plan,
        dispatch=dispatch,
        review=review,
        result=result,
        graph_state=graph_state,
    )
    if review.get("_batch_review_finalized"):
        return review["_result"]
    await _check_review_owner(self, state, pending)
    if (
        review.get("independent_review_id")
        and review.get("independent_review_applied")
    ):
        from backend.services.independent_review import (
            validate_review_for_application,
        )

        reviewed = next(
            (
                item for item in (state.independent_reviews or [])
                if str(item.id) == str(review["independent_review_id"])
            ),
            None,
        )
        if reviewed is None:
            raise RuntimeError("The reviewed batch decision record is missing")
        await validate_review_for_application(
            self, state, reviewed, gate=None,
            owner_cursor=_independent_batch_material(state, pending, review),
        )
    transaction = StateTransaction(state)
    try:
        # Condition 1 of the acceptance rule: a co-PI proposal that takes
        # effect without any user/timer question is adopted directly.  The
        # acceptance cursor is part of the same persisted transition.
        if (
            pending.validation_actor == "co_pi"
            and int(pending.rewritten_proposal_revision)
            != int(pending.proposal_revision or 0)
        ):
            pending.accepted_proposal_revision = int(
                pending.proposal_revision or 0
            )
        review["round_status_decision"] = normalize_round_status_decision(
            str(pending.projected_round_status or "completed"),
            requested=review.get("round_status"), reason=review.get("round_status_reason"),
            closing=review["control_action"] == "close_review",
        )
        review["reviewed_plan_version"] = str(plan.id)
        final_action_id = _review_action_id(
            str(pending.review_id), review["control_action"],
        )
        from backend.services.claim_ledger import (
            LedgerWriteResult, apply_review_claims,
        )
        revision = int(pending.proposal_revision or 0)
        if (
            int(pending.accepted_proposal_revision) == revision
            and int(pending.rewritten_proposal_revision) != revision
        ):
            ledger = apply_review_claims(
                state,
                pending,
                review,
                review_action_id=final_action_id,
            )
        else:
            # Never write an overridden proposal's claims.  The rewrite audit
            # record already preserves them for the next review payload.
            ledger = LedgerWriteResult(
                warnings=(
                    ["proposal_rewritten"]
                    if int(pending.rewritten_proposal_revision) == revision
                    else (
                        ["proposal_not_accepted"]
                        if (pending.proposed_claims or pending.claim_relations)
                        else []
                    )
                ),
            )
        review["claim_ids"] = list(ledger.claim_ids)
        review["ledger_warnings"] = list(ledger.warnings)
        pending.review = review
        pending.decision_finalized = True
        if review["control_action"] == "close_review" and "readiness" not in pending.validated_stages:
            pending.validated_stages.append("readiness")
        record = append_batch_review(
            state, pending=pending, review=review, actor=pending.validation_actor,
            control_action=review["control_action"], accepted_design=pending.accepted_design,
            proposed_claims=list(pending.proposed_claims or []),
            claim_ids=list(ledger.claim_ids),
            claim_relations=list(pending.claim_relations or []),
            ledger_warnings=list(ledger.warnings),
        )
        if str(record.id) != final_action_id:
            raise RuntimeError(
                "The final batch review id does not match its canonical claim scope"
            )
        if (
            review.get("independent_review_id")
            and review.get("independent_review_applied")
        ):
            from backend.services.independent_review import (
                mark_review_applied,
            )
            settled_review = next(
                (
                    item for item in (state.independent_reviews or [])
                    if str(item.id) == str(review["independent_review_id"])
                ),
                None,
            )
            if settled_review is not None:
                mark_review_applied(state, settled_review, record.id)
        if review["control_action"] == "request_changes":
            from backend.services.working_memory.rejected import record_rejected_attempt
            record_rejected_attempt(
                state, review=review, batch=pending.batch,
                execution_ids=list(pending.batch.get("execution_receipt_ids") or [
                    str(item.get("execution_id")) for item in pending.batch.get("execution_receipts", [])
                ]),
                review_id=pending.review_id, review_attempt_id=pending.batch_id,
            )
            state.round_loop.phase = "discussing"
        else:
            state.round_loop.phase = "reviewing"
        update_dispatch(state, dispatch.dispatch_id, review_status="reviewed", review_id=pending.review_id, escalation_id=pending.escalation_id)
        if not await persist_review_state(self, state):
            raise RuntimeError("The final batch review could not be force-saved")
    except BaseException as exc:
        transaction.rollback(exc)
        raise
    return {"control_action": review["control_action"], "batch": dict(pending.batch), "review": review, "pending": pending}

async def _run_text_plan_batch_review(
    self: Any,
    analysis_state: Any,
    result: Dict[str, Any],
    planning_stage: str,
    *,
    direction: str = "",
    summary: str = "",
    graph_state: Any = None,
) -> Dict[str, Any]:
    """Run the mandatory review for one batch and persist every action."""
    plan = analysis_state.current_plan
    if plan is None:
        raise RuntimeError("text batch review requires an approved current plan")
    scope = _scope_for(analysis_state, plan)
    from backend.services.lineage_visibility import record_visible_for_state
    dispatch = next(
        (
            record for record in reversed(
                analysis_state.round_loop.additional_execution_dispatches
            )
            if str(record.plan_id or "") == str(plan.id)
            and str(record.budget_scope or "") == scope
            and record_visible_for_state(record, analysis_state)
            and str(record.state or "") in {
                "dispatched", "executing", "completed", "failed", "cancelled",
            }
        ),
        None,
    )
    if dispatch is None:
        raise RuntimeError(
            "The text batch review has no terminal attempted dispatch; "
            "no synthetic review identity was created."
        )
    dispatch_id = str(getattr(dispatch, "dispatch_id", "") or "")
    batch_id = dispatch_id
    loop = analysis_state.round_loop
    pending = loop.pending_execution_review
    question_row = batch_review_row_for_pending(analysis_state)
    unresolved_question = bool(
        question_row is not None
        and question_row.status in {"open", "queued", "answered", "timed_out"}
        and question_row.resolution_phase != "consumed"
    )
    if (
        pending is not None
        and pending.batch_id == batch_id
        and str((pending.review or {}).get("control_action") or "")
        in {"close_review", "request_changes"}
        and pending.review.get("round_status_decision")
        and pending.decision_finalized
        and not unresolved_question
    ):
        return {
            "control_action": str(pending.review.get("control_action") or ""),
            "batch": dict(pending.batch),
            "review": dict(pending.review),
            "pending": pending,
        }
    if (
        pending is not None
        and pending.batch_id == batch_id
        and unresolved_question
    ):
        return await _resume_saved_batch_question(
            self,
            analysis_state,
            pending,
            question_row,
            plan=plan,
            dispatch=dispatch,
            result=result,
            graph_state=graph_state,
        )
    if pending is not None and pending.batch_id == batch_id and pending.proposal_recorded:
        # Pass a consumed receipt so a not-yet-finalized answer saved before
        # the adjudication fields existed is settled here.  A withdrawn or
        # stale row is never handed to the receipt owner.
        settled_row = (
            question_row
            if (
                question_row is not None
                and question_row.status in {"answered", "timed_out"}
                and question_row.resolution_phase == "consumed"
            )
            else None
        )
        return await _resume_saved_batch_question(
            self, analysis_state, pending, settled_row, plan=plan,
            dispatch=dispatch, result=result, graph_state=graph_state,
        )
    preparation_transaction = StateTransaction(analysis_state)
    if pending is None or pending.batch_id != batch_id:
        pending = PendingBatchReview(
            batch_id=batch_id,
            dispatch_id=dispatch_id,
            round_number=int(analysis_state.current_round or 0),
            budget_scope=scope,
            plan_id=str(plan.id),
            plan_version_text=str(getattr(plan, "id", "") or ""),
            batch={},
            review_id=f"review_{uuid.uuid4().hex}",
            mandate_snapshot=_review_mandate_snapshot(analysis_state),
            mandate_captured=True,
            round_wait_seconds=int(
                getattr(
                    analysis_state, "round_wait_seconds",
                    DEFAULT_ROUND_WAIT_SECONDS,
                )
            ),
        )
    else:
        pending.review_id = pending.review_id or f"review_{uuid.uuid4().hex}"
        if not pending.mandate_captured:
            # Historical rows predate the explicit capture marker.  Capture
            # exactly once, then never refresh on later re-entry.
            pending.mandate_snapshot = _review_mandate_snapshot(analysis_state)
            pending.mandate_captured = True
        # Historical rows also predate the captured round wait.  Freeze the
        # then-effective value once so later session edits cannot move the
        # inherited legacy timer of this review's remaining questions.
        _capture_review_round_wait(pending, analysis_state)
    loop.pending_execution_review = pending
    # Every later calculation, dossier field, question row and continuation
    # for this review uses the same captured full mandate.
    mandate = pending.mandate_snapshot.model_copy(deep=True)

    declaration = cohort_declaration_for_plan(analysis_state, plan)
    baseline = (
        accepted_declaration_baseline(
            analysis_state,
            stage=str(getattr(plan, "stage", "") or ""),
            lineage_id=_lineage(analysis_state),
            mandate_version=int(getattr(mandate, "version", 0) or 0),
        )
        if declaration is not None else None
    )
    cohort_trigger = None
    if declaration is not None:
        cohort_trigger = evaluate_plan_cohort_trigger(
            analysis_state,
            plan,
            declaration,
            baseline=baseline,
            mandate=mandate,
        )
    dossier = build_batch_dossier(
        analysis_state,
        {**result, "findings": list(result.get("findings") or [])},
        plan=plan,
        dispatch=dispatch,
        batch_id=batch_id,
        direction=direction,
        summary=summary,
        readiness=dict(pending.batch.get("readiness") or {}),
        design_change=dict(pending.batch.get("design_change") or {}),
        work_done=list((pending.review or {}).get("work_done") or []),
        mandate=mandate,
        review_id=str(pending.review_id or ""),
    )
    if cohort_trigger:
        dossier["cohort_trigger"] = cohort_trigger
    # Design-change facts are host observations included before the model call.
    observations = [
        observation
        for receipt in (analysis_state.code_history or [])
        if str(getattr(receipt, "dispatch_id", "") or "") == dispatch_id
        for observation in (getattr(receipt, "design_observations", None) or [])
    ]
    design = design_observation_trigger(
        analysis_state,
        declaration,
        observations,
        accepted_design=accepted_design_baseline(
            analysis_state,
            stage=str(getattr(plan, "stage", "") or ""),
            lineage_id=_lineage(analysis_state),
            mandate_version=int(getattr(mandate, "version", 0) or 0),
        ),
        mandate=mandate,
        stage=str(getattr(plan, "stage", "") or ""),
        lineage_id=_lineage(analysis_state),
        mandate_version=int(getattr(mandate, "version", 0) or 0),
    )
    dossier["design_change"] = design
    dossier["design_observations"] = [
        observation.model_dump(mode="json")
        for observation in aggregate_design_observations(observations)
    ][:60]
    pending.batch = dossier
    pending.plan_version_text = str(getattr(plan, "id", "") or "")
    pending.runtime_resume_available = bool(
        getattr(dispatch, "runtime_resume_available", True) is not False
        if dispatch is not None else True
    )
    pending.projected_round_status = round_execution_status(
        analysis_state, result.get("status"),
    )
    cache_store(
        analysis_state,
        f"bioinformatics_dispatch:{dispatch_id or batch_id}",
        serialize_review_record({
            **result,
            "findings": list(result.get("findings") or []),
            "figures": list(result.get("figures") or []),
        }),
    )
    await _commit_review_state(self, analysis_state, preparation_transaction,
        "The pending batch review and its cache could not be force-saved; PI review was not called.")

    await _check_review_owner(self, analysis_state, pending)
    from backend.services.literature_ledger import (
        consultation_available,
        consultation_rows,
    )
    review = await self.pi_agent.review_execution_batch(
        analysis_state,
        plan=plan,
        batch={
            **pending.batch,
            "inspection_rounds": pending.inspection_rounds,
            "inspection_ids": pending.inspection_ids,
            "inspection_evidence": pending.inspection_evidence,
            "inspected_figure_ids": pending.inspected_figure_ids,
        },
        additional_cycles_used=additional_cycles_used(
            analysis_state, budget_scope=scope,
        ),
        additional_cycles_remaining=additional_cycles_remaining(
            analysis_state, budget_scope=scope, mandate=mandate,
        ),
        direction=direction,
        projected_round_status=str(pending.projected_round_status or ""),
        literature_available=consultation_available(self, analysis_state),
        consultations_used=len(
            consultation_rows(
                analysis_state, review_attempt_id=str(pending.batch_id),
            )
        ),
    )
    await _check_review_owner(self, analysis_state, pending)
    proposal_transaction = StateTransaction(analysis_state)
    if not review:
        review = {"control_action": "review_failed"}
    review = _stored_review_proposal(analysis_state, pending, review)
    pending.dispatch_id = dispatch_id
    pending.review_id = str(pending.review_id or f"review_{uuid.uuid4().hex}")

    if review.get("control_action") == "review_failed":
        append_batch_review(
            analysis_state,
            pending=pending,
            review=review,
            actor="co_pi",
            control_action="review_failed",
            review_status="technical_failure",
        )
        loop.phase = "reviewing"
        await _commit_review_state(self, analysis_state, proposal_transaction, "The failed review could not be saved")
        raise UpstreamExhaustedError(
            "PI execution batch review returned no usable control action",
            agent_name="pi",
            model=str(getattr(self.pi_agent, "model", "") or "pi"),
            failure_kind="parse_error",
        )

    if pending.inspection_ids or pending.inspected_figure_ids:
        append_batch_review(
            analysis_state,
            pending=pending,
            review=review,
            actor="co_pi",
            control_action="inspect",
            suffix=f"inspect:{pending.inspection_rounds}",
        )

    pending.proposal_recorded = True
    await _commit_review_state(self, analysis_state, proposal_transaction, "The batch proposal could not be saved")
    return await _resume_saved_batch_question(
        self, analysis_state, pending, None, plan=plan, dispatch=dispatch,
        result=result, graph_state=graph_state,
    )


def apply_text_plan_withdrawal(
    state: Any,
    *,
    reason: str,
    continuation: str,
    remaining_limitations: Optional[List[str]] = None,
) -> ReviewContinuation:
    """Close an execution revision without a dispatch or a second charge."""
    plan = _stage_plan(state)
    stage = str(getattr(plan, "stage", "") or "")
    legal = _legal_continuation(stage, continuation)
    if legal is None:
        raise ValueError("withdrawal has no legal continuation for this stage")
    if not str(reason or "").strip():
        raise ValueError("withdrawal requires a reason")
    limitations = (
        [str(item).strip() for item in remaining_limitations if str(item).strip()]
        if remaining_limitations is not None
        else [str(reason).strip()]
    )
    if not limitations:
        raise ValueError("withdrawal requires explicit remaining limitations")
    pending = state.round_loop.pending_execution_review
    if pending is None:
        raise ValueError("withdrawal requires an execution-requested revision")
    review = {
        "control_action": "close_review",
        "continuation": legal,
        "reasoning": str(reason or "")[:6000],
        "requested_change": str(
            (pending.review or {}).get("requested_change") or ""
        )[:4000],
        "issues": str((pending.review or {}).get("issues") or "")[:4000],
        "reviewed_plan_version": str(pending.plan_version_text or pending.plan_id),
        "review_available": False,
        "origin": "pi_withdrawal",
        "escalation_id": pending.escalation_id,
        "remaining_limitations": limitations[:20],
        "withdrawal_reason": str(reason)[:2000],
    }
    append_batch_review(
        state,
        pending=pending,
        review=review,
        actor="co_pi",
        control_action="close_review",
        review_status="completed",
        suffix="withdrawal",
    )
    state.round_loop.pending_execution_review = None
    state.round_loop.phase = "reviewing"
    record = ReviewContinuation(
        action=legal,
        origin="pi_withdrawal",
        reason=str(reason or "")[:6000],
        review_available=False,
        reviewed_plan_version=str(pending.plan_version_text or pending.plan_id),
        review_id=str(pending.review_id or ""),
        dispatch_id=str(pending.dispatch_id or ""),
        round_status_decision=dict(
            (pending.review or {}).get("round_status_decision") or {}
        ),
        remaining_limitations=limitations[:20],
        withdrawal_reason=str(reason)[:2000],
        pi_recommends_stop=False,
        resume_stage=(
            "stage2" if stage == "stage1" and legal == "end_analysis" else None
        ),
    )
    state.round_loop.execution_review_continuation = record
    return record


async def apply_text_continuation(
    self: Any,
    analysis_state: Any,
    result: Dict[str, Any],
    batch_review: Dict[str, Any],
    *,
    graph_state: Any,
    before_commit: Optional[Callable[[dict], None]] = None,
) -> Dict[str, Any]:
    """Persist the final continuation and apply the stage/dispatch boundary.

    ``before_commit`` runs after the decision fields are written and before any
    save in the same transaction (including the Stage 1 checkpoint capture), so
    the attempt outcome can never be left behind by a crash on this path.
    """
    if isinstance(graph_state, dict):
        # A reused graph-state dict must not carry a previous settlement's
        # exhausted marker into this continuation's attempt outcome.
        graph_state.pop("execution_revision_budget_exhausted", None)
    loop = analysis_state.round_loop
    plan = analysis_state.current_plan
    stage = str(getattr(plan, "stage", "") or "")
    review = dict(batch_review.get("review") or {})
    action = str(review.get("control_action") or batch_review.get("control_action") or "")
    pending = loop.pending_execution_review
    if pending is not None:
        await _check_review_owner(self, analysis_state, pending)
    budget_exhausted = False
    if action == "request_changes":
        # Every accepted revision request spends one shared execution-revision
        # credit. The credit is keyed by lineage/round/stage/logical task and is
        # idempotent per attempt identity, so a replayed review cannot spend it
        # twice. Once the credit is gone the same failure must not be re-planned
        # forever: the batch closes with its recorded limitations instead.
        from ...workflow.helpers import consume_execution_revision_attempt

        # Only an unclean execution spends the bounded credit. A review that
        # asks for plan changes after a clean batch is ordinary scientific
        # review, not the same failure being re-planned, and stays unbounded.
        execution_status = str(result.get("status") or "").strip().lower()
        execution_clean = execution_status in {
            "completed", "partial", "success", "succeeded",
            "completed_with_fallback",
        }
        transaction = StateTransaction({"analysis_state": analysis_state, "graph_state": graph_state})
        try:
            spent = None if execution_clean else consume_execution_revision_attempt(
                analysis_state,
                stage or "full",
                attempt_id=str(result.get("execution_attempt_id") or "") or None,
                failure_category="execution_incomplete",
                next_action="request_changes",
            )
            if (
                execution_clean
                or spent.consumed
                or spent.source == "already_consumed"
            ):
                if (
                    pending is not None
                    and pending.revision_mandate_snapshot is None
                ):
                    # The plan-revision judgement is a new gate.  Freeze the
                    # policy that is effective when that gate opens; a later
                    # edit or a restart while revision planning is parked must
                    # not replace it.
                    pending.revision_mandate_snapshot = (
                        analysis_state.research_mandate.model_copy(deep=True)
                    )
                graph_state["plan_revision_needed"] = True
                graph_state["plan_revision_context"] = {
                    "origin": "pi_execution_review",
                    "review_id": str(pending.review_id if pending else ""),
                    "dispatch_id": str(pending.dispatch_id if pending else ""),
                    "issues": str(review.get("issues") or ""),
                    "requested_change": str(review.get("requested_change") or ""),
                    "reasoning": str(review.get("reasoning") or ""),
                    "reviewed_plan_version": str(review.get("reviewed_plan_version") or ""),
                    "batch_status": str((pending.batch if pending else {}).get("status") or ""),
                }
                loop.execution_review_continuation = None
                if pending is not None:
                    # The stored decision is only routable to planning once it
                    # has actually been applied. Recovery uses this marker to
                    # decide whether the batch-review owner must re-apply it.
                    pending.continuation_applied = True
                if before_commit is not None:
                    before_commit(graph_state)
                # The revision policy snapshot/context must be durable before
                # the next planning node can observe or recapture it.
                if not await persist_review_state(self, analysis_state):
                    raise RuntimeError(
                        "The plan-revision continuation could not be force-saved; "
                        "routing was not applied."
                    )
                return graph_state
            # The ceiling is spent: restore the counter this attempt would have
            # charged and settle the review below.
            transaction.rollback()
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        budget_exhausted = True
        review = {
            **review,
            "continuation": "end_analysis",
            "origin": "technical",
            "reasoning": (
                "The bounded execution-revision budget for this "
                "lineage/round/stage/task is spent; the batch closes with its "
                "recorded limitations instead of re-planning the same failure."
            ),
            "review_available": False,
        }
        action = "close_review"
    if action != "close_review":
        graph_state["plan_revision_needed"] = False
        if before_commit is not None:
            transaction = StateTransaction({
                "analysis_state": analysis_state,
                "graph_state": graph_state,
            })
            try:
                before_commit(graph_state)
                if not await persist_review_state(self, analysis_state):
                    raise RuntimeError(
                        "The batch outcome could not be force-saved after its "
                        "continuation; routing was not applied."
                    )
            except BaseException as exc:
                transaction.rollback(exc)
                raise
        return graph_state

    continuation_value = _legal_continuation(
        stage, review.get("continuation"),
    )
    if continuation_value is None:
        # The review owner corrects an illegal close before it can be
        # persisted.  Reaching here means corrupt/stale durable state: fail
        # closed instead of manufacturing an automatic end-of-analysis.
        raise RuntimeError(
            "The stored batch close has no legal continuation for this stage; "
            "a technical intervention is required. No automatic end or "
            "dispatch was applied."
        )
    continuation = ReviewContinuation(
        action=continuation_value,
        origin=str(review.get("origin") or "co_pi"),
        policy_code=review.get("policy_code"),
        reason=str(review.get("reasoning") or "")[:6000],
        review_available=bool(review.get("review_available", True)),
        reviewed_plan_version=str(review.get("reviewed_plan_version") or getattr(plan, "id", "")),
        review_id=str(pending.review_id if pending else ""),
        dispatch_id=str(pending.dispatch_id if pending else ""),
        round_status_decision=dict(review.get("round_status_decision") or {}),
        pi_recommends_stop=(
            continuation_value == "end_analysis"
            and str(review.get("origin") or "co_pi") == "co_pi"
        ),
        resume_stage=(
            "stage2"
            if stage == "stage1" and continuation_value == "end_analysis"
            else None
        ),
    )
    transaction = StateTransaction({"analysis_state": analysis_state, "graph_state": graph_state})
    try:
        if budget_exhausted:
            # These flags belong to the close transaction: a failed close save
            # must roll back the exhausted marker along with the review.
            graph_state["plan_revision_needed"] = False
            graph_state["execution_revision_budget_exhausted"] = True
        loop.execution_review_continuation = continuation
        # Final decision and pending-review clear are one persisted transition.
        loop.pending_execution_review = None
        if before_commit is not None:
            # Before the Stage 1 checkpoint capture, whose internal forced save
            # must already carry the settled attempt.
            before_commit(graph_state)
        if stage == "stage1" and continuation_value == "stage2_planning":
            _stage1_to_stage2(
                self, analysis_state, result, review, graph_state,
            )
            await _capture_stage1_technical_foundation(
                self,
                analysis_state,
                graph_state.pop("_stage1_foundation_plan", None),
                result,
                graph_state,
            )
        elif continuation_value == "continue_workflow" and stage == "stage2":
            graph_state["planning_stage"] = "full"
            graph_state["planning_context"] = None
            graph_state["plan_approved"] = False
            graph_state["plan_revision_needed"] = False
        if not await persist_review_state(self, analysis_state):
            raise RuntimeError(
                "The final continuation could not be force-saved; routing was not applied."
            )
    except BaseException as exc:
        transaction.rollback(exc)
        raise
    if graph_state.get("execution_revision_budget_exhausted"):
        # The close is durable. The notice is outside the transaction and its
        # cancellation must not roll the saved state back.
        try:
            await self._send_message(
                "status",
                "The bounded execution-revision budget for this round is "
                "spent; the batch closes with its recorded limitations "
                "instead of requesting another revision.",
                AgentType.PI,
            )
        except Exception:
            pass
    return graph_state


def _stage1_to_stage2(
    self: Any,
    analysis_state: Any,
    result: Dict[str, Any],
    review: Dict[str, Any],
    graph_state: Dict[str, Any],
) -> None:
    from backend.services.plan_versions import archive_current_plan
    from backend.workflow.agent_nodes.shared import _reset_pi_instructions_for_stage2

    stage1_plan = analysis_state.current_plan
    archive_current_plan(analysis_state)
    analysis_state.current_plan = None
    graph_state["planning_stage"] = "stage2"
    graph_state["plan_approved"] = False
    graph_state["plan_revision_needed"] = False
    graph_state["pi_instructions"] = _reset_pi_instructions_for_stage2(
        graph_state.get("pi_instructions") or {}
    )
    graph_state["planning_context"] = {
        "stage1_summary": str(result.get("summary") or ""),
        "stage1_findings": list(result.get("findings") or []),
        "stage1_figures": list(result.get("figures") or []),
        "stage1_steps_executed": int(result.get("steps_executed", 0) or 0),
        "pi_review_assessment": str(review.get("reasoning") or "")[:4000],
        "pi_selected_continuation": "stage2_planning",
    }
    # The caller awaits the technical capture; this avoids fabricating a
    # checkpoint when the runtime is already gone.
    graph_state["_stage1_foundation_plan"] = stage1_plan


async def _capture_stage1_technical_foundation(
    self: Any,
    analysis_state: Any,
    stage1_plan: Any,
    result: Dict[str, Any],
    graph_state: Dict[str, Any],
) -> None:
    """Capture the neutral Stage 1 technical checkpoint after close."""
    if stage1_plan is None:
        return
    try:
        from backend.workflow.adata_checkpoint_hooks import (
            capture_and_persist_boundary,
        )

        source_context = dict(result.get("resolved_adata_source_context") or {})
        outcome = await capture_and_persist_boundary(
            self,
            analysis_state,
            boundary="stage1_complete",
            event_scope=f"plan:{stage1_plan.id}",
            round_number=int(analysis_state.current_round or 0),
            planning_stage="stage1",
            phase=str(
                getattr(analysis_state.analysis_phase, "value", "")
                or analysis_state.analysis_phase or "exploration"
            ),
            source_plan_id=stage1_plan.id,
            direction=str(
                getattr(analysis_state, "current_round_direction", "") or ""
            ),
            research_label=(
                "Stage 1 technical checkpoint for Stage 2 planning "
                "(PI-selected continuation; no scientific acceptance implied)"
            ),
            summary_at_capture=str(result.get("summary") or "")[:4000],
            outcome_at_capture=str(result.get("status") or "unknown"),
            source_preparation_ids_at_capture=tuple(
                source_context.get("source_preparation_ids") or []
            ),
            active_source_preparation_id=source_context.get(
                "active_source_preparation_id"
            ),
            source_scope_id_at_capture=source_context.get("active_source_scope_id"),
            executor_settlement_scope_id_at_capture=result.get(
                "executor_settlement_scope_id"
            ),
            execution_ids_at_capture=tuple(
                result.get("evidence_execution_ids") or []
            ),
            attempt_execution_ids_at_capture=tuple(
                result.get("settlement_attempt_execution_ids") or []
            ),
            executor_checkpoint_name=result.get("executor_checkpoint_name"),
            executor_checkpoint_names=result.get("executor_checkpoint_names"),
        )
        if getattr(outcome, "available", False):
            from backend.services.plan_scope import (
                capture_accepted_foundation_inventory,
            )

            capture_accepted_foundation_inventory(
                analysis_state,
                stage1_plan,
                outcome.record,
                provenance="pi_continuation",
            )
        else:
            graph_state["adata_checkpoint_notice"] = (
                "Stage 2 planning continues without a separate Stage 1 "
                "technical checkpoint; source records remain available and "
                "were not labelled accepted."
            )
    except Exception as exc:
        from ...utils.llm_client import UpstreamExhaustedError

        graph_state["foundation_inventory_notice"] = (
            "The Stage 1 checkpoint or plan-level foundation inventory could "
            "not be recorded; the pending Stage 2 continuation was not routed. "
            + str(exc)[:500]
        )
        raise UpstreamExhaustedError(
            graph_state["foundation_inventory_notice"],
            agent_name="bioinformatics",
            model=str(getattr(self.bioinformatics_agent, "model", "") or ""),
            failure_kind="technical_checkpoint",
        ) from exc
