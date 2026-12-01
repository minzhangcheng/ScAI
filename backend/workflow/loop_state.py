"""One owner for durable loop-entry and restart precedence."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backend.models.schema_parts.round_loop import (
    LoopPhase,
    PendingBatchReview,
    ReviewContinuation,
    RoundStopRecommendation,
)
from backend.services.execution_cycles import dispatch_records
from backend.services.lineage_visibility import record_visible_for_state


@dataclass(frozen=True)
class LoopEntry:
    phase: LoopPhase
    preserve_round: bool
    user_summary_requested: bool
    summary_requested: bool
    execution_review_continuation: Optional[ReviewContinuation]
    continuation_action: str
    continuation_consumed: bool
    round_stop_recommendation: Optional[RoundStopRecommendation]
    pending_continuation_resume: bool
    pending_request_changes: bool
    pending_review_retry: bool
    pending_revision_matches: bool
    active_dispatch_seen: bool
    active_dispatch_resume: bool
    runtime_unavailable_reasons: List[str] = field(default_factory=list)
    preserved_or_consumed_round_state: bool = False
    current_round_dispatches: List[Any] = field(default_factory=list)
    pending_execution_review: Optional[PendingBatchReview] = None
    pending_revision: Any = None
    pending_review: Optional[Dict[str, Any]] = None


def _current_round(analysis_state: Any) -> int:
    return int(getattr(analysis_state, "current_round", 0) or 0)


def _lineage(analysis_state: Any) -> str:
    return str(getattr(analysis_state, "restore_branch_id", None) or "main")


def _derived_kind(analysis_state: Any, scope: str) -> str:
    records = dispatch_records(analysis_state, budget_scope=scope)
    return "additional" if records else "initial"


def _round_result_for_stop(analysis_state: Any, stop: RoundStopRecommendation) -> bool:
    for result in getattr(analysis_state, "round_results", None) or []:
        if int(getattr(result, "round_number", -1) or -1) != int(stop.round_number):
            continue
        if str(getattr(result, "lineage_id", None) or "main") != str(stop.lineage_id or "main"):
            continue
        if isinstance(getattr(result, "pi_stop_recommendation", None), dict):
            return True
    return False


def resolve_loop_entry(
    analysis_state: Any,
    workflow_state: Any = None,
    *,
    preserve_round_on_initialize: bool = False,
) -> LoopEntry:
    """Resolve durable entry facts; stale graph booleans never override them."""
    del workflow_state
    loop = analysis_state.round_loop
    user_summary_requested = bool(loop.user_summary_requested)
    summary_requested = bool(loop.summary_requested)
    continuation = loop.execution_review_continuation
    continuation_action = str(continuation.action if continuation else "")
    pending_continuation_resume = bool(
        continuation
        and not continuation.consumed
        and continuation_action in {
            "continue_workflow", "stage2_planning", "end_analysis",
        }
        and not summary_requested
    )
    pending_execution_review = loop.pending_execution_review
    pending_review = (
        dict(pending_execution_review.review)
        if pending_execution_review is not None
        and isinstance(pending_execution_review.review, dict)
        else None
    )
    stored_action = str((pending_review or {}).get("control_action") or "")
    pending_revision = loop.pending_text_revision_dispatch
    current_plan = getattr(analysis_state, "current_plan", None)
    current_plan_id = str(getattr(current_plan, "id", "") or "")
    current_plan_approved = (
        current_plan is not None
        and str(getattr(current_plan, "status", "") or "") == "approved"
    )
    pending_revision_matches = bool(
        pending_revision is not None
        and not pending_continuation_resume
        and current_plan_approved
        and str(pending_revision.plan_id or "") == current_plan_id
        and str(pending_revision.kind or "")
        == _derived_kind(analysis_state, str(pending_revision.budget_scope or ""))
        and pending_revision.runtime_resume_available is not False
        and not summary_requested
    )
    # A 0.68.1 archive predates ``continuation_applied``. Treat a stored
    # request_changes as applied if any durable artifact from applying it is
    # present:
    #   1. the explicit 0.68.2 marker;
    #   2. the revision mandate snapshot written in the same save as the
    #      applied continuation (and only then by the revision gate);
    #   3. a revision draft already installed as current_plan for this review.
    pending_plan_id = str(
        getattr(pending_execution_review, "plan_id", "") or ""
    )
    request_changes_applied = bool(
        pending_execution_review is not None
        and (
            bool(
                getattr(
                    pending_execution_review,
                    "continuation_applied",
                    False,
                )
            )
            or getattr(
                pending_execution_review,
                "revision_mandate_snapshot",
                None,
            ) is not None
            or (
                bool(pending_plan_id)
                and current_plan is not None
                and current_plan_id != pending_plan_id
                and str(
                    getattr(current_plan, "revision_of", "") or ""
                ) == pending_plan_id
            )
        )
    )
    pending_request_changes = bool(
        pending_execution_review is not None
        and stored_action == "request_changes"
        and request_changes_applied
        and not pending_continuation_resume
        and not summary_requested
        and not pending_revision_matches
    )
    # A request_changes review that was saved but never applied has no durable
    # planning hand-off yet. The batch-review owner must re-apply the stored
    # decision (idempotently charged per attempt), so it routes back to
    # bioinformatics rather than skipping the revision.
    review_retry_action = stored_action in {"", "review_failed", "close_review"} or (
        stored_action == "request_changes"
        and not request_changes_applied
    )
    pending_review_retry = bool(
        pending_execution_review is not None
        and review_retry_action
        and not pending_continuation_resume
        and str(pending_execution_review.plan_id or "") == current_plan_id
        and not summary_requested
        and not pending_revision_matches
    )
    round_stop = loop.round_stop_recommendation
    round_stop_resume = bool(
        round_stop is not None
        and not round_stop.consumed
        and not summary_requested
        and _round_result_for_stop(analysis_state, round_stop)
    )

    current_dispatches = [
        record
        for record in (
            getattr(loop, "additional_execution_dispatches", None) or []
        )
        if int(record.round_number or 0) == _current_round(analysis_state)
        and record_visible_for_state(record, analysis_state)
    ]
    active_dispatch_seen = any(
        str(record.state or "") in {"dispatched", "executing"}
        for record in current_dispatches
    )
    active_dispatch_resume = any(
        str(record.state or "") in {"dispatched", "executing"}
        and record.runtime_resume_available is not False
        for record in current_dispatches
    )

    runtime_unavailable_reasons: List[str] = []
    if (
        pending_execution_review is not None
        and pending_execution_review.runtime_resume_available is False
    ):
        runtime_unavailable_reasons.append("pending PI execution review")
    if (
        pending_revision is not None
        and pending_revision.runtime_resume_available is False
    ):
        runtime_unavailable_reasons.append("approved revision")
    if any(
        str(record.state or "") in {"dispatched", "executing"}
        and record.runtime_resume_available is False
        for record in current_dispatches
    ):
        runtime_unavailable_reasons.append("active execution dispatch")

    preserve_round = bool(
        preserve_round_on_initialize
        or summary_requested
        or round_stop_resume
        or pending_continuation_resume
        or pending_revision_matches
        or pending_request_changes
        or pending_review_retry
        or active_dispatch_resume
        or runtime_unavailable_reasons
    )
    preserved_or_consumed_round_state = bool(
        preserve_round
        or (continuation is not None and continuation.consumed)
        or active_dispatch_seen
    )

    if summary_requested or round_stop_resume:
        phase: LoopPhase = "stopped"
    elif pending_request_changes:
        phase = "discussing"
    elif pending_review_retry:
        # Includes a reconciled attempted batch whose runtime is gone: the
        # stored batch (or its honest uncertain disclosure) still needs review.
        phase = "reviewing"
    elif pending_revision_matches or active_dispatch_resume:
        phase = "executing"
    elif runtime_unavailable_reasons:
        phase = "closed"
    else:
        phase = "stopped"

    return LoopEntry(
        phase=phase,
        preserve_round=preserve_round,
        user_summary_requested=user_summary_requested,
        summary_requested=summary_requested,
        execution_review_continuation=continuation,
        continuation_action=continuation_action,
        continuation_consumed=bool(continuation.consumed if continuation else False),
        round_stop_recommendation=round_stop if round_stop_resume else None,
        pending_continuation_resume=pending_continuation_resume,
        pending_request_changes=pending_request_changes,
        pending_review_retry=pending_review_retry,
        pending_revision_matches=pending_revision_matches,
        active_dispatch_seen=active_dispatch_seen,
        active_dispatch_resume=active_dispatch_resume,
        runtime_unavailable_reasons=runtime_unavailable_reasons,
        preserved_or_consumed_round_state=preserved_or_consumed_round_state,
        current_round_dispatches=current_dispatches,
        pending_execution_review=pending_execution_review,
        pending_revision=pending_revision,
        pending_review=pending_review,
    )


def loop_entry_target(entry: LoopEntry) -> Optional[str]:
    """The exact real graph owner for a preserved loop entry.

    ``None`` means ordinary round initialization is correct.  This is kept in
    one pure place so initialize and the graph router cannot disagree about the
    precedence table in §6.2.
    """
    if entry.summary_requested:
        return "generate_final_report"
    if entry.round_stop_recommendation is not None:
        return "wait_for_user_input"
    if entry.pending_continuation_resume:
        action = str(entry.continuation_action or "")
        if action == "stage2_planning":
            return "planning_dialogue"
        # continue_workflow and end_analysis both need the ordinary
        # literature → synthesis path; end_analysis parks at the round gate
        # after synthesis writes its durable recommendation.
        return "literature_research"
    if entry.pending_request_changes:
        return "planning_dialogue"
    if entry.pending_revision_matches or entry.pending_review_retry:
        return "bioinformatics_analysis"
    if entry.active_dispatch_resume:
        return "bioinformatics_analysis"
    if entry.runtime_unavailable_reasons:
        # The dispatch/review owner must produce the honest disclosure or
        # technical refusal; the graph does not silently start a new round.
        return "bioinformatics_analysis"
    return None
