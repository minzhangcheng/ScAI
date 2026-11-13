"""Loop recovery helpers shared by import, snapshot and restart."""
from __future__ import annotations

from typing import Any, Dict, Optional


class LoopSealError(ValueError):
    """Imported loop state cannot be ratified without inventing identity."""


def seal_imported_loop_state(state: Any) -> None:
    """Validate durable loop identity before an import is committed."""
    loop = getattr(state, "round_loop", None)
    if loop is None:
        raise LoopSealError("imported state has no loop owner")
    dispatch_ids = set()
    for record in getattr(loop, "additional_execution_dispatches", None) or []:
        dispatch_id = str(getattr(record, "dispatch_id", "") or "")
        if not dispatch_id:
            raise LoopSealError("an imported dispatch record has no identity")
        if dispatch_id in dispatch_ids:
            raise LoopSealError(f"duplicate imported dispatch id: {dispatch_id}")
        dispatch_ids.add(dispatch_id)
        if str(getattr(record, "state", "")) not in {
            "dispatched", "executing", "parked", "completed", "failed",
            "cancelled",
        }:
            raise LoopSealError(
                f"dispatch {dispatch_id} has an unsupported state"
            )
    review_ids = set()
    for review in getattr(state, "batch_reviews", None) or []:
        review_id = str(getattr(review, "id", "") or "")
        if not review_id:
            raise LoopSealError("an imported batch review has no action identity")
        if review_id in review_ids:
            raise LoopSealError(f"duplicate imported review action id: {review_id}")
        review_ids.add(review_id)
    pending = getattr(loop, "pending_execution_review", None)
    if pending is not None:
        dispatch_id = str(getattr(pending, "dispatch_id", "") or "")
        if dispatch_id and dispatch_ids and dispatch_id not in dispatch_ids:
            raise LoopSealError(
                "the imported pending review names a dispatch absent from history"
            )


def build_continuation_batch_result(
    state: Any,
    round_number: int,
) -> Optional[Dict[str, Any]]:
    """Hydrate the exact batch payload from per-dispatch cache first."""
    from backend.workflow.helpers import cache_hit

    pending = getattr(state.round_loop, "pending_execution_review", None)
    candidates = []
    if pending is not None:
        candidates.append(str(pending.dispatch_id or ""))
    for record in reversed(
        getattr(state.round_loop, "additional_execution_dispatches", None) or []
    ):
        if int(record.round_number or 0) != int(round_number):
            continue
        candidates.append(str(record.dispatch_id or ""))
    for dispatch_id in dict.fromkeys(candidates):
        if not dispatch_id:
            continue
        cached = cache_hit(
            state, f"bioinformatics_dispatch:{dispatch_id}",
        )
        if isinstance(cached, dict):
            return dict(cached)
    if pending is not None and isinstance(pending.batch, dict):
        batch = dict(pending.batch)
        return {
            "status": str(batch.get("status") or "unknown"),
            "findings": list(batch.get("findings") or []),
            "finding_records": list(batch.get("finding_records") or []),
            "figures": list(batch.get("figures") or []),
            "summary": str(batch.get("summary") or ""),
        }
    return None


def mark_loop_runtime_unavailable(state: Any) -> bool:
    """Honest results-only state: no active dispatch may be replayed."""
    changed = False
    loop = state.round_loop
    for record in loop.additional_execution_dispatches:
        if str(record.state or "") == "parked":
            record.state = "failed"
            record.result_status = "outcome_uncertain"
            record.outcome_uncertain = True
            record.finished_at = record.finished_at or __import__(
                "datetime"
            ).datetime.now(__import__("datetime").timezone.utc).isoformat()
            record.continuation_note = (
                "Imported results-only with an unfinished mid-batch park; the "
                "checkpoint/runtime cannot be replayed."
            )
            changed = True
        if (
            str(record.state or "") in {"dispatched", "executing"}
            and record.runtime_resume_available is not False
        ):
            record.runtime_resume_available = False
            record.continuation_note = (
                "Imported without its original runtime; receipts remain "
                "reviewable but the dispatch cannot be replayed."
            )
            changed = True
        if record.run_scope_id is not None:
            record.run_scope_id = None
            changed = True
    for park in getattr(loop, "mid_batch_parks", None) or []:
        if park.status in {"pending", "answering", "answered"}:
            park.status = "uncertain"
            changed = True
    if getattr(loop, "pending_mid_batch_park_id", None):
        loop.pending_mid_batch_park_id = None
        changed = True
    from backend.services.run_budget import reconcile_usage_on_load

    before_usage = None
    usage = getattr(state, "budget_usage", None)
    if usage is not None:
        before_usage = (
            float(usage.accumulated_active_seconds or 0.0),
            dict(usage.parked_reasons or {}),
        )
    reconcile_usage_on_load(state, has_open_user_wait=True)
    if usage is not None and before_usage != (
        float(usage.accumulated_active_seconds or 0.0),
        dict(usage.parked_reasons or {}),
    ):
        changed = True
    if (
        loop.pending_execution_review is not None
        and loop.pending_execution_review.runtime_resume_available is not False
    ):
        loop.pending_execution_review.runtime_resume_available = False
        changed = True
    if (
        loop.pending_text_revision_dispatch is not None
        and loop.pending_text_revision_dispatch.runtime_resume_available is not False
    ):
        loop.pending_text_revision_dispatch.runtime_resume_available = False
        changed = True
    for plan in [getattr(state, "current_plan", None), *(state.plan_versions or [])]:
        if plan is None:
            continue
        if plan.bioinformatics_run_scope_id or plan.bioinformatics_settlement_scope_id:
            plan.bioinformatics_run_scope_id = None
            plan.bioinformatics_settlement_scope_id = None
            changed = True
    return changed


def hydrate_continuation_channels(state: Any, workflow_state: Dict[str, Any]) -> None:
    """Repopulate the graph channels a durable loop owner will read.

    Only missing channels are filled; a live process's newer in-memory result
    is never overwritten by a retained checkpoint.
    """
    from backend.workflow.loop_state import resolve_loop_entry

    entry = resolve_loop_entry(state, workflow_state)
    plan = getattr(state, "current_plan", None)
    plan_stage = str(getattr(plan, "stage", "") or "full")
    plan_approved = bool(
        plan is not None
        and str(getattr(plan, "status", "") or "") == "approved"
    )
    workflow_state.setdefault("planning_stage", plan_stage)
    workflow_state.setdefault("plan_approved", plan_approved)
    workflow_state.setdefault("plan_revision_needed", False)
    workflow_state.setdefault("plan_revision_resume", False)

    result = build_continuation_batch_result(
        state, int(getattr(state, "current_round", 0) or 0),
    )
    if result is not None and not workflow_state.get("bioinformatics_result"):
        workflow_state["bioinformatics_result"] = result

    pending = entry.pending_execution_review
    if entry.pending_request_changes and pending is not None:
        review = dict(pending.review or {})
        workflow_state["plan_approved"] = False
        workflow_state["plan_revision_needed"] = True
        workflow_state["plan_revision_resume"] = False
        workflow_state["plan_revision_context"] = {
            "origin": "pi_execution_review",
            "review_id": str(pending.review_id or ""),
            "dispatch_id": str(pending.dispatch_id or ""),
            "issues": str(review.get("issues") or ""),
            "requested_change": str(review.get("requested_change") or ""),
            "reasoning": str(review.get("reasoning") or ""),
            "reviewed_plan_version": str(
                review.get("reviewed_plan_version")
                or pending.plan_version_text
                or pending.plan_id
            ),
            "batch_status": str((pending.batch or {}).get("status") or ""),
        }
        workflow_state["planning_stage"] = plan_stage

    continuation = entry.execution_review_continuation
    if entry.pending_continuation_resume and continuation is not None:
        workflow_state["plan_approved"] = False
        workflow_state["plan_revision_needed"] = False
        if continuation.action == "stage2_planning":
            workflow_state["planning_stage"] = "stage2"
            if not isinstance(workflow_state.get("planning_context"), dict) or not workflow_state.get("planning_context"):
                batch = (
                    pending.batch if pending is not None else (result or {})
                ) or {}
                workflow_state["planning_context"] = {
                    "stage1_summary": str(
                        batch.get("summary")
                        or (continuation.reason or "")
                    )[:4000],
                    "stage1_findings": list(batch.get("findings") or []),
                    "stage1_figures": list(batch.get("figures") or []),
                    "stage1_steps_executed": int(
                        batch.get("steps_executed", 0) or 0
                    ),
                    "pi_review_assessment": str(continuation.reason or "")[:4000],
                    "pi_selected_continuation": "stage2_planning",
                }
        else:
            workflow_state["planning_stage"] = plan_stage
    elif entry.pending_request_changes:
        workflow_state["planning_stage"] = plan_stage
    elif plan is not None:
        workflow_state["planning_stage"] = plan_stage

    stop = entry.round_stop_recommendation
    if stop is not None and not workflow_state.get("round_result"):
        lineage = str(getattr(stop, "lineage_id", None) or "main")
        matching = next(
            (
                result for result in reversed(
                    getattr(state, "round_results", None) or []
                )
                if int(getattr(result, "round_number", -1) or -1)
                == int(stop.round_number or 0)
                and str(getattr(result, "lineage_id", None) or "main")
                == lineage
            ),
            None,
        )
        if matching is not None:
            workflow_state["round_result"] = matching
            if not workflow_state.get("bioinformatics_result"):
                workflow_state["bioinformatics_result"] = {
                    "status": str(
                        getattr(matching, "round_status", "") or "partial"
                    ),
                    "findings": list(
                        getattr(matching, "bioinformatics_findings", None) or []
                    ),
                    "finding_records": list(
                        getattr(
                            matching, "bioinformatics_finding_records", None,
                        ) or []
                    ),
                    "summary": str(getattr(matching, "pi_summary", "") or ""),
                }
    if state.current_plan is None and not entry.pending_continuation_resume:
        workflow_state["plan_approved"] = False
