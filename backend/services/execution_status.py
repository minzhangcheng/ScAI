"""Host projection of batch/round execution status and PI status normalization."""
from __future__ import annotations

from typing import Any, Dict, Optional


def round_execution_status(analysis_state: Any, latest_status: Any = None) -> str:
    """Project one technical status from the current Round's durable batches."""
    successful = {"completed", "partial", "success", "succeeded"}
    failed = {
        "failed", "error", "timeout", "max_steps_reached", "forced_stop",
        "adata_source_error",
    }
    partial = {"partial", "completed_with_fallback", "paused_for_revision"}
    round_number = int(getattr(analysis_state, "current_round", 0) or 0)

    cell_statuses = [
        str(getattr(execution, "execution_status", "") or "").strip().lower()
        for execution in (getattr(analysis_state, "code_history", None) or [])
        if int(getattr(execution, "round_number", -1) or -1) == round_number
    ]

    from backend.services.execution_cycles import dispatch_records

    records = dispatch_records(analysis_state, round_number=round_number)
    if not records:
        statuses = list(cell_statuses)
        latest = str(latest_status or "").strip().lower()
        if latest and (not statuses or latest not in statuses):
            statuses.append(latest)
        if statuses and all(status not in successful for status in statuses):
            return "failed"
        return "completed"

    batch_statuses: list[Optional[str]] = []
    pending_indexes: list[int] = []
    for record in records:
        status = str(record.result_status or "").strip().lower()
        if not status:
            pending_indexes.append(len(batch_statuses))
            batch_statuses.append(None)
        else:
            batch_statuses.append(status)
    latest = str(latest_status or "").strip().lower()
    if latest:
        if pending_indexes:
            batch_statuses[pending_indexes[-1]] = latest
        else:
            batch_statuses.append(latest)

    known = [status for status in batch_statuses if status]
    if not known:
        statuses = list(cell_statuses)
        if latest:
            statuses.append(latest)
        if statuses and all(status not in successful for status in statuses):
            return "failed"
        return "completed"
    latest_batch = known[-1]
    if latest_batch in failed:
        earlier = known[:-1]
        return (
            "partial"
            if any(status in successful or status in partial for status in earlier)
            else "failed"
        )
    if latest_batch in partial:
        return "partial"
    return "completed"


def normalize_round_status_decision(
    projected: Any,
    *,
    requested: Any = None,
    reason: Any = "",
    closing: bool = False,
) -> Dict[str, Any]:
    """Apply a PI status only when the host projection is partial."""
    projected = str(projected or "completed").strip().lower()
    if projected not in {"completed", "partial", "failed"}:
        projected = "completed"
    requested = str(requested or "").strip().lower()
    if projected != "partial":
        return {
            "projected": projected,
            "decided": projected,
            "reason": (
                "The host projection was not partial, so no PI Round-status "
                "decision was requested."
            ),
            "source": "host_default",
        }
    if closing and requested in {"completed", "partial", "failed"}:
        return {
            "projected": "partial",
            "decided": requested,
            "reason": str(
                reason or "PI supplied a Round-status decision while closing the Round."
            )[:2000],
            "source": "pi",
        }
    return {
        "projected": "partial",
        "decided": "partial",
        "reason": (
            "No PI Round-status decision was recorded; the host partial "
            "projection is retained."
        ),
        "source": "host_default",
    }


def next_round_status_value(latest_batch_status: Any) -> str:
    """Small reporting helper used by summary/disclosure readers."""
    value = str(latest_batch_status or "").strip().lower()
    if value in {"failed", "error", "timeout", "adata_source_error"}:
        return "failed"
    if value in {"partial", "completed_with_fallback", "paused_for_revision"}:
        return "partial"
    return "completed"
