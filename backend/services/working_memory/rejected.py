"""Durable rejected-attempt journal writer for batch review requests."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List

MAX_REJECTED_ATTEMPTS = 80
MAX_TEXT = 2_000


def record_rejected_attempt(
    state: Any,
    *,
    review: Dict[str, Any],
    batch: Dict[str, Any],
    execution_ids: Iterable[Any],
    review_id: str = "",
    review_attempt_id: str = "",
) -> None:
    """Record one request_changes outcome without deleting kernel lineage."""
    journal = getattr(state, "analysis_journal", None)
    if journal is None:
        return
    review_id = str(
        review_id
        or review.get("review_id")
        or review.get("id")
        or review.get("review_attempt_id")
        or ""
    )
    if not review_id:
        review_id = "review:" + str(review.get("dispatch_id") or "") + ":" + str(
            review.get("requested_change") or ""
        )[:80]
    for existing in journal.rejected_attempts:
        if str(existing.get("review_id") or "") == review_id:
            return
    entry = {
        "review_id": review_id,
        "review_attempt_id": str(
            review_attempt_id or batch.get("batch_id") or ""
        ),
        "dispatch_id": str(review.get("dispatch_id") or batch.get("dispatch_id") or ""),
        "round_number": int(review.get("round_number") or batch.get("round_number") or 0),
        "plan_id": str(review.get("plan_id") or batch.get("plan_id") or ""),
        "requested_change": str(review.get("requested_change") or "")[:MAX_TEXT],
        "reasoning": str(review.get("reasoning") or "")[:MAX_TEXT],
        "execution_ids": list(dict.fromkeys(
            str(value) for value in execution_ids if str(value)
        ))[:40],
    }
    journal.rejected_attempts.append(entry)
    if len(journal.rejected_attempts) > MAX_REJECTED_ATTEMPTS:
        journal.rejected_attempts = journal.rejected_attempts[-MAX_REJECTED_ATTEMPTS:]
