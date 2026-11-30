"""One reader for new batch reviews and historical execution-review records."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional


def _iso(value: Any) -> str:
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return str(value or "")


def _batch_record_dict(record: Any) -> Dict[str, Any]:
    if hasattr(record, "model_dump"):
        payload = record.model_dump(mode="python")
        payload["id"] = str(record.id)
        payload["_source"] = "batch_reviews"
        return payload
    if isinstance(record, dict):
        return {**record, "_source": record.get("_source") or "batch_reviews"}
    return {}


def _historical_record_dict(record: Any) -> Dict[str, Any]:
    if not isinstance(record, dict):
        return {}
    payload = dict(record)
    payload["_source"] = "post_execution_reviews"
    return payload


def _canonical_key(record: Dict[str, Any]) -> str:
    for key in ("id", "review_id"):
        value = str(record.get(key) or "")
        if value:
            return value
    attempt = str(record.get("review_attempt_id") or "")
    action = str(record.get("control_action") or "")
    created = _iso(record.get("created_at"))
    if attempt:
        return f"{attempt}:{action}:{created}"
    return "|".join((str(record.get("dispatch_id") or ""),
                     str(record.get("round_number") or ""),
                     action,
                     created))


def _sort_key(record: Dict[str, Any]) -> tuple:
    created = _iso(
        record.get("created_at")
        or record.get("timestamp")
        or record.get("reviewed_at")
    )
    return (
        created,
        str(record.get("dispatch_id") or ""),
        _canonical_key(record),
    )


def _source_key(record: Dict[str, Any]) -> str:
    """Canonical action identity including its exact source dispatch/round."""
    return "|".join((
        _canonical_key(record),
        str(record.get("dispatch_id") or ""),
        str(record.get("round_number") or ""),
    ))


def iter_review_history(
    state: Any,
    *,
    lineage_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return the complete oldest-first canonical review history in scope.

    Bounds belong to presentation projections or report-specific selected
    views, never to this durable reader: lineage/round selection must happen
    before any display limit, and a material review outside a recent window
    still invalidates a report draft.  Visibility uses the exact inherited
    round/dispatch binding owner; canonical dedupe happens after it and keeps
    source dispatch/round identity instead of collapsing on a global id.
    """
    from backend.services.lineage_visibility import (
        current_lineage_id, record_visible_for_state,
    )

    target = str(lineage_id or "")
    current = current_lineage_id(state)
    include_all_visible = not target or target == current
    records: List[Dict[str, Any]] = []
    for record in getattr(state, "batch_reviews", None) or []:
        converted = _batch_record_dict(record)
        if not converted:
            continue
        if str(converted.get("origin") or "") == "proposal_rewrite":
            # An audit-only preservation of a replaced proposal is not a
            # review action: it is never an approval, retry or closure.
            continue
        if include_all_visible:
            if not record_visible_for_state(record, state):
                continue
        elif str(converted.get("lineage_id") or "main") != target:
            continue
        records.append(converted)
    for record in getattr(state, "post_execution_reviews", None) or []:
        converted = _historical_record_dict(record)
        if not converted:
            continue
        if include_all_visible:
            if not record_visible_for_state(record, state):
                continue
        elif str(converted.get("lineage_id") or "main") != target:
            continue
        records.append(converted)
    records.sort(key=_sort_key)
    seen: set[str] = set()
    result: List[Dict[str, Any]] = []
    for record in records:
        key = _source_key(record)
        if key in seen:
            continue
        seen.add(key)
        result.append(record)
    return result


def review_attempt_key(record: Dict[str, Any]) -> str:
    return str(
        record.get("review_attempt_id")
        or record.get("id")
        or record.get("review_id")
        or ""
    )


def unified_review_is_superseded(
    records: Iterable[Any],
    review: Dict[str, Any],
) -> bool:
    """Whether a request_changes action was followed by a later action."""
    if not isinstance(review, dict):
        return False
    if str(review.get("control_action") or "") != "request_changes":
        return False
    records = list(records or [])
    key = _canonical_key(review)
    try:
        index = next(
            i for i, candidate in enumerate(records)
            if isinstance(candidate, dict) and (
                candidate is review or _canonical_key(candidate) == key
            )
        )
    except StopIteration:
        return False
    round_number = str(review.get("round_number") or "")
    lineage = str(review.get("lineage_id") or "main")
    for candidate in records[index + 1:]:
        if not isinstance(candidate, dict):
            continue
        if str(candidate.get("round_number") or "") != round_number:
            continue
        if str(candidate.get("lineage_id") or "main") != lineage:
            continue
        if str(candidate.get("control_action") or "") in {
            "close_review", "request_changes", "review_failed",
        }:
            return True
    return False


def bounded_review_projection(
    state: Any,
    *,
    lineage_id: Optional[str] = None,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    records = iter_review_history(state, lineage_id=lineage_id)
    projected = []
    for record in records[-limit:]:
        projected.append({
            "id": _canonical_key(record),
            "review_attempt_id": review_attempt_key(record),
            "dispatch_id": str(record.get("dispatch_id") or ""),
            "round_number": int(record.get("round_number") or 0),
            "plan_id": str(record.get("plan_id") or ""),
            "plan_version": str(record.get("plan_version") or ""),
            "actor": str(
                record.get("actor")
                or ("co_pi" if record.get("_source") == "batch_reviews" else "co_pi")
            ),
            "control_action": str(record.get("control_action") or ""),
            "continuation": record.get("continuation"),
            "reasoning": str(
                record.get("reasoning")
                or record.get("review_reason")
                or (record.get("assessment") or {}).get("summary")
                or ""
            )[:1200],
            "requested_changes": str(
                record.get("requested_changes")
                or record.get("requested_change")
                or ""
            )[:1200],
            "round_status": record.get("round_status"),
            "review_status": str(record.get("review_status") or ""),
            "review_available": bool(record.get("review_available", True)),
            "lineage_id": str(record.get("lineage_id") or "main"),
            "created_at": _iso(record.get("created_at")),
            "superseded": unified_review_is_superseded(records, record),
        })
    return projected


def reports_visible_action(record: Dict[str, Any]) -> str:
    """Map one review action to the report disclosure bucket."""
    action = str(record.get("control_action") or "")
    status = str(record.get("review_status") or "")
    origin = str(record.get("origin") or "")
    if status in {"failed", "technical_failure"} or action == "review_failed":
        if origin == "user":
            return "unavailable_user_stop"
        if origin == "runtime_unavailable":
            return "unavailable_runtime"
        if origin == "dispatch_persistence_failed":
            return "unavailable_dispatch_persistence"
        return "technical_failure"
    if action == "close_review":
        return "pi_closed"
    if action == "request_changes":
        return "request"
    if action == "inspect":
        return "inspect"
    if action == "escalate":
        return "escalate"
    return action
