"""Durable Phase 4 run-budget clock and direction-round accounting.

Cycles remain owned by ``execution_cycles.py``.  This module adds only the
existing ``RunBudget`` direction-round and wall-clock limits.  The clock stores
active intervals, never parked intervals, so nested waits cannot subtract time
twice.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from backend.models.schema_parts.round_loop import DirectionRoundAdmission

KIND_CYCLES = "cycles"
KIND_DIRECTION_ROUNDS = "direction_rounds"
KIND_WALL_CLOCK = "wall_clock"
TERMINAL_DISPATCH_STATES = {"completed", "failed", "cancelled"}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: Optional[datetime]) -> Optional[datetime]:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _budget(mandate: Any) -> Any:
    return getattr(mandate, "budget", None)


def budget_policy_digest(
    mandate: Any, limit_kind: Optional[str] = None,
) -> str:
    """Identity of the limit policy that a grant belongs to.

    Direction-round and wall-clock grants are independent policy decisions:
    changing the other limit (or an unrelated budget field) must not erase a
    grant.  The baseline for the selected kind is part of the identity, so a
    changed base limit does not inherit an extension granted against the old
    baseline.
    """
    budget = _budget(mandate)
    if limit_kind == KIND_DIRECTION_ROUNDS:
        payload = {
            "limit_kind": KIND_DIRECTION_ROUNDS,
            "max_direction_rounds": (
                getattr(budget, "max_direction_rounds", None)
                if budget is not None else None
            ),
        }
    elif limit_kind == KIND_WALL_CLOCK:
        payload = {
            "limit_kind": KIND_WALL_CLOCK,
            "max_wall_clock_minutes": (
                getattr(budget, "max_wall_clock_minutes", None)
                if budget is not None else None
            ),
        }
    else:
        payload = budget.model_dump(mode="json") if budget is not None else None
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:24]


def wall_clock_seconds(state: Any, now: Optional[datetime] = None) -> float:
    usage = getattr(state, "budget_usage", None)
    if usage is None:
        return 0.0
    now = _aware(now) or utcnow()
    total = max(0.0, float(usage.accumulated_active_seconds or 0.0))
    active_since = _aware(usage.active_since)
    if active_since is not None and not usage.parked_reasons:
        total += max(0.0, (now - active_since).total_seconds())
    return total


def _append_warning(usage: Any, note: str) -> None:
    warnings = list(getattr(usage, "clock_warnings", None) or [])
    if note not in warnings:
        warnings.append(note[:500])
    usage.clock_warnings = warnings[-20:]


def _close_active_interval(usage: Any, now: datetime) -> None:
    active_since = _aware(usage.active_since)
    if active_since is None:
        return
    elapsed = (now - active_since).total_seconds()
    if elapsed < 0:
        _append_warning(
            usage, "Non-monotonic wall clock interval was clamped to zero."
        )
        elapsed = 0.0
    usage.accumulated_active_seconds = (
        float(usage.accumulated_active_seconds or 0.0) + elapsed
    )
    usage.active_since = None


def heartbeat(state: Any, now: Optional[datetime] = None) -> None:
    usage = getattr(state, "budget_usage", None)
    if usage is None:
        return
    usage.last_heartbeat_at = _aware(now) or utcnow()
    usage.updated_at = usage.last_heartbeat_at


def start_active_clock(state: Any, now: Optional[datetime] = None) -> None:
    usage = getattr(state, "budget_usage", None)
    if usage is None or usage.parked_reasons:
        return
    if _aware(usage.active_since) is None:
        usage.active_since = _aware(now) or utcnow()
        usage.updated_at = usage.active_since


def park(
    state: Any,
    reason: str,
    owner_id: str,
    now: Optional[datetime] = None,
) -> None:
    usage = getattr(state, "budget_usage", None)
    if usage is None:
        return
    key = f"{reason}:{owner_id}" if owner_id else reason
    now = _aware(now) or utcnow()
    if key in usage.parked_reasons:
        return
    if not usage.parked_reasons:
        _close_active_interval(usage, now)
    usage.parked_reasons[key] = now
    usage.last_heartbeat_at = now
    usage.updated_at = now


def resume(
    state: Any,
    reason: str,
    owner_id: str,
    now: Optional[datetime] = None,
) -> None:
    usage = getattr(state, "budget_usage", None)
    if usage is None:
        return
    key = f"{reason}:{owner_id}" if owner_id else reason
    if key not in usage.parked_reasons:
        return
    usage.parked_reasons.pop(key, None)
    now = _aware(now) or utcnow()
    if not usage.parked_reasons:
        usage.active_since = now
        heartbeat(state, now)
    usage.updated_at = now


def reconcile_usage_on_load(
    state: Any,
    *,
    now: Optional[datetime] = None,
    has_open_user_wait: bool = False,
) -> None:
    """Never charge time between a persisted state and a cold load.

    An open active interval is closed at the last durable heartbeat (or the
    open interval start if no heartbeat is trustworthy), never at restore time.
    A running session with no user wait starts a new active interval at load.
    """
    usage = getattr(state, "budget_usage", None)
    if usage is None:
        return
    now = _aware(now) or utcnow()
    active_since = _aware(usage.active_since)
    if active_since is not None:
        heartbeat_at = _aware(usage.last_heartbeat_at)
        if heartbeat_at is None:
            heartbeat_at = active_since
            _append_warning(
                usage,
                "Missing heartbeat evidence; the offline interval was not charged.",
            )
        heartbeat_at = min(heartbeat_at, now)
        if heartbeat_at < active_since:
            heartbeat_at = active_since
            _append_warning(
                usage,
                "Heartbeat predates the active interval; no offline time was charged.",
            )
        _close_active_interval(usage, heartbeat_at)
    if has_open_user_wait:
        usage.parked_reasons.setdefault("offline_recovery", now)
    else:
        usage.active_since = now
    heartbeat(state, now)
    usage.updated_at = now


def _direction_extension_total(state: Any, lineage_id: str, digest: str) -> int:
    from backend.services.lineage_visibility import record_visible_for_state

    from backend.services.lineage_visibility import current_lineage_id

    current = current_lineage_id(state)
    total = 0
    for extension in (
        getattr(getattr(state, "round_loop", None), "budget_extensions", None)
        or []
    ):
        if str(getattr(extension, "limit_kind", "") or "") != KIND_DIRECTION_ROUNDS:
            continue
        extension_lineage = str(
            getattr(extension, "lineage_id", "main") or "main"
        )
        if extension_lineage != lineage_id and (
            lineage_id != current or not record_visible_for_state(extension, state)
        ):
            continue
        if (
            str(getattr(extension, "budget_policy_digest", "") or "")
            and digest
            and str(extension.budget_policy_digest) != digest
        ):
            continue
        total += int(getattr(extension, "extra_direction_rounds", 0) or 0)
    return total


def _grant_policy_snapshot(state: Any, extension: Any) -> Optional[Any]:
    """The one policy snapshot saved by the decision that granted this extension.

    Older extensions predate ``budget_policy_digest``.  Their grant is evidence
    only when the answering escalation row still holds the exact mandate the
    user was shown; several different snapshots are ambiguous and prove none.
    """
    import json as _json

    escalation_id = str(getattr(extension, "escalation_id", "") or "").strip()
    if not escalation_id:
        return None
    snapshots: Dict[str, Any] = {}
    for row in getattr(state, "escalations", None) or []:
        if str(getattr(row, "id", "") or "") != escalation_id:
            continue
        if str(getattr(row, "status", "") or "") == "withdrawn":
            continue
        snapshot = getattr(row, "mandate_snapshot", None)
        if snapshot is None:
            continue
        snapshots[_json.dumps(
            snapshot.model_dump(mode="json"), sort_keys=True,
        )] = snapshot
    if len(snapshots) != 1:
        return None
    return next(iter(snapshots.values()))


def _wall_extension_minutes(state: Any, lineage_id: str, digest: str) -> int:
    from backend.services.lineage_visibility import record_visible_for_state

    from backend.services.lineage_visibility import current_lineage_id

    current = current_lineage_id(state)
    total = 0
    for extension in (
        getattr(getattr(state, "round_loop", None), "budget_extensions", None)
        or []
    ):
        if str(getattr(extension, "limit_kind", "") or "") != KIND_WALL_CLOCK:
            continue
        extension_lineage = str(
            getattr(extension, "lineage_id", "main") or "main"
        )
        if extension_lineage != lineage_id and (
            lineage_id != current or not record_visible_for_state(extension, state)
        ):
            continue
        extension_digest = str(
            getattr(extension, "budget_policy_digest", "") or ""
        )
        if extension_digest:
            if not digest or extension_digest != digest:
                continue
        else:
            # An extension with no recorded digest cannot be attributed to the
            # policy this request was admitted under unless the granting row
            # still proves that policy.  Never count it unconditionally.
            snapshot = _grant_policy_snapshot(state, extension)
            granted_digest = (
                budget_policy_digest(snapshot, KIND_WALL_CLOCK)
                if snapshot is not None else ""
            )
            usage = getattr(state, "budget_usage", None)
            if not digest or granted_digest != digest:
                if usage is not None:
                    _append_warning(
                        usage,
                        "Ignored wall-clock extension "
                        f"{str(getattr(extension, 'id', '') or '')[:80]}: its "
                        "grant-time policy snapshot is unavailable or does not "
                        "match the admitted policy.",
                    )
                continue
        total += int(getattr(extension, "extra_wall_clock_minutes", 0) or 0)
    return total


def _admission_visible(state: Any, admission: Any) -> bool:
    from backend.services.lineage_visibility import (
        current_lineage_id, inherited_record_bindings, inherited_round_keys,
    )

    origin = str(getattr(admission, "origin_lineage_id", "main") or "main")
    round_number = int(getattr(admission, "round_number", 0) or 0)
    if origin == current_lineage_id(state):
        return True
    if (origin, round_number) in inherited_round_keys(state):
        return True
    admission_id = str(getattr(admission, "id", "") or "")
    for binding in inherited_record_bindings(state):
        if str(binding.get("lineage_id") or "main") != origin:
            continue
        if int(binding.get("round_number") or 0) != round_number:
            continue
        if admission_id and admission_id in {
            str(binding.get("dispatch_id") or ""),
            str(binding.get("id") or ""),
        }:
            return True
    return False


def _legacy_direction_identities(
    state: Any, lineage_id: Optional[str] = None,
) -> set[tuple[str, int]]:
    from backend.services.execution_cycles import dispatch_records
    from backend.services.lineage_visibility import record_visible_for_state

    identities: set[tuple[str, int]] = set()
    for result in getattr(state, "round_results", None) or []:
        if str(getattr(result, "phase", "") or "") != "innovation":
            continue
        if not record_visible_for_state(result, state):
            continue
        lineage = str(
            getattr(result, "inherited_from_lineage_id", None)
            or getattr(result, "lineage_id", None)
            or "main"
        )
        if lineage_id is not None and lineage != str(lineage_id):
            continue
        identities.add((lineage, int(getattr(result, "round_number", 0) or 0)))
    plan_by_id = {
        str(getattr(plan, "id", "") or ""): plan
        for plan in [
            getattr(state, "current_plan", None),
            *(getattr(state, "plan_versions", None) or []),
        ]
        if plan is not None
    }
    for record in dispatch_records(state):
        if str(getattr(record, "stage", "") or "") not in {"stage1", "stage2", "full"}:
            continue
        if not record_visible_for_state(record, state):
            continue
        plan = plan_by_id.get(str(getattr(record, "plan_id", "") or ""))
        if plan is None or str(getattr(plan, "phase", "") or "") not in {
            "innovation",
        }:
            continue
        lineage = str(getattr(record, "lineage_id", "main") or "main")
        if lineage_id is not None and lineage != str(lineage_id):
            continue
        identities.add((lineage, int(getattr(record, "round_number", 0) or 0)))
    return identities


def direction_identity_admitted(
    state: Any, origin_lineage_id: str, round_number: int,
) -> bool:
    identity = (str(origin_lineage_id or "main"), int(round_number or 0))
    admissions = {
        (
            str(getattr(item, "origin_lineage_id", "main") or "main"),
            int(getattr(item, "round_number", 0) or 0),
        )
        for item in (
            getattr(getattr(state, "round_loop", None), "direction_round_admissions", None)
            or []
        )
        if _admission_visible(state, item)
    }
    return identity in (
        admissions | _legacy_direction_identities(state, str(origin_lineage_id))
    )


def direction_rounds_used(
    state: Any, *, lineage_id: Optional[str] = None,
) -> int:
    target = str(lineage_id) if lineage_id is not None else None
    admissions = {
        (
            str(getattr(item, "origin_lineage_id", "main") or "main"),
            int(getattr(item, "round_number", 0) or 0),
        )
        for item in (
            getattr(getattr(state, "round_loop", None), "direction_round_admissions", None)
            or []
        )
        if (
            str(getattr(item, "origin_lineage_id", "main") or "main") == target
            if target is not None else _admission_visible(state, item)
        )
    }
    return len(
        admissions | _legacy_direction_identities(state, target)
    )


def record_direction_admission(
    state: Any,
    *,
    origin_lineage_id: str,
    round_number: int,
    budget_policy_digest: str,
    direction_label: str = "",
    plan_id: str = "",
    dispatch_id: str = "",
) -> DirectionRoundAdmission:
    loop = getattr(state, "round_loop", None)
    if loop is None:
        raise RuntimeError("direction admission requires round_loop state")
    target_round = int(round_number or 0)
    target_lineage = str(origin_lineage_id or "main")
    for item in loop.direction_round_admissions or []:
        if (
            str(item.origin_lineage_id or "main") == target_lineage
            and int(item.round_number or 0) == target_round
        ):
            return item
    admission = DirectionRoundAdmission(
        id=f"dirapprove_{target_lineage}_{target_round}",
        origin_lineage_id=target_lineage,
        round_number=target_round,
        budget_policy_digest=str(budget_policy_digest or ""),
        direction_label=str(direction_label or "")[:1000],
        plan_id=str(plan_id or ""),
        dispatch_id=str(dispatch_id or ""),
    )
    loop.direction_round_admissions = [
        *(loop.direction_round_admissions or []),
        admission,
    ]
    return admission


def check_run_budget(
    state: Any,
    *,
    mandate: Any,
    admission_identity: Optional[tuple[str, int]] = None,
    new_direction: bool = False,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    budget = _budget(mandate)
    if budget is None:
        return []
    lineage = str(
        admission_identity[0]
        if admission_identity else
        (getattr(state, "restore_branch_id", None) or "main")
    )
    issues: List[Dict[str, Any]] = []
    if new_direction and budget.max_direction_rounds is not None:
        direction_digest = budget_policy_digest(mandate, KIND_DIRECTION_ROUNDS)
        base = max(0, int(budget.max_direction_rounds))
        limit = base + _direction_extension_total(
            state, lineage, direction_digest,
        )
        used = direction_rounds_used(state)
        if used >= limit:
            issues.append({
                "limit_kind": KIND_DIRECTION_ROUNDS,
                "code": "direction_round_budget_exhausted",
                "used": used,
                "limit": limit,
                "base_limit": base,
                "policy_digest": direction_digest,
            })
    if budget.max_wall_clock_minutes is not None:
        wall_digest = budget_policy_digest(mandate, KIND_WALL_CLOCK)
        base_minutes = max(0, int(budget.max_wall_clock_minutes))
        minutes = base_minutes + _wall_extension_minutes(
            state, lineage, wall_digest,
        )
        used_seconds = wall_clock_seconds(state, now)
        if used_seconds >= minutes * 60:
            issues.append({
                "limit_kind": KIND_WALL_CLOCK,
                "code": "wall_clock_budget_exhausted",
                "used_seconds": used_seconds,
                "limit_seconds": minutes * 60,
                "base_limit_minutes": base_minutes,
                "policy_digest": wall_digest,
            })
    return issues


def _report_observed_at(usage: Any) -> Optional[datetime]:
    if usage is None:
        return None
    return (
        _aware(getattr(usage, "last_heartbeat_at", None))
        or _aware(getattr(usage, "updated_at", None))
    )


def _report_observed_active_seconds(state: Any) -> float:
    """Read-only active time observed at the last durable clock boundary.

    Report projection is a pure input projection.  It must not start or freeze
    the live clock as a side effect.  The last heartbeat/update is the stable
    boundary for a report input; repeated reads of unchanged state agree.
    """
    usage = getattr(state, "budget_usage", None)
    if usage is None:
        return 0.0
    total = max(0.0, float(usage.accumulated_active_seconds or 0.0))
    active_since = _aware(usage.active_since)
    if active_since is None or usage.parked_reasons:
        return total
    observed_at = _report_observed_at(usage) or active_since
    if observed_at < active_since:
        observed_at = active_since
    return total + max(0.0, (observed_at - active_since).total_seconds())


def report_projection(
    state: Any, mandate: Any = None, *, lineage_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Stable report material: no live ``now`` and no state mutation."""
    budget = _budget(mandate) if mandate is not None else None
    usage = getattr(state, "budget_usage", None)
    lineage = str(
        lineage_id
        or getattr(state, "restore_branch_id", None)
        or "main"
    )
    from backend.services.lineage_visibility import (
        current_lineage_id, record_visible_for_state,
    )

    current_lineage = current_lineage_id(state)
    retained = (getattr(usage, "lineage_report_snapshots", None) or {}).get(lineage)
    if lineage != current_lineage and isinstance(retained, dict) and retained.get("lineage_id") == lineage:
        from copy import deepcopy

        return deepcopy(retained)
    report_mandate = mandate if lineage == current_lineage else None
    if lineage != current_lineage:
        # A historical report uses the mandate captured by that lineage's
        # exact dispatch when available, never the current child's edit.
        from backend.services.execution_cycles import dispatch_records

        for record in dispatch_records(state):
            if str(getattr(record, "lineage_id", "main") or "main") != lineage:
                continue
            captured = getattr(record, "mandate_snapshot", None)
            if captured is not None:
                report_mandate = captured
    budget = _budget(report_mandate) if report_mandate is not None else None
    direction_digest = (
        budget_policy_digest(report_mandate, KIND_DIRECTION_ROUNDS)
        if report_mandate is not None else ""
    )
    wall_digest = (
        budget_policy_digest(report_mandate, KIND_WALL_CLOCK)
        if report_mandate is not None else ""
    )
    extensions = []
    for extension in (
        getattr(getattr(state, "round_loop", None), "budget_extensions", None)
        or []
    ):
        extension_lineage = str(
            getattr(extension, "lineage_id", "main") or "main"
        )
        if extension_lineage != lineage and not (
            lineage == current_lineage
            and record_visible_for_state(extension, state)
        ):
            continue
        extensions.append({
            "id": str(getattr(extension, "id", "") or ""),
            "kind": str(getattr(extension, "limit_kind", "cycles") or "cycles"),
            "extra_cycles": int(getattr(extension, "extra_cycles", 0) or 0),
            "extra_direction_rounds": int(
                getattr(extension, "extra_direction_rounds", 0) or 0
            ),
            "extra_wall_clock_minutes": int(
                getattr(extension, "extra_wall_clock_minutes", 0) or 0
            ),
            "budget_scope": str(getattr(extension, "budget_scope", "") or ""),
            "round_number": int(getattr(extension, "round_number", 0) or 0),
            "lineage_id": str(getattr(extension, "lineage_id", "main") or "main"),
            "mandate_version": int(getattr(extension, "mandate_version", 1) or 1),
            "budget_policy_digest": str(
                getattr(extension, "budget_policy_digest", "") or ""
            ),
            "captured_base_limit": getattr(
                extension, "captured_base_limit", None
            ),
        })
    base_direction = (
        int(getattr(budget, "max_direction_rounds", 0) or 0)
        if budget is not None
        and getattr(budget, "max_direction_rounds", None) is not None
        else None
    )
    base_wall = (
        int(getattr(budget, "max_wall_clock_minutes", 0) or 0)
        if budget is not None
        and getattr(budget, "max_wall_clock_minutes", None) is not None
        else None
    )
    try:
        from backend.services.lineage_visibility import current_lineage_id

        target_for_usage = (
            None
            if lineage_id is None or lineage == current_lineage_id(state)
            else lineage
        )
        direction_used = direction_rounds_used(
            state, lineage_id=target_for_usage,
        )
    except Exception:
        direction_used = 0
    direction_limit = (
        base_direction + _direction_extension_total(
            state, lineage, direction_digest,
        )
        if base_direction is not None else None
    )
    wall_limit_minutes = (
        base_wall + _wall_extension_minutes(state, lineage, wall_digest)
        if base_wall is not None else None
    )
    observed_active_seconds = (
        _report_observed_active_seconds(state) if lineage == current_lineage else None
    )
    sandbox = getattr(state, "sandbox_state", None) or {}
    limitation_records = [
        {**dict(item), "inherited": str(item.get("lineage_id") or "main") != lineage}
        for item in sandbox.get("run_budget_limitation_records", []) or []
        if isinstance(item, dict) and (
            str(item.get("lineage_id") or "main") == lineage
            or (lineage == current_lineage and record_visible_for_state(item, state))
        )
    ]
    limitations = list(dict.fromkeys(
        str(value) for item in limitation_records for value in item.get("limitations", [])
    ))
    # Legacy strings have no round/lineage provenance; disclose them separately
    # rather than attributing inherited acceptance to the active branch.
    unattributed_limitations = (
        list(sandbox.get("run_budget_limitations", []) or [])
        if lineage == current_lineage and not sandbox.get("run_budget_limitation_records")
        else []
    )
    return {
        "lineage_id": lineage,
        "budget_observation_available": lineage == current_lineage,
        "budget_policy_available": report_mandate is not None,
        "direction_rounds_used": direction_used,
        "direction_rounds_base_limit": base_direction,
        "direction_rounds_effective_limit": direction_limit,
        "direction_rounds_remaining": (
            max(0, direction_limit - direction_used)
            if direction_limit is not None else None
        ),
        "accumulated_active_seconds": observed_active_seconds,
        "report_frozen_at": (
            _report_observed_at(usage).isoformat()
            if lineage == current_lineage and _report_observed_at(usage) is not None else None
        ),
        "active_interval_open": bool(
            lineage == current_lineage and getattr(usage, "active_since", None) is not None
        ),
        "wall_clock_base_limit_minutes": base_wall,
        "wall_clock_effective_limit_minutes": wall_limit_minutes,
        "wall_clock_remaining_minutes": (
            max(
                0.0,
                wall_limit_minutes * 60 - observed_active_seconds,
            ) / 60
            if wall_limit_minutes is not None and observed_active_seconds is not None else None
        ),
        "extensions": sorted(extensions, key=lambda item: item["id"]),
        "limitations": limitations,
        "limitation_records": limitation_records,
        "unattributed_limitations": unattributed_limitations,
        "clock_warnings": (
            list(getattr(usage, "clock_warnings", None) or [])
            if lineage == current_lineage else [
                "Historical active execution time is unavailable for this lineage."
            ]
        ),
    }


def capture_lineage_report_budget(state: Any) -> None:
    """Retain the source snapshot's observed budget before semantic branch rekey."""
    usage = getattr(state, "budget_usage", None)
    if usage is None:
        return
    from backend.services.lineage_visibility import current_lineage_id

    lineage = current_lineage_id(state)
    retained = dict(usage.lineage_report_snapshots or {})
    retained[lineage] = report_projection(state, getattr(state, "research_mandate", None))
    usage.lineage_report_snapshots = retained


def projection(state: Any, mandate: Any = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    budget = _budget(mandate) if mandate is not None else None
    return {
        "direction_rounds_used": direction_rounds_used(state),
        "direction_rounds_limit": (
            getattr(budget, "max_direction_rounds", None)
            if budget is not None else None
        ),
        "wall_clock_seconds": wall_clock_seconds(state, now),
        "wall_clock_limit_minutes": (
            getattr(budget, "max_wall_clock_minutes", None)
            if budget is not None else None
        ),
        "clock_warnings": list(
            getattr(getattr(state, "budget_usage", None), "clock_warnings", None)
            or []
        ),
    }
