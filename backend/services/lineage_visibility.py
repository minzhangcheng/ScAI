"""Exact inherited round/dispatch visibility for restored branches.

A restored branch may read work that existed at its restore point, but it does
not gain blanket access to the whole source lineage.  Visibility is bound to an
exact source round (reusing the cloned ``RoundResult.inherited_from_lineage_id``
provenance that reports already use) or to an exact unfinished dispatch/review
identity captured before the active lineage changed.  A second-generation
restore keeps the earlier bindings, so a grandchild can still see the original
main work without seeing unrelated source rounds or sibling branches.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional


def _field(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)


def record_lineage(record: Any) -> str:
    return str(_field(record, "lineage_id", None) or _field(record, "branch_id", None) or "main")


def inherited_source_lineage(state: Any) -> Optional[str]:
    """The immediate source branch of a restored session, if any."""
    current = str(getattr(state, "restore_branch_id", None) or "main")
    source = getattr(state, "restore_source_lineage_id", None)
    if not source:
        resolver = getattr(state, "_legacy_restore_source_lineage", None)
        if callable(resolver):
            try:
                source = resolver()
            except Exception:
                source = None
    source = str(source or "").strip()
    if not source or source == current:
        return None
    return source


def current_lineage_id(state: Any) -> str:
    return str(getattr(state, "restore_branch_id", None) or "main")


def inherited_record_bindings(state: Any) -> list[dict[str, Any]]:
    """Exact source identities captured before an active-lineage change."""
    bindings = getattr(state, "inherited_record_bindings", None) or []
    return [dict(item) for item in bindings if isinstance(item, dict)]


def record_binding_id(record: Any) -> str:
    if isinstance(record, dict):
        return str(
            record.get("dispatch_id")
            or record.get("id")
            or record.get("review_id")
            or ""
        )
    return str(
        getattr(record, "dispatch_id", None)
        or getattr(record, "id", None)
        or getattr(record, "review_id", None)
        or ""
    )


def inherited_round_keys(state: Any) -> set[tuple[str, int]]:
    """Exact ``(source_lineage, round_number)`` pairs inherited at restore.

    ``clone_round_results_for_branch`` keeps the original source lineage in
    ``inherited_from_lineage_id`` even across a second restore.  Unfinished dispatches use separate exact identity bindings; they do
    not grant access to the rest of their source round.
    """
    current = current_lineage_id(state)
    keys: set[tuple[str, int]] = set()
    for result in getattr(state, "round_results", None) or []:
        if record_lineage(result) != current:
            continue
        source = str(
            getattr(result, "inherited_from_lineage_id", None) or ""
        ).strip()
        if not source or source == current:
            continue
        try:
            round_number = int(getattr(result, "round_number", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            continue
        keys.add((source, round_number))
    return keys


def _bound_record_ids(state: Any) -> dict[str, str]:
    bound: dict[str, str] = {}
    for binding in inherited_record_bindings(state):
        record_id = str(
            binding.get("dispatch_id")
            or binding.get("review_id")
            or binding.get("id")
            or ""
        ).strip()
        source = str(binding.get("lineage_id") or "").strip()
        if record_id and source:
            bound[record_id] = source
    return bound


def visible_lineage_ids(state: Any) -> set[str]:
    """Current lineage plus lineages named by exact inherited keys/bindings."""
    current = current_lineage_id(state)
    visible = {current}
    visible.update(source for source, _round in inherited_round_keys(state))
    for binding in inherited_record_bindings(state):
        source = str(binding.get("lineage_id") or "").strip()
        if source:
            visible.add(source)
    return visible


def _record_round(record: Any) -> Optional[int]:
    try:
        for key in ("round_number", "created_round"):
            raw = _field(record, key, None)
            if raw not in (None, ""):
                return int(raw)
        scope = str(_field(record, "budget_scope", "") or "")
        if scope.startswith("r"):
            return int(scope.split(":", 1)[0][1:])
        # A missing round is not evidence for round zero. Inherited records
        # without exact round provenance are not silently treated as current.
        return None
    except (TypeError, ValueError, OverflowError):
        return None


def record_visible_for_state(record: Any, state: Any) -> bool:
    """Whether ``record`` belongs to this branch's exact inherited scope."""
    current = current_lineage_id(state)
    lineage = record_lineage(record)
    if lineage == current:
        return True
    keys = inherited_round_keys(state)
    round_number = _record_round(record)
    if round_number is not None and (lineage, round_number) in keys:
        return True
    record_id = record_binding_id(record)
    for binding in inherited_record_bindings(state):
        if str(binding.get("lineage_id") or "main") != lineage:
            continue
        if round_number != int(binding.get("round_number") or 0):
            continue
        bound_id = str(binding.get("dispatch_id") or binding.get("id") or "")
        if (binding.get("kind") == "supplementary_charge" and _field(record, "request_id", None)
                and bound_id and bound_id == _field(record, "id", None)):
            # A charge may also name its source dispatch. Snapshot bindings
            # identify the charge itself by id.
            return True
        if record_id and record_id == bound_id:
            return True
        dispatch_ids = _field(record, "dispatch_ids", None)
        if isinstance(dispatch_ids, (list, tuple, set)) and bound_id and any(
            str(item) == bound_id for item in dispatch_ids
        ):
            return True
        # Plans do not carry dispatch ids; the restore owner binds the exact
        # retained plan alongside its unfinished dispatch.
        if _field(record, "body", None) is not None and str(_field(record, "id", "")) == str(_field(binding, "plan_id", "") or ""):
            return True
    return False


def record_visible_for_lineage(
    record: Any,
    lineage_id: str,
    *,
    visible_ids: Optional[Iterable[str]] = None,
    inherited_keys: Optional[Iterable[tuple[str, int]]] = None,
    bound_ids: Optional[dict[str, str]] = None,
) -> bool:
    """Low-level visibility check for callers that hold precomputed scope."""
    target = str(lineage_id or "main")
    lineage = record_lineage(record)
    if lineage == target:
        return True
    allowed = {str(item) for item in (visible_ids or ()) if str(item)}
    if lineage not in allowed:
        return False
    keys = {(str(source), int(round_number)) for source, round_number in (inherited_keys or ())}
    round_number = _record_round(record)
    if round_number is not None and (lineage, round_number) in keys:
        return True
    record_id = record_binding_id(record)
    if record_id and (bound_ids or {}).get(record_id) == lineage:
        return True
    dispatch_id = str(_field(record, "dispatch_id", None) or "")
    return bool(dispatch_id and (bound_ids or {}).get(dispatch_id) == lineage)


def records_visible_for_state(
    records: Iterable[Any],
    state: Any,
) -> list[Any]:
    return [
        record for record in (records or [])
        if record_visible_for_state(record, state)
    ]


def records_for_current_lineage(
    records: Iterable[Any],
    state: Any,
) -> list[Any]:
    """Records owned by the current branch (clones already carry inherited work)."""
    target = current_lineage_id(state)
    return [
        record for record in (records or [])
        if record_lineage(record) == target
    ]
