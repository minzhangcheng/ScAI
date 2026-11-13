"""Exact technical provenance for registered score definitions.

Score selection and scientific interpretation are not decided here.  This
module keeps the existing current-only ``score_definitions`` contract and
archives replaced records for historical ledger resolution.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

from backend.services.execution_evidence import execution_is_current_receipt


def current_score_definitions(state: Any) -> list:
    return list(getattr(state, "score_definitions", None) or [])


def next_current_definition(state: Any, score_name: str) -> Optional[Any]:
    target = str(score_name or "")
    for record in reversed(getattr(state, "score_definitions", None) or []):
        if str(getattr(record, "score_name", "") or "") == target:
            return record
    return None


def archive_score_definition(state: Any, record: Any) -> bool:
    """Archive one exact replaced definition idempotently."""
    if record is None:
        return False
    record_id = str(getattr(record, "id", "") or "")
    if not record_id:
        return False
    history = getattr(state, "score_definition_history", None)
    if history is None:
        history = []
        state.score_definition_history = history
    if any(str(getattr(item, "id", "") or "") == record_id for item in history):
        return False
    history.append(record)
    return True


def score_definition_by_id(state: Any, score_id: str) -> Optional[Any]:
    target = str(score_id or "")
    if not target:
        return None
    for record in [
        *(getattr(state, "score_definitions", None) or []),
        *(getattr(state, "score_definition_history", None) or []),
    ]:
        if str(getattr(record, "id", "") or "") == target:
            return record
    return None


def _receipt_for_score(state: Any, score: Any) -> Optional[Any]:
    execution_id = str(getattr(score, "execution_id", "") or "")
    if not execution_id:
        return None
    for receipt in getattr(state, "code_history", None) or []:
        if str(getattr(receipt, "id", "") or "") == execution_id:
            return receipt
    return None


def _preregistration_valid(state: Any, score: Any, receipt: Any) -> bool:
    plan_id = str(getattr(score, "plan_id", "") or "")
    if not plan_id:
        return False
    plan = next(
        (
            item for item in (getattr(state, "scoring_plans", None) or [])
            if str(getattr(item, "id", "") or "") == plan_id
        ),
        None,
    )
    if plan is None:
        return False
    if str(getattr(plan, "score_name", "") or "") != str(
        getattr(score, "score_name", "") or ""
    ):
        return False
    if str(getattr(plan, "method", "") or "") != str(
        getattr(score, "method", "") or ""
    ):
        return False
    try:
        # Registration must precede the *cited execution*, not merely the
        # later register_score call that creates the definition.
        if getattr(plan, "timestamp", None) > getattr(receipt, "timestamp", None):
            return False
        if int(getattr(plan, "round_number", 0) or 0) > int(
            getattr(receipt, "round_number", 0) or 0
        ):
            return False
    except TypeError:
        return False
    plan_analysis_id = str(getattr(plan, "analysis_plan_id", "") or "")
    if plan_analysis_id and plan_analysis_id != str(
        getattr(receipt, "plan_id", "") or ""
    ):
        return False
    plan_lineage = str(getattr(plan, "lineage_id", "") or "main")
    if plan_lineage != str(getattr(receipt, "lineage_id", "") or "main"):
        return False
    plan_dispatch = str(getattr(plan, "dispatch_id", "") or "")
    if plan_dispatch and plan_dispatch != str(
        getattr(receipt, "dispatch_id", "") or ""
    ):
        return False
    return True


def validate_score_execution(
    state: Any, score: Any
) -> Tuple[bool, str, Optional[Any]]:
    """Return ``(source_valid, note, receipt)`` for one score reference.

    A missing/invalid binding is false with a technical note.  Supersession is
    selection history and does not invalidate an otherwise exact historical
    execution.  The caller decides whether the id is visible/allowed.
    """
    if score is None:
        return False, "score_missing", None
    if str(getattr(score, "execution_binding_status", "") or "") != "bound":
        note = str(getattr(score, "execution_binding_status", "") or "unbound")
        return False, f"{note}_score_provenance", None
    receipt = _receipt_for_score(state, score)
    if receipt is None:
        return False, "score_execution_missing", None
    kwargs = {
        "round_number": int(getattr(score, "round_number", 0) or 0),
    }
    analysis_plan_id = str(getattr(score, "analysis_plan_id", "") or "")
    if analysis_plan_id:
        kwargs["plan_id"] = analysis_plan_id
    lineage_id = str(getattr(score, "lineage_id", "") or "")
    if lineage_id:
        kwargs["lineage_id"] = lineage_id
    if str(getattr(score, "execution_binding_status", "") or "") == "bound":
        analysis_generation = int(
            getattr(score, "analysis_generation", 0) or 0
        )
        if analysis_generation:
            kwargs["analysis_generation"] = analysis_generation
        cohort_generation = int(
            getattr(score, "cohort_generation", 0) or 0
        )
        if cohort_generation:
            kwargs["cohort_generation"] = cohort_generation
        cohort_digest = str(getattr(score, "cohort_digest", "") or "")
        if cohort_digest:
            kwargs["cohort_digest"] = cohort_digest
    if not execution_is_current_receipt(receipt, **kwargs):
        return False, "score_execution_not_current", receipt
    if not _preregistration_valid(state, score, receipt):
        return False, "preregistration_missing", receipt
    return True, "", receipt
