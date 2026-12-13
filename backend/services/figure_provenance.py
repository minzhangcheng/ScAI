"""Legacy figure provenance and capability-scope contracts for stored sessions.

Figure follow-up as an executor run kind was retired in 0.69.2. Two legacy
shapes still reach this module: persisted figure-follow-up capability scopes in
sandbox state, and plan-bound (v2) or follow-up-sourced figures written by older
releases. The read-only getter and the validators below exist only so those
stored sessions can still be validated, imported, restored, and reported on; no
current code path creates either shape.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Iterable

from backend.services.execution_evidence import (
    PLAN_LINKED_RECEIPT_STATUSES,
    execution_is_current_receipt,
)

# Persisted sandbox-state namespace for legacy figure-follow-up scopes.
SCOPE_KEY = "figure_followup_scopes_v1"



# The source session predates schema-v2 figure provenance. This exact artifact
# was audited as a post-hoc Scrublet rerun that conflicts with the accepted
# Round 1 cohort. Preserve the record, but never let an import/restore/report
# silently treat it as a current-plan result.
_KNOWN_INVALID_LEGACY_FIGURES = frozenset({
    (
        "14fc685e-9ffa-4bd2-bc03-2d92da0a9c87",
        "014b3726-7baa-44b2-a0e4-d78366063654",
        "a4989f32-064d-4c1d-b2ef-d47e153dd6ee",
    ),
})

def _value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)

def _receipt_map(state: Any, current_receipts: Iterable[Any] = ()) -> dict[str, Any]:
    receipts = [
        *(getattr(state, "code_history", None) or []),
        *(current_receipts or []),
    ]
    return {
        str(_value(receipt, "id", "")): receipt
        for receipt in receipts
        if str(_value(receipt, "id", ""))
    }

def get_figure_followup_scope(state: Any, run_scope_id: str | None) -> dict[str, Any] | None:
    if not run_scope_id:
        return None
    sandbox_state = getattr(state, "sandbox_state", None) or {}
    scopes = sandbox_state.get(SCOPE_KEY) or {}
    scope = scopes.get(str(run_scope_id)) if isinstance(scopes, Mapping) else None
    return dict(scope) if isinstance(scope, Mapping) else None

def validate_publication_figure_provenance(
    state: Any,
    figure: Any,
    *,
    followup_scope: dict[str, Any] | None = None,
    current_receipts: Iterable[Any] = (),
) -> str | None:
    """Revalidate receipt-bound (v3) and legacy plan-bound (v2) figure provenance."""
    version = _value(figure, "provenance_schema_version")
    plan_id = str(_value(figure, "plan_id", "") or "").strip()
    purpose = str(_value(figure, "purpose", "result") or "result")
    if not plan_id or purpose != "result":
        return None
    source_id = str(_value(figure, "source_execution_id", "") or "").strip()
    if version is None:
        signature = (
            str(_value(figure, "id", "") or ""),
            plan_id,
            source_id,
        )
        if signature in _KNOWN_INVALID_LEGACY_FIGURES:
            return (
                "Known legacy figure was invalidated because its post-hoc analysis "
                "does not represent the accepted foundation."
            )
        source = _receipt_map(state, current_receipts).get(source_id) if source_id else None
        if str(_value(source, "executor_run_kind", "") or "") == "figure_followup":
            return (
                "A legacy figure-follow-up execution cannot source a scientific "
                "result figure."
            )
        return str(_value(figure, "provenance_validation_reason", "") or "") or None
    if int(version or 0) not in (2, 3):
        return "Figure provenance schema version is not supported."
    if not source_id:
        return "Receipt-bound figure has no source execution ID."
    source = _receipt_map(state, current_receipts).get(source_id)
    if source is None:
        return f"Figure source execution {source_id} is missing from durable code history."
    round_number = int(_value(figure, "round_number", 0) or 0)
    figure_lineage = str(_value(figure, "lineage_id", "main") or "main")
    source_lineage = str(
        _value(figure, "inherited_from_lineage_id", None) or figure_lineage
    )
    if not execution_is_current_receipt(
        source,
        round_number=round_number,
        plan_id=plan_id,
        lineage_id=source_lineage,
    ):
        return "Figure source execution is failed, legacy, or no longer current."
    if str(_value(source, "plan_id", "") or "") != plan_id:
        return "Figure plan identity disagrees with its source receipt."
    source_run_kind = str(_value(source, "executor_run_kind", "") or "")
    persisted_source_kind = str(_value(figure, "source_execution_run_kind", "") or "")
    if source_run_kind == "figure_followup":
        return "A figure-follow-up execution cannot source a scientific result figure."
    if source_run_kind != "ordinary":
        return "Figure source must be an ordinary current-plan execution; supplementary sources require explicit adoption."
    if persisted_source_kind != source_run_kind:
        return "Persisted source run kind disagrees with the durable execution receipt."
    if _value(figure, "source_execution_validated") is not True:
        return "Figure source execution was not validated at creation."
    if int(version or 0) == 2:
        # v2 figures are legacy plan-bound records: keep their plan checks.
        if (
            str(_value(source, "plan_binding_status", "") or "")
            not in PLAN_LINKED_RECEIPT_STATUSES
        ):
            return "Figure source receipt is not bound to the approved plan."
        try:
            plan_step_id = int(_value(figure, "plan_step_id", 0) or 0)
        except (TypeError, ValueError):
            plan_step_id = 0
        source_steps = {
            int(raw)
            for raw in (_value(source, "plan_step_ids", None) or [])
            if str(raw).isdigit() and int(raw) > 0
        }
        if plan_step_id <= 0 or plan_step_id not in source_steps:
            return "Figure plan step is not linked to its source execution receipt."
    source_preparation = str(_value(source, "adata_source_preparation_id", "") or "") or None
    figure_preparation = str(_value(figure, "source_preparation_id", "") or "") or None
    if figure_preparation != source_preparation:
        return "Persisted figure preparation identity disagrees with the source receipt."
    if int(_value(source, "round_number", 0) or 0) != round_number:
        return "Figure round identity disagrees with its source receipt."
    if str(_value(source, "lineage_id", "main") or "main") != source_lineage:
        return "Figure source lineage disagrees with its durable receipt."
    for field_name in ("analysis_generation", "cohort_generation", "cohort_digest"):
        figure_value = _value(figure, field_name, None)
        source_value = _value(source, field_name, None)
        if (
            figure_value is not None
            and source_value is not None
            and figure_value != source_value
        ):
            return f"Figure {field_name.replace('_', ' ')} disagrees with its source receipt."

    from backend.services.report.artifacts import has_frozen_publication_pair

    if not has_frozen_publication_pair(figure):
        return "Figure JPG/PDF pair is missing or no longer matches its frozen digests."

    producer_kind = str(_value(figure, "producer_run_kind", "") or "")
    if producer_kind not in {"ordinary", "supplementary", "figure_followup", "platform"}:
        return "Figure producer run kind is missing or unsupported."
    if producer_kind == "figure_followup":
        run_scope_id = str(_value(figure, "producer_run_scope_id", "") or "")
        scope = followup_scope or get_figure_followup_scope(state, run_scope_id)
        if not scope or scope.get("run_scope_id") != run_scope_id:
            return "Figure follow-up scope is missing from durable state."
        if (
            scope.get("plan_id") != plan_id
            or int(scope.get("round_number", 0) or 0) != round_number
            or scope.get("lineage_id") != figure_lineage
            or scope.get("source_preparation_id") != figure_preparation
        ):
            return "Figure follow-up scope does not match persisted plan/round/lineage/preparation."
        tasks = scope.get("tasks") or []
        task_id = str(_value(figure, "figure_followup_task_id", "") or "")
        task = next((item for item in tasks if isinstance(item, Mapping) and item.get("task_id") == task_id), None)
        if task is None or source_id not in (task.get("eligible_execution_ids") or []):
            return "Figure source was not eligible for the persisted pre-follow-up task scope."
        if int(task.get("plan_step_id", 0) or 0) != int(_value(figure, "plan_step_id", 0) or 0):
            return "Figure plan step does not match its persisted follow-up task."
        if str(task.get("plan_requirement_key") or "") != str(_value(figure, "plan_requirement_key", "") or ""):
            return "Figure requirement does not match its persisted follow-up task."
    return None

def revalidate_publication_figures(state: Any) -> list[dict[str, str]]:
    """Annotate invalid figures while keeping their audit records."""
    failures = []
    for figure in getattr(state, "publication_figures", None) or []:
        reason = validate_publication_figure_provenance(state, figure)
        if reason:
            if isinstance(figure, dict):
                figure["provenance_validation_reason"] = reason[:1000]
            else:
                figure.provenance_validation_reason = reason[:1000]
            failures.append({"figure_id": str(_value(figure, "id", "")), "reason": reason[:1000]})
        elif isinstance(figure, dict):
            figure.pop("provenance_validation_reason", None)
        elif _value(figure, "provenance_validation_reason"):
            figure.provenance_validation_reason = None
    return failures
