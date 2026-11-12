"""Pure technical preparation shared by cold and live plan approval."""
from __future__ import annotations

import uuid
from typing import Any


class PlanPreparationError(ValueError):
    pass


def prepare_plan_approval(
    state: Any,
    plan: Any,
    *,
    allow_legacy_approved: bool = False,
) -> Any:
    from backend.services.figure_contract import record_plan_figure_inheritance
    from backend.services.plan_scope import (
        PlanScopeValidationError,
        validate_innovation_plan_scope,
    )

    if plan is None:
        raise PlanPreparationError("no plan to approve")
    try:
        validate_innovation_plan_scope(
            state, plan, allow_legacy_approved=allow_legacy_approved,
        )
    except PlanScopeValidationError as exc:
        raise PlanPreparationError(str(exc)[:1200]) from exc

    from backend.workflow.direction_coverage import (
        current_lineage_id,
        normalize_direction_key,
    )
    from backend.workflow.provenance import restore_provenance_id

    direction = state.current_round_direction or ""
    plan.round_number = state.current_round
    plan.direction = direction
    plan.direction_key = normalize_direction_key(direction)
    lineage_id = current_lineage_id(state)
    plan.branch_id = None if lineage_id == "main" else lineage_id
    plan.created_from_snapshot_id = restore_provenance_id(state)

    if not getattr(plan, "bioinformatics_run_scope_id", None):
        plan.bioinformatics_run_scope_id = f"run_scope_{uuid.uuid4().hex}"
    if not getattr(plan, "bioinformatics_settlement_scope_id", None):
        plan.bioinformatics_settlement_scope_id = (
            f"settle_scope_{uuid.uuid4().hex}"
        )
    state.bioinformatics_settlement_attempt_ids.setdefault(
        plan.bioinformatics_settlement_scope_id, []
    )
    record_plan_figure_inheritance(state, plan)
    return plan
