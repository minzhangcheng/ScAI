"""Runtime glue between living Markdown plans and the legacy plan carrier.

During the P2 transition ``AnalysisState.current_plan`` remains a thin
``AnalysisPlan`` carrier instead of a full method-level plan: its ``id`` is the
plan key, it keeps the AnnData source and the host-owned run scopes so the
downstream workflow keeps working unchanged, and its ``steps`` stay empty
because the Markdown document is the single source of truth for the steps.
This module is the only place that builds or retires that carrier.
"""
import copy
import uuid
from typing import Optional

from backend.models.schemas import AnalysisPlan, AnalysisState, PlanDoc
from backend.services.plan_book import (
    _plan_title,
    active_plan_doc,
    finish,
    supersede,
)

#: Revision decisions that count against the per-plan revision budget. The
#: budget bounds changes actually applied to the plan: a rejected or escalated
#: proposal never changed it, so neither consumes the budget.
_COUNTED_DECISIONS = frozenset({"accepted", "edited"})

_STAGES = ("stage1", "stage2")


def _new_scope(prefix: str) -> str:
    """Return a fresh host-owned scope identifier."""
    return f"{prefix}_{uuid.uuid4().hex}"


def sync_carrier_plan(
    analysis_state: AnalysisState,
    doc: PlanDoc,
    *,
    phase: str,
) -> AnalysisPlan:
    """Project ``doc`` onto ``analysis_state.current_plan`` and return it.

    Run scopes are reused only while the plan key and the AnnData source are
    unchanged. Changing the source of the same plan starts a new execution
    scope but keeps the settlement scope of the round; a new plan key starts
    both scopes afresh.
    """
    existing = analysis_state.current_plan
    if existing is not None and existing.id == doc.key:
        if existing.adata_source == doc.adata_source:
            run_scope_id = existing.bioinformatics_run_scope_id
            settlement_scope_id = existing.bioinformatics_settlement_scope_id
            preparation_id = existing.adata_source_preparation_id
        else:
            run_scope_id = _new_scope("run_scope")
            settlement_scope_id = existing.bioinformatics_settlement_scope_id
            preparation_id = None
    else:
        run_scope_id = _new_scope("run_scope")
        settlement_scope_id = _new_scope("settle_scope")
        preparation_id = None

    carrier = AnalysisPlan(
        id=doc.key,
        phase=phase,
        round_number=doc.round_number,
        direction=doc.direction,
        stage=doc.stage if doc.stage in _STAGES else "full",
        overview=_plan_title(doc),
        steps=[],
        status="approved",
        approved_at=doc.approved_at,
        adata_source=copy.deepcopy(doc.adata_source),
        adata_source_preparation_id=preparation_id,
        bioinformatics_run_scope_id=run_scope_id,
        bioinformatics_settlement_scope_id=settlement_scope_id,
    )
    analysis_state.current_plan = carrier
    return carrier


def change_revision_count(doc: PlanDoc) -> int:
    """Return how many plan changes consumed the revision budget."""
    return sum(
        1 for revision in doc.revisions if revision.decision in _COUNTED_DECISIONS
    )


def retire_active_plan(analysis_state: AnalysisState) -> Optional[PlanDoc]:
    """Retire the active plan of a round that is ending.

    Executing plans are finished so their unrun steps are stamped as not run;
    a plan that never executed is superseded. The active pointer is always
    cleared, so the next round starts from a blank slate even when the plan was
    already finished or superseded.
    """
    doc = active_plan_doc(analysis_state)
    if doc is not None:
        if doc.status == "executing":
            finish(doc)
        elif doc.status in ("draft", "approved"):
            supersede(doc)
    analysis_state.active_plan_key = None
    return doc
