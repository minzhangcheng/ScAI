"""Runtime glue between living Markdown plans and their execution.

The approved plan a round is executing is named by
``AnalysisState.execution_plan_key``. The plan document itself carries the
runtime state of that execution — the AnnData source preparation id and the
host-owned run scopes — so there is no separate carrier model. This module is
the only place that binds a plan document as the execution plan or retires it.
"""
import copy
import uuid
from typing import Optional

from backend.models.schemas import AnalysisState, PlanDoc
from backend.services.plan_book import (
    active_plan_doc,
    finish,
    get_plan_doc,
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


def bind_execution_plan(analysis_state: AnalysisState, doc: PlanDoc) -> PlanDoc:
    """Make ``doc`` the execution plan of ``analysis_state`` and return it.

    Run scopes are reused only while the plan key and the AnnData source are
    unchanged. Changing the source of the same plan starts a new execution
    scope but keeps the settlement scope of the round; a new plan key starts
    both scopes afresh.
    """
    if analysis_state.execution_plan_key == doc.key:
        if doc.bound_adata_source == doc.adata_source:
            run_scope_id = doc.bioinformatics_run_scope_id
            settlement_scope_id = doc.bioinformatics_settlement_scope_id
            preparation_id = doc.adata_source_preparation_id
        else:
            run_scope_id = _new_scope("run_scope")
            settlement_scope_id = (
                doc.bioinformatics_settlement_scope_id
                or _new_scope("settle_scope")
            )
            preparation_id = None
    else:
        run_scope_id = _new_scope("run_scope")
        settlement_scope_id = _new_scope("settle_scope")
        preparation_id = None

    doc.adata_source_preparation_id = preparation_id
    doc.bioinformatics_run_scope_id = run_scope_id
    doc.bioinformatics_settlement_scope_id = settlement_scope_id
    doc.bound_adata_source = copy.deepcopy(doc.adata_source)
    analysis_state.execution_plan_key = doc.key
    return doc


def execution_plan(analysis_state: Optional[AnalysisState]) -> Optional[PlanDoc]:
    """Return the plan document currently being executed, if any."""
    if analysis_state is None:
        return None
    key = getattr(analysis_state, "execution_plan_key", None)
    if not key:
        return None
    return get_plan_doc(analysis_state, key)


def execution_plan_id(analysis_state: AnalysisState) -> Optional[str]:
    """Return the key of the execution plan, if any."""
    doc = execution_plan(analysis_state)
    return doc.key if doc is not None else None


def clear_execution_plan(analysis_state: AnalysisState) -> None:
    """Forget the execution plan so the next bind starts fresh scopes."""
    analysis_state.execution_plan_key = None


def execution_stage(doc: Optional[PlanDoc]) -> str:
    """Return the planning stage of an execution plan.

    Chat and supplementary plans are not workflow plans: they execute the
    full-stage path.
    """
    if doc is not None and doc.stage in _STAGES:
        return doc.stage
    return "full"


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
