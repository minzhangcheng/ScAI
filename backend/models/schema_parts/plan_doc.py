"""Living Markdown plan documents (0.69.x).

``PlanDoc.markdown`` is the only plan text. backend/services/plan_book.py is
its only writer; rendered files under <session>/plans/ are projections.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from .adata_checkpoints import AdataSourceSelection

PlanDocStage = Literal["stage1", "stage2", "full", "chat", "supp"]
PlanDocStatus = Literal["draft", "approved", "executing", "finished", "superseded"]


class PlanRevision(BaseModel):
    number: int
    at: datetime = Field(default_factory=datetime.now)
    proposed_by: Literal["bioinformatics", "pi", "user"]
    decided_by: Literal["pi", "user"]
    decision: Literal["accepted", "edited", "rejected", "escalated"]
    reason: str = ""
    removed_pending: str = ""
    added_pending: str = ""


class PlanDoc(BaseModel):
    key: str
    round_number: int
    stage: PlanDocStage
    direction: str = ""
    lineage_id: str = "main"
    status: PlanDocStatus = "draft"
    markdown: str
    revisions: List[PlanRevision] = Field(default_factory=list)
    planning_notes: List[Dict[str, Any]] = Field(default_factory=list)
    adata_source: AdataSourceSelection = Field(default_factory=AdataSourceSelection)
    created_at: datetime = Field(default_factory=datetime.now)
    approved_at: Optional[datetime] = None
    approved_by: List[str] = Field(default_factory=list)
    finished_at: Optional[datetime] = None
    #: Proposed replacement pending steps awaiting user review; host-internal.
    pending_proposal: str = ""
    pending_proposal_reason: str = ""
    #: Runtime fields of the approved plan currently being executed. The host
    #: sets them when the plan is bound as the execution plan; they stay off
    #: the public plan payload.
    adata_source_preparation_id: Optional[str] = None
    bioinformatics_run_scope_id: Optional[str] = None
    bioinformatics_settlement_scope_id: Optional[str] = None
    #: Copy of the AnnData source at bind time, used to detect a source change.
    bound_adata_source: Optional[AdataSourceSelection] = None


def migrate_plan_carrier(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Fold a pre-0.69.14 ``current_plan`` carrier into the plan documents.

    Sessions saved by 0.69.2–0.69.13 carry a thin plan carrier whose ``id``
    names the approved plan being executed. Its key becomes
    ``execution_plan_key`` and its AnnData source preparation and run scopes
    move onto the matching plan document, so a restored session keeps
    executing the same plan instead of re-planning. A carrier that names no
    plan document belongs to a pre-0.69.2 session; it is dropped and the
    session stays on the legacy path.
    """
    if "current_plan" not in payload:
        return payload
    migrated = dict(payload)
    carrier = migrated.pop("current_plan")
    if not isinstance(carrier, dict):
        return migrated
    docs = migrated.get("plan_docs")
    if not isinstance(docs, list):
        return migrated
    key = carrier.get("id")
    if key not in {item.get("key") for item in docs if isinstance(item, dict)}:
        return migrated
    moved = {
        "adata_source_preparation_id": carrier.get("adata_source_preparation_id"),
        "bioinformatics_run_scope_id": carrier.get("bioinformatics_run_scope_id"),
        "bioinformatics_settlement_scope_id": carrier.get(
            "bioinformatics_settlement_scope_id"
        ),
        "bound_adata_source": carrier.get("adata_source"),
    }
    updated = []
    for item in docs:
        if isinstance(item, dict) and item.get("key") == key:
            item = dict(item)
            for name, value in moved.items():
                if item.get(name) is None and value is not None:
                    item[name] = value
        updated.append(item)
    migrated["plan_docs"] = updated
    if not migrated.get("execution_plan_key"):
        migrated["execution_plan_key"] = key
    return migrated
