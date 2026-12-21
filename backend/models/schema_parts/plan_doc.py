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


class PlanStepTick(BaseModel):
    """One full timestamp for a plan step tick.

    The Markdown projection only keeps ``HH:MM``.  Recover needs the full
    instant to tell steps completed before the last saved runtime from steps
    completed after it, even when the paired graph checkpoint lagged behind
    the live session's plan book.
    """

    step: int
    at: datetime


class PlanDoc(BaseModel):
    key: str
    round_number: int
    stage: PlanDocStage
    direction: str = ""
    lineage_id: str = "main"
    status: PlanDocStatus = "draft"
    markdown: str
    revisions: List[PlanRevision] = Field(default_factory=list)
    #: Full tick timestamps; host-internal and never exposed in plan payloads.
    step_ticks: List[PlanStepTick] = Field(default_factory=list)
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
    adata_source_preparation_id: str | None = None
    bioinformatics_run_scope_id: str | None = None
    bioinformatics_settlement_scope_id: str | None = None
    #: Copy of the AnnData source at bind time, used to detect a source change.
    bound_adata_source: AdataSourceSelection | None = None
