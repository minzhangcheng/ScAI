"""Durable claim/evidence ledger and literature consultation records.

The host owns record identity and technical source resolution only.  Scientific
status, stance, strength and rationale are model/user assessments and remain
attributed.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


ClaimScope = Literal["annotation", "direction", "integration"]
ClaimStatus = Literal[
    "candidate", "supported", "refuted", "inconclusive", "withdrawn"
]
ClaimLifecycle = Literal["active", "provisional", "superseded"]
ClaimSourceKind = Literal["batch_review", "synthesis"]
EvidenceKind = Literal[
    "finding", "figure", "table", "score", "literature",
    "pathology", "biochemistry", "cross_modal",
]
AssessedBy = Literal["co_pi", "reviewer", "user"]


class Claim(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    id: str
    text: str
    scope: ClaimScope
    core: bool = False
    direction_key: Optional[str] = None
    status: ClaimStatus = "candidate"
    status_reason: str = ""
    created_round: int
    dispatch_ids: List[str] = Field(default_factory=list)
    lineage_id: str = "main"
    stage: str = ""
    source_kind: ClaimSourceKind = "synthesis"
    source_id: str = ""
    source_claim_key: str = ""
    source_result_identity_key: str = ""
    lifecycle: ClaimLifecycle = "active"
    last_assessed_by: AssessedBy = "co_pi"
    last_assessed_in: str = ""
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)


class EvidenceLink(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    id: str
    claim_id: str
    kind: EvidenceKind
    ref: Dict[str, str] = Field(default_factory=dict)
    source_valid: Optional[bool] = None
    validation_note: str = ""
    stance: Literal["supports", "contradicts", "context"]
    strength: Literal["strong", "moderate", "weak"]
    assessed_by: AssessedBy
    assessed_in: Optional[str] = None
    rationale: str = ""
    lineage_id: str = "main"
    created_at: datetime = Field(default_factory=_utcnow)


class ClaimRelation(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    from_claim: str
    to_claim: str
    relation: Literal["aggregates", "depends_on", "contradicts"]


class LiteratureReference(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    id: str
    source_kind: Literal["direction_search", "literature_report", "consultation"]
    source_id: str
    identity_kind: Literal["pmid", "url", "title"] = "pmid"
    pmid: str = ""
    title: str = ""
    url: str = ""
    year: Optional[str] = None
    authors: List[str] = Field(default_factory=list)
    journal: str = ""
    abstract: str = ""
    direction_id: Optional[str] = None
    round_number: int = 0
    lineage_id: str = "main"
    created_at: datetime = Field(default_factory=_utcnow)


class LiteratureConsultation(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    id: str
    review_id: str
    review_attempt_id: str
    dispatch_id: str
    plan_id: str
    round_number: int
    stage: str = ""
    lineage_id: str = "main"
    attempt_index: int = Field(ge=1, le=2)
    proposal_revision: int = 0
    query: str
    status: Literal[
        "pending", "completed", "partial", "failed", "uncertain", "cancelled",
    ] = "pending"
    summary: str = ""
    reference_ids: List[str] = Field(default_factory=list)
    error: str = ""
    search_mode: str = "pubmed"
    provider: str = "literature"
    started_at: datetime = Field(default_factory=_utcnow)
    finished_at: Optional[datetime] = None
