"""Phase 4 durable independent review, readiness and budget records."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from .gate_decisions import GateKind


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class IndependentReviewRecord(BaseModel):
    model_config = {"extra": "ignore", "validate_assignment": True}

    id: str
    attempt_id: str
    review_key: str
    kind: Literal["annotation", "stage1_close", "direction", "core_claim"]
    gate: Optional[GateKind] = None
    gate_instance_id: Optional[str] = None
    review_id: Optional[str] = None
    dispatch_id: Optional[str] = None
    proposal_revision: int = 0
    round_number: int
    stage: str = ""
    lineage_id: str = "main"
    mandate_version: int = 1
    policy_digest: str = ""
    reviewer_enabled_snapshot: bool = True
    proposal_digest: str = ""
    evidence_fingerprint: str = ""
    owner_cursor_digest: str = ""
    source_record_ids: List[str] = Field(default_factory=list)
    status: Literal["pending", "settled", "uncertain", "cancelled"] = "pending"
    reviewer_available: bool = True
    reviewer_model: str = ""
    technical_retries: List[str] = Field(default_factory=list, max_length=2)
    completion_truncated: Optional[bool] = None
    outcome: Optional[Literal[
        "agree", "disagree", "unavailable", "failed", "malformed"
    ]] = None
    reasoning: str = ""
    issues: List[str] = Field(default_factory=list)
    escalation_id: Optional[str] = None
    application_key: Optional[str] = None
    applied: bool = False
    stale_reason: str = ""
    started_at: datetime = Field(default_factory=_utcnow)
    settled_at: Optional[datetime] = None
    applied_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=_utcnow)


class LedgerTriggerRecord(BaseModel):
    model_config = {"extra": "ignore", "validate_assignment": True}

    id: str
    trigger_key: str
    claim_id: str
    evidence_link_ids: List[str] = Field(default_factory=list)
    source_refs: List[Dict[str, str]] = Field(default_factory=list)
    stored_source_valid: List[Optional[bool]] = Field(default_factory=list)
    resolved_source_validity: List[Optional[bool]] = Field(default_factory=list)
    validation_notes: List[str] = Field(default_factory=list)
    round_number: int
    lineage_id: str = "main"
    direction_key: str = ""
    fingerprint: str = ""
    escalation_id: Optional[str] = None
    created_at: datetime = Field(default_factory=_utcnow)


class ConclusionReadiness(BaseModel):
    model_config = {"extra": "ignore", "validate_assignment": True}

    checked_round: int
    lineage_id: str = "main"
    stage: str = ""
    scope: Literal["direction", "integration"] = "direction"
    ready: bool = False
    missing: List[str] = Field(default_factory=list)
    target_claim_ids: List[str] = Field(default_factory=list)
    # Exact synthesis input identities, retained so a gate-time freshness
    # check can reassess the same target/source set after a relation or source
    # material edit without guessing from current global state.
    source_claim_ids: List[str] = Field(default_factory=list)
    source_results: List[dict] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=_utcnow)
    fingerprint: str = ""
