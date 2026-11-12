"""Durable audit records for human/co-PI gate decisions."""
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

GateKind = Literal[
    "plan_review", "plan_revision", "annotation", "direction",
    "round_acceptance", "integration",
]
GateActor = Literal["user", "co_pi", "timer"]


class GateDecisionRecord(BaseModel):
    """Who decided one gate, what was applied, and the snapshot that can undo it."""

    id: str
    gate: GateKind
    round_number: int
    stage: str = ""
    actor: GateActor
    delegated_by: Optional[Literal["user", "timer"]] = None
    mode: Literal["legacy", "manual", "tiered"] = "legacy"
    action: Dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    claim_ids: List[str] = Field(default_factory=list)
    dispatch_id: Optional[str] = None
    escalation_id: Optional[str] = None
    reviewer_verdict: Optional[str] = None
    mandate_version: Optional[int] = None
    snapshot_id: Optional[str] = None
    reversed_by: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
