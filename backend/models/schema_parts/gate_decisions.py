"""Durable audit records for human/co-PI gate decisions."""
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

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
    lineage_id: str = "main"
    stage: str = ""
    gate_instance_id: Optional[str] = None
    actor: GateActor
    policy_code: Optional[str] = None
    delegated_by: Optional[Literal["user", "timer"]] = None
    mode: Literal["legacy", "manual", "tiered"] = "legacy"
    action: Dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    claim_ids: List[str] = Field(default_factory=list)
    dispatch_id: Optional[str] = None
    escalation_id: Optional[str] = None
    independent_review_id: Optional[str] = None
    reviewer_verdict: Optional[str] = None
    mandate_version: Optional[int] = None
    snapshot_id: Optional[str] = None
    acknowledgement_digests: Dict[str, str] = Field(default_factory=dict)
    reversed_by: Optional[str] = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class EscalationOption(BaseModel):
    label: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    action: Dict[str, Any] = Field(default_factory=dict)


class EscalationQuestion(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    options: List[EscalationOption] = Field(min_length=1, max_length=4)
    recommended: Optional[int] = None
    cited_red_lines: List[str] = Field(default_factory=list, max_length=100)
    cited_objective_id: Optional[str] = Field(default=None, max_length=200)
    why_asking: str = Field(default="", max_length=2000)
    impact_if_wrong: str = Field(default="", max_length=2000)

    @field_validator("recommended", mode="before")
    @classmethod
    def _recommendation_is_an_index(cls, value: Any) -> Any:
        """A boolean (or any non-int) is not an option index.

        Replayed/saved rows can carry ``true`` from a model that confused the
        field with a consent flag; treating it as index 1 would let a timer
        apply a different action than the one the question names.
        """
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value


class GateDecision(BaseModel):
    """Transient output of one nonlegacy gate policy call."""

    gate: GateKind
    outcome: Literal["decide", "escalate"]
    action: Dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    claim_ids: List[str] = Field(default_factory=list)
    question: Optional[EscalationQuestion] = None
    proposed_category: Optional[Literal["authority", "judgement"]] = None
    independent_review_id: Optional[str] = None
    reviewer_verdict: Optional[str] = None
