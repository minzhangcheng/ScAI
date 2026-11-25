"""Host-owned cohort declarations and direction-discovery preflight records."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
import uuid

from pydantic import BaseModel, ConfigDict, Field


class CohortDeclarationDraft(BaseModel):
    """Model-authored declaration fields only; the host assigns plan identity."""

    model_config = ConfigDict(extra="ignore")

    scope: Literal["full", "subset"] = "full"
    excluded_samples: List[str] = Field(default_factory=list)
    excluded_groups: List[str] = Field(default_factory=list)
    regrouping: Optional[str] = None
    subset_rule: Optional[str] = None


class CohortDeclaration(BaseModel):
    """The one immutable cohort declaration bound to a plan version."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(default_factory=lambda: f"cohort_{uuid.uuid4().hex}")
    plan_id: str
    plan_version: str
    scope: Literal["full", "subset"] = "full"
    excluded_samples: List[str] = Field(default_factory=list)
    excluded_groups: List[str] = Field(default_factory=list)
    regrouping: Optional[str] = None
    subset_rule: Optional[str] = None
    # Host-owned label provenance.  None is the honest "unknown" value for
    # legacy declarations and for sources whose applicable verified maps
    # disagree; it is never inferred from the presence of any other map.
    labels_verified: Optional[bool] = None
    labels_source_changed: Optional[bool] = None
    label_source_maps: List[Dict[str, Any]] = Field(default_factory=list)
    label_universe_digest: Optional[str] = None
    mandate_version: Optional[int] = None
    accepted_by: Optional[Literal["user", "co_pi", "timer"]] = None
    accepted_decision_id: Optional[str] = None
    accepted_escalation_id: Optional[str] = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class DirectionDiscoveryReadiness(BaseModel):
    """Durable technical preflight consumed once by exploration synthesis."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    round_number: int = 0
    lineage_id: str = "main"
    plan_id: str = ""
    status: Literal["ready", "missing"] = "missing"
    assessed_empty: bool = False
    missing: List[str] = Field(default_factory=list)
    raw_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    direction_literature_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    exploration_report: Optional[Dict[str, Any]] = None
    dispatch_id: Optional[str] = None
    source_fingerprint: str = ""
    policy_identity: Dict[str, Any] = Field(default_factory=dict)
    technical_error: Optional[str] = None
    consumed: bool = False
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
