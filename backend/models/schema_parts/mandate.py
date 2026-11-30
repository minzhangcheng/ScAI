"""Research mandate and autonomy-mode models (Phase 1)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from .gate_decisions import GateKind

DEFAULT_AUTONOMY_MODE = "legacy"


class RedLine(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=2000)


class RunBudget(BaseModel):
    """The one user-owned run-budget configuration."""

    max_additional_cycles: int = 3
    max_direction_rounds: Optional[int] = None
    max_wall_clock_minutes: Optional[int] = None


class RunBudgetUsage(BaseModel):
    """Portable active-time accounting; parked time is not accumulated."""

    accumulated_active_seconds: float = 0.0
    active_since: Optional[datetime] = None
    parked_reasons: dict[str, datetime] = Field(default_factory=dict)
    last_heartbeat_at: Optional[datetime] = None
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    clock_warnings: List[str] = Field(default_factory=list, max_length=20)
    report_frozen_active_seconds: Optional[float] = None
    report_frozen_at: Optional[datetime] = None
    report_frozen_source: Optional[str] = None
    lineage_report_snapshots: dict[str, dict] = Field(default_factory=dict)


class CohortAuthorization(BaseModel):
    """Typed, user-owned permission for exact cohort exclusions/regrouping."""

    allowed_excluded_samples: List[str] = Field(default_factory=list, max_length=500)
    allowed_excluded_groups: List[str] = Field(default_factory=list, max_length=100)
    allowed_regroupings: List[str] = Field(default_factory=list, max_length=100)


class ResearchMandate(BaseModel):
    version: int = 1
    objective_id: str = "objective"
    objective: str = ""
    constraints: List[str] = Field(default_factory=list, max_length=20)
    red_lines: List[RedLine] = Field(default_factory=list, max_length=20)
    reserved_decisions: List[GateKind] = Field(default_factory=list)
    autonomy: Literal["legacy", "manual", "tiered"] = DEFAULT_AUTONOMY_MODE
    soft_escalation_timeout_seconds: int = -1
    # Explicit unattended hard wait (0 starts after durable publication).  None inherits
    # the previous defaults; it never bypasses human authorization of gates.
    unattended_hard_wait_seconds: Optional[int] = Field(
        default=None, ge=0, le=2_147_483_647, strict=True, exclude_if=lambda value: value is None,
    )
    budget: Optional[RunBudget] = None
    cohort_authorization: Optional[CohortAuthorization] = None
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @classmethod
    def has_complete_snapshot(cls, value: object) -> bool:
        # The opt-in timeout is intentionally omitted when disabled. All policy
        # fields present before its introduction are still required for replay.
        required = set(cls.model_fields) - {"unattended_hard_wait_seconds"}
        return isinstance(value, dict) and required <= value.keys()
