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
    """Fields only in Phase 1; Phase 4 consumes them."""

    max_additional_cycles: int = 3
    max_direction_rounds: Optional[int] = None
    max_wall_clock_minutes: Optional[int] = None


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
    budget: Optional[RunBudget] = None
    cohort_authorization: Optional[CohortAuthorization] = None
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
