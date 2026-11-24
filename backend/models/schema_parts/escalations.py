"""Durable structured gate escalations."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from .gate_decisions import EscalationQuestion, GateKind
from .mandate import ResearchMandate


class EscalationRequest(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    context: Literal["gate", "batch_review", "mid_batch"] = "gate"
    gate: Optional[GateKind] = None
    gate_instance_id: Optional[str] = None
    dispatch_id: Optional[str] = None
    review_id: Optional[str] = None
    round_number: int = 0
    stage: str = ""
    question: EscalationQuestion
    hard_trigger: Optional[str] = None
    category: Literal["hard", "authority", "judgement"] = "judgement"
    cited_red_lines: List[str] = Field(default_factory=list)
    cited_objective_id: Optional[str] = None
    status: Literal[
        "queued", "open", "answered", "withdrawn", "timed_out"
    ] = "open"
    answer: Optional[Dict[str, Any]] = None
    answer_digest: Optional[str] = None
    decision_id: Optional[str] = None
    answered_by: Optional[Literal["user", "timer"]] = None
    free_text_followup_count: int = 0
    followup_question: Optional[str] = None
    last_free_text_digest: Optional[str] = None
    mode: Literal["legacy", "manual", "tiered"] = "legacy"
    mandate_version: int = 1
    mandate_snapshot: Optional[ResearchMandate] = None
    resolution_phase: Optional[
        Literal["received", "applied", "consumed"]
    ] = None
    result_summary: Optional[Dict[str, Any]] = None
    question_revision: int = 1
    soft_timeout_seconds: Optional[int] = None
    timeout_source: Optional[Literal["soft", "round_wait"]] = None
    timeout_seconds: Optional[int] = None
    captured_round_wait_seconds: Optional[int] = None
    deadline_at: Optional[datetime] = None
    paused_remaining_seconds: Optional[float] = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    answered_at: Optional[datetime] = None
