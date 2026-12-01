"""Typed durable state for the text-plan execution loop."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .gate_decisions import EscalationQuestion
from .mandate import ResearchMandate


LoopPhase = Literal["executing", "reviewing", "discussing", "closed", "stopped"]
DispatchKind = Literal["initial", "additional"]
DispatchState = Literal[
    "dispatched", "executing", "parked", "completed", "failed", "cancelled",
]


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DispatchRecord(BaseModel):
    """One durable execution dispatch identity."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    dispatch_id: str
    round_number: int
    budget_scope: str
    stage: str
    plan_id: str
    plan_version: str
    kind: DispatchKind = "initial"
    origin: str = "user"
    reason: str = ""
    counts_toward_budget: bool = False
    state: DispatchState = "dispatched"
    execution_ids: List[str] = Field(default_factory=list)
    result_status: Optional[str] = None
    review_status: str = "pending"
    run_scope_id: Optional[str] = None
    handoff_run_key: Optional[str] = None
    created_at: str = Field(default_factory=_utcnow_iso)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    runtime_resume_available: Optional[bool] = None
    continuation_note: Optional[str] = None
    escalation_id: Optional[str] = None
    review_id: Optional[str] = None
    lineage_id: str = "main"
    outcome_uncertain: bool = False
    mandate_snapshot: ResearchMandate = Field(default_factory=ResearchMandate)


class PendingBatchReview(BaseModel):
    """A recorded batch awaiting or undergoing the mandatory PI review."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    batch_id: str
    dispatch_id: str
    round_number: int
    budget_scope: str
    plan_id: str
    plan_version_text: str = ""
    deliverable_rereview_key: str = ""
    batch: Dict[str, Any] = Field(default_factory=dict)
    review: Dict[str, Any] = Field(default_factory=dict)
    review_id: str = ""
    inspection_rounds: int = 0
    inspection_ids: List[str] = Field(default_factory=list)
    inspection_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    inspected_figure_ids: List[str] = Field(default_factory=list)
    escalation_id: Optional[str] = None
    projected_round_status: Optional[str] = None
    round_status_decision: Dict[str, Any] = Field(default_factory=dict)
    runtime_resume_available: Optional[bool] = None
    design_change: Dict[str, Any] = Field(default_factory=dict)
    mandate_snapshot: ResearchMandate = Field(default_factory=ResearchMandate)
    # Explicit marker because a legitimately captured default policy equals
    # ResearchMandate().  False means migrate an older row once from the
    # then-effective state; True means this review's snapshot is authoritative.
    mandate_captured: bool = False
    # Frozen once at the review boundary (not at dispatch admission).  Legacy
    # batch-review timers inherit this value, so editing the session round
    # wait while the review is running cannot change the inherited wait of
    # this review's later questions.  ``None`` marks an older persisted row
    # whose value must migrate once from the then-effective state on entry.
    round_wait_seconds: Optional[int] = None
    # Durable cursor: only a fully validated final review may fast-return.
    decision_finalized: bool = False
    # True once a stored request_changes decision has been applied by
    # ``apply_text_continuation``. A cold restore must re-apply a decision that
    # was saved without this marker instead of routing straight to planning.
    continuation_applied: bool = False
    proposal_recorded: bool = False
    validated_stages: List[Literal["model", "budget", "design", "readiness"]] = Field(default_factory=list)
    validation_actor: Literal["co_pi", "user", "timer"] = "co_pi"
    accepted_design: Optional[Dict[str, Any]] = None
    proposed_claims: List[Dict[str, Any]] = Field(default_factory=list)
    claim_relations: List[Dict[str, Any]] = Field(default_factory=list)
    consultation_ids: List[str] = Field(default_factory=list)
    last_consultation_id: Optional[str] = None
    independent_review_id: Optional[str] = None
    reviewer_verdict: Optional[str] = None
    # Incremented once whenever a newly returned model proposal is durably
    # stored. User answers and replay do not increment it.
    proposal_revision: int = 0
    # Normalized decision digest of each stored proposal, keyed by its string
    # ``proposal_revision``.  The digest covers the whole decision body, so two
    # ``request_changes`` proposals with different ``requested_change`` text are
    # never treated as the same proposal.  It is written with the revision bump
    # and survives a clear/rebuild of the pending review only through the
    # durable escalation row and batch-review audit.
    proposal_summary: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    # The revision whose proposal the received answer matched exactly, and the
    # revision that answer rewrote.  ``-1`` means "none".  Only an accepted
    # revision may write its proposed claims into the ledger.
    accepted_proposal_revision: int = -1
    rewritten_proposal_revision: int = -1
    # Captured once when this pending review opens its plan-revision gate.
    # Re-entry must not replace it with a later edited mandate.
    revision_mandate_snapshot: Optional[ResearchMandate] = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ReviewContinuation(BaseModel):
    """A durable review continuation decision.  It is the only routing record."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    action: Literal[
        "continue_workflow", "stage2_planning", "end_analysis"
    ]
    origin: str = "co_pi"
    policy_code: Optional[str] = None
    reason: str = ""
    review_available: bool = True
    reviewed_plan_version: str = ""
    review_id: str = ""
    dispatch_id: str = ""
    round_status_decision: Dict[str, Any] = Field(default_factory=dict)
    remaining_limitations: List[str] = Field(default_factory=list)
    withdrawal_reason: str = ""
    pi_recommends_stop: bool = False
    resume_stage: Optional[Literal["stage2"]] = None
    consumed: bool = False


class RoundStopRecommendation(BaseModel):
    """Durable copy of an end-analysis recommendation for the round gate."""

    action: Literal["end_analysis"] = "end_analysis"
    reason: str = ""
    review_id: str = ""
    dispatch_id: str = ""
    resume_stage: Optional[Literal["stage2"]] = None
    consumed: bool = False
    round_number: int = 0
    lineage_id: str = "main"


class PendingDispatchIntent(BaseModel):
    """Approved plan identity that has not yet been admitted as a dispatch."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    dispatch_id: str
    plan_id: str
    plan_version: str
    stage: str
    budget_scope: str
    kind: DispatchKind = "initial"
    origin: str = "co_pi"
    reason: str = ""
    review_id: str = ""
    escalation_id: Optional[str] = None
    cohort_declaration_id: str = ""
    mandate_snapshot: ResearchMandate = Field(default_factory=ResearchMandate)
    runtime_resume_available: Optional[bool] = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class DirectionRoundAdmission(BaseModel):
    """Durable proof that one innovation direction round was admitted."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    id: str
    origin_lineage_id: str = "main"
    round_number: int
    phase: str = "innovation"
    admitted_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    budget_policy_digest: str = ""
    direction_label: str = ""
    plan_id: str = ""
    dispatch_id: str = ""


class SupplementaryCharge(BaseModel):
    """Immutable fact that one supplementary request was admitted.

    The charge is the budget-accounting record only; request execution state
    stays in ``sandbox_state["supplementary_requests_v1"]`` and is linked back
    with ``request_id``.  A charge id is never a dispatch or execution id.
    """

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    id: str
    request_id: str
    decision_id: str = ""
    actor: Literal["user", "co_pi", "timer"] = "co_pi"
    delegated_by: Literal["user", "co_pi", "timer"] = "co_pi"
    gate: str = ""
    gate_instance_id: str = ""
    lineage_id: str = "main"
    round_number: int = 0
    stage: str = "full"
    budget_scope: str = ""
    plan_id: str = ""
    plan_version: str = ""
    dispatch_id: str = ""
    counts_toward_budget: bool = True
    admitted_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    budget_policy_digest: str = ""
    mandate_snapshot: ResearchMandate = Field(default_factory=ResearchMandate)
    run_scope_id: str = ""
    settlement_scope_id: str = ""
    source: str = ""
    # Raw keys that were absent when this charge was loaded from disk.  The
    # charge fields above have defaults, so a missing actor/mandate/scope would
    # otherwise silently become "co-PI with an unlimited policy and a free
    # scope".  The fact is recorded before those defaults apply and survives
    # later saves and loads; admission must verify or repair it, never treat
    # the default as evidence.
    provenance_missing: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _record_raw_provenance_gaps(cls, data: Any) -> Any:
        """Remember fields the raw record did not contain before defaults apply.

        Assignment validation (``validate_assignment``) passes the new field
        value here, not a whole model mapping, so later assignments cannot
        clear or forge this durable evidence.
        """
        if not isinstance(data, dict):
            return data
        values = dict(data)
        missing: List[str] = []
        for name in ("actor", "mandate_snapshot", "budget_scope"):
            if name not in values:
                missing.append(name)
            elif values.get(name) is None:
                # An explicit null carried no policy either; dropping it keeps
                # old exports loadable while preserving the gap as evidence.
                values.pop(name, None)
                missing.append(name)
        if missing:
            known = values.get("provenance_missing")
            merged = [
                str(item) for item in known
            ] if isinstance(known, (list, tuple)) else []
            for name in missing:
                if name not in merged:
                    merged.append(name)
            values["provenance_missing"] = merged
        return values


class BudgetExtension(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    id: str
    budget_scope: str
    round_number: int = 0
    lineage_id: str = "main"
    extra_cycles: int = Field(default=0, ge=0, le=3)
    extra_direction_rounds: int = Field(default=0, ge=0, le=10)
    extra_wall_clock_minutes: int = Field(default=0, ge=0, le=1440)
    limit_kind: Literal["cycles", "direction_rounds", "wall_clock"] = "cycles"
    mandate_version: int = 1
    budget_policy_digest: str = ""
    captured_base_limit: Optional[int] = None
    escalation_id: Optional[str] = None
    review_id: Optional[str] = None
    reason: str = ""
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class BatchReview(BaseModel):
    """One durable audit action in a batch review attempt."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    id: str
    review_attempt_id: str
    dispatch_id: str
    round_number: int
    budget_scope: str
    plan_id: str
    plan_version: str
    actor: Literal["co_pi", "user", "timer"]
    control_action: Literal[
        "close_review", "request_changes", "inspect", "escalate",
        "review_failed", "consult_literature",
    ]
    reasoning: str = ""
    requested_changes: Optional[str] = None
    inspect_ids: List[str] = Field(default_factory=list)
    inspected_figure_ids: List[str] = Field(default_factory=list)
    inspection_rounds: int = 0
    literature_query: Optional[str] = None
    continuation: Optional[str] = None
    round_status: Optional[str] = None
    round_status_reason: str = ""
    round_status_decision: Dict[str, Any] = Field(default_factory=dict)
    proposed_claims: List[Dict[str, Any]] = Field(default_factory=list)
    claim_ids: List[str] = Field(default_factory=list)
    claim_relations: List[Dict[str, Any]] = Field(default_factory=list)
    ledger_warnings: List[str] = Field(default_factory=list)
    literature_consultation_id: Optional[str] = None
    independent_review_id: Optional[str] = None
    reviewer_verdict: Optional[str] = None
    remaining_limitations: List[str] = Field(default_factory=list)
    withdrawal_reason: str = ""
    escalation_id: Optional[str] = None
    mandate_snapshot: ResearchMandate = Field(default_factory=ResearchMandate)
    mandate_version: int = 1
    work_done: List[Dict[str, Any]] = Field(default_factory=list)
    accepted_design: Optional[Dict[str, Any]] = None
    deliverable_coverage: Dict[str, Any] = Field(default_factory=dict)
    review_status: Literal["completed", "failed", "technical_failure"] = "completed"
    review_available: bool = True
    # Bounded record of why a model proposal was narrowed before it was shown
    # (for example filtered escalation options that disabled its timer).  The
    # default keeps older archives loadable; an absent diagnostic means none
    # was recorded, never that everything was accepted.
    review_diagnostics: Dict[str, Any] = Field(default_factory=dict)
    # Present on an audit-only record that preserves the original proposal a
    # received answer replaced.  Such a record is never an approval, retry or
    # closure: consumers exclude ``origin == "proposal_rewrite"``.
    proposal_revision: int = 0
    rewrite_reason: str = ""
    origin: str = "co_pi"
    lineage_id: str = "main"
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class MidBatchPark(BaseModel):
    """A durable executor park with an exact transcript/runtime binding."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    id: str
    park_key: str
    dispatch_id: str
    round_number: int
    stage: str = ""
    lineage_id: str = "main"
    question: EscalationQuestion
    question_revision: int = 1
    question_digest: str = ""
    escalation_id: Optional[str] = None
    checkpoint_name: str = ""
    plan_id: str = ""
    plan_version: str = ""
    runtime_identity: Dict[str, Any] = Field(default_factory=dict)
    answer_checkpoint_name: Optional[str] = None
    checkpoint_answer_digest: Optional[str] = None
    step_count: int = 0
    tool_call_id: str = ""
    executed_tool_ids: List[str] = Field(default_factory=list)
    status: Literal[
        "pending", "answering", "answered", "consumed", "cancelled", "uncertain",
    ] = "pending"
    resolution_phase: Optional[Literal["received", "applied", "consumed"]] = None
    answer_option_index: Optional[int] = None
    answer_action: Dict[str, Any] = Field(default_factory=dict)
    answer_digest: Optional[str] = None
    answer_text: str = ""
    policy_code: Optional[str] = None
    answered_by: Optional[Literal["user", "timer"]] = None
    result_summary: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    answered_at: Optional[datetime] = None
    consumed_at: Optional[datetime] = None


class RoundLoopState(BaseModel):
    """The durable owner of text-plan review, dispatch and stop state."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    phase: LoopPhase = "stopped"
    pending_execution_review: Optional[PendingBatchReview] = None
    execution_review_continuation: Optional[ReviewContinuation] = None
    pending_text_revision_dispatch: Optional[PendingDispatchIntent] = None
    round_stop_recommendation: Optional[RoundStopRecommendation] = None
    user_summary_requested: bool = False
    # Actual owner of a durable Stop & Summarize.  The user's own request keeps
    # user_summary_requested, while a recovered timer/co-PI Stop records its
    # actor here so routing and cancellation never claim the user asked.
    summary_request_origin: Optional[Literal["user", "co_pi", "timer"]] = None
    additional_execution_dispatches: List[DispatchRecord] = Field(default_factory=list)
    supplementary_charges: List[SupplementaryCharge] = Field(default_factory=list)
    budget_extensions: List[BudgetExtension] = Field(default_factory=list)
    direction_round_admissions: List[DirectionRoundAdmission] = Field(
        default_factory=list,
    )
    mid_batch_parks: List[MidBatchPark] = Field(default_factory=list)
    pending_mid_batch_park_id: Optional[str] = None

    @property
    def summary_requested(self) -> bool:
        """Whether any actor asked for a Stop & Summarize."""
        return bool(self.user_summary_requested or self.summary_request_origin)
