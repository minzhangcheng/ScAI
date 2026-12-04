"""
Data models for the Multi-Agent Single-Cell Analysis System
"""
from pydantic import (
    BaseModel,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)
from typing import Optional, List, Dict, Any, Literal
from datetime import datetime, timezone
from enum import Enum
import uuid
import asyncio
import logging

logger = logging.getLogger(__name__)

DEFAULT_ROUND_WAIT_SECONDS: int = 300

# How many directions one PI-decide gate may commit to at once. Both gates
# extend max_rounds by exactly the number of directions selected, so an
# ambitious selection multiplies a run's wall clock with nobody having chosen
# that trade. 0 means no ceiling, which is the shipped default: how long a run
# may grow is the operator's call, not a constant's.
DEFAULT_MAX_DIRECTIONS_PER_GATE: int = 0

# Sequencing data type constants
DATA_TYPE_SCRNASEQ = "scRNA-seq"
DATA_TYPE_BULK_RNASEQ = "bulk RNA-seq"

# Module-level lock for async-safe state version increments
_version_lock = asyncio.Lock()

from .schema_parts.round_report import StageReviewReport
from .schema_parts.snapshot_failure import sanitize_snapshot_failure


def _sanitize_snapshot_failure(payload: Dict[str, Any]) -> Any:
    return sanitize_snapshot_failure(payload)


# Implementations live in ./schema_parts/; re-exported here so existing
# importers and tests keep resolving them from this module.
from .schema_parts.enums import (  # noqa: F401
    AgentType,
    MessageRole,
    TaskStatus,
    AnalysisPhase,
    AnalysisPhaseType,
    PlanStage,
    PlanStatus,
    FigureReviewStatus,
)
from .schema_parts.analysis import (  # noqa: F401
    ScoringPlan, ContextBudgetObservation,
    AgentError,
    AgentMessage,
    CodeExecution, BulkInputProfile, MethodDecision,
    AnalysisStep, ScoreDefinitionArtifactRef,
    ScoreDefinition,
    TreatmentGroup,
    SampleCountRecord,
    DataFile,
    GenericUploadReceipt,
    BiochemistryIndicator,
    LiteratureMechanismSignal,
    DataDrivenMechanismProgram,
    LiteratureReport,
    CrossModalEvidenceItem,
    CrossModalMechanismCandidate,
    CrossModalSynthesis,
    DesignMap,
    DesignObservation,
    AnalysisJournal,
    KernelDiff,
    KernelObjectFingerprint,
    KernelWriteEvent,
    ObjectLineage,
    HandoffItem,
    HandoffRecord,
)
from .schema_parts.ledger import (  # noqa: F401
    Claim,
    ClaimLifecycle,
    ClaimRelation,
    ClaimScope,
    ClaimSourceKind,
    ClaimStatus,
    EvidenceKind,
    EvidenceLink,
    LiteratureConsultation,
    LiteratureReference,
)
from .schema_parts.gate_decisions import (  # noqa: F401
    EscalationOption,
    EscalationQuestion,
    GateActor,
    GateDecision,
    GateDecisionRecord,
    GateKind,
)
from .schema_parts.mandate import (  # noqa: F401
    DEFAULT_AUTONOMY_MODE,
    CohortAuthorization,
    RedLine,
    ResearchMandate,
    RunBudget,
    RunBudgetUsage,
)
from .schema_parts.review import (  # noqa: F401
    ConclusionReadiness,
    IndependentReviewRecord,
    LedgerTriggerRecord,
)
from .schema_parts.cohort import (  # noqa: F401
    CohortDeclaration,
    CohortDeclarationDraft,
    DirectionDiscoveryReadiness,
)
from .schema_parts.round_loop import (  # noqa: F401
    BatchReview,
    BudgetExtension,
    DispatchRecord,
    PendingBatchReview,
    PendingDispatchIntent,
    ReviewContinuation,
    RoundLoopState,
    RoundStopRecommendation,
    SupplementaryCharge,
)
from .schema_parts.escalations import EscalationRequest  # noqa: F401
from .schema_parts.session import (  # noqa: F401
    AnnotationCitation,
    ClusterAnnotation,
    AnnotationConfirmationState,
    SelectionEntry,
    DirectionSelectionRecord,
    AnnotationClusterEntry,
    AnnotationRecord,
    AgentRoundCache,
    DetailedReportSegment,
    FigureRequirement,
    AcceptedFoundationStep,
    AcceptedFoundationInventory,
    FoundationReference,
    PlanAnalysisScope,
    PlanStep,
    AnalysisPlan,
    SpeciesTissueQualification,
    DirectionSearchTerm,
    DirectionConceptGroup,
    DirectionExclusionGroup,
    DirectionSearchScope,
    DirectionSearchTask,
    DirectionSearchExecution,
    DirectionArticleInventory,
    DirectionLiteratureExtraction,
    DirectionPIReview,
    DirectionLiteratureInProgress,
    DirectionSearchQuery,
    PubMedArticle,
    PubMedEvidenceItem,
    DirectionLiteratureEvidence,
    ResearchDirectionCandidate,
    DirectionSelectionDecision,
    tolerant_from_llm_dict,
)
from .schema_parts.adata_checkpoints import (  # noqa: F401
    AdataCheckpointRecord,
    AdataLiveBindingRecord,
    AdataSourcePreparation,
    AdataSourceSelection,
    canonical_id_set_digest,
    normalize_id_set,
)
from .schema_parts.outputs import (  # noqa: F401
    ExplorationReport,
    PathologyCoverageRecord,
    RoundResult,
    PublicationFigure,
    LegacyArtifactRecord,
    PublicationTable, FigureRevisionTask, PIDecisionRecord,
    IntegratedReportFigureRef, PendingIntegratedReportGeneration,
    IntegratedReportPublication, IntegratedReportState,
    GraphicAbstract,
    APIRequest,
    APIResponse,
    UploadRequest,
    WebSocketMessage,
)

RestartIntentKind = Literal[
    "cold_plan_decision",
    "cold_plan_review",
    "cold_gate_consumer",
    "cold_answer_redrive",
    "cold_report",
]


class HostAnswerBinding(BaseModel):
    kind: Literal["mid_batch", "run_budget", "integration_conclusion_readiness"]
    escalation_id: str
    answer_digest: str
    question_revision: int
    park_id: Optional[str] = None
    dispatch_id: Optional[str] = None


class RestartIntent(BaseModel):
    """The one durable authority a cold decision leaves behind (§6.1).

    A cold decision (an HTTP answer applied while no workflow consumes it)
    cannot keep its authority in memory.  It commits exactly one of these in
    the same forced save as the decision itself; the target node or gate
    consumes it at *its* first durable commit and leaves PAUSED then.

    ``suspended`` is the user's Pause of an armed intent; a suspended or
    consumed intent authorizes nothing.  ``lifecycle_generation`` and
    ``lineage_id`` bind the intent to the session generation and branch that
    wrote it, so a recreated session or a sibling branch can never inherit it.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    kind: RestartIntentKind
    #: The graph node the reconnect must enter.  Empty means the intent leaves
    #: the entry to the gate cold-recovery router (``resume_cold_gate_owner``).
    target_node: Optional[str] = None
    #: The status written together with the intent (default PAUSED;
    #: ``cold_report`` always writes GENERATING_REPORT).
    target_status: TaskStatus = TaskStatus.PAUSED
    #: The presentation this intent is bound to, when it names one.
    gate: Optional[str] = None
    instance_id: Optional[str] = None
    presentation_revision: Optional[int] = None
    lineage_id: Optional[str] = None
    #: The cold decision record, pending dispatch intent, receipt and
    #: supplementary request the intent points at.
    decision_id: Optional[str] = None
    dispatch_intent_id: Optional[str] = None
    receipt_client_request_id: Optional[str] = None
    supplementary_request_id: Optional[str] = None
    host_answer: Optional[HostAnswerBinding] = None
    #: Ownership.
    lifecycle_generation: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: str = ""
    #: Suspended by an explicit user Pause.
    suspended: bool = False
    suspended_at: Optional[datetime] = None
    suspended_by: Optional[str] = None
    #: Handoff completed (§6.5).  A consumed intent is never authority again.
    consumed_at: Optional[datetime] = None
    consumed_by: Optional[str] = None
    #: Revoked by an explicit Stop.  Unlike consumption (the target handed the
    #: work over), revocation means the user closed the authority before it was
    #: used.  The reason is retained so a reload can explain why work that was
    #: once authorized no longer runs.
    revoked_at: Optional[datetime] = None
    revoked_by: Optional[str] = None
    revoke_reason: str = ""
    #: Monotonic revision of this intent's own payload.
    revision: int = 1


class AnalysisState(BaseModel):
    """Complete state of an analysis session"""

    @model_validator(mode="before")
    @classmethod
    def _open_persisted_secrets(cls, value):
        """Decrypt credentials emitted by the matching state serializer."""
        if isinstance(value, dict):
            from backend.utils.secret_redaction import open_analysis_state_payload

            payload = open_analysis_state_payload(value)
            if payload.get("snapshot_failure") is not None:
                payload = dict(payload)
                payload["snapshot_failure"] = _sanitize_snapshot_failure(payload)
            return payload
        return value

    @model_serializer(mode="wrap")
    def _seal_persisted_secrets(self, handler):
        """Ensure model_dump/checkpoint/snapshot payloads never contain raw keys."""
        from backend.utils.secret_redaction import seal_analysis_state_payload

        payload = seal_analysis_state_payload(handler(self))
        if payload.get("snapshot_failure") is not None:
            payload = dict(payload)
            payload["snapshot_failure"] = _sanitize_snapshot_failure(payload)
        return payload

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    lifecycle_generation: int = 0
    scai_version: Optional[str] = None
    # For a restored session: the signed source snapshot's application version.
    # Provenance only; it never selects compatibility behavior.
    restore_source_scai_version: Optional[str] = None
    name: str = "Untitled Analysis"
    user_id: str = Field(..., min_length=1)  # Owner user ID (required, non-empty)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)

    # State version control for synchronization
    state_version: int = 0
    last_sync_timestamp: datetime = Field(default_factory=datetime.now)

    # Status
    status: TaskStatus = TaskStatus.PENDING
    pre_pause_status: Optional[TaskStatus] = None
    current_round: int = 0
    max_rounds: int = 3  # User-configurable maximum rounds
    original_max_rounds: Optional[int] = Field(default=None)  # Preserved during stop to avoid clobbering max_rounds
    round_wait_seconds: int = DEFAULT_ROUND_WAIT_SECONDS  # Countdown seconds between rounds (-1=manual, 0=no wait)
    max_directions_per_gate: int = DEFAULT_MAX_DIRECTIONS_PER_GATE  # 0 = no ceiling
    plan_review_wait_seconds: int = -1
    auto_approve_plans: bool = False
    allow_partial_report: bool = False
    partial_report_requested_at: Optional[datetime] = None
    waiting_input_started_at: Optional[datetime] = None

    # Two-phase workflow state
    analysis_phase: AnalysisPhase = AnalysisPhase.EXPLORATION
    annotation_state: Optional[AnnotationConfirmationState] = None
    annotation_gate_metrics: Dict[str, int | float] = Field(default_factory=dict)
    exploration_report: Optional[ExplorationReport] = None
    user_chosen_direction: Optional[str] = None  # User's chosen direction for innovation phase (backward compat)
    current_round_direction: str = ""  # Active direction for current innovation round (preserved after user_chosen_direction is consumed)

    @field_validator("current_round_direction", mode="before")
    @classmethod
    def _coerce_none_round_direction(cls, v):
        return "" if v is None else v

    @model_validator(mode="after")
    def _fill_mandate_objective(self):
        if (
            not self.research_mandate.objective
            and self.initial_instruction
            and int(getattr(self.research_mandate, "version", 1) or 1) <= 1
        ):
            self.research_mandate.objective = self.initial_instruction
        return self

    # Multi-direction workflow
    user_chosen_directions: List[Dict[str, Any]] = Field(default_factory=list)
    # Each dict: {"direction": str, "notes": str, "is_custom": bool, "candidate_index": int|None}
    directions_queue: List[Dict[str, Any]] = Field(default_factory=list)
    # Remaining directions to process (popped one by one)
    multi_direction_correlation: Optional[str] = None
    integration_cycle: int = 0
    max_integration_cycles: int = 3
    pending_integration: bool = False
    active_direction_batch: List[Dict[str, Any]] = Field(default_factory=list)
    last_integrated_round: int = 0
    integration_gate_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    direction_selection_records: List[DirectionSelectionRecord] = Field(default_factory=list)
    annotation_record: Optional[AnnotationRecord] = None
    annotation_supplementary_requests: List[str] = Field(default_factory=list)
    # Durable audit trail for the five human/co-PI gates and internal
    # correlation for the gate instance that is currently being presented.
    # Both fields are serialized; neither is exposed through _API_KEY_MAP.
    gate_decision_records: List[GateDecisionRecord] = Field(default_factory=list)
    pending_gate_context: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    research_mandate: ResearchMandate = Field(default_factory=ResearchMandate)
    independent_reviewer_enabled: bool = False
    independent_reviews: List[IndependentReviewRecord] = Field(default_factory=list)
    ledger_triggers: List[LedgerTriggerRecord] = Field(default_factory=list)
    budget_usage: RunBudgetUsage = Field(default_factory=RunBudgetUsage)
    escalations: List[EscalationRequest] = Field(default_factory=list)
    # Keep the Stop decision after its former restart intent has been replaced.
    stop_decisions: List[Dict[str, Any]] = Field(default_factory=list)
    integration_gate_literature_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    integration_reports: List[str] = Field(default_factory=list)
    final_report_requested: bool = False

    def consume_final_report_request(self) -> bool:
        """Atomically read-and-clear the one-shot final-report request flag."""
        requested = bool(self.final_report_requested)
        self.final_report_requested = False
        return requested

    # Correlation analysis result for multi-direction mode
    exploration_report_html_path: Optional[str] = None
    # Path to exploration report HTML file
    annotation_report_html_path: Optional[str] = None
    integration_report_html_path: Optional[str] = None
    # Path to annotation context report HTML file

    # Incremental detailed report segments (built at each HITL point)
    stage_review_reports: List[StageReviewReport] = Field(default_factory=list)
    detailed_report_segments: List[DetailedReportSegment] = Field(default_factory=list)
    detailed_report_html_path: Optional[str] = None

    last_restored_snapshot_id: Optional[str] = None  # Tracks which snapshot was last restored (for parent chain)
    # Durable first-round restore provenance; survives routing consume until
    # the canonical RoundResult records it (then consume_restore_provenance).
    restore_provenance_snapshot_id: Optional[str] = None
    last_snapshot_id: Optional[str] = None  # Lineage head: id of the most recently created/restored snapshot, used as the forward parent
    restore_start_intent: Optional[
        Literal["explicit_start", "completed_reanalysis"]
    ] = None
    restore_resume_phase: Optional[str] = None
    restore_resume_kind: Optional[Literal["graph_node", "semantic_gate", "terminal"]] = None
    restore_resume_node: Optional[str] = None
    restore_resume_gate: Optional[str] = None
    # Verified frozen WorkflowState for graph-node restore (internal; excluded from API)
    restore_resume_workflow_state: Optional[Dict[str, Any]] = None
    restore_branch_id: Optional[str] = None
    restore_branch_label: Optional[str] = None
    # Immediate source lineage captured before a decision snapshot restore
    # assigns the new child branch. Internal report provenance; not an API key.
    restore_source_lineage_id: Optional[str] = None
    # Exact unfinished dispatch/review source identities captured before a
    # restore changes the active lineage.  Preserved across later restores so a
    # grandchild keeps precisely the inherited work (never a whole-parent
    # whitelist).
    inherited_record_bindings: List[Dict[str, Any]] = Field(default_factory=list)
    # T3: the single durable authority a cold decision writes (§6.1).  It is
    # additive to the round-2 evidence chain (§3.7) and never replaces it.
    # Internal: excluded from _API_KEY_MAP on purpose.
    restart_intent: Optional[RestartIntent] = None
    # Old cold approvals whose dispatch intent could not be proven when the
    # user explicitly resumed (§6.5.5 case 3).  A quarantined row can never be
    # dispatched again; the plan is reopened for an explicit decision instead.
    quarantined_dispatch_intents: List[Dict[str, Any]] = Field(default_factory=list)

    # Snapshot runtime consistency (Stage 1 foundation safety).
    # "complete": kernel runtime matches restored business state.
    # "unavailable": restored without a consistent runtime; forward resume is blocked.
    # "intentionally_kept": user override kept a mismatched live runtime (risk accepted).
    runtime_restore_status: Literal["complete", "unavailable", "intentionally_kept"] = "complete"
    runtime_restore_warning: Optional[str] = None
    # Set when a run is started specifically to recompute a kernel that is gone
    # (the usual cause is an import without runtime state). Consumed by the
    # bioinformatics data context so the agent reloads its inputs instead of
    # referencing variables from a session it can no longer see.
    runtime_recompute_pending: bool = False

    # Audit reason when a session is terminated (e.g. snapshot_failure).
    termination_reason: Optional[str] = None

    # Retired-subsystem blockers. Nothing writes these any more; they are
    # declared so a session persisted by an older build still parses and
    # `sanitize_legacy_state` can clear them on load. Dropping the fields
    # instead would leave such a session WAITING_INPUT on a reason no dialog
    # answers. Spec 4.6.
    snapshot_failure: Optional[Dict[str, Any]] = None
    snapshot_transaction: Optional[Dict[str, Any]] = None
    skip_required_snapshot_phase: Optional[str] = None

    # Recovery failure marker: set when journal recovery fails, blocks mutations
    recovery_blocked: bool = False

    report_generation_id: Optional[str] = None
    # §6.8.2: the durable report generation record.  The report task registry is
    # per-process, so this record is what a restart reads to decide whether the
    # generation it would publish is already running (adopt it, never mint a
    # second id) or already completed (publish nothing).  Internal bookkeeping;
    # not part of _API_KEY_MAP.
    report_generation: Optional[Dict[str, Any]] = None
    # Keep terminal results across subsequent approvals and re-analysis.
    partial_report_receipts: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    # Also a retired-subsystem blocker; see snapshot_failure above.
    pending_required_snapshot: Optional[Dict[str, Any]] = None
    # Durable handoff from a bounded detailed-report LLM intervention. Once
    # armed, a restarted workflow must bypass the failed upstream and finish
    # with the deterministic report-content fallback.
    detailed_report_fallback_pending: bool = False

    # Collaborative analysis planning
    current_plan: Optional[AnalysisPlan] = None
    plan_dialogue_history: List[Dict[str, Any]] = Field(default_factory=list)  # PI↔生信对话记录
    # New sessions explicitly write "text"; the default is the legacy/read-only
    # value so sessions saved before Phase 2 load without migration.
    plan_format: Literal["structured", "text"] = "structured"
    plan_versions: List[AnalysisPlan] = Field(default_factory=list)
    cohort_declarations: List[CohortDeclaration] = Field(default_factory=list)
    batch_reviews: List[BatchReview] = Field(default_factory=list)
    round_loop: RoundLoopState = Field(default_factory=RoundLoopState)
    direction_discovery_readiness: Optional[DirectionDiscoveryReadiness] = None
    accepted_foundation_inventories: List[AcceptedFoundationInventory] = Field(
        default_factory=list, max_length=8
    )

    # Initial inputs
    initial_instruction: str = ""

    # Species identification (global, visible to all agents)
    species: str = ""
    species_resolved: bool = False
    species_genes_validated: bool = False
    species_input_info: Optional[Dict[str, Any]] = None

    # Agent messages history
    messages: List[AgentMessage] = Field(default_factory=list)
    context_budget_observations: List[ContextBudgetObservation] = Field(default_factory=list, max_length=20)
    # Realtime messages for WebSocket (persisted for session restoration)
    realtime_messages: List["WebSocketMessage"] = Field(default_factory=list)
    # Code execution history (for reproducibility)
    code_history: List[CodeExecution] = Field(default_factory=list)
    bulk_input_profiles: List[BulkInputProfile] = Field(default_factory=list)
    method_decisions: List[MethodDecision] = Field(default_factory=list)
    # Comprehensive analysis log (ALL steps with agent reasoning, chronological)
    analysis_log: List[AnalysisStep] = Field(default_factory=list)

    # Treatment groups and uploaded data (multi-group, multi-sample)
    treatment_groups: List[TreatmentGroup] = Field(default_factory=list)
    data_files: List[DataFile] = Field(default_factory=list)
    biochemistry_indicators: List[BiochemistryIndicator] = Field(default_factory=list)
    # Literature reports
    literature_reports: List[LiteratureReport] = Field(default_factory=list)
    # Claim/evidence ledger. Host identity and technical source validity are
    # separate from model/user scientific status.
    claims: List[Claim] = Field(default_factory=list)
    evidence_links: List[EvidenceLink] = Field(default_factory=list)
    claim_relations: List[ClaimRelation] = Field(default_factory=list)
    literature_references: List[LiteratureReference] = Field(default_factory=list)
    literature_consultations: List[LiteratureConsultation] = Field(default_factory=list)
    # Replaced score definitions are archived here; score_definitions remains
    # the current-only list used by existing consumers.
    score_definition_history: List[ScoreDefinition] = Field(default_factory=list)

    # Resolved label of the literature model(s) actually used (DR vs PubMed), for the report
    literature_actual_model: Optional[str] = None
    # Round results
    round_results: List[RoundResult] = Field(default_factory=list)
    current_round_cache: Optional[AgentRoundCache] = None

    # AnnData checkpoint lineage catalog. These fields are persisted in
    # session.json and graph checkpoints but are intentionally excluded from
    # the default public session payload (_API_KEY_MAP); in particular
    # blob_relative_path is Host-internal.
    adata_checkpoints: List[AdataCheckpointRecord] = Field(default_factory=list)
    active_adata_checkpoint_id: Optional[str] = None
    active_adata_lineage_id: Optional[str] = None
    adata_checkpoint_sequence: int = 0
    adata_source_preparations: List[AdataSourcePreparation] = Field(default_factory=list)
    adata_live_bindings: List[AdataLiveBindingRecord] = Field(default_factory=list)
    # Host-internal accumulator for not-yet-settled executor attempt IDs.
    bioinformatics_settlement_attempt_ids: Dict[str, List[str]] = Field(
        default_factory=dict
    )
    # Figure rendering attempts are audit metadata, never analytical evidence.
    figure_attempt_execution_ids: Dict[str, List[str]] = Field(
        default_factory=dict
    )

    # Data-driven mechanism programs captured across rounds
    data_driven_mechanism_programs: List[DataDrivenMechanismProgram] = Field(default_factory=list)

    # Final summary
    final_summary: Optional[str] = None

    # Publication-quality outputs
    publication_figures: List[PublicationFigure] = Field(default_factory=list)
    # ``None`` means the session was persisted before artifact registration was
    # enforced.  New session factories explicitly stamp the current version;
    # deserialization must not guess from mtimes or today's application version.
    artifact_registry_version: Optional[int] = None
    legacy_artifacts: List[LegacyArtifactRecord] = Field(default_factory=list)
    publication_tables: List[PublicationTable] = Field(default_factory=list)
    figure_revision_tasks: List[FigureRevisionTask] = Field(default_factory=list)
    # PI guidance issued after plan approval. Figure review reads applicable
    # records so a later decision cannot be silently replaced by stale plan text.
    pi_decision_records: List[PIDecisionRecord] = Field(default_factory=list)
    invalidated_artifact_stems: List[str] = Field(default_factory=list)
    graphic_abstract: Optional[GraphicAbstract] = None
    integrated_report: Optional[str] = None  # Integrated report with figure/table references
    # Versioned authority for new reports. ``integrated_report`` remains a
    # compatibility mirror for clients and sessions predating this contract.
    integrated_report_state: IntegratedReportState = Field(
        default_factory=IntegratedReportState
    )

    # Score definitions (methodology tracking for report transparency)
    score_definitions: List[ScoreDefinition] = Field(default_factory=list)
    # Monotonic session audit: at least one mandatory evidence gate exhausted
    # its retry ceiling and was force-released.
    evidence_gate_degraded: bool = False
    evidence_gate_findings: List[Dict[str, Any]] = Field(default_factory=list)
    # Replicate counts measured from the data, one record per
    # (group, data_type). Supersedes TreatmentGroup.sample_count wherever a
    # record exists; consumers resolve these per modality.
    detected_sample_counts: List[SampleCountRecord] = Field(default_factory=list)
    # Host-inferred sample/group designs from profiling. Persisted with the
    # session; maps are used even when verification is incomplete.
    design_maps: List[DesignMap] = Field(default_factory=list)
    # Durable lineage, bounded Supervisor handoffs and idempotency records.
    # Kernel state is never stored here.
    analysis_journal: AnalysisJournal = Field(default_factory=AnalysisJournal)
    # How many execution-driven plan revisions each lineage/round/stage/logical
    # task has already spent. The revision cycle bypasses check_convergence, so
    # this counter is the only thing bounding it; see
    # MAX_EXECUTION_REVISION_ATTEMPTS. Legacy "<round>:<stage>" keys are
    # migrated by backend.workflow.helpers.
    execution_revision_attempts: Dict[str, int] = Field(default_factory=dict)
    # Explicit logical task identity. Empty derives from the active direction;
    # a replacement plan UUID deliberately does not reset the budget.
    execution_revision_task_key: Optional[str] = None
    # Stable identities for bounded execution attempts. The active map is keyed
    # by the revision-budget context; the ledger records the pre-request identity
    # and the save-boundary outcome so a replay cannot spend the budget twice.
    execution_attempt_active: Dict[str, str] = Field(default_factory=dict)
    execution_attempt_last: Dict[str, str] = Field(default_factory=dict)
    execution_attempt_ledger: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict
    )
    # Why a legacy revision count could not be attributed to the current
    # lineage/round/stage/task, and which conservative value was used.
    execution_revision_notes: List[Dict[str, Any]] = Field(default_factory=list)
    # One independent, Host-owned repair of technical Innovation scope identity
    # fields. It is never part of the executor revision budget.
    plan_scope_correction_attempts: Dict[str, int] = Field(default_factory=dict)
    # Consecutive host-rejected cohort declarations, keyed by the stable
    # lineage/round/stage/task correction key.  Reset by a successful approval;
    # the model gets bounded correction rounds before the gate asks the user.
    plan_declaration_rejections: Dict[str, int] = Field(default_factory=dict)
    # Bounded user grants for a Host lineage replan, keyed by the stable
    # lineage/round/stage correction key.  This lives on AnalysisState because
    # undeclared graph-state keys are dropped between LangGraph nodes; keeping
    # it in ``state`` let the "replan at most once" limit reset on every pass.
    plan_lineage_replans: Dict[str, int] = Field(default_factory=dict)
    # Bounded user grants for one more cohort-declaration correction after the
    # consecutive rejection budget is spent, same stable key.
    plan_declaration_grants: Dict[str, int] = Field(default_factory=dict)
    # Durable evidence-gap disclosure. Set when approval must wait for a real
    # source instead of asking a model to invent the missing Round 1 identity.
    foundation_evidence_pending: Optional[Dict[str, Any]] = None
    plan_scope_approval_records: List[Dict[str, Any]] = Field(default_factory=list)

    # Scoring plans frozen before their results were known. register_score cites
    # one of these; the handler re-hashes the panel to detect post-hoc revision.
    scoring_plans: List[ScoringPlan] = Field(default_factory=list)

    # Post-execution review records, one per audited bioinformatics execution.
    # Carries the plan-versus-evidence audit and, when a supplementary pass ran,
    # its plan and outcome. Keyed by a deterministic attempt id so node retry and
    # snapshot restore reuse a completed review instead of paying for it twice.
    post_execution_reviews: List[Dict[str, Any]] = Field(default_factory=list)
    plan_evidence_reconciliations: List[Dict[str, Any]] = Field(default_factory=list)
    # Agent prompts (can be customized per session)
    custom_prompts: Dict[str, str] = Field(default_factory=dict)
    # Agent models (can be customized per session)
    custom_models: Dict[str, str] = Field(default_factory=dict)
    
    # Agent temperatures (can be customized per session)
    custom_temperatures: Dict[str, float] = Field(default_factory=dict)

    # Per-agent LLM server overrides (agent_name -> {"llm_base_url": ..., "api_key": ...})
    agent_server_configs: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    # P2-11: Session-configurable DEG significance thresholds.
    # Different research domains use different cutoffs (e.g. tumor heterogeneity uses |logFC|>0.5).
    deg_thresholds: Dict[str, float] = Field(
        default_factory=lambda: {"logfc": 1.0, "padj": 0.05}
    )

    # Agent vision capability settings (agent_name -> bool, True = supports vision)
    agent_vision_settings: Dict[str, bool] = Field(default_factory=dict)

    # Literature agent configuration
    literature_config: Dict[str, Any] = Field(default_factory=lambda: {
        "mode": "pubmed_llm",                 # deep_research | gemini_deep_research | pubmed_llm
        "deep_research_model": "o4-mini-deep-research",
        "deep_research_llm_base_url": "",    # Separate LLM server for deep research (optional)
        "deep_research_api_key": "",         # Separate API key for deep research (optional)
        "google_api_key": "",                # For Gemini Deep Research mode
        "pubmed_email": "",                  # For PubMed mode (NCBI requirement)
        "max_search_rounds": 20,             # Max iterative search rounds
    })
    literature_search_cache: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    # In-progress PI-directed direction search checkpoints.  The key is a
    # stable gate identity (phase/round/candidate batch/policy).  This is
    # intentionally additive and empty for old sessions.
    direction_literature_in_progress: Dict[str, "DirectionLiteratureInProgress"] = Field(
        default_factory=dict
    )
    environment_api_notes: Dict[str, str] = Field(default_factory=dict)
    
    # Chat messages (PI Agent free-form chat, separate from workflow)
    chat_messages: List[Dict[str, Any]] = Field(default_factory=list)
    # Chat-owned execution/review cycles, separate from round review identities.
    chat_analysis_reviews: List[Dict[str, Any]] = Field(default_factory=list)

    # Sandbox state (for potential restoration)
    sandbox_state: Optional[Dict[str, Any]] = Field(
        default_factory=lambda: {"runtime_revision": 0, "saved_runtime_revision": 0}
    )
    pause_warning: Optional[Literal["runtime_not_persisted"]] = None
    runtime_persistence: Dict[str, Any] = Field(default_factory=lambda: {
        "status": "stale",
        "current_revision": 0,
        "saved_revision": 0,
        "dirty_since": None,
        "last_saved_at": None,
        "last_restored_at": None,
        "last_failed_at": None,
        "failed_variables": [],
        "error_summary": None,
        "requires_recompute": False,
        "recompute_variables": [],
        "recommended_action": None,
        "commit_source": None,
        "runtime_digest": None,
        "budget_violations": [],
        "top_offenders": [],
    })
    
    # Config snapshot
    config_snapshot: Optional[Dict[str, Any]] = None
    
    # Human intervention support
    pending_human_input: Optional[str] = None  # Human message waiting to be processed
    pending_uploaded_files: List[Dict[str, Any]] = Field(default_factory=list)  # Files uploaded with human input
    # Idempotency receipts for generic attachments.  Generic files are stored
    # but are never analysis inputs, so they cannot be receipted on a DataFile
    # (T4 §7.3 rule 1b).  Sessions written before the contract simply have none.
    generic_upload_receipts: List[GenericUploadReceipt] = Field(
        default_factory=list
    )
    human_input_requested: bool = False  # Whether system is waiting for human input
    human_messages: List[Dict[str, Any]] = Field(default_factory=list)  # History of human interventions

    # LLM failure user intervention
    wait_input_reason: Optional[str] = None    # Pending HITL gate identifier.
    llm_failure_info: Optional[Dict[str, Any]] = None
    # llm_failure_info keys when set:
    #   "agent": str       — agent name (e.g. "pathology")
    #   "model": str       — model identifier
    #   "llm_server": str  — base URL
    #   "error": str       — error message
    #   "node_name": str   — workflow node name
    #   "generation": int  — monotonic counter

    agent_disabled_info: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Info about a disabled core agent the workflow is waiting on. "
                    "Keys: agent (str), node_name (str), generation (int).",
    )

    # Error tracking for parallel analysis
    agent_errors: List[AgentError] = Field(default_factory=list)

    _API_KEY_MAP: Dict[str, str] = {
        "id": "session_id",
        "user_id": "user_id",
        "name": "name",
        "status": "status",
        "current_round": "current_round",
        "max_rounds": "max_rounds",
        "round_wait_seconds": "round_wait_seconds",
        "independent_reviewer_enabled": "independent_reviewer_enabled",
        "max_directions_per_gate": "max_directions_per_gate",
        "waiting_input_started_at": "waiting_input_started_at",
        "created_at": "created_at",
        "updated_at": "updated_at",
        "initial_instruction": "initial_instruction",
        "treatment_groups": "treatment_groups",
        "data_files": "data_files",
        "biochemistry_indicators": "biochemistry_indicators",
        "round_results": "round_results",
        "final_summary": "final_summary",
        "analysis_phase": "analysis_phase",
        # The annotation gate is rebuilt from this on reload; the
        # annotation_confirmation message alone is too lossy to rely on
        # (replay window, stream cap, snapshot restore all drop it).
        "annotation_state": "annotation_state",
        "annotation_gate_metrics": "annotation_gate_metrics",
        "realtime_messages": "messages",
        "custom_prompts": "custom_prompts",
        "custom_models": "custom_models",
        "custom_temperatures": "custom_temperatures",
        "deg_thresholds": "deg_thresholds",
        "state_version": "state_version",
        "last_sync_timestamp": "last_sync_timestamp",
        "current_plan": "current_plan",
        "plan_dialogue_history": "plan_dialogue_history",
        "plan_format": "plan_format",
        "plan_versions": "plan_versions",
        "batch_reviews": "batch_reviews",
        "cohort_declarations": "cohort_declarations",
        "agent_errors": "agent_errors",
        "runtime_persistence": "runtime_persistence",
        "pause_warning": "pause_warning",
        "evidence_gate_degraded": "evidence_gate_degraded",
        "evidence_gate_findings": "evidence_gate_findings",
        "detected_sample_counts": "detected_sample_counts",
        "publication_figures": "publication_figures",
        "publication_tables": "publication_tables",
        "bulk_input_profiles": "bulk_input_profiles", "method_decisions": "method_decisions",
        "figure_revision_tasks": "figure_revision_tasks",
        "graphic_abstract": "graphic_abstract",
        "integrated_report": "integrated_report",
        "integrated_report_state": "integrated_report_state",
        "species": "species",
        "species_resolved": "species_resolved",
        "species_genes_validated": "species_genes_validated",
        "species_input_info": "species_input_info",
        # Pending HITL gates must be part of the authoritative load response.
        # WebSocket state_sync delivery is best-effort and cannot be the only
        # way a refreshed client learns how to reopen an intervention dialog.
        "wait_input_reason": "wait_input_reason",
        "llm_failure_info": "llm_failure_info",
        "agent_disabled_info": "agent_disabled_info",
        "literature_config": "literature_config",
        "runtime_restore_status": "runtime_restore_status",
        "runtime_restore_warning": "runtime_restore_warning",
        "restore_branch_id": "restore_branch_id",
        "termination_reason": "termination_reason",
        "snapshot_failure": "snapshot_failure",
        "snapshot_transaction": "snapshot_transaction",
        "pending_required_snapshot": "pending_required_snapshot",
        "detailed_report_fallback_pending": "detailed_report_fallback_pending",
        "research_mandate": "research_mandate",
        "escalations": "escalations",
        "gate_decision_records": "gate_decision_records",
    }

    def public_gate_protocol(
        self,
        *,
        live: Optional[bool] = None,
        reason_cache: Optional[dict] = None,
    ) -> Dict[str, Any]:
        from backend.services.supplementary_authority import (
            merge_resume_projection, supplementary_resume_projection,
        )

        protocol = self._native_gate_protocol(
            live=live, reason_cache=reason_cache,
        )
        if not (self.sandbox_state or {}).get("supplementary_requests_v1"):
            return protocol
        projection = supplementary_resume_projection(self, live=False)
        if projection and live is not False:
            projection["resume_required"] = False
        return merge_resume_projection(protocol, projection)

    def _native_gate_protocol(
        self, *, live: Optional[bool] = None,
        reason_cache: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """Computed, non-authoritative protocol readiness for UI controls.

        ``live`` says whether a consumer workflow exists; a received answer
        needs a Resume only when nobody will consume it (``resume_required``).
        """
        contexts = self.pending_gate_context or {}
        pointer = contexts.get("_active") if isinstance(contexts, dict) else None
        # Observation only (§3.5): the page distinguishes a technical PAUSED
        # (one consumer is authorized; reconnect starts it) from a user PAUSED.
        # The intent itself stays the only authority.
        from backend.services.restart_intent import active_restart_intent

        restart_intent = active_restart_intent(self)
        restart_fields = {
            "restart_pending": restart_intent is not None,
            "restart_gate": (
                restart_intent.gate if restart_intent is not None else None
            ),
            "restart_kind": (
                restart_intent.kind if restart_intent is not None else None
            ),
        }
        gate = None
        context: Dict[str, Any] = {}
        if isinstance(pointer, dict):
            gate = pointer.get("gate")
            candidate = contexts.get(gate) if gate else None
            if isinstance(candidate, dict) and (
                candidate.get("instance_id") == pointer.get("instance_id")
            ):
                context = candidate
        if not context:
            return {"gate": None, "instance_id": None, "mode": None,
                    "ready": False, "question_revision": None,
                    "presentation_revision": None, "plan_id": None,
                    "wait_seconds": None, "deadline_at": None,
                    "remaining_seconds": None, "hard_wait": False,
                    "hard_wait_reason": "", "trigger_code": "",
                    "trigger_detail": "", "trigger_input_digest": "",
                    "requires_explicit_user": False, "paused": False,
                    "presentation_ready": False,
                    "origin_required": True,
                    "timing_source": "",
                    "answer_state": "", "resume_required": False,
                    "pending_answer": None, "client_request_id": None,
                    "state_version": int(self.state_version or 0),
                    "lineage_id": str(self.restore_branch_id or "main"),
                    **restart_fields}
        instance_id = context.get("instance_id")
        open_row = next(
            (
                row
                for row in (self.escalations or [])
                if row.status == "open"
                and row.gate == gate
                and row.gate_instance_id == instance_id
            ),
            None,
        )
        paused_remaining = context.get("paused_remaining_seconds")
        remaining: Optional[float] = None
        if paused_remaining is not None:
            try:
                remaining = max(0.0, float(paused_remaining))
            except (TypeError, ValueError):
                remaining = None
        elif context.get("deadline_at"):
            try:
                deadline = datetime.fromisoformat(
                    str(context["deadline_at"]).replace("Z", "+00:00")
                )
                if deadline.tzinfo is None:
                    deadline = deadline.replace(tzinfo=timezone.utc)
                remaining = max(
                    0.0,
                    (deadline - datetime.now(timezone.utc)).total_seconds(),
                )
            except (TypeError, ValueError):
                remaining = None
        # The receipt owner is the single source for "received, not applied"
        # and applied/withdrawn results.  Imported lazily: models must not
        # depend on services at module import time.
        try:
            from backend.services.gate_receipts import answer_projection

            answer_projection_data = answer_projection(self, gate)
        except Exception:
            answer_projection_data = {}
        answer_state = str(
            answer_projection_data.get("answer_state") or ""
        )
        from backend.services.gate_presentation import sample_conflict_hints
        from backend.services.research_mandate import blocking_reasons
        return {
            "gate": gate,
            "instance_id": instance_id,
            "mode": context.get("mode", "legacy"),
            "ready": (
                open_row is not None
                and not open_row.publication_pending
                and bool(context.get("protocol_ready"))
            ),
            "question_revision": (
                open_row.question_revision if open_row is not None else None
            ),
            "presentation_revision": context.get("presentation_revision"),
            "plan_id": (
                context.get("presentation_plan_id") or context.get("plan_id")
            ),
            "wait_seconds": context.get("wait_seconds"),
            "deadline_at": context.get("deadline_at"),
            "remaining_seconds": remaining,
            "hard_wait": bool(context.get("hard_wait")),
            "hard_wait_reason": str(context.get("hard_wait_reason") or ""),
            "trigger_code": str(context.get("trigger_code") or ""),
            "trigger_detail": str(context.get("trigger_detail") or "")[:1800],
            "sample_conflicts": sample_conflict_hints(self, gate),
            "reasons": blocking_reasons(
                self, open_row or {**context, "gate": gate},
                cache=reason_cache,
            ),
            "trigger_input_digest": str(
                context.get("trigger_input_digest") or ""
            ),
            "requires_explicit_user": bool(
                context.get("requires_explicit_user")
            ),
            "paused": paused_remaining is not None,
            "presentation_ready": bool(
                context.get("presentation_prepared")
            ),
            "origin_required": bool(context.get("origin_required")),
            "timing_source": str(context.get("timing_source") or ""),
            "answer_state": answer_state,
            # A consumer (live workflow) will apply the receipt; only a cold
            # refresh needs to start one via /resume.
            "resume_required": bool(
                answer_state == "answer_received" and live is False
                and self.status != TaskStatus.PAUSED
            ),
            "pending_answer": answer_projection_data.get("pending_answer"),
            "client_request_id": answer_projection_data.get(
                "client_request_id"
            ),
            "state_version": int(self.state_version or 0),
            "lineage_id": str(self.restore_branch_id or "main"),
            **restart_fields,
        }

    # --- Data helper methods ---

    def get_files_by_section(self, section: str) -> List[DataFile]:
        """Get all data files for a section (pathology/sequencing/biochemistry)"""
        return [f for f in self.data_files if f.section == section]

    def get_files_by_group(self, group_id: Optional[str], section: Optional[str] = None) -> List[DataFile]:
        """Get data files for a specific group, optionally filtered by section"""
        files = [f for f in self.data_files if f.group_id == group_id]
        if section:
            files = [f for f in files if f.section == section]
        return files

    def has_sequencing_data(self) -> bool:
        """Check if any sequencing data is uploaded"""
        return any(f.section == "sequencing" for f in self.data_files)

    def has_bulk_rnaseq(self) -> bool:
        """Check if bulk RNA-seq data is available"""
        return any(f.data_type == DATA_TYPE_BULK_RNASEQ for f in self.get_files_by_section("sequencing"))

    def has_scrnaseq(self) -> bool:
        """Check if scRNA-seq data is available"""
        return any(f.data_type == DATA_TYPE_SCRNASEQ for f in self.get_files_by_section("sequencing"))

    def get_group_by_id(self, group_id: Optional[str]) -> Optional[TreatmentGroup]:
        """Lookup a treatment group by ID"""
        if group_id is None:
            return None
        for g in self.treatment_groups:
            if g.id == group_id:
                return g
        return None

    def build_experimental_design_summary(self) -> str:
        """Generate a text description of the experimental design for agent prompts."""
        from collections import Counter
        if not self.treatment_groups:
            # Check if there are ungrouped files
            if self.data_files:
                parts = ["Experimental Design: No groups defined (ungrouped data)"]
                for section in ["pathology", "sequencing", "biochemistry"]:
                    section_files = self.get_files_by_section(section)
                    if section_files:
                        types = Counter(f.data_type for f in section_files)
                        parts.append(f"  {section}: {dict(types)}")
                return "\n".join(parts)
            return "No experimental groups or data defined."

        # Counts measured from the data, one per (group, data_type). Where a
        # record exists it is the operative number: the declared count is a
        # user's statement that nothing verified, and this very string is what
        # carried an unverified "3 sample(s)" into a plan step's acceptance
        # condition that the data could never satisfy.
        detected_by_group: Dict[Any, List[Any]] = {}
        for record in (self.detected_sample_counts or []):
            if record.group_id is None:
                continue
            detected_by_group.setdefault(record.group_id, []).append(record)

        parts = [f"Experimental Design: {len(self.treatment_groups)} group(s)"]
        for g in sorted(self.treatment_groups, key=lambda x: x.order):
            found = detected_by_group.get(g.id) or []
            usable = [r for r in found if r.detected_count >= 1]
            # Computed once and shown after either branch below: a group can
            # have records that are ALL undetermined, and that must still show
            # up here -- otherwise it looks indistinguishable from a group
            # detection never touched, which is the gap this feature exists to
            # close.
            undetermined = [r for r in found if r.detected_count < 1]
            if usable:
                per_type = ", ".join(
                    f"{r.data_type}: {r.detected_count}"
                    for r in sorted(usable, key=lambda r: r.data_type)
                )
                line = (f"  - {g.name} (declared {g.sample_count} sample(s); "
                        f"detected by modality [{per_type}]): {g.description}")
                # r.conflicts is fixed at detection time, but sample_count can be
                # edited afterward with no round or profiling guard (PUT
                # /session/{id}/groups/{id}) -- comparing against the stored flag
                # can show a conflict that a later correction already resolved, or
                # miss one a later edit just introduced. Recompute live instead.
                if any(r.detected_count != g.sample_count for r in usable):
                    line += (f"  [CONFLICT: user declared {g.sample_count}; "
                             f"the detected counts above are authoritative]")
                parts.append(line)
            else:
                parts.append(
                    f"  - {g.name} ({g.sample_count} sample(s)): {g.description}")
            if undetermined:
                parts.append("    undetermined: " + ", ".join(
                    r.data_type for r in undetermined))
            group_files = self.get_files_by_group(g.id)
            for section in ["pathology", "sequencing", "biochemistry"]:
                section_files = [f for f in group_files if f.section == section]
                if section_files:
                    types = Counter(f.data_type for f in section_files)
                    parts.append(f"    {section}: {dict(types)}")

        # Also show ungrouped data. These are FILE counts, while the per-group
        # block above is SAMPLE counts. A file carrying no group label of its
        # own can still hold samples that were detected and attributed to those
        # groups -- a merged count matrix whose columns split three-and-three is
        # exactly that. Printed side by side without the distinction, "bulk
        # RNA-seq: 3", "bulk RNA-seq: 3" and "bulk RNA-seq: 1" read as a seventh
        # unidentified sample, and rounds were spent planning provenance work to
        # establish the identity of a sample that does not exist.
        ungrouped = self.get_files_by_group(None)
        if ungrouped:
            parts.append("  - Files with no group label of their own "
                         "(file counts, not sample counts):")
            # Imported here, not at module scope: models must not depend on
            # services. SampleCountRecord.data_type is written from a model's own
            # words while DataFile.data_type is the stored upload type, so "loom"
            # and "scRNA-seq" are one modality spelled two ways — every other
            # comparison of the two goes through this function, and a raw string
            # comparison makes the note below vanish silently instead.
            from ..services.sample_design import canonical_modality

            grouped_modalities = {
                (record.section, canonical_modality(record.section, record.data_type))
                for record in (self.detected_sample_counts or [])
                if record.group_id is not None and record.detected_count >= 1
            }
            # A modality that ALSO has detected samples no group could claim is
            # exactly where an unlabelled file may hold a real unidentified
            # sample. The sentence below asserts a fact, so it is withheld there
            # rather than contradicting the "not safely assignable" line printed
            # a few lines down — which is the one the planner must act on.
            unresolved_modalities = {
                (record.section, canonical_modality(record.section, record.data_type))
                for record in (self.detected_sample_counts or [])
                if record.group_id is None and record.detected_count >= 1
            }
            attributed: List[str] = []
            for section in ["pathology", "sequencing", "biochemistry"]:
                section_files = [f for f in ungrouped if f.section == section]
                if section_files:
                    types = Counter(f.data_type for f in section_files)
                    parts.append(f"    {section}: {dict(types)}")
                    attributed.extend(
                        t for t in types
                        if (section, canonical_modality(section, t))
                        in grouped_modalities
                        and (section, canonical_modality(section, t))
                        not in unresolved_modalities
                    )
            if attributed:
                parts.append(
                    "    Samples inside these files are already counted in the "
                    "groups above for: " + ", ".join(sorted(set(attributed)))
                    + ". The file carries no group label; it is not an "
                    "additional unidentified sample."
                )
        ungrouped_counts = [
            record for record in (self.detected_sample_counts or [])
            if record.group_id is None
        ]
        if ungrouped_counts:
            rendered = ", ".join(
                f"{record.data_type}: "
                f"{record.detected_count if record.detected_count >= 1 else 'undetermined'}"
                for record in sorted(ungrouped_counts, key=lambda r: r.data_type)
            )
            parts.append(
                "    detected counts not safely assignable to groups: " + rendered
            )

        # Show biochemistry indicators summary
        if self.biochemistry_indicators:
            parts.append(f"  Biochemistry indicators: {len(self.biochemistry_indicators)} manual entries")

        return "\n".join(parts)

    async def increment_version(self):
        """Atomically increment state version for synchronization

        Uses a module-level async lock to ensure safe increment in concurrent async environments.
        """
        async with _version_lock:
            self.state_version += 1
            self.last_sync_timestamp = datetime.now()
            self.updated_at = datetime.now()

    def add_error(self, agent: AgentType, error_type: str, message: str,
                  details: Optional[str] = None) -> AgentError:
        """Add a structured error record"""
        error = AgentError(
            agent=agent,
            error_type=error_type,
            message=message,
            details=details,
            round_number=self.current_round
        )
        self.agent_errors.append(error)
        self.updated_at = datetime.now()
        return error

    def get_unresolved_errors(self) -> List[AgentError]:
        """Get all unresolved errors"""
        return [e for e in self.agent_errors if not e.resolved]

    def get_errors_by_agent(self, agent: AgentType) -> List[AgentError]:
        """Get errors for a specific agent"""
        return [e for e in self.agent_errors if e.agent == agent]

    def resolve_error(self, error_id: str, resolution: Optional[str] = None):
        """Mark an error as resolved"""
        for error in self.agent_errors:
            if error.id == error_id:
                error.resolved = True
                error.resolution = resolution
                self.updated_at = datetime.now()
                break

    def add_message(self, agent: AgentType, role: MessageRole, content: str, **metadata):
        """Add a message to history"""
        msg = AgentMessage(
            agent=agent,
            role=role,
            content=content,
            metadata=metadata
        )
        self.messages.append(msg)
        self.updated_at = datetime.now()
        return msg
    
    def get_agent_messages(self, agent: AgentType) -> List[AgentMessage]:
        """Get all messages for a specific agent"""
        return [m for m in self.messages if m.agent == agent]
    
    def get_latest_round(self) -> Optional[RoundResult]:
        """Get the latest round result"""
        if self.round_results:
            return self.round_results[-1]
        return None
    
    def should_stop(self, convergence_rounds: int = 2) -> bool:
        """Check if analysis should stop based on convergence"""
        if len(self.round_results) < convergence_rounds:
            return False

        # Check if last N rounds had no new findings
        recent_rounds = self.round_results[-convergence_rounds:]
        return all(not r.new_findings for r in recent_rounds)

    @staticmethod
    def _serialize_dialogue_history(history: list) -> list:
        """Serialize plan dialogue history, converting nested datetime objects."""
        def _convert(value):
            if hasattr(value, 'isoformat'):
                return value.isoformat()
            if isinstance(value, dict):
                return {k: _convert(v) for k, v in value.items()}
            if isinstance(value, list):
                return [_convert(v) for v in value]
            return value

        return [_convert(entry) if isinstance(entry, dict) else entry for entry in history]

    def _bounded_plan_version_projection(self) -> list[dict]:
        from backend.models.plan_text import derive_overview, plan_body

        result = []
        for plan in list(self.plan_versions or [])[-20:]:
            body = plan_body(plan)
            result.append({
                "id": plan.id,
                "status": str(plan.status),
                "stage": str(plan.stage),
                "approved_by": plan.approved_by,
                "revision_of": plan.revision_of,
                "change_explanation": plan.change_explanation,
                "revision_reason": plan.revision_reason,
                "overview": (plan.overview or derive_overview(body))[:240],
                "created_at": plan.created_at,
                "approved_at": plan.approved_at,
                "body_length": len(body),
                "deliverables": [item.model_dump(mode="json") for item in plan.deliverables],
                "plan_format": "text" if body else "structured",
            })
        return result

    def _bounded_batch_review_projection(self) -> list[dict]:
        from backend.services.lineage_visibility import record_visible_for_state

        result = []
        visible_reviews = [
            review for review in (self.batch_reviews or [])
            if str(getattr(review, "origin", "") or "") != "proposal_rewrite"
            and record_visible_for_state(review, self)
        ]
        for review in visible_reviews[-20:]:
            result.append({
                "id": review.id,
                "review_attempt_id": review.review_attempt_id,
                "dispatch_id": review.dispatch_id,
                "round_number": review.round_number,
                "plan_id": review.plan_id,
                "plan_version": review.plan_version,
                "actor": review.actor,
                "control_action": review.control_action,
                "reasoning": review.reasoning[:1200],
                "requested_changes": (
                    review.requested_changes[:1200]
                    if review.requested_changes else None
                ),
                "continuation": review.continuation,
                "round_status": review.round_status,
                "escalation_id": review.escalation_id,
                "review_status": review.review_status,
                "review_available": review.review_available,
                "lineage_id": review.lineage_id,
                "created_at": review.created_at,
            })
        return result

    def _bounded_cohort_projection(self) -> list[dict]:
        result = []
        for declaration in list(self.cohort_declarations or [])[-20:]:
            result.append({
                "id": declaration.id,
                "plan_id": declaration.plan_id,
                "plan_version": declaration.plan_version,
                "scope": declaration.scope,
                "excluded_samples": list(declaration.excluded_samples)[:200],
                "excluded_groups": list(declaration.excluded_groups)[:100],
                "regrouping": declaration.regrouping,
                "subset_rule": declaration.subset_rule,
                "labels_verified": declaration.labels_verified,
                "labels_source_changed": declaration.labels_source_changed,
                "label_universe_digest": declaration.label_universe_digest,
                "label_source_maps": list(declaration.label_source_maps)[:20],
                "mandate_version": declaration.mandate_version,
                "accepted_by": declaration.accepted_by,
                "created_at": declaration.created_at,
            })
        return result

    def batch_summaries(self, *, round_number: Optional[int] = None) -> list[dict]:
        """Compact per-round batch summaries shared by load, sync and routes."""
        from backend.services.execution_cycles import (
            additional_cycles_limit,
            additional_cycles_used,
            dispatch_records,
        )
        from backend.services.lineage_visibility import record_visible_for_state

        target_round = (
            int(round_number)
            if round_number is not None
            else int(self.current_round or 0)
        )
        reviews_by_dispatch: Dict[str, Any] = {}
        for review in self.batch_reviews or []:
            if int(review.round_number or 0) != target_round:
                continue
            if str(getattr(review, "origin", "") or "") == "proposal_rewrite":
                # Audit-only proposal preservation, never a batch decision.
                continue
            if not record_visible_for_state(review, self):
                continue
            reviews_by_dispatch[str(review.dispatch_id or "")] = review
        declarations = {
            str(item.id): item for item in (self.cohort_declarations or [])
        }
        result = []
        for record in dispatch_records(self, round_number=target_round):
            if not record_visible_for_state(record, self):
                continue
            dispatch_id = str(record.dispatch_id or "")
            review = reviews_by_dispatch.get(dispatch_id)
            plan = next(
                (
                    item for item in [self.current_plan, *self.plan_versions]
                    if item is not None and str(item.id) == str(record.plan_id)
                ),
                None,
            )
            declaration = None
            if plan is not None and getattr(plan, "cohort_declaration_id", None):
                declaration = declarations.get(str(plan.cohort_declaration_id))
            result.append({
                "dispatch_id": dispatch_id,
                "round_number": record.round_number,
                "budget_scope": record.budget_scope,
                "stage": record.stage,
                "plan_id": record.plan_id,
                "plan_version": record.plan_version,
                "kind": record.kind,
                "origin": record.origin,
                "state": record.state,
                "result_status": record.result_status,
                "review_status": record.review_status,
                "review_action": review.control_action if review else None,
                "review_actor": review.actor if review else None,
                "review_continuation": review.continuation if review else None,
                "review_reasoning": (
                    review.reasoning[:600] if review else ""
                ),
                "declaration": (
                    {
                        "id": declaration.id,
                        "scope": declaration.scope,
                        "excluded_samples": list(declaration.excluded_samples)[:40],
                        "excluded_groups": list(declaration.excluded_groups)[:20],
                        "regrouping": declaration.regrouping,
                    }
                    if declaration else None
                ),
                "additional_execution_cycles_used": additional_cycles_used(
                    self, budget_scope=record.budget_scope
                ),
                "additional_execution_cycles_limit": additional_cycles_limit(
                    self, budget_scope=record.budget_scope,
                    mandate=record.mandate_snapshot,
                ),
                "lineage_id": record.lineage_id,
            })
        return result

    def public_batch_review_projection(self) -> Optional[Dict[str, Any]]:
        """One owned batch-review question for the existing decision UI."""
        from backend.services.escalations import (
            batch_review_context_key, batch_review_row_for_pending,
        )

        pending = getattr(self.round_loop, "pending_execution_review", None)
        row = batch_review_row_for_pending(self)
        if pending is None or row is None:
            return None
        if row.status in {"answered", "timed_out"} and row.resolution_phase == "consumed":
            return None
        context = (self.pending_gate_context or {}).get(
            batch_review_context_key(
                str(row.dispatch_id or ""), str(row.review_id or ""),
            )
        )
        if not isinstance(context, dict):
            return None
        if context.get("terminal_recorded") or context.get("stop_recorded"):
            return None
        return {
            "ready": row.status == "open" and context.get("ready") is True and not row.publication_pending,
            "escalation_id": row.id,
            "gate_instance_id": row.gate_instance_id,
            "dispatch_id": str(row.dispatch_id or ""),
            "review_id": str(row.review_id or ""),
            "round_number": int(row.round_number or 0),
            "stage": str(row.stage or ""),
            "status": row.status,
            "question_revision": row.question_revision,
            "question": row.question.model_dump(mode="json"),
            "followup_question": row.followup_question,
            "deadline_at": (
                row.deadline_at.isoformat() if row.deadline_at else None
            ),
        }

    def public_mid_batch_park_projection(self) -> Optional[Dict[str, Any]]:
        """One owned mid-batch question for the existing decision UI."""
        loop = self.round_loop
        pointer = getattr(loop, "pending_mid_batch_park_id", None)
        if not pointer:
            return None
        park = next(
            (
                item for item in (loop.mid_batch_parks or [])
                if str(item.id) == str(pointer)
            ),
            None,
        )
        if park is None or park.status not in {
            "pending", "answering", "answered",
        }:
            return None
        row = next(
            (
                item for item in (self.escalations or [])
                if str(item.id) == str(park.escalation_id or "")
            ),
            None,
        )
        if row is None or row.status not in {"open", "queued", "answered", "timed_out"}:
            return None
        if row.resolution_phase == "consumed":
            return None
        summary = row.result_summary or {}
        return {
            "ready": summary.get("phase") == "ready" and row.status == "open" and not row.publication_pending,
            "escalation_id": row.id,
            "park_id": park.id,
            "dispatch_id": str(park.dispatch_id or ""),
            "round_number": int(park.round_number or 0),
            "stage": str(park.stage or ""),
            "status": row.status,
            "park_status": park.status,
            "question_revision": int(row.question_revision or 0),
            "question_digest": str(park.question_digest or ""),
            "question": row.question.model_dump(mode="json"),
            "followup_question": row.followup_question,
            "deadline_at": (
                row.deadline_at.isoformat() if row.deadline_at else None
            ),
        }

    def public_loop_projection(self) -> Dict[str, Any]:
        """Bounded loop display state; never exposes the full dossier."""
        from backend.services.execution_cycles import (
            additional_cycles_limit,
            additional_cycles_used,
            current_budget_scope,
            dispatch_records,
        )
        from backend.services.plan_format import is_structured_read_only
        from backend.services.gate_decisions import active_gate_context, gate_mandate_policy
        from backend.services.lineage_visibility import (
            current_lineage_id, record_visible_for_state,
        )
        from backend.services.run_budget import check_run_budget
        from backend.services.supplementary_budget import (
            gate_supplementary_scope, is_terminal_supplementary_status, is_valid_budget_scope,
            supplementary_charges,
        )

        loop = self.round_loop
        pending = loop.pending_execution_review
        scope = current_budget_scope(self)
        lineage = current_lineage_id(self)
        revision = loop.pending_text_revision_dispatch
        gate, gate_data = active_gate_context(self)
        waiting_for_supplement = (
            gate in {"annotation", "direction", "round_acceptance"}
            and self.status in {TaskStatus.WAITING_ANNOTATION, TaskStatus.WAITING_INPUT, TaskStatus.PAUSED}
            and not gate_data.get("presentation_resolved")
            and not gate_data.get("terminal_recorded")
        )
        restricted_gate = bool(waiting_for_supplement and gate_data.get("supplementary_budget_blocked"))
        gate_policy = gate_mandate_policy(self, gate) if waiting_for_supplement else None
        if gate_policy is not None:
            _, scope, _ = gate_supplementary_scope(self, gate)

        # An admitted supplementary request is paced by the policy and scope
        # frozen on its charge.  While it is still running, the page shows that
        # same allowance instead of re-deriving one from the latest mandate.
        active_charge = None
        request_map = (getattr(self, "sandbox_state", None) or {}).get(
            "supplementary_requests_v1"
        )
        if isinstance(request_map, dict):
            live_charges = []
            charges_by_id = {
                str(charge.id or ""): charge
                for charge in supplementary_charges(self)
            }
            for record in request_map.values():
                if not isinstance(record, dict):
                    continue
                if is_terminal_supplementary_status(record.get("status")):
                    continue
                charge = charges_by_id.get(str(record.get("charge_id") or ""))
                if charge is None or not record_visible_for_state(charge, self):
                    continue
                if charge.provenance_missing or not is_valid_budget_scope(charge.budget_scope):
                    continue
                live_charges.append(charge)
            if live_charges:
                same_scope = [
                    charge for charge in live_charges
                    if str(charge.budget_scope) == scope
                ]
                active_charge = (same_scope or live_charges)[-1]
        if active_charge is not None:
            scope = str(active_charge.budget_scope)

        scope_records = [
            record for record in dispatch_records(self, budget_scope=scope)
            if record_visible_for_state(record, self)
        ]
        used = additional_cycles_used(self, budget_scope=scope)
        budget_mandate = self.research_mandate
        budget_source = "current_mandate"
        if active_charge is not None:
            budget_mandate = active_charge.mandate_snapshot
            budget_source = "supplementary_charge"
        elif gate_policy is not None:
            budget_mandate = gate_policy
            budget_source = "gate_mandate"
        elif revision is not None and str(revision.budget_scope) == scope:
            budget_mandate = revision.mandate_snapshot
            budget_source = "pending_intent"
        elif scope_records:
            budget_mandate = scope_records[-1].mandate_snapshot
            budget_source = "captured_dispatch"
        limit = additional_cycles_limit(
            self, budget_scope=scope, mandate=budget_mandate,
        )
        has_dispatch = bool(scope_records) or active_charge is not None or gate_policy is not None
        plan = self.current_plan
        stop = loop.round_stop_recommendation
        read_only = is_structured_read_only(self)
        _budget_issues: List[Dict[str, Any]] = []
        if budget_mandate is not None:
            budget_identity = (lineage, int(self.current_round or 0))
            if active_charge is not None:
                budget_identity = (
                    str(active_charge.lineage_id or lineage),
                    int(active_charge.round_number or 0),
                )
            try:
                _budget_issues = check_run_budget(
                    self,
                    mandate=budget_mandate,
                    admission_identity=budget_identity,
                    new_direction=False,
                ) or []
            except Exception:
                _budget_issues = []
        return {
            "round_number": int(self.current_round or 0),
            "lineage_id": lineage,
            "phase": loop.phase,
            "pending_review_dispatch_id": (
                pending.dispatch_id if pending is not None else None
            ),
            "pending_review_status": (
                str((pending.review or {}).get("control_action") or "")
                if pending is not None else None
            ),
            "pending_review_escalation_id": (
                pending.escalation_id if pending is not None else None
            ),
            "additional_execution_cycles_used": used if has_dispatch else None,
            "additional_execution_cycles_limit": limit if has_dispatch else None,
            "budget_scope": scope if has_dispatch else None,
            "budget_mandate_version": (
                int(getattr(budget_mandate, "version", 0) or 0)
                if has_dispatch else None
            ),
            "budget_source": budget_source if has_dispatch else None,
            "gate_supplementary_blocked": restricted_gate,
            "wall_clock_exhausted": restricted_gate or any(
                str(issue.get("limit_kind") or "") == "wall_clock" for issue in _budget_issues
            ),
            "budget_blocked_codes": [
                str(issue.get("code") or "") for issue in _budget_issues[:4]
            ],
            "current_plan_id": getattr(plan, "id", None),
            "current_plan_stage": getattr(plan, "stage", None),
            "current_plan_approved_by": getattr(plan, "approved_by", None),
            "user_summary_requested": bool(loop.user_summary_requested),
            "pending_revision": (
                {
                    "dispatch_id": revision.dispatch_id,
                    "plan_id": revision.plan_id,
                    "stage": revision.stage,
                    "kind": revision.kind,
                }
                if revision is not None else None
            ),
            "round_stop_recommendation": (
                {
                    "action": stop.action,
                    "resume_stage": stop.resume_stage,
                    "reason": stop.reason[:600],
                }
                if stop is not None and not stop.consumed else None
            ),
            "read_only": read_only,
            "structured_notice": (
                "This session contains a legacy structured plan and cannot run "
                "new analysis. Results, reports, exports and snapshots remain "
                "available."
                if read_only else None
            ),
            "batch_summaries": self.batch_summaries(),
        }

    def to_api_dict(self, *, strip_message_base64=None, include_messages: bool = True, live: Optional[bool] = None) -> dict:
        """Serialize state for the load_session API response.

        Uses model_dump(mode="json") as baseline, then applies snake_case →
        camelCase key renaming via _API_KEY_MAP and special transformations.
        Fields not in _API_KEY_MAP are excluded from the API response.

        ``live`` tells the gate projection whether a consumer workflow exists.
        A cold load must report ``resume_required`` truthfully, otherwise a
        refreshed page waits for a consumer that will never start.
        """
        dumped = self.model_dump(
            mode="json",
            exclude=None if include_messages else {"realtime_messages"},
        )

        # One projection, one reason evaluation per exact question.  The memo
        # lives only for this response: a later request re-verifies, and expiry
        # consumption or recovery never sees it.
        reason_cache: dict = {}
        result = {}
        for field_name, api_key in self._API_KEY_MAP.items():
            if field_name not in dumped:
                continue
            val = dumped[field_name]
            if field_name == "treatment_groups":
                result[api_key] = self._serialize_treatment_groups(val)
            elif field_name == "data_files":
                result[api_key] = self._serialize_data_files(val)
            elif field_name == "biochemistry_indicators":
                result[api_key] = self._serialize_biochemistry_indicators(val)
            elif field_name == "detected_sample_counts":
                result[api_key] = self._serialize_detected_sample_counts(val)
            elif field_name == "round_results":
                lineage_id = self.restore_branch_id or "main"
                if self.restore_branch_id and not any(
                    (item.get("lineage_id") or "main") == lineage_id
                    for item in val
                ):
                    legacy_source = self._legacy_restore_source_lineage()
                    if legacy_source:
                        lineage_id = legacy_source
                result[api_key] = self._serialize_round_results(
                    val,
                    lineage_id=lineage_id,
                )
            elif field_name == "agent_errors":
                result[api_key] = self._serialize_agent_errors(val)
            elif field_name == "publication_figures":
                result[api_key] = self._serialize_publication_figures(
                    val,
                    lineage_id=(self.restore_branch_id or "main"),
                )
            elif field_name == "publication_tables":
                result[api_key] = self._serialize_publication_tables(
                    val,
                    lineage_id=(self.restore_branch_id or "main"),
                    state=self,
                )
            elif field_name == "graphic_abstract":
                result[api_key] = self._serialize_graphic_abstract(val)
            elif field_name == "plan_dialogue_history":
                result[api_key] = self._serialize_dialogue_history(self.plan_dialogue_history)
            elif field_name == "plan_versions":
                result[api_key] = self._bounded_plan_version_projection()
            elif field_name == "escalations":
                from backend.services.escalations import escalation_projection
                result[api_key] = [
                    escalation_projection(self, row, reason_cache=reason_cache)
                    for row in self.escalations
                ]
            elif field_name == "batch_reviews":
                result[api_key] = self._bounded_batch_review_projection()
            elif field_name == "cohort_declarations":
                result[api_key] = self._bounded_cohort_projection()
            elif field_name == "literature_config":
                from backend.utils.settings_provider import AgentSettingsProvider
                result[api_key] = AgentSettingsProvider.mask_literature_config(val)
            elif field_name == "realtime_messages":
                if include_messages:
                    result[api_key] = self._serialize_messages(strip_message_base64)
            else:
                result[api_key] = val

        from backend.services.report.stage_reviews import latest_stage_review_url
        result["exploration_report_url"] = latest_stage_review_url(self, "stage2")
        result["annotation_report_url"] = latest_stage_review_url(self, "stage1")
        result["integration_report_url"] = (
            f"/api/session/{self.id}/integration-report/html"
            if getattr(self, 'integration_report_html_path', None) else None
        )
        result["detailed_report_url"] = (
            f"/api/session/{self.id}/detailed-report/html"
            if getattr(self, 'detailed_report_html_path', None) else None
        )
        result["gate_protocol"] = self.public_gate_protocol(
            live=live, reason_cache=reason_cache,
        )
        from backend.services.plan_format import is_structured_read_only
        result["plan_read_only"] = is_structured_read_only(self)
        result["round_loop_public"] = self.public_loop_projection()
        result["batch_summaries"] = self.batch_summaries()
        result["batch_review_public"] = self.public_batch_review_projection()
        result["mid_batch_public"] = self.public_mid_batch_park_projection()
        from backend.services.review_history import bounded_review_projection
        result["unified_review_history"] = bounded_review_projection(
            self,
            lineage_id=(self.restore_branch_id or "main"),
            limit=8,
        )
        return result

    def _legacy_restore_source_lineage(self) -> Optional[str]:
        """Resolve only the unambiguous pre-clone restored-session shape."""
        target = self.restore_branch_id or ""
        if not target or not self.last_restored_snapshot_id:
            return None
        if self.restore_source_lineage_id:
            return self.restore_source_lineage_id

        lineages: set[str] = set()
        for records in (
            self.round_results,
            self.publication_figures,
            self.publication_tables,
            self.code_history,
        ):
            for record in records or []:
                lineage = str(getattr(record, "lineage_id", None) or "main")
                if lineage == target:
                    return None
                lineages.add(lineage)
        return next(iter(lineages)) if len(lineages) == 1 else None

    @staticmethod
    def _serialize_treatment_groups(groups):
        return [
            {"id": g["id"], "name": g["name"], "description": g["description"],
             "sampleCount": g["sample_count"], "order": g["order"]}
            for g in groups
        ]

    @staticmethod
    def _serialize_data_files(files):
        return [
            {"id": f["id"], "filename": f["filename"], "filePath": f["file_path"],
             "section": f["section"], "dataType": f["data_type"],
             "groupId": f["group_id"], "sampleNumber": f["sample_number"],
             "description": f["description"], "timestamp": f["timestamp"]}
            for f in files
        ]

    @staticmethod
    def _serialize_biochemistry_indicators(indicators):
        return [
            {"id": r["id"], "indicator": r["indicator"], "value": r["value"], "unit": r["unit"],
             "origin": r["origin"],
             "referenceRange": r["reference_range"], "interpretation": r["interpretation"],
             "groupId": r["group_id"], "sampleNumber": r["sample_number"],
             "sourceGroupLabel": r["source_group_label"], "provenanceNotes": r["provenance_notes"]}
            for r in indicators
        ]

    @staticmethod
    def _serialize_detected_sample_counts(records):
        return [
            {"groupId": r["group_id"], "groupName": r["group_name"], "section": r["section"],
             "dataType": r["data_type"], "detectedCount": r["detected_count"],
             "declaredCount": r["declared_count"], "method": r["method"],
             "evidence": r["evidence"], "conflicts": r["conflicts"]}
            for r in records
        ]

    @staticmethod
    def _serialize_round_results(results, *, lineage_id: str = "main"):
        def _simplify_candidates(cms):
            if not cms:
                return []
            # Same 5 fields as CrossModalMechanismCandidate.to_summary_dict().
            # Per-field defaults match the Pydantic model defaults.
            _SUMMARY_DEFAULTS = {
                "theme": "", "mechanism_statement": "",
                "confidence": "low",
                "relation_to_current_direction": "uncovered",
                "report_recommendation": "future_direction",
            }
            return [{k: c.get(k, v) for k, v in _SUMMARY_DEFAULTS.items()}
                    for c in (cms.get("candidates") or [])]

        return [
            {"round": r["round_number"], "pi_summary": r["pi_summary"],
             "report_segment_id": r.get("report_segment_id"),
             "phase": r.get("phase", "exploration"),
             "pathology_findings": r["pathology_findings"],
             "pathology_coverage": r.get("pathology_coverage", []),
             "bioinformatics_findings": r["bioinformatics_findings"],
             "biochemistry_findings": r["biochemistry_findings"],
             "literature_findings": r["literature_findings"],
             "literature_source_types": r.get("literature_source_types", []),
             "next_steps": r["next_steps"], "conflicts": r["conflicts"],
             "cross_modal_candidates": _simplify_candidates(r.get("cross_modal_synthesis")),
             "integration_report_summary": r.get("integration_report_summary", ""),
             "integration_candidates": r.get("integration_candidates", []),
             "round_status": r.get("round_status", "completed"),
             "evidence_status": r.get("evidence_status", "empty"),
             "direction_coverage_eligible": r.get("direction_coverage_eligible"),
             "bioinformatics_evidence_verified": r.get("bioinformatics_evidence_verified"),
             "bioinformatics_evidence_linked_count": r.get(
                 "bioinformatics_evidence_linked_count"
             ),
             "bioinformatics_evidence_total_count": r.get(
                 "bioinformatics_evidence_total_count"
             ),
             "evidence_gate_degraded": r.get("evidence_gate_degraded", False),
             "evidence_execution_ids": r.get("evidence_execution_ids", []),
             "evidence_notes": r.get("evidence_notes", []),
             "evidence_gate_findings": r.get("evidence_gate_findings", []),
             "lineage_id": r.get("lineage_id", "main"),
             "branch_id": r.get("branch_id"),
             "branch_label": r.get("branch_label"),
             "restored_from_snapshot_id": r.get("restored_from_snapshot_id"),
             "direction": r.get("direction", ""),
             "direction_key": r.get("direction_key", ""),
             "result_identity_key": r.get("result_identity_key", ""),
             "timestamp": r["timestamp"]}
            for r in results
            if (r.get("lineage_id") or "main") == (lineage_id or "main")
        ]

    @staticmethod
    def _serialize_agent_errors(errors):
        return [
            {"id": e["id"], "agent": e["agent"],
             "error_type": e["error_type"], "message": e["message"],
             "details": e["details"], "round_number": e["round_number"],
             "timestamp": e["timestamp"],
             "resolved": e["resolved"], "resolution": e["resolution"]}
            for e in errors
        ]

    @staticmethod
    def _serialize_publication_figures(figures, *, lineage_id: str = "main"):
        from backend.services.figure_layout import blocking_violations
        from backend.services.report.artifacts import (
            archival_render_available,
            description_with_data_drift_warning,
            gallery_artifacts,
        )

        # round / layout_blocking / diagnostic are the gallery's badges. The
        # integrated_report WebSocket message carries them for the figures it
        # curated, but a reload rebuilds the gallery from this payload alone —
        # so they have to travel with the record too, or the badges disappear
        # on the first refresh. ``round`` comes from the record's own
        # round_number (source 2 of services/report/figure_attribution.py),
        # which is set for every promoted figure; 0 means unattributed and is
        # reported as such rather than as round zero.
        target = lineage_id or "main"
        gallery_figures = gallery_artifacts([
            figure for figure in figures
            if (figure.get("lineage_id") or "main") == target
        ])
        return [
            {"id": f["id"], "name": f["name"],
             "description": description_with_data_drift_warning(f),
             "figure_type": f["figure_type"], "png_path": f["png_path"],
             "pdf_path": f["pdf_path"], "png_base64": f["png_base64"],
             "review_status": f["review_status"], "review_unavailable": bool(f.get("review_unavailable", False)),
             "pi_degraded_acceptance": bool(f.get("pi_degraded_acceptance", False)),
             "pi_degraded_acceptance_reason": f.get("pi_degraded_acceptance_reason"),
             "pi_feedback": f["pi_feedback"], "revision_count": f["revision_count"],
             "round": f.get("round_number") or None,
             "plan_step_id": f.get("plan_step_id"),
             "plan_id": f.get("plan_id"),
             "dispatch_id": f.get("dispatch_id"),
             "plan_requirement_key": f.get("plan_requirement_key"), "submitted_plan_step_id": f.get("submitted_plan_step_id"),
             "supervisor_binding_decision": f.get("supervisor_binding_decision"), "supervisor_binding_reason": f.get("supervisor_binding_reason"),
             "source_execution_id": f.get("source_execution_id"),
             "provenance_schema_version": f.get("provenance_schema_version"),
             "producer_run_kind": f.get("producer_run_kind"),
             "producer_run_scope_id": f.get("producer_run_scope_id"),
             "source_execution_run_kind": f.get("source_execution_run_kind"),
             "source_execution_validated": f.get("source_execution_validated"),
             "source_preparation_id": f.get("source_preparation_id"),
             "figure_followup_task_id": f.get("figure_followup_task_id"),
             "provenance_validation_reason": f.get(
                 "provenance_validation_reason"
             ),
             "purpose": f.get("purpose", "result"),
             "logical_figure_id": f.get("logical_figure_id"),
             "render_attempt_id": f.get("render_attempt_id"),
             "producer_status": f.get("producer_status", "published"),
             "revision_of_id": f.get("revision_of_id"),
             "supersedes_id": f.get("supersedes_id"),
             "is_published_head": bool(f.get("is_published_head", True)),
             "is_publication": True,
             "layout_blocking": bool(blocking_violations(f.get("layout_violations"))),
             "diagnostic": bool(f.get("diagnostic")),
             "created_at": f["created_at"]}
            for f in gallery_figures
            if archival_render_available(f)
        ]

    @staticmethod
    def _serialize_publication_tables(
        tables, *, lineage_id: str = "main", state: Any = None,
    ):
        from backend.services.lineage_visibility import (
            record_visible_for_state,
        )
        from backend.services.report.artifacts import (
            description_with_data_drift_warning,
        )

        return [
            {"id": t["id"], "name": t["name"],
             "description": description_with_data_drift_warning(t),
             "csv_path": t["csv_path"], "columns": t["columns"],
             "preview_data": t["preview_data"],
             "review_status": t["review_status"],
             "plan_id": t.get("plan_id"),
             "dispatch_id": t.get("dispatch_id"),
             "pi_feedback": t["pi_feedback"], "created_at": t["created_at"]}
            for t in tables
            if (
                str(t.get("lineage_id") or "main") == (lineage_id or "main")
                if state is None
                else record_visible_for_state(t, state)
            )
        ]

    @staticmethod
    def _serialize_graphic_abstract(ga):
        if not ga:
            return None
        from backend.utils.llm_client_parts.media import (
            VisionPayloadError, validate_image_payload,
        )
        image_base64 = ga.get("image_base64")
        image_invalid = False
        if image_base64:
            try:
                image_base64, _ = validate_image_payload(image_base64)
            except VisionPayloadError:
                image_base64 = None
                image_invalid = True
        return {
            "id": ga["id"], "prompt": ga["prompt"],
            "image_base64": image_base64,
            "image_invalid": image_invalid,
            "text_diagram": ga["text_diagram"],
            "is_text_mode": bool(ga.get("text_diagram") and not image_base64),
            "created_at": ga["created_at"],
        }

    def _serialize_messages(self, strip_message_base64):
        from backend.services.report.artifacts import (
            archival_render_available,
            eligible_artifacts,
        )

        current_figures = [
            figure for figure in eligible_artifacts(
                self.publication_figures, state=self
            )
            if (getattr(figure, "lineage_id", None) or "main")
            == (self.restore_branch_id or "main")
            and archival_render_available(figure)
        ]
        current_ids = {str(figure.id) for figure in current_figures}
        current_names = {str(figure.name) for figure in current_figures}

        def _registered_figure_is_current(raw) -> bool:
            if not isinstance(raw, dict):
                return True
            if raw.get("is_publication") is False:
                return True
            figure_id = str(raw.get("id") or raw.get("figure_id") or "")
            name = str(raw.get("name") or raw.get("figure_name") or "")
            if figure_id:
                return figure_id in current_ids
            return bool(name and name in current_names)

        serialized = []
        for msg in self.realtime_messages:
            content = (
                strip_message_base64(msg.type, msg.content)
                if strip_message_base64 else msg.content
            )
            if msg.type in {"figure_review", "figure_approved", "figure_revision"}:
                nested = content.get("figure") if isinstance(content, dict) else None
                if nested is not None and not _registered_figure_is_current(nested):
                    continue
            elif msg.type == "integrated_report" and isinstance(content, dict):
                content = dict(content)
                content["figures"] = [
                    raw for raw in (content.get("figures") or [])
                    if _registered_figure_is_current(raw)
                ]
            serialized.append({
                "id": msg.id,
                "type": msg.type,
                "agent": msg.agent.value if msg.agent else None,
                "content": content,
                "timestamp": msg.timestamp.isoformat() if msg.timestamp else "",
            })
        return serialized
