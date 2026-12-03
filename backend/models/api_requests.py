"""Pydantic request bodies used across API routes.

Extracted verbatim from backend/main.py to decouple route handlers from
the FastAPI app module.
"""
from datetime import datetime
from uuid import UUID

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, StringConstraints, field_validator, model_validator

from backend.models.schemas import (
    DEFAULT_ROUND_WAIT_SECONDS,
    CohortAuthorization,
    GateKind,
    RedLine,
    RunBudget,
)
from backend.utils.llm_credentials import reject_scai_api_key


VALID_AGENTS = Literal["pi", "pathology", "bioinformatics", "biochemistry", "literature", "painter", "supervisor", "technique"]


class ConfigRequest(BaseModel):
    api_key: str  # Main LLM API key
    llm_base_url: str = "https://openrouter.ai/api/v1"
    proxy_url: Optional[str] = None
    google_api_key: str = ""  # Deprecated: kept for backward compat, now in literature_config

    @field_validator("api_key", "google_api_key")
    @classmethod
    def _reject_scai_api_key(cls, value: str) -> str:
        return reject_scai_api_key(value)


class ValidateKeyRequest(BaseModel):
    api_key: str
    llm_base_url: str = "https://openrouter.ai/api/v1"
    proxy_url: Optional[str] = None

    @field_validator("api_key")
    @classmethod
    def _reject_scai_api_key(cls, value: str) -> str:
        return reject_scai_api_key(value)


class PromptUpdateRequest(BaseModel):
    agent: VALID_AGENTS
    prompt: str = Field(max_length=50000)


class ModelUpdateRequest(BaseModel):
    agent: VALID_AGENTS
    model: str


class TemperatureUpdateRequest(BaseModel):
    agent: VALID_AGENTS
    temperature: float = Field(ge=0.0, le=2.0)


class VisionSettingUpdateRequest(BaseModel):
    agent: VALID_AGENTS
    vision_enabled: bool


class LiteratureConfigRequest(BaseModel):
    mode: Literal["deep_research", "gemini_deep_research", "pubmed_llm", "disabled"] = Field(default="pubmed_llm")
    deep_research_model: str = "o4-mini-deep-research"
    deep_research_llm_base_url: str = ""
    deep_research_api_key: str = ""
    google_api_key: str = ""
    pubmed_email: str = ""
    max_search_rounds: int = Field(default=20, ge=1, le=50)

    @field_validator("deep_research_api_key", "google_api_key")
    @classmethod
    def _reject_scai_api_key(cls, value: str) -> str:
        return reject_scai_api_key(value)


class AgentServerSnapshotRequest(BaseModel):
    llm_base_url: str = ""
    context_window: Optional[int] = Field(default=None, ge=8_192)


class LiteratureSettingsSnapshotRequest(BaseModel):
    mode: Optional[Literal["deep_research", "gemini_deep_research", "pubmed_llm", "disabled"]] = None
    deep_research_model: Optional[str] = None
    deep_research_llm_base_url: Optional[str] = None
    pubmed_email: Optional[str] = None
    max_search_rounds: Optional[int] = Field(default=None, ge=1, le=50)


class AgentSettingsSnapshotRequest(BaseModel):
    """Non-secret Agent defaults copied into a newly created session."""
    prompts: Dict[str, Annotated[str, Field(max_length=50000)]] = Field(default_factory=dict)
    models: Dict[str, str] = Field(default_factory=dict)
    temperatures: Dict[str, Annotated[float, Field(ge=0.0, le=2.0)]] = Field(
        default_factory=dict
    )
    agent_server_configs: Dict[str, AgentServerSnapshotRequest] = Field(default_factory=dict)
    vision_settings: Dict[str, bool] = Field(default_factory=dict)
    literature_config: Optional[LiteratureSettingsSnapshotRequest] = None


class StartRequest(BaseModel):
    instruction: str
    session_name: Optional[str] = None
    round_wait_seconds: int = Field(ge=-1, le=3600, default=DEFAULT_ROUND_WAIT_SECONDS)
    agent_settings: Optional[AgentSettingsSnapshotRequest] = None
    independent_reviewer_enabled: bool = False


class AgentServerConfigRequest(BaseModel):
    agent: Literal["pi", "pathology", "bioinformatics", "biochemistry", "literature", "painter", "supervisor", "technique"]
    llm_base_url: str = ""
    api_key: str = ""
    context_window: Optional[int] = Field(default=None, ge=8_192)

    @field_validator("api_key")
    @classmethod
    def _reject_scai_api_key(cls, value: str) -> str:
        return reject_scai_api_key(value)


class AgentSettingsUpdateRequest(BaseModel):
    """Atomically update all editable settings for one agent."""
    agent: VALID_AGENTS
    prompt: str = Field(max_length=50000)
    model: str
    temperature: float = Field(ge=0.0, le=2.0)
    llm_base_url: str = ""
    api_key: str = ""
    context_window: Optional[int] = Field(default=None, ge=8_192)
    vision_enabled: bool
    literature_config: Optional[LiteratureConfigRequest] = None
    save_as_user_default: bool = False

    @field_validator("api_key")
    @classmethod
    def _reject_scai_api_key(cls, value: str) -> str:
        return reject_scai_api_key(value)


class AgentConfigUpdateRequest(BaseModel):
    """Unified request for updating a single agent config field.

    Only one value field should be provided per request.
    The `field` parameter specifies which field to update.
    """
    agent: VALID_AGENTS
    field: Literal["prompt", "model", "temperature", "vision_enabled"]
    value: Union[str, float, bool]


class BiochemistryInput(BaseModel):
    indicator: str = Field(..., min_length=1, max_length=200, description="Biochemistry indicator name")
    value: float = Field(..., description="Indicator value")
    unit: str = Field(..., max_length=50, description="Measurement unit")
    group_id: Optional[str] = None
    sample_number: Optional[int] = None


class SessionUpdateRequest(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=200)
    instruction: Optional[str] = None


class GroupCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: str = ""
    sample_count: int = Field(1, ge=1, le=100)


class GroupUpdateRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    sample_count: Optional[int] = Field(None, ge=1, le=100)


class StopAnalysisRequest(BaseModel):
    """Request to stop an analysis"""
    action: Literal["immediate", "summarize"]


class PartialReportApprovalRequest(BaseModel):
    client_request_id: Optional[str] = Field(default=None, min_length=1, max_length=200, pattern=r"\S")


class RetryNodeRequest(BaseModel):
    """Request to retry or skip a failed node"""
    node_name: str
    skip: bool = False  # If True, skip instead of retry


class UploadedFileInfo(BaseModel):
    """Info about an uploaded file"""
    type: str  # 'image' or 'file'
    filename: str
    id: Optional[str] = None


class HumanInputRequest(BaseModel):
    """Request for human intervention"""
    message: str
    target_agent: str = "pi"  # Which agent to send the message to
    uploaded_files: List[UploadedFileInfo] = Field(default_factory=list)
    clear_queue: bool = False  # Clear remaining direction queue (multi-direction mode)
    origin: Optional[Literal["user", "client_countdown"]] = None
    gate_instance_id: Optional[str] = None
    presentation_revision: Optional[int] = None
    # Stable id for one submitted answer; a retry reuses it so the receipt can
    # replay the original result without applying the effects twice.
    client_request_id: Optional[str] = None
    # A hard wait requires the user to acknowledge the displayed trigger.
    hard_wait_confirmed: Optional[bool] = None


class HumanInputWithdrawRequest(BaseModel):
    """Withdraw a received-but-not-applied native gate answer."""

    gate: str = "round_acceptance"
    gate_instance_id: Optional[str] = None
    presentation_revision: Optional[int] = None
    client_request_id: Optional[str] = None
    reason: str = ""


class ResumeRequest(BaseModel):
    """Optional identity for an automatic resume of a cold native gate.

    The browser sends the presentation it observed.  Both the short field names
    used by the resume payload and the explicit ``expected_*`` aliases are
    accepted; the lineage and client request id bind the answer to its owner.
    """

    gate: Optional[str] = None
    gate_instance_id: Optional[str] = None
    presentation_revision: Optional[int] = None
    lineage_id: Optional[str] = None
    client_request_id: Optional[str] = None
    # The automatic-resume target.  An explicit Resume (the Resume button)
    # carries neither this nor any expected identity; a request that names a
    # target is an automatic resume and must match the presentation, receipt
    # or supplementary request it observed.
    target: Optional[str] = None
    supplementary_request_id: Optional[str] = None
    expected_supplementary_request_id: Optional[str] = None
    expected_gate: Optional[str] = None
    expected_gate_instance_id: Optional[str] = None
    expected_presentation_revision: Optional[int] = None


class AnnotationConfirmation(BaseModel):
    """Request body for confirming cluster annotations"""
    annotations: List[Dict[str, Any]] = Field(default_factory=list)
    # Each item: {"cluster_id": str, "user_override": Optional[str], "user_confirmed": bool}
    origin: Optional[Literal["user", "client_countdown"]] = None
    gate_instance_id: Optional[str] = None
    presentation_revision: Optional[int] = None
    # A hard wait requires the user to acknowledge the displayed trigger.
    hard_wait_confirmed: Optional[bool] = None
    # Stable id for one click; a retry after a lost response replays the
    # durable receipt instead of confirming the presentation twice.
    client_request_id: Optional[str] = Field(default=None, max_length=200)


class SupplementaryAnalysisRequest(BaseModel):
    """Request body for supplementary analysis at HITL points.

    The legacy route is the one place a supplementary request still creates its
    own admission, so the browser must name the presentation it acted on and
    the one user click that produced this body.  ``client_request_id`` makes a
    retry after a lost response replay the original request instead of
    admitting (and charging) a second one.
    """
    request_text: str = Field(..., min_length=1, max_length=2000)
    # P1-6: target=round handles supplementary analysis during round-wait gates
    target: str = Field(..., pattern=r"^(annotation|direction|round)$")
    gate_instance_id: Optional[str] = None
    presentation_revision: Optional[int] = None
    client_request_id: Optional[str] = Field(default=None, max_length=200)
    # A hard wait requires the user to acknowledge the displayed trigger.
    hard_wait_confirmed: Optional[bool] = None


class DirectionChoice(BaseModel):
    """Request body for choosing innovation phase direction"""
    direction: str = ""  # backward compat: single direction
    let_pi_decide: bool = False
    # Multi-direction support
    directions: List[Dict[str, Any]] = Field(default_factory=list)
    # Each dict: {"direction": str, "notes": str, "is_custom": bool}
    origin: Optional[Literal["user", "client_countdown"]] = None
    gate_instance_id: Optional[str] = None
    presentation_revision: Optional[int] = None
    # A hard wait requires the user to acknowledge the displayed trigger.
    hard_wait_confirmed: Optional[bool] = None
    # Stable id for one click; a retry after a lost response replays the
    # durable receipt instead of recording a second direction decision.
    client_request_id: Optional[str] = Field(default=None, max_length=200)


class IntegrationFinalizeRequest(BaseModel):
    """Request body for finalizing the integration gate."""
    origin: Optional[Literal["user", "client_countdown"]] = None
    gate_instance_id: Optional[str] = None
    presentation_revision: Optional[int] = None
    # A hard wait requires the user to acknowledge the displayed trigger.
    hard_wait_confirmed: Optional[bool] = None
    # Stable id for one click; a retry after a lost response replays the
    # durable receipt instead of starting a second report.
    client_request_id: Optional[str] = Field(default=None, max_length=200)


class LlmFailureActionRequest(BaseModel):
    """Request to handle an LLM timeout/failure after user intervention."""
    action: Literal["retry", "skip", "terminate"]
    node_name: str
    generation: int  # monotonic counter from frontend for idempotency
    # The exact published question this click answered. Required for the
    # foundation decision so a global Stop & Summarize wake or a stale dialog
    # cannot be mistaken for consent.
    question_token: Optional[str] = Field(default=None, max_length=64)


class PlanReviewRequest(BaseModel):
    """Request body for plan review actions.

    ``origin`` is required for every plan presentation; omitting it is a stale
    client and the route answers 409 rather than guessing who answered.  The
    instance id and revision identify the presentation the user actually saw.
    """
    action: Literal["approve", "skip", "modify"] = "skip"
    user_input: str = Field(default="", max_length=65536)

    @field_validator("user_input")
    @classmethod
    def _valid_feedback(cls, value):
        from .schema_parts.session import validate_plan_feedback
        return validate_plan_feedback(value)

    origin: Optional[Literal["user", "client_countdown"]] = None
    gate_instance_id: Optional[str] = None
    presentation_revision: Optional[int] = None
    plan_id: Optional[str] = None
    # A hard wait requires the user to acknowledge the displayed trigger.
    hard_wait_confirmed: bool = False
    # Stable id for this click; a retry replays the durable receipt instead of
    # recording a second answer for the same presentation.
    client_request_id: Optional[str] = None


class SpeciesInputRequest(BaseModel):
    """One explicit answer to the frozen species prompt.

    ``skip`` is a first-class decision, not an empty submission: it must not
    carry text and is resolved by the workflow's documented defaults.  A
    ``prompt_id`` binds the answer to the presentation the user actually saw,
    and ``client_request_id`` makes a retried click replay instead of
    answering the same prompt twice.
    """
    action: Literal["submit", "skip"] = "submit"
    input: Optional[
        Annotated[
            str,
            StringConstraints(strip_whitespace=True, max_length=1000),
        ]
    ] = None
    prompt_id: Optional[str] = Field(default=None, min_length=1, max_length=200)
    client_request_id: Optional[str] = Field(default=None, min_length=1, max_length=200)

    @model_validator(mode="after")
    def _validate_action_payload(self):
        if self.action == "skip":
            if self.input not in (None, ""):
                raise ValueError("skip must not include species input text")
        elif not self.input:
            raise ValueError("submit requires non-empty species input")
        return self


class IndependentReviewerRequest(BaseModel):
    enabled: bool = False


class RunBudgetUpdate(BaseModel):
    """Strict user-supplied limits; booleans and nonintegers are rejected."""

    max_additional_cycles: int = Field(default=3, ge=0, strict=True)
    max_direction_rounds: Optional[int] = Field(
        default=None, ge=0, strict=True,
    )
    max_wall_clock_minutes: Optional[int] = Field(
        default=None, ge=0, strict=True,
    )


class MandateUpdateRequest(BaseModel):
    objective: str = Field(min_length=1, max_length=4000)
    constraints: List[str] = Field(default_factory=list, max_length=20)
    red_lines: List[RedLine] = Field(default_factory=list, max_length=20)
    reserved_decisions: List[GateKind] = Field(default_factory=list)
    autonomy: Literal["legacy", "manual", "tiered"] = "legacy"
    soft_escalation_timeout_seconds: int = Field(default=-1, ge=-1)
    # Omitted preserves the stored value; explicit null clears it so previous
    # default waits apply again.  Authorization of gates always stays human.
    unattended_hard_wait_seconds: Optional[int] = Field(
        default=None, ge=0, le=2_147_483_647, strict=True,
    )
    cohort_authorization: Optional[CohortAuthorization] = None
    # Omitted preserves the existing budget; explicit null clears optional
    # direction/time limits while preserving cycle configuration.
    budget: Optional[RunBudgetUpdate] = None


class DeadlineExtensionRequest(BaseModel):
    model_config = {"extra": "forbid"}

    client_request_id: UUID
    observed_deadline: datetime
    escalation_id: Optional[str] = None
    question_revision: Optional[int] = Field(default=None, ge=1)
    gate: Optional[GateKind] = None
    gate_instance_id: Optional[str] = None
    presentation_revision: Optional[int] = Field(default=None, ge=1)


class EscalationAnswerRequest(BaseModel):
    confirmation_token: Optional[str] = Field(default=None, min_length=1, max_length=80)
    client_request_id: Optional[str] = None
    option_index: Optional[int] = None
    action: Optional[Dict[str, Any]] = None
    text: Optional[str] = None
    # Chat may capture the exact question target before interpretation; the
    # answer route rejects a row that changed in between.
    expected_question_revision: Optional[int] = None
    expected_gate_instance_id: Optional[str] = None
    # Revision of the gate presentation the answer was composed against; the
    # answer route rejects an outdated one instead of guessing.
    presentation_revision: Optional[int] = None
    # Native four-gate answers must state who is answering: a browser
    # countdown may only reproduce the gate's own default timeout action once
    # the frozen deadline has passed, and it is recorded as the timer rather
    # than a human confirmation.
    origin: Optional[Literal["user", "client_countdown"]] = None
    # A hard wait requires the user to acknowledge the displayed trigger.
    hard_wait_confirmed: bool = False
