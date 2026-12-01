"""Workflow state definition and initialization."""
from typing import Any, Dict, List, Optional, TypedDict, Annotated
import operator

from ..models.schemas import AnalysisState, RoundResult, WebSocketMessage


class WorkflowState(TypedDict, total=False):
    """State for the LangGraph workflow"""
    analysis_state: AnalysisState
    current_round: int
    pi_instructions: Dict[str, Any]
    pathology_result: Optional[Dict[str, Any]]
    bioinformatics_result: Optional[Dict[str, Any]]
    biochemistry_result: Optional[Dict[str, Any]]
    literature_result: Optional[Dict[str, Any]]
    round_result: Optional[RoundResult]
    should_continue: bool
    error: Optional[str]
    messages: Annotated[List[WebSocketMessage], operator.add]
    # Human intervention fields
    human_guidance: Optional[str]
    human_stop_requested: bool
    human_guidance_processed: bool
    # User input processing fields
    user_action: Optional[str]
    new_data_files: List[Dict[str, Any]]
    adjusted_instructions: Optional[Dict[str, Any]]
    data_requests: Optional[List[Dict[str, Any]]]
    # Retry mechanism fields
    failed_node: Optional[str]  # Name of failed node (for retry)
    node_retry_count: Dict[str, int]  # Retry count per node
    node_errors: Dict[str, str]  # Error messages per node
    skip_nodes: List[str]  # Nodes to skip on resume
    node_retry_id: Optional[str]  # Last durably scheduled explicit node retry
    # Planning-related fields
    planning_stage: str  # "full", "stage1", "stage2"
    plan_approved: bool  # Whether current plan is approved for execution
    planning_result: Optional[Dict[str, Any]]  # Result from planning_dialogue node
    planning_context: Optional[Dict[str, Any]]  # Context passed to planning (stage1 results, etc.)
    user_plan_feedback: Optional[str]  # User's modification feedback for plan revision
    plan_revision_needed: bool  # True when mid-execution revision is triggered
    plan_revision_context: Optional[Dict[str, Any]]  # Context for mid-execution revision
    plan_revision_resume: bool  # True when mid-execution revision is approved, route back to bioinfo
    plan_revision_gate: bool  # revision decision uses the plan_revision gate identity
    plan_revision_gate_instance_id: Optional[str]
    # Bounded Innovation scope decision. These are declared routing fields, not
    # free-form notes: LangGraph drops undeclared channels before a conditional
    # edge reads them.
    plan_scope_status: Optional[str]  # valid | scope_correctable | evidence_missing | invalid
    plan_scope_missing: List[str]
    plan_scope_available_sources: List[str]
    plan_scope_next_action: Optional[str]  # execute | correct_scope | revise_plan | wait_for_input
    plan_scope_waiting_for_input: bool
    plan_scope_correction_used: bool
    plan_scope_failure: Optional[Dict[str, Any]]
    plan_scope_save_failed: bool
    # Stable identity of the execution attempt whose failure spends the bounded
    # revision budget. Allocated and persisted before the model/executor request.
    execution_revision_attempt_id: Optional[str]
    execution_revision_budget_key: Optional[str]
    execution_revision_budget: Optional[Dict[str, Any]]
    execution_revision_save_failed: bool
    # An early executor return (for example adata_source_error) still consumes
    # the same budget and must not be treated as a successful stage summary.
    bioinformatics_early_return: Optional[str]
    bioinformatics_failed_source: Optional[str]
    bioinformatics_available_sources: List[str]
    # Report validation fields
    report_blocked: bool
    # Integration loop routing (set by _integration_synthesis, read by _after_integration)
    integration_next: Optional[str]  # "gate" | "stop"
    # Stable checkpoint identity.  TaskStatus is lifecycle state and may be
    # RUNNING while a restored semantic wait node is executing.
    semantic_gate: Optional[str]
    # The entry plan `restore_entry` computes and `_route_from_restore_entry`
    # acts on. It has to be declared here, not merely returned by the node: a
    # conditional-edge router whose state parameter is type-annotated is handed
    # the *declared channels*, not the node's raw return, so an undeclared key
    # is dropped between the two and the router silently takes its default
    # ("normal") route. That is what sent every graph-node restore through
    # `initialize_round` instead of to the node the capsule named.
    #
    # Safe to persist: `restore_entry` is the graph's entry point and rewrites
    # this on every invocation, so the router never reads a stale plan, and no
    # other node consults it.
    _restore_entry_plan: Dict[str, Any]
    # One-shot same-round control for an explicit Start on an idle/manual
    # restore. Declared because LangGraph only carries schema channels between
    # a node and its router/next node; `restore_entry` writes this False on
    # every ordinary entry, and `initialize_round` consumes it by returning
    # False in its own state update. It must never be part of a persisted
    # continuation capsule.
    _preserve_round_on_initialize: bool
    # One-shot restart route to the durable Stage 1 round-stop gate.
    _resume_round_gate: bool
    # One-shot restart route to any other durable loop owner (pending review,
    # revised intent, continuation, active dispatch, or report-only stop).
    _resume_loop_target: Optional[str]
    resume_stage2_same_round: bool


def make_initial_workflow_state(analysis_state: AnalysisState, current_round: int = 0) -> "WorkflowState":
    """Build a clean WorkflowState for a fresh graph invocation."""
    plan = analysis_state.current_plan
    plan_approved = plan is not None and plan.status == "approved"
    planning_stage = plan.stage if plan and plan.stage else "full"
    result: WorkflowState = {
        "analysis_state": analysis_state,
        "current_round": current_round,
        "pi_instructions": {},
        "pathology_result": None,
        "bioinformatics_result": None,
        "biochemistry_result": None,
        "literature_result": None,
        "round_result": None,
        "should_continue": True,
        "error": None,
        "messages": [],
        "plan_approved": plan_approved,
        "planning_stage": planning_stage,
        # Declared routing defaults. A cold-loaded graph state may omit them;
        # initializing them here keeps conditional-edge reads type-stable.
        "plan_scope_waiting_for_input": False,
        "plan_scope_save_failed": False,
        "plan_scope_missing": [],
        "plan_scope_available_sources": [],
        "bioinformatics_available_sources": [],
        "execution_revision_save_failed": False,
    }
    # Graph-node restore: preserve the target node in the workflow state so
    # _should_continue_after_init can route directly to it, bypassing the
    # normal initialize_round → pi_planning → … pipeline.
    if analysis_state.restore_resume_kind == "graph_node" and analysis_state.restore_resume_node:
        result["_restore_resume_node"] = analysis_state.restore_resume_node
    return result
