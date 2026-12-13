"""
Bioinformatics Agent - Handles snRNA-seq analysis with iterative code execution
Supports autonomous technical steps and PI consultation for biological decisions
With step-level checkpointing for recovery from interruptions
"""
from typing import Dict, Any, List, Optional, Callable, Awaitable, Sequence, Tuple
import asyncio
import functools
import json
import logging
import base64
import io
import uuid
import re
import ast
import textwrap
import time
from pathlib import Path
from datetime import datetime

import aiofiles

from ..base import BaseAgent, AgentConfig
from ...utils.settings_provider import AgentSettingsProvider
from ...utils.sandbox import (
    validate_code_safety, DANGEROUS_PATTERNS, extract_code_from_markdown,
    LocalJupyterSandbox, CodeExecutionResult, _TPL_NOOP_INSTALL,
)
from ...utils.checkpoint import CheckpointManager
import inspect
import json as _json
from backend.services import ora_kernel
from backend.services.marker_priors import MarkerDB, summarize_database_priors
from backend.services.plan_runtime import change_revision_count
from backend.services.execution_evidence import (
    _FAILED_EVIDENCE_OUTPUT_RE,
    execution_supports_evidence as _execution_supports_evidence,
)

_ORA_KERNEL_SRC = inspect.getsource(ora_kernel)
from ...utils.formatting import format_revision_history, truncate_for_llm
from ...utils.mechanism_policy import MECHANISM_EVIDENCE_POLICY

# Configure logger
logger = logging.getLogger(__name__)

# Implementations live in ./bioinformatics/; re-exported here so existing
# importers and tests keep resolving them from this module.
from ..bioinformatics.kernel_templates import (  # noqa: F401
    _TPL_SAFE_CLOSE_ALL,
    _TPL_PLT_RESTORE_BASELINE,
    _build_exec_autosave_wrapper,
    _build_publication_figure_wrapper,
)
from ..bioinformatics.mechanism_validation import (  # noqa: F401
    _OVERCLAIM_WORDS,
    _NEGATION_WORDS,
    _MAX_PROGRAMS,
    _MAX_GENES,
    _MAX_OBS_LEN,
    _DEFAULT_MISSING,
    _REQUIRED_FIELDS,
    _ensure_list,
    _overclaim_unnegated,
    validate_mechanism_program_payload,
)
from ..bioinformatics.tool_schemas import (  # noqa: F401
    TOOLS,
    KNOWN_TOOL_NAMES,
)


def build_gate_skip_note(gate_label: str) -> str:
    """Visible note appended to findings when a mandatory gate is released after
    max rejections without the analysis actually being performed."""
    return (f"[LIMITATION] The mandatory '{gate_label}' analysis was NOT completed "
            f"after repeated attempts and was released by the gate. Downstream "
            f"conclusions should not assume this validation was performed.")


def count_saved_figures(analysis_log) -> int:
    """Count figures actually written to disk during a run.

    Each AnalysisStep records the filenames it saved in saved_figure_filenames.
    Accepts AnalysisStep objects or plain dicts (node-retry serialization form).
    Used for completion logging instead of the misleading inline-capture count.
    """
    if not analysis_log:
        return 0
    saved_names = set()
    for step in analysis_log:
        if step is None:
            continue
        if isinstance(step, dict):
            names = step.get("saved_figure_filenames") or []
        else:
            names = getattr(step, "saved_figure_filenames", None) or []
        saved_names.update(Path(str(name)).stem for name in names if name)
        pub_name = (
            step.get("pub_figure_name")
            if isinstance(step, dict)
            else getattr(step, "pub_figure_name", None)
        )
        pub_result = (
            step.get("pub_figure_result")
            if isinstance(step, dict)
            else getattr(step, "pub_figure_result", None)
        )
        # A tool-call name is an intention, not a saved file.  Older code added
        # it even when validation failed, the render was blank, or the budget
        # rejected the call.  Count it only when the handler returned evidence
        # that a render reached disk.  ``saved_figure_filenames`` above remains
        # the authoritative path for execute_code figures.
        failed_markers = (
            "code validation failed",
            "generation failed",
            "generation blocked",
            "file was not created",
            "appears to be blank",
            "budget exhausted",
            "skipped after",
            "rejected",
        )
        result_text = str(pub_result or "").lower()
        if pub_name and result_text and not any(marker in result_text for marker in failed_markers):
            saved_names.add(Path(str(pub_name)).stem)
    return len(saved_names)

from ...models.schemas import (
    AgentType, AnalysisPhase, AnalysisState, MessageRole, CodeExecution,
    DataDrivenMechanismProgram, PublicationFigure, FigureReviewStatus,
    AnalysisStep, PlanStage,
    DATA_TYPE_SCRNASEQ, DATA_TYPE_BULK_RNASEQ,
)
from ...utils.llm_client import (
    OpenAICompatibleClient,
    ToolCall,
    UpstreamExhaustedError,
    ToolProtocolError,
    EMPTY_CONTENT_PLACEHOLDER,
)
from ...utils.tool_messages import tool_calls_are_paired, append_missing_tool_results
from ...constants import PROFILED_OBJECTS_KEY
from ...utils.error_parsing import (
    compact_traceback,
    strip_ansi,
    extract_error_type,
    TECHNICAL_ERROR_TYPES,
    detect_swallowed_error,
)
from ...utils.expression_contract import (
    build_expression_runtime_code,
    build_expression_preflight_code,
    extract_sensitive_expression_inputs,
    has_direct_expression_contract_call,
    instrument_expression_contract_calls,
    mutates_expression_representation,
    parse_expression_contracts,
    prepares_expression_before_sensitive_call,
    record_expression_contract,
    record_executed_representation_change,
    describe_invalidated_artifacts,
    record_invalidated_file_stems,
    round_start_ns,
    record_representation_change,
    unchanged_artifact_stems,
    workspace_artifact_versions,
    strip_expression_contract_markers,
)
from ..supervisor_agent import SupervisorEvalResult

# Pre-compiled pattern for detecting manual cell_type assignment in code
_DYNAMIC_CONTEXT_PREFIX = "[Analysis Context]"
_APPROVED_PLAN_PREFIX = "[Approved Analysis Plan]"
_CELL_TYPE_ASSIGN_RE = re.compile(
    r"""\.obs\[\s*['"](?:cell_?type|cluster_identity|cell_identity|cell_annotation|annotation)['"]\s*\]\s*=(?!=)"""
)


def format_adata_source_context(source_context: Optional[Dict[str, Any]]) -> str:
    """Render the Host-resolved source block without paths or tokens."""
    if not isinstance(source_context, dict) or not source_context:
        return ""
    mode = str(source_context.get("mode") or "current")
    if mode == "current":
        active_var = str(source_context.get("active_adata_var") or "").strip()
        return (
            "\n\nApproved AnnData source: current live state (no reload was "
            "performed by the Host)."
            + (f" Current default working object: `{active_var}`." if active_var else "")
        )
    binding_name = str(source_context.get("binding_name") or "") or "(canonical adata)"
    binding_id = str(source_context.get("binding_id") or "") or "canonical"
    status = str(source_context.get("binding_identity_status") or "unknown")
    lineage = str(source_context.get("adata_lineage_id") or "")[:24]
    extra = ""
    if mode == "checkpoint_branch":
        extra = (
            "\n`adata` was rebound to the selected checkpoint; previously "
            "retained variables may belong to another AnnData lineage and must "
            "not be reused without checking compatibility."
        )
    elif mode == "checkpoint_copy":
        extra = (
            "\nThe live `adata` and unrelated kernel variables were retained. "
            "Operate on the resolved working binding unless the plan says "
            "otherwise; the round backup captures canonical `adata`."
        )
    elif mode in {"live_binding", "promote_live"}:
        extra = (
            "\nThe existing modified object was retained without reloading its "
            "original checkpoint."
        )
    return (
        f"\n\nApproved AnnData source: {mode}.\n"
        f"Resolved binding: {binding_name} ({binding_id}); status={status}; "
        f"lineage={lineage or 'unknown'}.\n"
        "This records the approved input binding, not proof that every cell "
        "reads it; cite successful execution IDs for results."
        + extra
    )


def build_approved_plan_context(
    plan: Any,
    *,
    resumed_from_plan_id: Optional[str] = None,
    source_context: Optional[Dict[str, Any]] = None,
) -> str:
    """Build the bounded plan message used by the autonomous executor.

    Planning conversations deliberately live outside the executor transcript.
    On a mid-execution revision, the executor receives the approved replacement
    plan as one explicit message while its checkpointed tool history remains
    unchanged.
    """
    def _render_step(step: Any) -> str:
        requirements = []
        for req in getattr(step, "figure_requirements", None) or []:
            figure_type = getattr(req, "figure_type", None)
            description = getattr(req, "description", None)
            minimum = getattr(req, "minimum_count", 1)
            requirements.append(
                f"{figure_type or 'other'} x{minimum}: {description or 'result figure'}"
            )
        visual = ""
        if requirements:
            visual = " | required figures: " + "; ".join(requirements)
        elif getattr(step, "allow_text_only", False):
            reason = str(getattr(step, "text_only_reason", "") or "").strip()
            visual = " | text-only exception"
            if reason:
                visual += f": {reason}"
        return (
            f"  [{step.status}] Step {step.id}: "
            f"{truncate_for_llm(str(step.title), max_chars=300)} — "
            f"{truncate_for_llm(str(step.method), max_chars=700)}"
            f"{truncate_for_llm(visual, max_chars=1200)}"
        )

    steps = "\n".join(_render_step(step) for step in plan.steps) \
        or "  (No executable steps were provided.)"
    steps = truncate_for_llm(steps, max_chars=24_000)
    decisions = truncate_for_llm(
        ", ".join(str(item) for item in plan.key_decision_points),
        max_chars=4_000,
    ) or "None specified"
    overview = truncate_for_llm(str(plan.overview), max_chars=4_000)

    if resumed_from_plan_id is None:
        heading = "APPROVED ANALYSIS PLAN (follow this plan)"
        transition = "Execute the steps in order."
    else:
        heading = "APPROVED PLAN REVISION (apply to remaining work)"
        replaced = plan.revision_of or resumed_from_plan_id or "unknown"
        reason = truncate_for_llm(
            plan.revision_reason or "The plan was revised after execution feedback.",
            max_chars=2_000,
        )
        transition = (
            f"This plan replaces plan {replaced}. Revision reason: {reason}\n"
            "Resume from the existing checkpoint. Preserve completed work and do "
            "not repeat successful steps; apply this revision to remaining work only."
        )

    return f"""{_APPROVED_PLAN_PREFIX}
## {heading}
Plan ID: {plan.id}
Overview: {overview}

Steps:
{steps}

Key Decision Points: {decisions}

{transition} For key decision points, use consult_pi.
If results significantly deviate from plan expectations, report via consult_pi immediately.""" + format_adata_source_context(source_context)


def inject_revised_plan_context(
    messages: List[Dict[str, Any]],
    plan: Any,
    checkpoint_plan_id: Optional[str],
    source_context: Optional[Dict[str, Any]] = None,
) -> bool:
    """Append an approved plan only when it differs from the checkpoint plan.

    Returns True when a message was appended. Old checkpoints have no plan ID;
    they intentionally receive the current approved plan once during migration.
    """
    if not plan or getattr(plan, "status", None) != "approved":
        return False
    if checkpoint_plan_id == str(plan.id):
        return False
    messages.append({
        "role": "user",
        "content": build_approved_plan_context(
            plan,
            resumed_from_plan_id=checkpoint_plan_id or "legacy-checkpoint",
            source_context=source_context,
        ),
    })
    return True


def build_plan_doc_context(
    doc: Any,
    *,
    revision_note: str = "",
    source_context: Optional[Dict[str, Any]] = None,
    allow_changes: bool = True,
) -> str:
    """Build the bounded text-plan message used by the autonomous executor.

    The plan book is the single source of truth for the approved plan. The
    executor receives the whole plan text plus the two mechanical tools that
    keep it current: ``update_plan`` after every step and
    ``propose_plan_change`` when the remaining steps must change. Chat plans
    pass ``allow_changes=False``: their steps cannot change mid-run, so the
    message names only ``update_plan`` and the PI review path.
    """
    plan_text = truncate_for_llm(str(getattr(doc, "markdown", "") or ""), max_chars=24_000)
    note = str(revision_note or "").strip()
    revision_block = f"\n\nRevision note: {note}" if note else ""
    if allow_changes:
        change_instruction = (
            "Ticked steps are frozen; only unticked steps can change. Use "
            "propose_plan_change instead of silently deviating from the plan, "
            "and never run work that is not part of the plan without approval."
        )
    else:
        change_instruction = (
            "Ticked steps are frozen. This Chat plan cannot change during the "
            "run: mark a step that cannot run as failed and explain it in "
            "report_findings."
        )
    return (
        f"{_APPROVED_PLAN_PREFIX}\n{plan_text}{revision_block}\n\n"
        "Call update_plan right after each step finishes: record the step "
        "number, its outcome and a one-line summary naming any produced "
        "figures or tables. " + change_instruction
        + format_adata_source_context(source_context)
    )


def inject_plan_doc_revision(
    messages: List[Dict[str, Any]],
    doc: Any,
    checkpoint_revision: Optional[int],
    source_context: Optional[Dict[str, Any]] = None,
) -> bool:
    """Append the current plan document when its change-revision count changed.

    The change-revision count (rejected proposals do not count) keeps checkpoint
    writes, resume injection and the budget reset on one definition. Returns
    True when a message was appended. A checkpoint without a recorded revision
    count receives the current plan once during migration.
    """
    if doc is None:
        return False
    try:
        current_revision = change_revision_count(doc)
    except TypeError:
        return False
    if checkpoint_revision == current_revision:
        return False
    revision_note = ""
    if doc.revisions:
        latest = doc.revisions[-1]
        revision_note = (
            f"Rev {latest.number} {latest.decision} by {latest.decided_by}"
        )
        reason = str(getattr(latest, "reason", "") or "").strip()
        if reason:
            revision_note += f" — {truncate_for_llm(reason, max_chars=600)}"
    messages.append({
        "role": "user",
        "content": build_plan_doc_context(
            doc,
            revision_note=revision_note,
            source_context=source_context,
        ),
    })
    return True


def code_is_statically_unsafe(
    code: str,
    main_var: str,
    denylist: Sequence[str],
) -> Optional[str]:
    """Return why isolated validation code is statically unsafe, if applicable.

    The annotation validator uses this helper to protect its live main object;
    supplementary execution has a separate objective-safety check because an
    approved supplementary task may intentionally mutate or rebind that object.
    """
    low = code.lower()
    for pat in denylist:
        if pat in low:
            return f"disallowed operation '{pat}'"
    if re.search(rf"(^|\n)\s*{re.escape(main_var)}\s*=(?!=)", code):
        return f"assignment to main object '{main_var}'"
    return None


def execution_supports_evidence(execution: CodeExecution) -> bool:
    """Return whether a code cell may be cited as scientific evidence."""
    return _execution_supports_evidence(execution)


def successful_evidence_executions(
    executions: List[CodeExecution],
    *,
    round_number: Optional[int] = None,
    plan_id: Optional[str] = None,
    lineage_id: Optional[str] = None,
    cohort_digest: Optional[str] = None,
    cohort_generation: Optional[int] = None,
    analysis_generation: Optional[int] = None,
    adata_source_preparation_id: Optional[str] = None,
) -> List[CodeExecution]:
    """Filter code history to successful, non-contradictory executions."""
    return [
        execution
        for execution in executions
        if execution_supports_evidence(execution)
        and (round_number is None or execution.round_number == round_number)
        and (
            plan_id is None
            or str(getattr(execution, "plan_id", "") or "") == str(plan_id)
        )
        and (
            lineage_id is None
            or (getattr(execution, "lineage_id", None) or "main") == lineage_id
        )
        and (
            cohort_digest is None
            or str(getattr(execution, "cohort_digest", "") or "")
            == str(cohort_digest)
        )
        and (
            cohort_generation is None
            or int(getattr(execution, "cohort_generation", 0) or 0)
            == int(cohort_generation)
        )
        and (
            analysis_generation is None
            or int(getattr(execution, "analysis_generation", 0) or 0)
            == int(analysis_generation)
        )
        and (
            adata_source_preparation_id is None
            or str(getattr(execution, "adata_source_preparation_id", "") or "")
            == str(adata_source_preparation_id)
        )
    ]


def current_execution_identity_error(
    state: Any, execution: Any, *, executor_context: Any = None,
) -> Optional[str]:
    """Return why a receipt cannot source a current derived record.

    This checks only Host-owned identity and lifecycle fields. It deliberately
    makes no semantic judgment about what the execution computed.
    """
    if execution is None:
        return "execution_id is unknown"
    if not execution_supports_evidence(execution):
        return "execution_id is failed, partial, or ineligible"
    if getattr(execution, "evidence_schema_version", None) != 2:
        return "execution_id is legacy-unverifiable"
    if int(getattr(execution, "round_number", 0) or 0) != int(
        getattr(state, "current_round", 0) or 0
    ):
        return "execution_id belongs to another round"
    chat_receipt = (
        getattr(executor_context, "executor_run_kind", None) == "chat"
        and getattr(execution, "executor_run_kind", None) == "chat"
    )
    if chat_receipt:
        expected_scope = getattr(executor_context, "executor_run_scope_id", None)
        if not expected_scope or getattr(execution, "executor_run_scope_id", None) != expected_scope:
            return "execution_id belongs to another Chat request"
    else:
        active_plan_id = str(
            getattr(getattr(state, "current_plan", None), "id", "") or ""
        )
        if not active_plan_id or str(getattr(execution, "plan_id", "") or "") != active_plan_id:
            return "execution_id belongs to another approved plan"
    active_lineage = getattr(state, "restore_branch_id", None) or "main"
    if (getattr(execution, "lineage_id", None) or "main") != active_lineage:
        return "execution_id belongs to another lineage"
    # Generation/cohort values are provenance observations.  A legal mutation
    # or rebinding of the approved source advances them and must not make an
    # earlier execution unreferenceable.  The approved plan's preparation id,
    # when present, is the explicit source scope.
    active_preparation_id = str(
        getattr(getattr(state, "current_plan", None), "adata_source_preparation_id", "")
        or ""
    )
    if chat_receipt:
        active_preparation_id = (
            getattr(executor_context, "resolved_adata_source_context", None) or {}
        ).get("preparation_id")
    if active_preparation_id:
        execution_preparation_id = str(
            getattr(execution, "adata_source_preparation_id", "") or ""
        )
        if execution_preparation_id != active_preparation_id:
            return "execution_id belongs to another AnnData source preparation"
    return None


_STAGE1_GUIDANCE = """
This is STAGE 1 of exploration. Plan ONLY these steps:
1. Data loading and initial inspection (count matrices only — see exclusions below)
2. Quality control (filter cells/genes)
3. Doublet detection/assessment
4. Batch effect assessment and correction
5. Normalization, HVG selection
6. Dimensionality reduction (PCA, UMAP)
7. Clustering (leiden/louvain)
8. Cell type annotation (via marker genes + annotate_clusters tool)

Do NOT duplicate the standard annotation, batch/sample, cluster, or marker
baseline panels merely to satisfy visual coverage — the platform renders those
itself at the end of this stage from the annotated object. Preserve explicit
user requests and declare ``figure_requirements`` for additional decision views
such as doublet diagnostics, filtering thresholds, resolution stability, or
batch-correction before/after comparisons. Those additional views are genuine
plan deliverables, not optional substitutes for the platform baseline.

Do NOT include downstream analysis (DEG, GO/KEGG, cell communication, RNA velocity, trajectory/pseudotime, etc.) — those will be planned in Stage 2 after seeing clustering results.

Do NOT add Stage 1 plan steps to load, read, merge, or preprocess data whose ONLY purpose is to feed a Stage 2 analysis. In particular:
- Do NOT add a Stage 1 step to load Loom files or assign spliced / unspliced layers (these belong to Stage 2 RNA velocity).
- Do NOT compute or store inputs for trajectory / pseudotime, cell-cell communication (CellChat / liana / NicheNet ligand-receptor tables), or DEG contrasts.
- Do NOT pre-stage gene sets, signatures, or pathway databases for Stage 2 enrichment.

If pre-planning profiling already inspected or loaded a Stage 2-only input, do
not merge it into the canonical Stage 1 atlas or use it for downstream analysis.
The registered original remains available to Stage 2 whether or not a profiling
object remains live in memory. Deferral is a scope decision, not evidence that
the registered original input lacks data or layers needed later.

If a step's rationale references "for downstream", "to support Stage 2", "for velocity", "for trajectory", "for communication", or any Stage 2 analysis by name, the step does NOT belong in Stage 1. Defer it to Stage 2 where the loading can happen alongside the analysis."""

_VELOCITY_INPUT_GUIDANCE = """
When the user objective or PI tasks include an RNA-velocity or directional
splicing question and registered Loom inputs are available, include an explicit
input-inspection and mapping step before assessing feasibility. Recommend that
the original registered Loom inputs be opened read-only, their actual layers be
inspected, and their cell and feature identifiers be mapped to the accepted
Stage 1 atlas. Missing layers on the accepted atlas alone do not establish that
the original inputs lack them. Do not fabricate spliced / unspliced layers from
the expression matrix.

The plan may recommend a splicing-kinetics method such as scVelo when the
observed inputs and question support it, but it must not require scVelo or any
other specific algorithm. Bioinformatics proposes the method and the PI reviews
the scientific choice. DPT/PAGA may be proposed for an expression-ordering or
connectivity question, but must be described as a different analysis rather
than an automatic substitute for RNA velocity.

Recommend a diagnostic strategy appropriate to the proposed kinetic method,
such as documenting layer provenance, preprocessing and model mode, inspecting
gene fits or phase portraits, and comparing local directions with the sampled
manifold. These are scientific responsibilities for Bioinformatics and PI, not
host pass/fail thresholds. When a kinetic result is selected, not selected, or
remains inconclusive, recommend recording the decision and the observed
diagnostics in the update_plan summary for that step. If a visual result would communicate
the outcome, recommend an appropriate velocity or diagnostic figure; do not
manufacture a positive velocity result or require a figure when the analysis is
genuinely infeasible."""

_STAGE2_GUIDANCE = """
This is STAGE 2 of exploration. Based on Stage 1 results (clustering + annotation above),
plan downstream analysis including but not limited to:
1. Condition-level differential expression for relevant clusters
2. GO/KEGG pathway enrichment for DEG results
3. Cell-cell communication analysis (liana)
4. Visualization of key findings
5. Any additional analyses suggested by the clustering/annotation results"""


def _stage_guidance_text(planning_stage: str) -> str:
    if planning_stage == "stage1":
        return _STAGE1_GUIDANCE
    if planning_stage == "stage2":
        return _STAGE2_GUIDANCE + "\n\n" + _VELOCITY_INPUT_GUIDANCE
    if planning_stage == "full":
        return _VELOCITY_INPUT_GUIDANCE
    return ""


def build_bulk_profile_block(state: Any) -> str:
    """Render host-observed bulk input facts for a planning prompt.

    These facts are measurements, not a method choice; the block says so.
    Empty when no bulk table was profiled. Shared by the JSON plan prompt
    (``planning.py``) and the Markdown text-plan prompt
    (``text_planning.py``) so the two renderings cannot drift apart.
    """
    profiles = list(getattr(state, "bulk_input_profiles", None) or [])
    if not profiles:
        return ""
    profile_lines = [
        (
            f"- {item.id}: shape={item.shape}; annotation_columns="
            f"{item.annotation_columns}; candidate_sample_columns="
            f"{item.candidate_sample_columns}; integer_like_fraction="
            f"{item.integer_like_fraction}; negative_values="
            f"{item.negative_value_count}; declared_scale="
            f"{item.declared_scale}; profile_status="
            f"{item.profile_status}; rows_scanned={item.rows_scanned}"
        )
        for item in profiles[:12]
    ]
    return (
        "\n\n## Host-observed bulk input facts\n"
        "These facts do not select a statistical method. Resolve material "
        "claim-level ambiguity with the PI and let Bioinformatics select "
        "and justify a compatible method.\n" + "\n".join(profile_lines)
    )


def build_loaded_objects_block(state: Any, *, first_plan: bool) -> str:
    """State that profiled sequencing data already sits in the analysis kernel.

    ``first_plan`` is the caller's gate: only a genuine first plan of round 1
    should carry this note, because later rounds and mid-round revisions must
    not be told to re-verify an already-used object. Empty when nothing was
    profiled or the gate is closed.

    The acceptance-condition warning is load-bearing: without it the planner
    writes a load step that re-reads the files and an acceptance condition that
    restates the declared sample count, which is exactly the condition the data
    cannot satisfy. Shared by both planning prompts so neither copy can drop it.
    """
    profiled = (getattr(state, "sandbox_state", None) or {}).get(
        PROFILED_OBJECTS_KEY
    ) or []
    if not profiled or not first_plan:
        return ""
    return (
        "\n\nThe sequencing data is ALREADY LOADED in the analysis "
        f"kernel as: {', '.join(profiled)}. Replicate counts per group "
        "and data type were established by reading it and appear above."
        "\nDo NOT plan a step that re-reads these files from disk. Do "
        "NOT plan a step whose acceptance condition restates how many "
        "samples are expected -- the counts above are the measurement, "
        "not a target. The first step should verify the loaded object: "
        "its dimensions, its obs columns, and the group labels it "
        "carries."
    )


def _build_swallowed_error_feedback(error_type: str, doc_hint: str) -> str:
    """Build the steering message injected when agent code caught a technical
    error and tried to skip the step. Pure function (no I/O) for testability."""
    msg = (
        f"\n[System] Your code caught a {error_type} and recorded a skip/abandon "
        f"decision. A skip is ONLY acceptable when the DATA is genuinely "
        f"incompatible (e.g. missing spliced/unspliced layers, no overlapping "
        f"barcodes). If this was an API or version error, do NOT skip: it is "
        f"fixable. Correct the call and retry. If the planned scientific question "
        f"still cannot be answered, consult the PI and record the observed "
        f"diagnostics and method decision. DPT/PAGA answer different questions "
        f"from RNA velocity and must never be presented as equivalent fallbacks."
    )
    if doc_hint:
        msg += f"\n[API Documentation]\n{doc_hint}"
    else:
        msg += (
            "\nCall lookup_documentation(function_path=...) for the failing "
            "function before retrying."
        )
    return msg


_MARKER_DB = None


def _get_marker_db():
    """Lazily construct the shared MarkerDB; sessions that never need DB priors
    don't pay for it at import time."""
    global _MARKER_DB
    if _MARKER_DB is None:
        _MARKER_DB = MarkerDB()
    return _MARKER_DB


def marker_priors_write(organism: str, workspace_dir):
    """模块级间接层，便于测试 monkeypatch。"""
    return _get_marker_db().write_workspace_input(organism, workspace_dir)
