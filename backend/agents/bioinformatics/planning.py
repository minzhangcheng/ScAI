# Analysis-plan generation, incremental revision, and checkpoint discovery.
# Moved verbatim out of backend/agents/bioinformatics_agent.py; composed into BioinformaticsAgent.
"""
Bioinformatics Agent - Handles snRNA-seq analysis with iterative code execution
Supports autonomous technical steps and PI consultation for biological decisions
With step-level checkpointing for recovery from interruptions
"""
from typing import Dict, Any, List, Optional, Callable, Awaitable, Tuple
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
from ...services.sample_design import sequencing_design_instruction
from ...services.method_decision_cards import build_planning_guidance_query

from ...utils.formatting import (
    as_list,
    coerce_json_text,
    format_revision_history,
    render_plan_steps,
    safe_parse_json,
    truncate_for_llm,
)
from ...utils.mechanism_policy import MECHANISM_EVIDENCE_POLICY
from ...utils.bioinformatics_evidence import normalize_evidence_summary
from ...utils.direction_payload import (
    DirectionContext,
    build_direction_context_block,
    resolve_direction_context,
)

# Configure logger
logger = logging.getLogger(__name__)

# Prompt budgets for rendered plan steps. Generous on purpose: a revision that
# cannot see what a step consumed and why will regenerate those fields from the
# title alone, which is how a plan's biology decays into pure methodology over
# successive PI review rounds.
_COMPLETED_STEPS_BUDGET = 16_000
_AFFECTED_STEPS_BUDGET = 28_000


from .planning_support import (
    render_pi_modifications,
    _normalize_plan_boundary,
    REJECTED_PLAN_POLICY,
    _planner_modality_line,
)


from .shared import (  # noqa: F401
    Dict,
    Any,
    List,
    Optional,
    Callable,
    Awaitable,
    Tuple,
    asyncio,
    functools,
    json,
    logging,
    base64,
    io,
    uuid,
    re,
    ast,
    textwrap,
    time,
    Path,
    datetime,
    aiofiles,
    BaseAgent,
    AgentConfig,
    AgentSettingsProvider,
    validate_code_safety,
    DANGEROUS_PATTERNS,
    extract_code_from_markdown,
    LocalJupyterSandbox,
    CodeExecutionResult,
    _TPL_NOOP_INSTALL,
    CheckpointManager,
    inspect,
    _json,
    ora_kernel,
    MarkerDB,
    summarize_database_priors,
    _ORA_KERNEL_SRC,
    format_revision_history,
    truncate_for_llm,
    MECHANISM_EVIDENCE_POLICY,
    _TPL_SAFE_CLOSE_ALL,
    _TPL_PLT_RESTORE_BASELINE,
    _build_exec_autosave_wrapper,
    _build_publication_figure_wrapper,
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
    TOOLS,
    KNOWN_TOOL_NAMES,
    build_gate_skip_note,
    count_saved_figures,
    AgentType,
    AnalysisPhase,
    AnalysisState,
    MessageRole,
    CodeExecution,
    DataDrivenMechanismProgram,
    PublicationFigure,
    FigureReviewStatus,
    AnalysisStep,
    PlanStage,
    DATA_TYPE_SCRNASEQ,
    DATA_TYPE_BULK_RNASEQ,
    OpenAICompatibleClient,
    ToolCall,
    UpstreamExhaustedError,
    EMPTY_CONTENT_PLACEHOLDER,
    tool_calls_are_paired,
    append_missing_tool_results,
    strip_ansi,
    extract_error_type,
    TECHNICAL_ERROR_TYPES,
    detect_swallowed_error,
    build_expression_preflight_code,
    extract_sensitive_expression_inputs,
    mutates_expression_representation,
    parse_expression_contracts,
    prepares_expression_before_sensitive_call,
    record_expression_contract,
    record_invalidated_file_stems,
    record_representation_change,
    unchanged_artifact_stems,
    workspace_artifact_versions,
    SupervisorEvalResult,
    _DYNAMIC_CONTEXT_PREFIX,
    _APPROVED_PLAN_PREFIX,
    _CELL_TYPE_ASSIGN_RE,
    _FAILED_EVIDENCE_OUTPUT_RE,
    build_approved_plan_context,
    inject_revised_plan_context,
    execution_supports_evidence,
    successful_evidence_executions,
    _STAGE1_GUIDANCE,
    _STAGE2_GUIDANCE,
    _stage_guidance_text,
    build_bulk_profile_block,
    build_loaded_objects_block,
    _build_swallowed_error_feedback,
    _MARKER_DB,
    _get_marker_db,
    marker_priors_write,
)


class PlanningMixin:
    """Analysis-plan generation, incremental revision, and checkpoint discovery."""

    async def _call_planning_llm(self, prompt: str, *, temperature: float) -> str:
        """Run one no-history planning call with bounded outcome retries.

        The budget lives in ``chat_without_history`` so every call site shares
        one. Wrapping again here would nest two, and a persistently broken
        upstream would then be paid for 4x4 = 16 times.
        """

        async def notify_retry(attempt, max_retries, delay, error):
            await self._notify(
                "status",
                "Planning LLM response was incomplete; retrying the same request "
                f"({attempt}/{max_retries}) in {delay:.0f}s.",
            )

        return await self.chat_without_history(
            prompt, temperature=temperature, on_retry=notify_retry,
        )

    def _research_context_block(self, state: AnalysisState) -> str:
        """Objective, active direction, and that direction's own open questions.

        Planning prompts previously carried only the PI's task list. When a
        revision round re-derived the plan, nothing in its prompt stated what
        the study was for, so the model had no basis for keeping content the
        tasks had introduced.

        """
        parts: List[str] = []
        objective = truncate_for_llm(
            str(getattr(state, "initial_instruction", "") or ""),
            max_chars=3_000,
        )
        if objective:
            parts.append(f"\n## Research Objective\n{objective}")
        direction = str(getattr(state, "current_round_direction", "") or "").strip()
        if direction:
            parts.append(f"\n## Current Research Direction\n{direction}")
        try:
            context = resolve_direction_context(state, direction)
        except Exception:  # defensive: malformed history must not block planning
            logger.warning("[Bioinformatics] Could not resolve direction payload", exc_info=True)
            context = DirectionContext()
        block = build_direction_context_block(context)
        if block:
            parts.append(block)
        return "\n".join(parts)

    def _checkpoint_state_dir(self) -> str:
        """Resolve the directory where this session's checkpoint lives.

        Mirrors the resolution used inside run_autonomous_analysis so both
        agree on the checkpoint path.
        """
        if hasattr(self.sandbox, 'state_dir') and self.sandbox.state_dir:
            return str(self.sandbox.state_dir)
        state_dir = str(Path(self.sandbox.working_dir) / "states")
        Path(state_dir).mkdir(parents=True, exist_ok=True)
        return state_dir

    async def has_resumable_checkpoint(
        self, state: AnalysisState, planning_stage: str = "full"
    ) -> bool:
        """True when a non-completed checkpoint for the current round+stage exists.

        The workflow node uses this to decide whether a re-entry (e.g. the user
        clicking Retry after an LLM failure) should resume the autonomous loop
        directly. On resume, run_autonomous_analysis restores the conversation
        from the checkpoint and discards the freshly-built instruction, so the
        PI planning prelude (goal definition, task refinement, pre-execution
        snapshot) is wasted work — and worse, re-runs PI LLM calls that confuse
        the user and can fail the same way. The deeper message-shape validation
        still happens inside run_autonomous_analysis; this is only the cheap
        gate that distinguishes "fresh start" from "resume".

        The planning_stage check mirrors run_autonomous_analysis: stage1 and
        stage2 share a round_number, so a not-yet-cleared stage1 checkpoint must
        NOT be treated as resumable when stage2 begins. Only an explicit stage
        mismatch disqualifies it (pre-fix checkpoints carry no planning_stage).
        """
        from . import executor_checkpoint

        plan = getattr(state, "current_plan", None)
        source = getattr(plan, "adata_source", None)
        run_scope = str(
            getattr(plan, "bioinformatics_run_scope_id", "") or ""
        )
        settlement_scope = str(
            getattr(plan, "bioinformatics_settlement_scope_id", "") or ""
        )
        preparation = None
        preparation_id = str(
            getattr(plan, "adata_source_preparation_id", "") or ""
        )
        for record in getattr(state, "adata_source_preparations", None) or []:
            if str(getattr(record, "preparation_id", "") or "") == preparation_id:
                preparation = record
                break
        legacy_allowed = bool(
            getattr(source, "mode", "current") == "current"
            and not getattr(state, "adata_source_preparations", None)
            and not getattr(state, "adata_live_bindings", None)
            and not getattr(state, "adata_checkpoints", None)
        )
        expected_identity = None
        try:
            if run_scope and settlement_scope:
                identity = executor_checkpoint.build_executor_checkpoint_identity(
                    state,
                    run_kind="ordinary",
                    planning_stage=planning_stage,
                    run_scope_id=run_scope,
                    settlement_scope_id=settlement_scope,
                    source_selection=source,
                    preparation=preparation,
                )
                checkpoint_mgr = CheckpointManager(
                    session_id=state.id,
                    state_dir=self._checkpoint_state_dir(),
                    prefix=executor_checkpoint.executor_checkpoint_prefix(
                        run_kind="ordinary",
                        scope_digest=identity.scope_digest,
                    ),
                )
                expected_identity = identity.checkpoint_fields()
            elif legacy_allowed:
                checkpoint_mgr = CheckpointManager(
                    session_id=state.id,
                    state_dir=self._checkpoint_state_dir(),
                    prefix=executor_checkpoint.legacy_checkpoint_prefix(),
                )
            else:
                return False
            checkpoint = await checkpoint_mgr.load()
        except Exception:
            return False
        if not checkpoint or checkpoint.get('completed', False):
            return False
        if checkpoint.get('round_number') != state.current_round:
            return False
        cp_stage = checkpoint.get('planning_stage')
        if cp_stage is not None and cp_stage != planning_stage:
            return False
        if expected_identity:
            if executor_checkpoint.validate_checkpoint(
                checkpoint,
                current_round=state.current_round,
                planning_stage=planning_stage,
                expected_identity=expected_identity,
            ):
                return False
        elif not legacy_allowed or checkpoint.get("_scope_digest"):
            return False
        return True

    def _normalize_report_finding_records(self, args: dict) -> list[dict]:
        """Normalize legacy shapes while retaining per-finding provenance."""
        raw = args.get("findings")
        items = [raw] if isinstance(raw, dict) else _ensure_list(raw)
        fallback_ids = [
            str(value).strip()
            for value in _ensure_list(args.get("evidence_execution_ids"))
            if str(value).strip()
        ]
        records = []
        for item in items:
            if isinstance(item, dict):
                text = item.get("text", item.get("finding", ""))
                if isinstance(text, str) and text.strip():
                    records.append({
                        "text": text,
                        "modality": item.get("modality"),
                        "evidence_execution_ids": [
                            str(value).strip()
                            for value in _ensure_list(
                                item.get("evidence_execution_ids"),
                            )
                            if str(value).strip()
                        ] or fallback_ids,
                        **({"evidence_summary": normalize_evidence_summary(item["evidence_summary"])}
                           if isinstance(item.get("evidence_summary"), dict) else {}),
                    })
            elif isinstance(item, str):
                if item.strip():
                    records.append({
                        "text": item,
                        "modality": None,
                        "evidence_execution_ids": fallback_ids,
                    })
        return records

    async def _handle_report_findings(self, args: dict) -> list:
        records = self._normalize_report_finding_records(args)
        findings = [record["text"] for record in records]
        self._last_finding_records = records
        self._last_findings = findings
        return findings
