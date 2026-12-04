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
from itertools import islice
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
from ...constants import PROFILED_OBJECTS_KEY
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


def _parse_text_plan_json(response: Any) -> Dict[str, Any]:
    """Extract one complete JSON object from a text-plan response."""
    text = str(response or "")
    start = text.find("{")
    if start < 0:
        return {}
    stack: list[str] = []
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack or stack.pop() != {"}": "{", "]": "["}[char]:
                return {}
            if not stack:
                parsed = safe_parse_json(text[start:index + 1], default={})
                return parsed if isinstance(parsed, dict) else {}
    return {}


# Prompt budgets for rendered plan steps. Generous on purpose: a revision that
# cannot see what a step consumed and why will regenerate those fields from the
# title alone, which is how a plan's biology decays into pure methodology over
# successive PI review rounds.
_COMPLETED_STEPS_BUDGET = 16_000
_AFFECTED_STEPS_BUDGET = 28_000


from .planning_support import (
    render_pi_modifications,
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
    PLAN_REVISION_NEEDED_TAG,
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
    _build_swallowed_error_feedback,
    _MARKER_DB,
    _get_marker_db,
    marker_priors_write,
)


class _HostPlanDiagnostic(str):
    """Host error provenance that survives dict copies and cannot come from JSON."""


class PlanGenerationFailure(RuntimeError):
    """Bounded, typed signal that a planner failed plan validation."""

    def __init__(self, detail: str, *, phase: str = "", stage: str = "full"):
        self.detail = str(detail or "missing or invalid steps")
        self.phase = str(phase)
        self.stage = str(stage)
        super().__init__(
            "Plan generation failed validation after "
            f"the bounded JSON repair attempt (phase={self.phase}, "
            f"stage={self.stage}): {self.detail}"
        )


def _substantive_text_plan_body(body: str) -> bool:
    """True for a real plan document, not a generated header-only envelope."""
    text = str(body or "").strip()
    if not text:
        return False
    content_lines = [
        line.strip() for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return any(
        sum(character.isalnum() for character in line) >= 12
        for line in content_lines
    )


def _planning_stage_objective(planning_stage: str, modalities: Dict[str, Any]) -> str:
    """Describe the work appropriate to this stage and the observed assays."""
    if planning_stage == "stage1":
        tasks = ["inspect inputs, assess quality, filter and normalize"]
        if "scRNA-seq" in modalities:
            tasks.append("assess doublets and batches, select variable genes, cluster and annotate cell types")
        if "bulk RNA-seq" in modalities:
            tasks.append("inspect sample-level structure in the bulk matrix")
        return "Stage 1 foundation: " + "; ".join(tasks) + ". Defer downstream comparisons to Stage 2."
    if planning_stage == "stage2":
        return ("Plan downstream comparisons, enrichment and direction candidates compatible with the "
                "observed assays. Build on the accepted Stage 1 foundation without repeating it.")
    return "Analyze the selected direction using the accepted foundation and its evidence."


def _render_design_map_identity(identity: Dict[str, Any]) -> str:
    """One design-map identity line without any of its sample labels."""
    return (
        f"- object={identity.get('object_name')!r}; "
        f"data_type={identity.get('data_type')!r}; "
        f"sample_key={dict(identity.get('sample_key') or {})!r}; "
        f"group_key={identity.get('group_key')!r}; "
        f"label_digest={str(identity.get('label_digest') or '')[:16]}; "
        f"content_digest={str(identity.get('content_digest') or '')[:16]}"
    )


def _validate_text_plan_envelope(payload: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    from ...models.plan_text import structured_payload_as_text

    if any(
        key in payload and payload.get(key) not in (None, "")
        for key in ("id", "plan_id", "plan_version")
    ):
        raise PlanGenerationFailure(
            "the model may not supply host plan identity",
        )
    body = str(payload.get("body") or "").strip()
    if not body and isinstance(payload.get("steps"), list):
        if not payload.get("steps"):
            raise PlanGenerationFailure(
                "the plan response contained an empty step envelope",
            )
        body = structured_payload_as_text(payload).strip()
    if not _substantive_text_plan_body(body):
        raise PlanGenerationFailure(
            "the text plan body is empty or only a header",
        )
    raw_draft = payload.get("cohort_declaration")
    if not isinstance(raw_draft, dict):
        raise PlanGenerationFailure(
            "the plan response did not include a cohort declaration draft",
        )
    if any(
        key in raw_draft and raw_draft.get(key) not in (None, "")
        for key in ("plan_id", "plan_version", "id")
    ):
        raise PlanGenerationFailure(
            "the model may not supply host plan identity on the cohort declaration",
        )
    if raw_draft.get("scope") not in {"full", "subset"}:
        raise PlanGenerationFailure(
            "the cohort declaration must declare scope full or subset",
        )
    return body, raw_draft


def _plan_deliverables(raw: Any, *, clamp_text: bool = False) -> List[Any]:
    """Validate raw B8-lite checklist items through the AnalysisPlan model."""
    from ...models.schema_parts.session import normalize_plan_deliverables

    try:
        return normalize_plan_deliverables(raw, clamp_text=clamp_text)
    except ValueError as exc:
        raise PlanGenerationFailure(f"invalid plan deliverables: {exc}") from exc


def _resolve_revised_deliverables(
    payload: Dict[str, Any],
    *,
    previous: Any,
    clamp_text: bool = False,
) -> List[Any]:
    """Revised checklist: omitted keeps the previous one, [] clears it."""
    if "deliverables" not in payload:
        if previous is None:
            return []
        return _plan_deliverables(
            getattr(previous, "deliverables", []), clamp_text=clamp_text,
        )
    return _plan_deliverables(payload.get("deliverables"), clamp_text=clamp_text)


def _render_deliverables(plan: Any) -> str:
    """Render a plan's checklist for the planner prompt (no-op when empty)."""
    items = list(getattr(plan, "deliverables", None) or []) if plan is not None else []
    lines: List[str] = []
    for item in items:
        if isinstance(item, dict):
            item_id, kind, text = item.get("id"), item.get("kind"), item.get("text")
        else:
            item_id = getattr(item, "id", "")
            kind = getattr(item, "kind", "")
            text = getattr(item, "text", "")
        lines.append(f"- {item_id} [{kind}]: {text}")
    return "\n".join(lines)


class PlanningMixin:
    """Analysis-plan generation, incremental revision, and checkpoint discovery."""

    def _parse_plan_response(self, response: str) -> dict:
        """Require a complete JSON object before accepting executable steps.

        The shared forgiving parser may synthesize closing strings/brackets for
        truncated output. That would turn an unfinished plan into an apparently
        valid revision and discard steps from the previous complete plan.
        Markdown fences, surrounding prose, and syntax repair inside a closed
        JSON envelope remain supported.
        """
        start = response.find("{") if response else -1
        stack = []
        in_string = False
        escaped = False
        for index in range(start, len(response or "")) if start >= 0 else ():
            char = response[index]
            if escaped:
                escaped = False
                continue
            if char == "\\" and in_string:
                escaped = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char in "{[":
                stack.append(char)
            elif char in "}]":
                if not stack or stack.pop() != {"}": "{", "]": "["}[char]:
                    break
                if not stack:
                    # BaseAgent's wrapper also returns a parse_error dict on
                    # failure, which is indistinguishable from model JSON here.
                    parsed = safe_parse_json(response[start:index + 1], default=None)
                    if not isinstance(parsed, dict):
                        return {
                            "steps": [],
                            "parse_error": _HostPlanDiagnostic(
                                "Failed to extract valid JSON from response"
                            ),
                        }
                    parsed.pop("_incomplete_plan_json", None)
                    return parsed
        return {
            "steps": [],
            "_incomplete_plan_json": start >= 0,
            "parse_error": _HostPlanDiagnostic(
                "Incomplete or invalid plan JSON: missing a closed JSON object"
            ),
        }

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

    def _method_decision_guidance_block(self, *query_parts: Any) -> str:
        """Return optional, bounded planning context without selecting a method."""
        try:
            if self._provider.get_method_decision_guidance_enabled() is not True:
                return ""
        except Exception as exc:
            logger.warning(
                "[Bioinformatics] method decision guidance switch unavailable: %s",
                exc,
            )
            return ""

        try:
            from ...services.method_decision_cards import guidance_for_query

            query = "\n".join(str(part) for part in query_parts if part)
            guidance = guidance_for_query(query)
        except Exception as exc:
            logger.warning(
                "[Bioinformatics] method decision guidance unavailable: %s", exc
            )
            return ""
        if not guidance:
            return ""
        return f"""

## Non-binding Method Decision Guidance
The retrieved guidance compares unranked approaches. Use observed facts to choose
and justify an executable method and its material parameters. Do not treat a
card as a required method or threshold. Explain any unresolved material
alternative and its consequence in the plan body for PI review.

{guidance}"""

    async def _planning_label_context(self, state, *, plan=None):
        """Freeze the observations used to write this version before awaiting the planner."""
        from ...services.cohort_design import label_source_for_plan, sample_label_universe
        from ...services.working_memory.probe import probe_kernel

        observation = await probe_kernel(getattr(self, "sandbox", None))
        universe = sample_label_universe(state, label_source_for_plan(state, plan))
        snapshot = {key: universe[key] for key in ("source", "verified", "label_digest", "maps")}
        return observation.probe if observation.ok else None, universe, snapshot

    def _plan_shared_context(
        self,
        state: AnalysisState,
        *,
        phase: str,
        planning_stage: PlanStage,
        pi_tasks: Optional[List[Any]],
        overview: str,
        label_universe: Optional[Dict[str, Any]] = None,
        kernel_observation: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Bounded host facts shared by initial and revised text-plan prompts.

        Every block is truncated on its own so a long sample map cannot crowd
        out the PI's current feedback, and a cut list is labelled as incomplete
        rather than presented as the full cohort.
        """
        from ...services.sample_design import samples_per_group_by_modality

        def bounded(label: str, text: Any, cap: int) -> str:
            value = str(text or "").strip()
            if not value:
                return ""
            if len(value) > cap:
                value = (
                    value[:cap]
                    + f"\n[... {label} truncated at {cap} characters; the "
                    "omitted part is not shown and must not be assumed ...]"
                )
            return value

        parts: List[str] = []
        research = bounded(
            "research context", self._research_context_block(state), 3_000,
        )
        if research:
            parts.append(research)

        try:
            modalities = samples_per_group_by_modality(state)
        except Exception:
            logger.warning("[Bioinformatics] Could not resolve planning modality design", exc_info=True)
            modalities = {}
        modality_lines: List[str] = []
        for modality in sorted(modalities):
            counts = modalities.get(modality) or {}
            if counts:
                rendered = ", ".join(f"{name}={count}" for name, count in counts.items())
                modality_lines.append(f"- {modality}: {rendered}")
            else:
                modality_lines.append(
                    f"- {modality}: presence recorded, independent-unit counts "
                    "unresolved for at least one declared group"
                )
        stage_lines = [
            "## Stage and observed modalities",
            f"Planning stage: {planning_stage}",
            f"Phase: {phase}",
        ]
        if modality_lines:
            stage_lines.extend(modality_lines)
        else:
            stage_lines.append("- No sequencing modality is recorded in the uploaded design.")
        profiling_status = dict(
            dict(getattr(state, "sandbox_state", None) or {}).get("profiling_status")
            or {}
        )
        if profiling_status and (
            str(profiling_status.get("status") or "") != "completed"
            or int(profiling_status.get("records") or 0) == 0
        ):
            reason = str(profiling_status.get("summary") or "").strip()[:500]
            stage_lines.append(
                "- Replicate counts are unverified by data profiling"
                + (f" ({reason})" if reason else "")
                + "; use the declared design as fallback and do not claim measured counts."
            )
        if {"scRNA-seq", "bulk RNA-seq"}.issubset(modalities):
            stage_lines.append("Keep the single-cell and bulk objects distinct; establish whether their samples are shared before comparing them.")
        stage_lines.append(
            _planning_stage_objective(str(planning_stage), modalities)
        )
        parts.append("\n".join(stage_lines))

        profiled_names = [
            str(name) for name in (
                dict(getattr(state, "sandbox_state", None) or {}).get(
                    PROFILED_OBJECTS_KEY
                ) or []
            ) if str(name)
        ]
        observation = (
            kernel_observation if isinstance(kernel_observation, dict) else None
        )
        observed_by_name: Dict[str, Any] = {}
        if observation is not None:
            observed_by_name = {
                str(item.get("name")): item
                for item in observation.get("objects") or []
                if isinstance(item, dict) and str(item.get("name") or "")
            }
        observation_available = (
            observation is not None
            and isinstance(observation.get("objects"), list)
        )
        observation_complete = bool(
            observation_available and observation.get("complete") is True
        )
        object_names = sorted(set(profiled_names) | set(observed_by_name))
        if object_names:
            kernel_lines = ["## Kernel object observation (bounded read-only probe)"]
            if not observation_available:
                kernel_lines.append(
                    "No current kernel probe observation is available. The "
                    "objects below are historical observations only; check "
                    "whether each exists before use, and do not claim it is loaded."
                )
            elif not observation_complete:
                kernel_lines.append(
                    "The current kernel probe was bounded or incomplete. An "
                    "object absent from it may still be loaded: check before use, "
                    "and do not claim an unlisted object is loaded."
                )
            for name in object_names:
                if name in observed_by_name:
                    kernel_lines.append(
                        f"- {name!r}: observed loaded in the current kernel; "
                        "inspect it before use and do not reread it from disk."
                    )
                elif observation_complete:
                    kernel_lines.append(
                        f"- {name!r}: not present in the complete kernel "
                        "observation at planning time; it is a historical "
                        "observation only. Check whether it exists before use; do "
                        "not claim it is loaded."
                    )
                else:
                    kernel_lines.append(
                        f"- {name!r}: historical observation only; it was not "
                        "included in the current kernel observation, which may be "
                        "bounded. Check whether it exists before use; do not claim "
                        "it is loaded."
                    )
            parts.append(bounded("kernel object observation", "\n".join(kernel_lines), 2_500))

        design = bounded(
            "experimental design",
            state.build_experimental_design_summary(),
            4_000,
        )
        if design:
            parts.append(f"## Experimental design (declared vs observed)\n{design}")

        sequencing = bounded(
            "measured sequencing design", sequencing_design_instruction(state), 3_000,
        )
        if sequencing:
            parts.append(
                "## Measured sequencing design (facts, not a method choice)\n"
                + sequencing
            )

        if getattr(state, "bulk_input_profiles", None):
            profile_lines = []
            for profile in state.bulk_input_profiles[:12]:
                profile_lines.append(
                    f"- source_file_id={profile.source_file_id}; shape={profile.shape}; "
                    f"candidate_sample_columns={profile.candidate_sample_columns}; "
                    f"annotation_columns={profile.annotation_columns}; "
                    f"declared_scale={profile.declared_scale}; "
                    f"profile_status={profile.profile_status}"
                )
            if len(state.bulk_input_profiles) > 12:
                profile_lines.append(
                    f"[... {len(state.bulk_input_profiles) - 12} further bulk "
                    "input profiles omitted ...]"
                )
            parts.append(
                "## Host-observed bulk input profiles (input facts)\n"
                "These profiles describe what the files contain. They do not choose "
                "a statistical method; state any unresolved method choice and its "
                "consequence in the plan.\n"
                + bounded("bulk input profiles", "\n".join(profile_lines), 3_000)
            )

        identity_lines = ["## Sample and group identity (exact labels)"]
        groups = list(getattr(state, "treatment_groups", None) or [])
        if groups:
            for group in sorted(groups, key=lambda item: getattr(item, "order", 0)):
                identity_lines.append(
                    f"- group name={group.name!r}; id={group.id!r}; "
                    f"declared_samples={group.sample_count}; "
                    f"description={getattr(group, 'description', '')!r}"
                )
        else:
            identity_lines.append("- No treatment groups are defined.")

        from ...services.cohort_design import design_map_applies_to_source, sample_label_universe

        universe = label_universe if label_universe is not None else sample_label_universe(state)
        source = universe["source"]
        identity_lines.append(f"Label source: object={source['object_name']!r}; modalities={source['modalities']!r}.")
        if universe["verified"] is True:
            identity_lines.append("Verified sample-to-group maps (exact case preserved):")
            matches = (m for m in state.design_maps if m.verified and m.sample_to_group
                       and design_map_applies_to_source(state, source, m))
            for design_map in islice(matches, 8):
                pairs = design_map.sample_to_group
                rendered = ", ".join(f"{label!r} -> {group!r}" for label, group in islice(pairs.items(), 60))
                if len(pairs) > 60:
                    rendered += f" ... [{len(pairs) - 60} further sample labels omitted]"
                identity_lines.append(f"- object={design_map.object_name!r}; group_key={design_map.group_key!r}; {rendered}")
        else:
            identity_lines.append("Exact sample labels cannot be verified for this source. Do not invent labels or reject a plan solely because its map is missing or ambiguous.")
            if universe["conflicts"]:
                identity_lines.append("Conflicting or ambiguous verified map identities:")
                identity_lines.extend(_render_design_map_identity(item) for item in universe["conflicts"][:8])
        if len(universe["maps"]) > 8:
            identity_lines.append(f"[... {len(universe['maps']) - 8} further verified sample-to-group maps omitted ...]")
        parts.append(bounded("sample and group identity", "\n".join(identity_lines), 8_000))

        try:
            from ...services.plan_scope import resolve_foundation_inventory

            inventory = resolve_foundation_inventory(state, reconstruct=True)
        except Exception:
            logger.warning("[Bioinformatics] Could not resolve foundation inventory", exc_info=True)
            inventory = None
        if inventory is not None:
            foundation_lines = [
                "## Current verifiable work (accepted foundation)",
                f"- inventory_id={inventory.inventory_id}; provenance={inventory.provenance}; "
                f"round={inventory.round_number}; planning_stage={inventory.planning_stage}; "
                f"plan_id={inventory.plan_id}",
                f"- checkpoint_id={inventory.adata_checkpoint_id or 'none'}; "
                f"cohort_digest={str(inventory.cohort_digest or '')[:16] or 'none'}",
            ]
            for step in inventory.steps[:30]:
                foundation_lines.append(
                    f"- accepted step {step.plan_step_id}: {step.title!r} "
                    f"(method={step.method!r}; "
                    f"evidence={list(step.evidence_execution_ids or [])})"
                )
            if len(inventory.steps or []) > 30:
                foundation_lines.append(
                    f"[... {len(inventory.steps) - 30} further accepted foundation "
                    "steps omitted ...]"
                )
            if inventory.observed_adata_structure:
                foundation_lines.append(
                    f"- observed structure: {json.dumps(inventory.observed_adata_structure, default=str)[:1_000]}"
                )
            foundation_lines.append(
                "Reuse only the recorded objects/steps above and cite their evidence "
                "when claiming prior work. Do not assert that any other object or "
                "result is still loaded in the kernel without such evidence."
            )
        else:
            foundation_lines = [
                "## Current verifiable work (accepted foundation)",
                "No accepted foundation inventory is recorded for this lineage. Do not "
                "claim that prior results or objects are currently loaded.",
            ]
        parts.append("\n".join(foundation_lines))

        guidance = self._method_decision_guidance_block(
            str(getattr(state, "initial_instruction", "") or "")[:2_000],
            phase,
            "\n".join(str(task) for task in (pi_tasks or [])[:20]),
            overview,
        )
        method_lines = [
            "## Method and evidence boundary",
            MECHANISM_EVIDENCE_POLICY,
            "Available data and citation resources are those recorded by the host. "
            "Do not plan new profiling, external dataset retrieval, or downloads to "
            "assemble this plan; if a fact is unavailable, record the limitation.",
        ]
        parts.append(
            bounded("method and evidence boundary", "\n\n".join(method_lines), 3_200)
        )
        if guidance:
            # The card body is the useful part: method_decision_cards renders at
            # most two cards of ~2.6-3.3k characters, so it needs its own budget
            # instead of sharing one cap with the fixed policy text above.
            # The card body is the useful part: method_decision_cards renders at
            # most two cards of ~2.6-3.3k characters each, and the block adds a
            # short preamble, so a 6.0k cap would always truncate a full pair.
            parts.append(bounded("method decision guidance", guidance, 6_600))

        tasks_text = "\n".join(f"- {item}" for item in (pi_tasks or []))
        overview_text = bounded("PI overview", overview, 4_000)
        intent_lines = [
            "## PI intent",
            "PI overview: " + (overview_text or "(none)"),
            "PI tasks:",
            bounded("PI tasks", tasks_text, 6_000) or "(none beyond the research context)",
        ]
        parts.append("\n".join(intent_lines))

        context = "\n\n".join(parts)
        if len(context) > 32_000:
            # Cut whole blocks, not characters: a mid-block cut could delete the
            # method/evidence boundary or the decision guidance entirely, which
            # is exactly what the planner needs to stay honest.
            core_indexes = [
                index for index, part in enumerate(parts)
                if part.startswith("## Method and evidence boundary")
                or "Non-binding Method Decision Guidance" in part[:120]
            ]
            keep: List[int] = list(core_indexes)
            head_size = sum(len(parts[index]) + 2 for index in keep)
            for index in range(len(parts)):
                if index in keep:
                    continue
                size = len(parts[index]) + 2
                if head_size + size > 20_000:
                    break
                keep.append(index)
                head_size += size
            tail_indexes: List[int] = []
            tail_size = 0
            for index in range(len(parts) - 1, -1, -1):
                if index in keep:
                    continue
                size = len(parts[index]) + 2
                if tail_size + size > 12_000:
                    break
                tail_indexes.append(index)
                tail_size += size
            keep_set = set(keep) | set(tail_indexes)
            omitted = [
                index for index in range(len(parts)) if index not in keep_set
            ]
            boundary = min(tail_indexes) if tail_indexes else len(parts)
            omitted_chars = sum(len(parts[index]) + 2 for index in omitted)
            chunks: List[str] = []
            if omitted:
                titles = []
                for index in omitted:
                    lines = parts[index].splitlines()
                    titles.append(lines[0][:120] if lines else "(block)")
                marker = (
                    f"[... {len(omitted)} plan input block(s) omitted from the "
                    f"middle; {omitted_chars} characters ...]\n"
                    + "\n".join(f"- {title}" for title in titles)
                )
            else:
                marker = ""
            for index in range(len(parts)):
                if index == boundary and marker:
                    chunks.append(marker)
                if index in keep_set:
                    chunks.append(parts[index])
            if marker and boundary == len(parts):
                chunks.append(marker)
            context = "\n\n".join(chunks)
        return context

    async def generate_analysis_plan(
        self,
        state: AnalysisState,
        pi_tasks: List[str],
        overview: str,
        phase: str,
        planning_stage: PlanStage = "full",
        previous_results: Optional[Dict[str, Any]] = None,
        existing_plan: Optional['AnalysisPlan'] = None,
    ) -> 'AnalysisPlan':
        """Generate a method-level analysis plan based on PI's tasks.

        Args:
            state: Current analysis state
            pi_tasks: PI's assigned tasks (strings or dicts with task/rationale/expected_outcome)
            overview: PI's overall strategy description
            phase: "exploration" or "innovation"
            planning_stage: "full", "stage1" (QC+clustering+annotation), or "stage2" (downstream)
            previous_results: Results from stage1 (only for stage2 planning)
            existing_plan: Existing plan to revise (for mid-execution revision)

        Returns:
            AnalysisPlan with method-level steps
        """
        from ...services.plan_format import ensure_plan_writable

        ensure_plan_writable(state)
        return await self._generate_text_analysis_plan(
            state,
            pi_tasks=pi_tasks,
            overview=overview,
            phase=phase,
            planning_stage=planning_stage,
            previous_results=previous_results,
            existing_plan=existing_plan,
        )

    async def _generate_text_analysis_plan(
        self,
        state: AnalysisState,
        *,
        pi_tasks: List[str],
        overview: str,
        phase: str,
        planning_stage: PlanStage,
        previous_results: Optional[Dict[str, Any]],
        existing_plan: Optional['AnalysisPlan'],
    ) -> 'AnalysisPlan':
        from ...models.schemas import AdataSourceSelection, AnalysisPlan
        from ...services.plan_scope import render_innovation_text_context

        draft_selection = (
            existing_plan.adata_source.model_copy(deep=True)
            if existing_plan is not None
            else AdataSourceSelection()
        )
        kernel_observation, label_universe, label_snapshot = (
            await self._planning_label_context(
                state, plan=existing_plan,
            )
        )
        previous_text = truncate_for_llm(
            json.dumps(previous_results or {}, indent=2, default=str),
            max_chars=6_000,
        )
        revision = existing_plan is not None
        existing_text = (
            truncate_for_llm(str(getattr(existing_plan, "body", "") or ""), 24_000)
            if existing_plan is not None else ""
        )
        prompt = f"""You are writing the scientific analysis plan for one Bioinformatics batch.

{render_innovation_text_context(state, plan=existing_plan, phase=phase, planning_stage=planning_stage)}

{self._plan_shared_context(state, phase=phase, planning_stage=planning_stage, pi_tasks=pi_tasks, overview=overview, label_universe=label_universe, kernel_observation=kernel_observation)}

Previous results available at this boundary:
{previous_text or '(none)'}

The approved scientific plan is a complete Markdown document. Headings, tables,
numbering and section order are your choice. It must explain the stage, the
objective, the selected direction intent when present, reuse of prior
foundation/results, the analytical steps, expected outputs, and limitations.
Do not emit a step schema or a JSON plan-step array. A tolerated JSON envelope
with `steps` is not an executable plan; if you use JSON, put the full Markdown
document in `body`.

Every plan version must also include a host-owned cohort declaration draft:
- scope: "full" or "subset"
- excluded_samples: exact sample labels (usually empty)
- excluded_groups: group names or ids (usually empty)
- regrouping: exact description of merged/redefined groups, or null
- subset_rule: cell-type/cluster subset of the same samples, or null
Do not invent plan ids or plan versions; the host binds them.

Also emit an approved deliverable checklist `deliverables`: at most 20 items,
each {{"id": "<unique short slug or id>", "kind": "figure" | "table" | "method",
"text": "<what the deliverable must show>"}}. Ids must be unique and non-blank;
text must be non-blank and at most 500 characters (one sentence). On a revision,
omit `deliverables` to keep the current plan's checklist, or send the full
replacement list (an empty list clears it).

Return strict JSON:
{{"body": "<complete Markdown plan document>",
  "change_explanation": {"required for a revision" if revision else "null for an initial plan"},
  "cohort_declaration": {{"scope":"full", "excluded_samples":[],
    "excluded_groups":[], "regrouping":null, "subset_rule":null}},
  "deliverables": [{{"id":"fig-1", "kind":"figure", "text":"..."}}]}}
"""
        if revision:
            prompt += f"""
## Plan being revised
{existing_text}

## Current deliverable checklist
{_render_deliverables(existing_plan) or '(none)'}

Return the complete revised document, not a patch. Record a non-empty
change_explanation describing what changed and why.
"""
        payload = await self._call_text_plan_json(
            prompt,
            phase=phase,
            planning_stage=planning_stage,
            revision=revision,
            previous=existing_plan,
        )
        from ...models.schema_parts.cohort import CohortDeclarationDraft
        from ...models.plan_text import derive_overview

        try:
            body, raw_draft = _validate_text_plan_envelope(payload)
            deliverables = _resolve_revised_deliverables(
                payload, previous=existing_plan,
            )
        except PlanGenerationFailure as exc:
            raise PlanGenerationFailure(
                str(exc), phase=phase, stage=planning_stage,
            ) from exc
        try:
            draft = CohortDeclarationDraft.model_validate(raw_draft)
        except Exception as exc:
            raise PlanGenerationFailure(
                f"invalid cohort declaration draft: {exc}",
                phase=phase,
                stage=planning_stage,
            ) from exc
        change_explanation = (
            str(payload.get("change_explanation") or "").strip() or None
        )
        if revision and not change_explanation:
            raise PlanGenerationFailure(
                "a revised text plan must include change_explanation",
                phase=phase,
                stage=planning_stage,
            )
        previous = existing_plan
        from ...services.plan_versions import lineage_parent_for

        plan = AnalysisPlan(
            phase=phase,
            stage=planning_stage,
            body=body,
            overview=derive_overview(body),
            steps=[],
            deliverables=deliverables,
            key_decision_points=[],
            expected_runtime="",
            status="draft",
            revision_of=lineage_parent_for(state, previous),
            lineage_contract=1,
            revision_reason=(
                str(getattr(previous, "revision_reason", "") or "")
            )[:500] if previous is not None else None,
            change_explanation=change_explanation,
            cohort_declaration_draft=draft.model_dump(mode="json"),
            cohort_label_snapshot=label_snapshot,
            adata_source=draft_selection,
            adata_source_preparation_id=(
                previous.adata_source_preparation_id
                if previous is not None else None
            ),
            bioinformatics_run_scope_id=(
                previous.bioinformatics_run_scope_id
                if previous is not None else f"run_scope_{uuid.uuid4().hex}"
            ),
            bioinformatics_settlement_scope_id=(
                previous.bioinformatics_settlement_scope_id
                if previous is not None else f"settle_scope_{uuid.uuid4().hex}"
            ),
        )
        logger.info(
            "[Bioinformatics] Generated text plan: %s chars, stage=%s revision=%s",
            len(body), planning_stage, revision,
        )
        return plan

    async def _revise_text_analysis_plan(
        self,
        state: AnalysisState,
        *,
        current_plan: 'AnalysisPlan',
        pi_feedback: str,
        pi_tasks: Optional[List[Any]],
        overview: str,
        pi_modifications: Optional[List[Any]],
    ) -> 'AnalysisPlan':
        from ...models.schemas import AnalysisPlan
        from ...services.plan_scope import render_innovation_text_context

        kernel_observation, label_universe, label_snapshot = (
            await self._planning_label_context(state, plan=current_plan)
        )
        feedback = truncate_for_llm(str(pi_feedback or ""), 12_000)
        modifications = render_pi_modifications(pi_modifications)
        plan_stage = str(getattr(current_plan, "stage", "") or "full")
        if plan_stage not in ("stage1", "stage2"):
            plan_stage = "full"
        prompt = f"""Revise the complete text analysis plan before the next charged batch.

{render_innovation_text_context(state, plan=current_plan, phase=str(getattr(current_plan, "phase", "") or ""), planning_stage=plan_stage)}

{self._plan_shared_context(state, phase=str(getattr(current_plan, "phase", "") or ""), planning_stage=plan_stage, pi_tasks=pi_tasks, overview=overview, label_universe=label_universe, kernel_observation=kernel_observation)}

## Current plan document
{truncate_for_llm(str(getattr(current_plan, "body", "") or ""), 24_000)}

## Requested changes
{feedback or '(none)'}

{modifications}

## Current deliverable checklist
{_render_deliverables(current_plan) or '(none)'}

Return the COMPLETE revised Markdown plan in `body`, a non-empty
`change_explanation`, and the full updated cohort declaration draft. Do not
return a patch or a legacy JSON step array. The plan must stay within this
stage and address every requested change; retain prior work unless the change
requires revising it.

Also return `deliverables`: at most 20 items, each {{"id": "<unique non-blank id>",
"kind": "figure" | "table" | "method", "text": "<non-blank requirement, at
most 500 characters (one sentence)>"}}.
Omit `deliverables` to keep the current checklist unchanged; send the full
replacement list to change it, and an empty list to clear it.

Return strict JSON:
{{"body":"<complete Markdown plan>",
  "change_explanation":"<what changed and why>",
  "cohort_declaration":{{"scope":"full", "excluded_samples":[],
    "excluded_groups":[], "regrouping":null, "subset_rule":null}},
  "deliverables":[{{"id":"fig-1", "kind":"figure", "text":"..."}}]}}
"""
        payload = await self._call_text_plan_json(
            prompt,
            phase=str(getattr(current_plan, "phase", "exploration")),
            planning_stage=str(getattr(current_plan, "stage", "full")),
            revision=True,
            previous=current_plan,
        )
        from ...models.schema_parts.cohort import CohortDeclarationDraft
        from ...models.plan_text import derive_overview

        try:
            body, raw_draft = _validate_text_plan_envelope(payload)
            deliverables = _resolve_revised_deliverables(
                payload, previous=current_plan,
            )
        except PlanGenerationFailure as exc:
            raise PlanGenerationFailure(
                str(exc),
                phase=str(getattr(current_plan, "phase", "exploration")),
                stage=str(getattr(current_plan, "stage", "full")),
            ) from exc
        try:
            draft = CohortDeclarationDraft.model_validate(raw_draft)
        except Exception as exc:
            raise PlanGenerationFailure(
                f"invalid revised cohort declaration draft: {exc}",
                phase=str(getattr(current_plan, "phase", "exploration")),
                stage=str(getattr(current_plan, "stage", "full")),
            ) from exc
        change_explanation = str(
            payload.get("change_explanation") or ""
        ).strip()
        if not change_explanation:
            raise PlanGenerationFailure(
                "a revised text plan must include change_explanation",
                phase=str(getattr(current_plan, "phase", "exploration")),
                stage=str(getattr(current_plan, "stage", "full")),
            )
        from ...services.plan_versions import lineage_parent_for

        return AnalysisPlan(
            phase=current_plan.phase,
            stage=current_plan.stage,
            body=body,
            overview=derive_overview(body),
            steps=[],
            deliverables=deliverables,
            key_decision_points=[],
            expected_runtime="",
            status="draft",
            revision_of=lineage_parent_for(state, current_plan),
            lineage_contract=1,
            revision_reason=feedback[:500],
            change_explanation=change_explanation,
            cohort_declaration_draft=draft.model_dump(mode="json"),
            cohort_label_snapshot=label_snapshot,
            adata_source=current_plan.adata_source.model_copy(deep=True),
            adata_source_preparation_id=current_plan.adata_source_preparation_id,
            bioinformatics_run_scope_id=current_plan.bioinformatics_run_scope_id,
            bioinformatics_settlement_scope_id=(
                current_plan.bioinformatics_settlement_scope_id
            ),
        )

    async def _call_text_plan_json(
        self,
        prompt: str,
        *,
        phase: str,
        planning_stage: str,
        revision: bool,
        previous: Any = None,
    ) -> Dict[str, Any]:
        last_error = ""
        for attempt in range(2):
            request = prompt
            if attempt:
                request = prompt + (
                    "\n\nCORRECTION: the previous response could not be accepted ("
                    + (last_error or "reply with strict JSON")[:1200]
                    + "). Reply with strict JSON only, including a non-empty "
                    "`body` and a complete `cohort_declaration` object."
                )
            response = await self._call_planning_llm(request, temperature=0.3)
            payload = _parse_text_plan_json(response)
            valid_envelope = bool(
                isinstance(payload, dict)
                and (
                    str(payload.get("body") or "").strip()
                    or isinstance(payload.get("steps"), list)
                )
                and isinstance(payload.get("cohort_declaration"), dict)
                and (
                    not revision
                    or str(payload.get("change_explanation") or "").strip()
                )
            )
            if not valid_envelope:
                last_error = (
                    "the response was not a strict JSON plan with a non-empty "
                    "body, a complete cohort_declaration object"
                    + (" and change_explanation" if revision else "")
                )
                if attempt == 1:
                    raise PlanGenerationFailure(
                        "text plan response was not a valid JSON plan with a "
                        "cohort declaration"
                        + (" and change explanation" if revision else ""),
                        phase=phase,
                        stage=planning_stage,
                    )
                continue
            try:
                deliverables = _resolve_revised_deliverables(
                    payload, previous=previous,
                )
            except PlanGenerationFailure as exc:
                from ...models.schema_parts.session import (
                    deliverable_errors_are_text_length_only,
                )

                text_only = deliverable_errors_are_text_length_only(str(exc))
                if text_only and attempt == 1:
                    deliverables = _resolve_revised_deliverables(
                        payload, previous=previous, clamp_text=True,
                    )
                else:
                    last_error = str(exc)
                    if attempt == 1:
                        raise PlanGenerationFailure(
                            str(exc), phase=phase, stage=planning_stage,
                        ) from exc
                    continue
            payload["deliverables"] = [
                item.model_dump(mode="json") for item in deliverables
            ]
            return payload
        raise PlanGenerationFailure(
            "text plan response was not parseable",
            phase=phase,
            stage=planning_stage,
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

    async def revise_plan_incrementally(
        self,
        state: AnalysisState,
        current_plan: 'AnalysisPlan',
        pi_feedback: str,
        completed_step_ids: Optional[List[int]] = None,
        pi_tasks: Optional[List[Any]] = None,
        overview: str = "",
        pi_modifications: Optional[List[Any]] = None,
    ) -> 'AnalysisPlan':
        """Incrementally revise a plan based on PI feedback, preserving completed steps.

        The prompt carries the plan's full step payload, not just titles and
        methods. Rendering a step as ``title (method)`` and then asking for a
        FULL plan back forces the model to regenerate input, expected_output,
        and rationale from a name alone — so whatever biology those fields held
        is replaced by generic methodology. PI feedback accumulates across
        rounds while the plan is re-derived each time, so the caution compounds
        and the content decays; after four or five review rounds nothing
        specific survives.

        Args:
            state: Current analysis state
            current_plan: The existing plan to revise
            pi_feedback: PI's feedback on what to change
            completed_step_ids: IDs of steps that have been successfully executed (must not change)
            pi_tasks: PI's assigned tasks for this round — still binding on the revision
            overview: PI's overall strategy description
            pi_modifications: PI's structured per-step suggestions from plan review

        Returns:
            Revised AnalysisPlan with revision_of pointing to current_plan
        """
        from ...services.plan_format import ensure_plan_writable

        ensure_plan_writable(state)
        return await self._revise_text_analysis_plan(
            state,
            current_plan=current_plan,
            pi_feedback=pi_feedback,
            pi_tasks=pi_tasks,
            overview=overview,
            pi_modifications=pi_modifications,
        )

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
