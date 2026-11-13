"""Post-execution review of a finished round: plan-versus-evidence triage and
assessment of the bounded supplementary pass.

Composed into PIAgent. The deterministic half of the feature lives in
backend/workflow/post_execution_review.py — this module holds only the two
judgements that need the PI's model, and both are written to fail soft: an
unparseable answer returns {} and the caller proceeds as if nothing was proposed.
"""
from typing import Any, Dict, List, Optional
import json
import logging

from ...models.schemas import AnalysisState
from ...models.plan_text import plan_text
from ...agents.vision_replay import replay_safe_vision_call
from .execution_review_batch import (
    build_batch_review_payload,
    build_batch_review_prompt,
    collect_inspection_evidence,
    collect_inspection_figure_images,
    invalid_action_correction,
    normalize_batch_review_result,
    preserve_unusable_review,
)
from ...utils.direction_payload import (
    build_direction_projection,
    build_direction_projection_block,
)
from ...services.supplementary_contract import (
    render_supplementary_capability_contract,
)

logger = logging.getLogger(__name__)

# Prompt-side cap on every enumerated list. The review is a triage over a handful
# of audit facts; a longer list buys no accuracy and crowds out the instructions.
_MAX_PROMPT_ITEMS = 12
_MAX_PROMPT_ITEM_LEN = 400

# The name inventory is the one block where breadth beats brevity: a task that
# names an identifier the session does not hold is dead on arrival, and the
# executor's budget is spent finding that out. Capped per category rather than
# in total so a wide `obs` cannot crowd out the score names.
_MAX_NAMES_PER_CATEGORY = 60
_MAX_NAME_LEN = 80


class ExecutionReviewMixin:
    """Post-execution plan review and supplementary-result assessment."""

    async def select_chat_adata_source(
        self, request: str, inventory: Dict[str, Any], catalog: str,
        previous_source: Dict[str, Any], correction: str = "",
    ) -> Dict[str, Any]:
        """Choose the scientific source for one Chat analysis before execution."""
        prompt = f"""Select the AnnData source for this Chat request before Bioinformatics executes code.

Request and delegated task:
{request}

Live kernel AnnData inventory (observed now):
{json.dumps(inventory, ensure_ascii=False)[:16000]}

Registered source catalog:
{catalog or '(none)'}

Previously recorded working source (verify against the live inventory):
{json.dumps(previous_source, ensure_ascii=False)[:2000]}

If the task uses only non-AnnData results (for example a bulk table), set
uses_adata=false and adata_source=null. Otherwise choose the object that
matches the user's task and its analysis lineage. Reuse a
matching live object by choosing mode=current and its exact variable name; this
does not reload data. To use a registered checkpoint or live binding instead,
choose checkpoint_copy, checkpoint_branch, live_binding, or promote_live and
provide its exact catalog ID. Choose load_registered_inputs=true only when the
task requires loading new registered inputs rather than reusing any live AnnData.
If an AnnData source is scientifically ambiguous, set uses_adata=true,
explain the ambiguity in rationale, and return no selection; do not guess from
a variable name alone.

Return only JSON:
{{"uses_adata": true, "adata_source": {{"mode": "current",
"checkpoint_id": null, "live_binding_id": null}},
"active_adata_var": "exact live variable name or null",
"load_registered_inputs": false, "rationale": "scientific reason"}}
Replace mode with exactly one of current, checkpoint_copy, checkpoint_branch,
live_binding, or promote_live. Fill only the ID required by that mode.
For an ambiguous source, use adata_source=null and active_adata_var=null.
{correction}
"""
        response = await self.chat_without_history(prompt)
        parsed = self._safe_parse_json(response, default={})
        return parsed if isinstance(parsed, dict) else {}

    async def review_chat_execution(
        self, request: str, evidence: str, remaining_steps: int,
        remaining_revisions: int,
    ) -> Dict[str, Any]:
        """Review a Chat request against executed evidence, not round plans."""
        prompt = f"""Review the completed Chat analysis before its final answer.

Current user request and PI delegation details:
{request}

Execution evidence and review history:
{evidence}

The latest original user request is authoritative. PI delegation details and
earlier Chat requests cannot expand it. Compare execution against that user
request, including requested deliverables, output count, and constraints on
reusing existing data and annotations. Flag repeated historical tasks or extra
outputs outside that scope even if every delegated task completed successfully.
Disclose any scope overrun; do not request repeating valid work or performing
more out-of-scope work to correct it.

Assess whether the original question was answered, whether code and outputs
support the claims, and whether figures represent the computed results. Check
numerical logic, method assumptions, circular reasoning, uncertainty, and any
disagreement between records and narrative. Treat Supervisor feedback as advice.
Distinguish failed, unattempted, unsupported, and completed analyses. Do not
assume that successful execution or a visually acceptable figure establishes
scientific validity. Unreviewed figures are not visually approved. Earlier
findings may have been superseded; cite the relevant execution/figure identities.

You own the scientific decision. Choose accept, limited, or revise. Negative or
ambiguous results are valid outcomes; do not request work to obtain a preferred
conclusion. For revise, provide one actionable instruction restricted to this
request and existing inputs. Preserve prior evidence; correct or supplement only
what is needed. Do not restart the whole analysis or expand the research scope.
Remaining shared execution steps: {remaining_steps}.
Remaining correction cycles: {remaining_revisions}.
If no correction budget remains, disclose unresolved issues; do not imply repair.

Return JSON:
{{"decision": "accept|limited|revise", "rationale": "reason",
  "issues": ["issue with evidence reference"],
  "revision_instruction": "instruction, only for revise",
  "limitations": ["limitation to disclose in the final answer"]}}
"""
        unavailable = {
            "decision": "unavailable", "review_unavailable": True,
            "rationale": "PI execution review was unavailable or unparseable.",
        }
        try:
            response = await self.chat_without_history(prompt)
            data = self._safe_parse_json(response, default={})
            if not isinstance(data, dict) or data.get("decision") not in {
                "accept", "limited", "revise",
            }:
                return unavailable
            if not isinstance(data.get("rationale"), str):
                return unavailable
            for key in ("issues", "limitations"):
                if not isinstance(data.get(key, []), list) or any(
                    not isinstance(item, str) for item in data.get(key, [])
                ):
                    return unavailable
            if data["decision"] == "revise" and (
                not isinstance(data.get("revision_instruction"), str)
                or not data["revision_instruction"].strip()
            ):
                return unavailable
            return {key: data[key] for key in (
                "decision", "rationale", "issues", "limitations", "revision_instruction",
            ) if key in data}
        except Exception:
            logger.warning("Chat PI execution review failed", exc_info=True)
            return unavailable

    def _format_review_items(items: Any) -> str:
        """Bounded bullet list of free-text items for a review prompt."""
        return "\n".join(
            f"- {str(item)[:_MAX_PROMPT_ITEM_LEN]}"
            for item in (items or [])[:_MAX_PROMPT_ITEMS]
            if str(item).strip()
        )

    #: Rendered in this order, so the identifiers a repair task is most likely to
    #: need survive the per-category cap even on a wide object.
    _NAME_CATEGORIES = (
        ("registered_scores", "Registered score names"),
        ("obs_columns", "Columns on the active object"),
        ("layers", "Layers on the active object"),
        ("artifacts", "Files this round wrote"),
        ("variables", "Kernel variables holding the analysis objects"),
    )

    @classmethod
    def _format_session_names(cls, session_names: Optional[Dict[str, Any]]) -> str:
        """Render the inventory of identifiers this session actually holds.

        Returns "" when nothing is known, which is the honest rendering: an empty
        heading would read as "the session holds nothing" and push the review
        toward `out_of_scope` for work that is in fact runnable.
        """
        names = session_names or {}
        lines: List[str] = []
        source = names.get("analysis_source") or {}
        if isinstance(source, dict) and source:
            lines.append("- Resolved analysis source: " + json.dumps(source, ensure_ascii=False))
            lines.append("- Frame supplementary tasks against this source and its exact cluster_key; do not reuse cluster IDs from another partition. A selection_error is a technical source limitation, not missing scientific evidence.")
        for key, label in cls._NAME_CATEGORIES:
            values = [
                str(v)[:_MAX_NAME_LEN] for v in (names.get(key) or []) if str(v).strip()
            ]
            if not values:
                continue
            shown = values[:_MAX_NAMES_PER_CATEGORY]
            suffix = f" (+{len(values) - len(shown)} more)" if len(values) > len(shown) else ""
            lines.append(f"- {label}: {', '.join(shown)}{suffix}")
        if not lines:
            return ""
        return (
            "## Identifiers this session actually holds\n"
            "These are read from the live analysis objects and this round's registrations, "
            "not from prose. Anything not listed here does not exist yet.\n"
            + "\n".join(lines)
            + "\n"
        )

    @classmethod
    def _format_execution_audit(cls, plan_audit: Dict[str, Any], admissions: List[str]) -> str:
        """Render `PlanAudit.summary()` plus the agent's own admissions."""
        audit = plan_audit or {}
        awaiting_pi = audit.get("n_awaiting_pi_decision")
        if awaiting_pi is None:
            awaiting_pi = audit.get("n_unverifiable", 0)
        lines = [
            f"- Approved steps: {audit.get('n_steps', 0)} "
            f"(evidenced {audit.get('n_completed', 0)}, "
            f"legitimately skipped {audit.get('n_skipped', 0)}, "
            f"no execution evidence {audit.get('n_unmet', 0)}, "
            f"awaiting PI completion decision {awaiting_pi})"
        ]
        figure_steps = audit.get("n_figure_steps") or 0
        if figure_steps:
            lines.append(
                f"- Required figures: {figure_steps} approved step(s) declared one; "
                f"{audit.get('n_figure_unmet', 0)} produced no linked figure this "
                "round. Artifact linkage is a technical observation; whether the "
                "missing figures matter, and whether to ask for that work again, "
                "is your decision."
            )
        observations = audit.get("step_observations") or []
        if observations:
            lines.append("- Per-step technical observations (use these plan_step_id values):")
            for item in observations:
                if not isinstance(item, dict):
                    continue
                linkage = str(
                    item.get("technical_linkage") or "linkage_not_recorded"
                )[:40]
                if linkage == "unverified":
                    linkage = "linkage_not_recorded"
                lines.append(
                    "  - plan_step_id={step_id}; linkage={linkage}; "
                    "verifiable={verifiable}; title={title}; reason={reason}".format(
                        step_id=item.get("plan_step_id", "?"),
                        linkage=linkage,
                        verifiable=bool(item.get("verifiable", False)),
                        title=str(item.get("title") or "")[:_MAX_PROMPT_ITEM_LEN],
                        reason=str(item.get("reason") or "")[:_MAX_PROMPT_ITEM_LEN],
                    )
                )
        unmet = cls._format_review_items(audit.get("unmet_titles"))
        if unmet:
            lines.append("- Approved steps with NO execution evidence:")
            lines.append(unmet)
        for label, key in (
            ("Planned method families without execution evidence", "unmet_families"),
            ("Required publication figure types still missing", "unmet_figure_kinds"),
            ("Methods evidenced by a successful execution", "executed_families"),
            ("Method families with recorded import failures", "unavailable_families"),
        ):
            values = audit.get(key) or []
            if values:
                lines.append(f"- {label}: {', '.join(str(v) for v in values[:_MAX_PROMPT_ITEMS])}")
        if not audit.get("unavailable_families"):
            lines.append("- No method import failures are recorded in this audit; "
                         "this does not guarantee that every method is runnable.")
        admitted = cls._format_review_items(admissions)
        if admitted:
            lines.append("- The analysis agent itself recorded these as not run or failed:")
            lines.append(admitted)
        return "\n".join(lines)

    async def review_execution_batch(
        self,
        state: AnalysisState,
        *,
        plan: Any,
        batch: Dict[str, Any],
        additional_cycles_used: int,
        additional_cycles_remaining: int,
        direction: str = "",
        projected_round_status: str = "",
        readiness_missing: Optional[List[str]] = None,
        literature_available: bool = False,
        consultations_used: int = 0,
        consultation_context: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Mandatory PI review of one text-plan execution batch."""
        self.refresh_runtime_config_if_needed()
        plan_document = plan_text(plan, max_chars=24_000)
        batch_payload = build_batch_review_payload(
            plan, batch, direction, projected_round_status,
        )
        batch_json = json.dumps(batch_payload, ensure_ascii=False, default=str)
        plan_stage = str(getattr(plan, "stage", "") or "")
        correction = ""
        parsed: Dict[str, Any] = {}
        inspection_rounds = int(batch.get("inspection_rounds") or 0)
        inspection_ids = list(batch.get("inspection_ids") or [])
        inspection_evidence = list(batch.get("inspection_evidence") or [])
        inspected_figure_ids = list(batch.get("inspected_figure_ids") or [])
        pending_images: List[str] = []
        pending_image_ids: List[str] = []
        try:
            vision_enabled = bool(self.has_vision)
        except Exception:
            vision_enabled = False
        invalid_attempts = 0
        while True:
            inspect_available = inspection_rounds < 2
            consult_available = (
                bool(literature_available) and int(consultations_used or 0) < 2
            )
            prompt = build_batch_review_prompt(
                state=state,
                plan=plan,
                plan_document=plan_document,
                batch_json=batch_json,
                direction=direction,
                additional_cycles_used=additional_cycles_used,
                additional_cycles_remaining=additional_cycles_remaining,
                plan_stage=plan_stage,
                projected_round_status=projected_round_status,
                inspect_available=inspect_available,
                inspection_rounds_used=inspection_rounds,
                inspection_evidence=inspection_evidence,
                vision_enabled=vision_enabled,
                correction=correction,
                readiness_missing=readiness_missing,
                mandate_policy=dict(batch_payload.get("mandate") or {}),
                literature_available=literature_available,
                consultations_used=int(consultations_used or 0),
                consultation_context=consultation_context,
            )
            if pending_images:
                try:
                    vision_response = await replay_safe_vision_call(
                        self.llm_client,
                        agent_name="pi",
                        model=self.model,
                        text_prompt=prompt,
                        images=pending_images,
                        temperature=0.2,
                        system_prompt=self.system_prompt,
                        prefer_stream=True,
                    )
                    raw = getattr(vision_response, "content", "") or ""
                except Exception:
                    unavailable = set(pending_image_ids)
                    for item in inspection_evidence:
                        if (
                            isinstance(item, dict)
                            and str(item.get("id") or "") in unavailable
                        ):
                            item["status"] = "image_unavailable"
                            item["image_unavailable_reason"] = "vision_call_failed"
                    pending_images = []
                    pending_image_ids = []
                    vision_enabled = False
                    raw = await self.chat_without_history(
                        prompt
                        + "\n\n## Vision fallback\n"
                        "The requested figure pixels were unavailable. Continue "
                        "the review from textual evidence and disclose that "
                        "pixel-level verification is unavailable.",
                        temperature=0.2,
                    )
                pending_images = []
                pending_image_ids = []
            else:
                raw = await self.chat_without_history(prompt, temperature=0.2)
            parsed = self._safe_parse_json(raw, default={})
            if not isinstance(parsed, dict):
                parsed = {}
            action = str(parsed.get("control_action") or "").strip()
            if action == "inspect":
                if not inspect_available:
                    invalid_attempts += 1
                    correction = invalid_action_correction(
                        additional_cycles_remaining=additional_cycles_remaining,
                        inspect_available=False,
                        consult_available=consult_available,
                        consultations_used=int(consultations_used or 0),
                    )
                    if invalid_attempts >= 2:
                        break
                    continue
                inspect_values = parsed.get("inspect_ids")
                if not isinstance(inspect_values, (list, tuple, set)):
                    inspect_values = []
                figure_values = parsed.get("inspect_figure_ids")
                if not isinstance(figure_values, (list, tuple, set)):
                    figure_values = []
                if not inspect_values and not figure_values:
                    invalid_attempts += 1
                    correction = invalid_action_correction(
                        additional_cycles_remaining=additional_cycles_remaining,
                        inspect_available=True,
                        inspect_required_ids=True,
                        consult_available=consult_available,
                        consultations_used=int(consultations_used or 0),
                    )
                    if invalid_attempts >= 2:
                        break
                    continue
                inspection_evidence = collect_inspection_evidence(
                    state, batch, inspect_values,
                    previous=inspection_evidence,
                )
                figure_evidence, figure_images, figure_ids = (
                    collect_inspection_figure_images(
                        state,
                        batch,
                        figure_values,
                        vision_enabled=vision_enabled,
                        already_inspected=inspected_figure_ids,
                        total_so_far=len(inspected_figure_ids),
                    )
                )
                inspection_evidence = collect_inspection_evidence(
                    state,
                    batch,
                    [],
                    previous=[*inspection_evidence, *figure_evidence],
                )
                for value in inspect_values:
                    text = str(value or "")
                    if text and text not in inspection_ids:
                        inspection_ids.append(text)
                for figure_id in figure_ids:
                    if figure_id not in inspected_figure_ids:
                        inspected_figure_ids.append(figure_id)
                pending_images = figure_images
                pending_image_ids = list(figure_ids)
                inspection_rounds += 1
                correction = ""
                continue
            result = normalize_batch_review_result(
                parsed,
                plan=plan,
                batch=batch,
                plan_stage=plan_stage,
                projected_round_status=projected_round_status,
                additional_cycles_remaining=additional_cycles_remaining,
                inspection_rounds_used=inspection_rounds,
                inspection_ids=inspection_ids,
                inspection_evidence=inspection_evidence,
                inspected_figure_ids=inspected_figure_ids,
                consult_available=consult_available,
                consultations_used=int(consultations_used or 0),
            )
            if result is not None:
                return result
            invalid_attempts += 1
            correction = invalid_action_correction(
                additional_cycles_remaining=additional_cycles_remaining,
                inspect_available=inspect_available,
            )
            if invalid_attempts >= 2:
                break
        logger.warning("[PI] Execution batch review returned no usable control action")
        return preserve_unusable_review(parsed, plan=plan, batch=batch)
