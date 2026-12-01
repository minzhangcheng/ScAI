"""Shared response helpers for collaboration and lookup tools."""
from __future__ import annotations

from dataclasses import dataclass
import asyncio
import hashlib
import json
import logging
from uuid import uuid4

from backend.services.session_save_receipt import require_session_write
from .executor_checkpoint import (
    ANNOTATION_RESUME_NOTE, PendingToolCheckpoint, SPECIES_VALIDATION_RESUME_NOTE,
)
from .executor_dispatch import ToolAction
from .shared import current_execution_identity_error
from ...models.schemas import AnalysisStep, TaskStatus
from ...utils.llm_client import UpstreamExhaustedError
from ...utils.tool_messages import append_missing_tool_results

logger = logging.getLogger(__name__)
from ...services.figure_contract import (
    audit_figure_contract,
    collect_plan_figure_requirements,
)
from ...services.figure_revision_tasks import find_figure_revision_task


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )


async def _persist_figure_followup_attempt(context, tool_call) -> str:
    """Durably account for one scoped render before entering the renderer."""
    from ...services.figure_followup import get_figure_followup_scope
    from ...services.session_store import async_save_session, load_session_from_disk

    state = context.state
    run_scope_id = str(getattr(context, "executor_run_scope_id", "") or "").strip()
    if not run_scope_id or len(run_scope_id) > 240:
        raise ValueError("Figure follow-up has no bounded run scope ID.")
    if get_figure_followup_scope(state, run_scope_id) is None:
        raise ValueError("Figure follow-up has no persisted run scope.")

    tool_call_id = str(getattr(tool_call, "id", "") or "").strip() or uuid4().hex
    attempt_id = "figure_attempt_" + hashlib.sha256(
        f"{run_scope_id}\0{tool_call_id}".encode("utf-8")
    ).hexdigest()[:32]
    attempt_ids = list(getattr(context, "attempt_execution_ids", None) or [])
    if attempt_id not in attempt_ids:
        attempt_ids.append(attempt_id)
    context.attempt_execution_ids = attempt_ids[-256:]

    attempt_map = dict(
        getattr(state, "figure_attempt_execution_ids", None) or {}
    )
    scoped_ids = list(attempt_map.get(run_scope_id, []) or [])
    if attempt_id not in scoped_ids:
        scoped_ids.append(attempt_id)
    attempt_map.pop(run_scope_id, None)
    attempt_map[run_scope_id] = scoped_ids[-256:]
    while len(attempt_map) > 128:
        oldest = next(iter(attempt_map))
        attempt_map.pop(oldest, None)
    state.figure_attempt_execution_ids = attempt_map

    await state.increment_version()
    acknowledged = await async_save_session(str(state.id), state, force=True)
    if acknowledged is not True:
        raise RuntimeError("Session persistence did not acknowledge the figure attempt.")
    persisted = load_session_from_disk(str(state.id))
    persisted_ids = list(
        (getattr(persisted, "figure_attempt_execution_ids", None) or {}).get(
            run_scope_id, []
        )
    )
    if attempt_id not in persisted_ids:
        raise RuntimeError("Figure-attempt persistence could not be verified from disk.")
    return attempt_id


async def _record_figure_followup_attempt(context, tool_call) -> bool:
    try:
        await _persist_figure_followup_attempt(context, tool_call)
        return True
    except Exception as exc:
        tool_result = (
            "Figure follow-up render was not started because its audit attempt "
            f"could not be persisted: {str(exc)[:1000]}"
        )
        context.messages.append({
            "role": "tool", "tool_call_id": tool_call.id, "content": tool_result,
        })
        context.analysis_log.append(AnalysisStep(
            step_number=context.step_count,
            step_type="tool_error",
            agent_reasoning=context.agent_reasoning,
            text_content=tool_result[:2000],
        ))
        return False


def _species_assessment_digest(assessment) -> str:
    payload = json.dumps(assessment or {}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _species_validation_prompt_id(tool_call_id: str, digest: str) -> str:
    seed = f"{tool_call_id}\0{digest}".encode("utf-8")
    return "gv_" + hashlib.sha256(seed).hexdigest()[:32]


def species_validation_response(state, assessment, action=None) -> str:
    if assessment.get("match", True):
        return f"Gene names are consistent with {state.species}. Proceed with analysis."
    if action:
        if action.get("action") == "change_species":
            return f"Species updated to {action.get('new_species', '')}. Proceed."
        if action.get("action") == "custom":
            return "User instruction received. Proceed with analysis."
        return f"Keeping species as {state.species}. Proceed with caution."
    return (
        f"Warning: gene names may not match {state.species}. "
        f"{assessment.get('reasoning', '')}. Proceeding anyway."
    )


def method_guidance(method_question: str, *, format_rule, search_rules) -> str:
    hits = search_rules(method_question, limit=3)
    if hits:
        return "\n\n".join(format_rule(rule) for rule in hits)
    return (
        "No rule in the corpus covers that question. Proceed with standard "
        "practice and state your reasoning in the findings."
    )


def _method_decision_guidance_enabled(agent) -> bool:
    """Read the optional switch only through the agent settings provider."""
    try:
        return agent._provider.get_method_decision_guidance_enabled() is True
    except Exception:
        return False


def _typed_consult_error(context, tool_call, detail: str) -> ToolAction:
    """Fail closed inside the typed path; never spend a second legacy call."""
    text = (
        "The typed co-PI response could not be used: "
        f"{str(detail)[:1000]}. No PI judgment was applied; the question "
        "remains unresolved."
    )
    context.messages.append({
        "role": "tool", "tool_call_id": tool_call.id, "content": text,
    })
    context.analysis_log.append(AnalysisStep(
        step_number=context.step_count,
        step_type="tool_error",
        agent_reasoning=context.agent_reasoning,
        text_content=text[:2000],
    ))
    return ToolAction.CONTINUE


async def handle_consult_pi(context, tool_call) -> ToolAction:
    context.has_substantive_work = True
    args = tool_call.arguments
    question = args.get("question", "")
    pi_context = args.get("context", "")
    options = args.get("options", [])

    await context.agent._notify("status", f"Consulting PI: {question[:100]}...")
    await context.agent._notify(
        "pi_question",
        json.dumps({"question": question, "context": pi_context, "options": options}),
    )

    typed_callback = getattr(context.agent, "typed_pi_callback", None)
    if (
        callable(typed_callback)
        and str(getattr(context.state, "plan_format", "") or "") == "text"
    ):
        try:
            typed = await typed_callback(
                question, pi_context, options or [],
                mandate=getattr(context, "mandate_snapshot", None),
            )
        except UpstreamExhaustedError:
            raise
        except Exception as exc:
            from ...workflow.helpers import (
                WorkflowSupersededError, WorkflowTerminatedError,
            )

            if isinstance(exc, (WorkflowTerminatedError, WorkflowSupersededError)):
                raise
            logger.warning("Typed co-PI consultation failed technically", exc_info=True)
            return _typed_consult_error(context, tool_call, "the typed consultation failed")
        if isinstance(typed, dict) and typed.get("outcome") == "guidance":
            guidance = str(typed.get("guidance") or "").strip()
            if guidance:
                consultation = AnalysisStep(
                    step_number=context.step_count,
                    step_type="consult_pi",
                    tool_call_id=str(tool_call.id),
                    agent_reasoning=context.agent_reasoning,
                    pi_question=question,
                    pi_context=pi_context[:1000],
                    pi_options=options or [],
                    pi_response=guidance[:2000],
                )
                context.analysis_log.append(consultation)
                context.messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": (
                        f"PI Response: {guidance}\n"
                        f"PI consultation receipt: {consultation.id}"
                    ),
                })
                await context.agent._notify("pi_response", guidance)
                return ToolAction.CONTINUE
        if isinstance(typed, dict) and typed.get("outcome") == "escalate":
            from ...workflow.agent_nodes.mid_batch import (
                normalize_mid_batch_action,
            )
            from ...models.schema_parts.gate_decisions import (
                EscalationOption, EscalationQuestion,
            )

            raw_question = typed.get("question")
            if not isinstance(raw_question, dict):
                return _typed_consult_error(
                    context, tool_call, "the typed question is malformed",
                )
            text = str(raw_question.get("text") or "").strip()
            raw_options = raw_question.get("options")
            if not text or not isinstance(raw_options, list) or not 2 <= len(raw_options) <= 4:
                return _typed_consult_error(
                    context, tool_call,
                    "the typed question needs text and two to four options",
                )
            clean_options = []
            for item in raw_options:
                if not isinstance(item, dict):
                    return _typed_consult_error(
                        context, tool_call, "a typed option is malformed",
                    )
                label = str(item.get("label") or "").strip()
                if not label:
                    return _typed_consult_error(
                        context, tool_call, "a typed option has no label",
                    )
                try:
                    bounded_action = normalize_mid_batch_action(
                        item.get("action")
                    )
                except ValueError as exc:
                    return _typed_consult_error(context, tool_call, str(exc))
                clean_options.append(EscalationOption(
                    label=label[:200],
                    description=str(item.get("description") or "")[:2000],
                    action=bounded_action,
                ))
            recommended = raw_question.get("recommended")
            if not isinstance(recommended, int) or isinstance(
                recommended, bool
            ) or not 0 <= recommended < len(clean_options):
                recommended = None
            typed_question = EscalationQuestion(
                text=text[:2000],
                options=clean_options,
                recommended=recommended,
                cited_red_lines=raw_question.get("cited_red_lines") or [],
                cited_objective_id=raw_question.get("cited_objective_id"),
                why_asking=str(
                    raw_question.get("why_asking") or ""
                )[:2000],
                impact_if_wrong=str(
                    raw_question.get("impact_if_wrong") or ""
                )[:2000],
            )
            context.pending_mid_batch_escalation = {
                "question": typed_question,
                "proposed_category": str(
                    typed.get("proposed_category") or "judgement"
                ),
                "executor_question": str(question or "")[:4000],
                "executor_context": str(pi_context or "")[:8000],
            }
            context.park_tool_call_id = str(tool_call.id)
            consultation = AnalysisStep(
                step_number=context.step_count,
                step_type="consult_pi",
                tool_call_id=str(tool_call.id),
                agent_reasoning=context.agent_reasoning,
                pi_question=question,
                pi_context=pi_context[:1000],
                pi_options=options or [],
                pi_response=(
                    "Awaiting PI answer before this consultation "
                    "can continue."
                ),
            )
            context.analysis_log.append(consultation)
            return ToolAction.PARK
        if not isinstance(typed, dict) or typed.get("outcome") != "unsupported":
            return _typed_consult_error(
                context, tool_call, "the typed consultation returned no usable decision",
            )

    if context.agent.pi_callback:
        pi_response = await context.agent.pi_callback(question, pi_context)
        await context.agent._notify("pi_response", pi_response)
    else:
        pi_response = (
            "PI guidance is unavailable. No PI judgment was obtained; the question "
            "remains unresolved. This is not approval to change the plan."
        )

    consultation = AnalysisStep(
        step_number=context.step_count,
        step_type="consult_pi",
        tool_call_id=str(tool_call.id),
        agent_reasoning=context.agent_reasoning,
        pi_question=question,
        pi_context=pi_context[:1000],
        pi_options=options or [],
        pi_response=(pi_response or "")[:2000],
    )
    context.analysis_log.append(consultation)

    if PLAN_REVISION_NEEDED_TAG in pi_response:
        clean_response = pi_response.replace(PLAN_REVISION_NEEDED_TAG, "").strip()
        context.messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": (
                f"PI Response: {clean_response}\n"
                f"PI consultation receipt: {consultation.id}\n\n"
                "[System: A plan revision has been triggered. Pause and wait for updated plan.]"
            ),
        })
        context.plan_revision_needed = True
        context.plan_revision_context = {
            "question": question,
            "context": pi_context,
        }
        return ToolAction.BREAK

    context.messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": (
            f"PI Response: {pi_response}\n"
            f"PI consultation receipt: {consultation.id}"
        ),
    })
    return ToolAction.CONTINUE


_ANNOTATION_WRITE_SKIPPED_NOTE = (
    "[Not executed: the confirmed annotation labels could not be written to "
    "the analysis kernel and the retry was skipped.]"
)


@dataclass
class AnnotationWriteOutcome:
    """Result of applying confirmed labels to the live analysis kernel."""

    ok: bool
    text: str = ""
    detail: str = ""


def _same_annotation_partition(first, second) -> bool:
    """True only when both sides name the same, non-empty cluster partition.

    Two absent digests are not evidence that a partition is unchanged: they
    only prove neither side recorded one, so the confirmed labels cannot be
    attributed to the source the checkpoint reviewed.
    """
    first_digest = str((first or {}).get("partition_digest") or "")
    second_digest = str((second or {}).get("partition_digest") or "")
    return bool(first_digest) and first_digest == second_digest


#: The named identity of the annotated object.  ``partition_digest`` alone is
#: not enough when both sides carry a name: two different objects can expose a
#: partition with the same digest, and two different cluster keys can index the
#: same object.
_OBJECT_NAME_KEYS = ("var", "adata_var", "object_name", "binding_name")
_CLUSTER_KEY_KEYS = ("cluster_key",)


def _first_named_source_value(source, keys) -> str:
    for key in keys:
        value = str((source or {}).get(key) or "").strip()
        if value:
            return value
    return ""


def _annotation_source_mismatch(recorded, confirmed) -> str:
    """Why confirmed labels do not belong to the recorded source, or ``""``.

    The partition digest is always required (two absent digests are not
    evidence of an unchanged partition).  Object and cluster-key names are
    compared when both sides name them, so a confirmation for another object
    or clustering column is never applied to this one.
    """
    recorded = dict(recorded or {})
    confirmed = dict(confirmed or {})
    if not _same_annotation_partition(recorded, confirmed):
        return "the confirmed labels belong to a different cluster partition"
    recorded_object = _first_named_source_value(recorded, _OBJECT_NAME_KEYS)
    confirmed_object = _first_named_source_value(confirmed, _OBJECT_NAME_KEYS)
    if recorded_object and confirmed_object and recorded_object != confirmed_object:
        return "the confirmed labels belong to a different AnnData object"
    recorded_key = _first_named_source_value(recorded, _CLUSTER_KEY_KEYS)
    confirmed_key = _first_named_source_value(confirmed, _CLUSTER_KEY_KEYS)
    if recorded_key and confirmed_key and recorded_key != confirmed_key:
        return "the confirmed labels belong to a different cluster key"
    return ""


def _annotation_cell_type_map(annotations) -> dict:
    return {
        str(cid): (
            info.get("cell_type", "Unknown")
            if isinstance(info, dict) else "Unknown"
        )
        for cid, info in (annotations or {}).items()
    }


def _annotation_result_text(
    annotations,
    *,
    tissue_summary: str = "",
    adata_var: str = "adata",
    cluster_key: str = "leiden",
    already_confirmed: bool = False,
    planning_stage: str = "",
) -> str:
    """The tool result the model reads after a confirmed annotation pass."""
    result_lines = []
    if already_confirmed:
        if planning_stage == "stage1":
            result_lines.append(
                "[NOTE: These annotations were already confirmed by the user. "
                "No re-annotation needed. The platform will render the Stage 1 "
                "baseline figures after this pass; call report_findings now.]\n"
            )
        else:
            result_lines.append(
                "[NOTE: These annotations were already confirmed by the user. "
                "No re-annotation needed. Proceed to downstream analysis.]\n"
            )
    if tissue_summary:
        result_lines.append(f"Tissue context: {tissue_summary}\n")
    result_lines.append("Cluster annotations:")
    for cid, info in (annotations or {}).items():
        if isinstance(info, dict):
            cell_type = info.get("cell_type", "Unknown")
            confidence = info.get("confidence", "low")
            key_markers = info.get("key_markers", [])
            evidence = info.get("evidence", "")
            result_lines.append(
                f"  Cluster {cid}: {cell_type} (confidence: {confidence})"
            )
            if key_markers:
                result_lines.append(
                    f"    Key markers: {', '.join(key_markers[:5])}"
                )
            if evidence:
                result_lines.append(f"    Evidence: {evidence[:200]}")
    result_lines.append(f"\nTotal clusters annotated: {len(annotations or {})}")
    cell_type_dict = _annotation_cell_type_map(annotations)
    dict_str = json.dumps(cell_type_dict, ensure_ascii=False)
    result_lines.append(
        f"\nYou can now assign these annotations to {adata_var}.obs['cell_type'] using:\n"
        f"cluster_to_celltype = {dict_str}\n"
        f"{adata_var}.obs['cell_type'] = {adata_var}.obs['{cluster_key}'].astype(str).map(cluster_to_celltype).fillna('Unknown')"
    )
    return "\n".join(result_lines)


def _markers_summary(cluster_markers) -> str:
    summary = ", ".join(
        f"Cluster {k}: {', '.join(str(x) for x in v[:3]) if isinstance(v, list) else str(v)[:50]}"
        for k, v in list((cluster_markers or {}).items())[:5]
    )
    if len(cluster_markers or {}) > 5:
        summary += f" ... ({len(cluster_markers)} clusters total)"
    return summary


def _upsert_tool_result(messages, tool_call_id: str, content: str) -> None:
    """Replace the result for one call in place, or append it once."""
    for message in messages:
        if (
            isinstance(message, dict)
            and message.get("role") == "tool"
            and str(message.get("tool_call_id") or "") == str(tool_call_id)
        ):
            message["content"] = content
            return
    messages.append({
        "role": "tool", "tool_call_id": tool_call_id, "content": content,
    })


def _confirmed_annotation_labels(state) -> dict:
    """User overrides captured for confirmed clusters, by cluster id."""
    annotation_state = getattr(state, "annotation_state", None)
    if not annotation_state or not getattr(annotation_state, "confirmed", False):
        return {}
    labels = {}
    for item in getattr(annotation_state, "cluster_annotations", None) or []:
        cluster_id = str(getattr(item, "cluster_id", "") or "")
        if cluster_id:
            labels[cluster_id] = str(
                getattr(item, "user_override", None)
                or getattr(item, "cell_type", "")
                or "Unknown"
            )
    return labels


def _reply_position(context, tool_call):
    """This call and its siblings, plus the already-applied prefix.

    Position zero is a real position: ``0 or -1`` would silently drop the
    first call's siblings, so the index is parsed without truthiness.
    """
    calls = list(getattr(context, "response_tool_calls", None) or [])
    raw_index = getattr(context, "tool_index", -1)
    try:
        index = int(raw_index)
    except (TypeError, ValueError):
        index = -1
    if (
        calls
        and 0 <= index < len(calls)
        and str(calls[index].get("id") or "") == str(tool_call.id)
    ):
        return (
            [dict(item) for item in calls[index:]],
            [dict(item) for item in calls[:index]],
            index,
        )
    return (
        [{
            "id": str(tool_call.id),
            "name": str(tool_call.name),
            "arguments": dict(tool_call.arguments or {}),
            "index": 0,
        }],
        [],
        0,
    )


def _annotation_checkpoint_record(
    context,
    tool_call,
    *,
    annotation_source,
    adata_var,
    cluster_key,
    tissue,
    organism,
    cluster_markers,
    tool_index,
) -> dict:
    state = getattr(context, "state", None) or getattr(
        context, "analysis_state", None,
    )
    return {
        "tool_call_id": str(tool_call.id),
        "tool_index": int(tool_index),
        "annotation_source": dict(annotation_source or {}),
        "adata_var": adata_var,
        "cluster_key": cluster_key,
        "tissue": tissue,
        "organism": organism,
        "cluster_markers_summary": _markers_summary(cluster_markers),
        "confirmed_overrides": _confirmed_annotation_labels(state),
    }


async def _apply_confirmed_annotations(
    context,
    *,
    annotations,
    annotation_source,
    adata_var,
    cluster_key,
    tissue_summary,
    already_confirmed,
    planning_stage,
) -> AnnotationWriteOutcome:
    """Validate the partition and write the confirmed labels into the kernel.

    This is the single post-confirmation implementation: the live annotation
    tool and the post-restart completion path both call it.
    """
    if not annotations:
        return AnnotationWriteOutcome(
            False, detail="there are no confirmed annotations to apply",
        )
    sandbox = getattr(context.agent, "sandbox", None)
    if sandbox is None:
        return AnnotationWriteOutcome(
            False, detail="the analysis sandbox is unavailable",
        )
    source = dict(annotation_source or {})
    try:
        current_source = dict(
            await context.agent.resolve_analysis_source_metadata(source) or {}
        )
    except Exception as exc:
        return AnnotationWriteOutcome(
            False,
            detail=f"the annotation source could not be re-resolved: {exc}",
        )
    source_mismatch = _annotation_source_mismatch(current_source, source)
    if not current_source.get("var") or source_mismatch:
        return AnnotationWriteOutcome(
            False,
            detail=(
                "the annotation source or cluster partition changed during "
                "review; the annotations were not applied"
                + (f" ({source_mismatch})" if source_mismatch else "")
            ),
        )
    resolved_var = adata_var or source.get("var") or current_source.get("var")
    resolved_key = (
        cluster_key or source.get("cluster_key")
        or current_source.get("cluster_key")
    )
    if not resolved_var or not resolved_key:
        return AnnotationWriteOutcome(
            False,
            detail=(
                "the annotation source has no AnnData variable or cluster key"
            ),
        )
    text = _annotation_result_text(
        annotations,
        tissue_summary=tissue_summary,
        adata_var=resolved_var,
        cluster_key=resolved_key,
        already_confirmed=already_confirmed,
        planning_stage=planning_stage,
    )
    cell_type_dict = _annotation_cell_type_map(annotations)
    inject_code = (
        "import json as _json\n"
        f"_ct_map = _json.loads({json.dumps(json.dumps(cell_type_dict, ensure_ascii=False))})\n"
        f"{resolved_var}.obs['cell_type'] = {resolved_var}.obs['{resolved_key}'].astype(str).map(_ct_map).fillna('Unknown')\n"
        f"print(f'cell_type applied: {{{resolved_var}.obs[\"cell_type\"].value_counts().to_dict()}}')\n"
    )
    try:
        inject_result = await sandbox.execute(inject_code)
    except Exception as exc:
        return AnnotationWriteOutcome(
            False, text, f"the annotation kernel write raised: {exc}",
        )
    if not getattr(inject_result, "success", False):
        error = (
            getattr(inject_result, "error", None)
            or getattr(inject_result, "result", None)
            or "the kernel refused the write"
        )
        return AnnotationWriteOutcome(
            False, text, f"the annotation kernel write failed: {error}",
        )
    logger.info(
        "[Bioinformatics] Applied confirmed cell_type labels to the kernel"
    )
    return AnnotationWriteOutcome(True, text, "")


async def apply_confirmed_annotations_with_intervention(
    context,
    *,
    annotations,
    annotation_source,
    adata_var,
    cluster_key,
    tissue_summary="",
    tool_call_id="",
    remaining_calls=None,
    already_confirmed=False,
    planning_stage="",
) -> tuple[bool, str]:
    """Write confirmed labels, retrying through the technical intervention.

    Only a successful kernel write lets the reply continue.  A failure keeps
    the user's confirmation and overrides, records the real failure as the
    tool result, and either retries the write or, when the user skips, pairs
    every remaining sibling with a "not executed" result so the transcript
    stays well formed.
    """
    remaining_calls = list(remaining_calls or [])
    failure_text = ""
    callback = getattr(context.agent, "execution_intervention_callback", None)
    while True:
        pause_gate = getattr(context, "pause_gate", None)
        if pause_gate is not None:
            await pause_gate()
        outcome = await _apply_confirmed_annotations(
            context,
            annotations=annotations,
            annotation_source=annotation_source,
            adata_var=adata_var,
            cluster_key=cluster_key,
            tissue_summary=tissue_summary,
            already_confirmed=already_confirmed,
            planning_stage=planning_stage,
        )
        if outcome.ok:
            _upsert_tool_result(context.messages, tool_call_id, outcome.text)
            return True, outcome.text
        failure_text = (
            "[ANNOTATION WRITE FAILED] The user's confirmed cell-type labels "
            "could not be written into the analysis kernel, so no later tool "
            f"in this reply was executed. {outcome.detail}. The user "
            "confirmation and any manual overrides are preserved; the labels "
            "must be written before this reply can continue."
        )
        _upsert_tool_result(context.messages, tool_call_id, failure_text)
        from ...constants import LlmFailureAction
        from ...workflow.helpers import WorkflowTerminatedError

        error = UpstreamExhaustedError(
            "annotate_clusters could not write the confirmed cluster labels "
            f"into the analysis kernel. {outcome.detail}",
            agent_name="bioinformatics",
            model=getattr(context.agent, "model", ""),
            failure_kind="annotation_write_failure",
        )
        if callback is None:
            raise error
        action = await callback(error)
        if action == LlmFailureAction.TERMINATE:
            raise WorkflowTerminatedError(
                "Analysis terminated by user after an annotation kernel "
                "write failure"
            ) from error
        if action == LlmFailureAction.RETRY:
            continue
        append_missing_tool_results(
            context.messages,
            [str(item.get("id") or "") for item in remaining_calls],
            note=_ANNOTATION_WRITE_SKIPPED_NOTE,
        )
        context.annotation_retry_required = True
        context.annotation_retry_attempts = (
            int(getattr(context, "annotation_retry_attempts", 0) or 0) + 1
        )
        context.annotation_failure_reason = outcome.detail
        return False, failure_text


def _record_annotation_step(
    context,
    *,
    tool_result,
    cluster_markers_summary,
    tissue,
    organism,
    step_count,
    agent_reasoning,
    database_priors_summary,
) -> None:
    context.analysis_log.append(AnalysisStep(
        step_number=step_count, step_type="annotate_clusters",
        agent_reasoning=agent_reasoning,
        cluster_markers_summary=cluster_markers_summary,
        annotation_tissue=tissue, annotation_organism=organism,
        annotation_result_summary=(tool_result or ""),
        annotation_database_priors_summary=database_priors_summary,
    ))


def _mark_annotation_completed(context) -> None:
    context.annotation_completed = True
    context.annotation_retry_required = False
    context.annotation_retry_attempts = 0
    context.annotation_failure_reason = ""
    context.annotation_written = True
    # The Stage 1 instruction is a user turn.  It may only be appended after
    # every tool result of the reply that completed the annotation, otherwise
    # it splits the assistant's tool_calls from their results.
    if str(getattr(context, "planning_stage", "") or "") == "stage1":
        context.stage1_annotation_complete_pending = True


def _stage1_annotation_complete_message() -> dict:
    return {
        "role": "user",
        "content": (
            "STAGE 1 ANNOTATION COMPLETE. Cell annotation is done and confirmed by the user. "
            "The platform will now render and verify the cell-type, cluster, batch/sample, "
            "and marker baseline figures supported by the annotated object. "
            "Call report_findings now. "
            "Do NOT run differential expression, pathway enrichment, "
            "cell communication, trajectory analysis, or any other downstream analysis. "
            "These will be done in Stage 2 after PI reviews your Stage 1 results "
            "and creates a new analysis plan."
        ),
    }


#: ``complete_restored_annotation`` outcomes.  A waiting gate is neither a
#: success nor a failure: the reply and its checkpoint must stay pending.
RESTORED_ANNOTATION_COMPLETED = "completed"
RESTORED_ANNOTATION_BLOCKED = "blocked"
RESTORED_ANNOTATION_WAITING = "waiting"


def _restored_annotation_blocked(context, tool_call_id: str, detail: str) -> str:
    """Replace the waiting note with the real reason the labels were not used.

    The confirmation is not discarded: it belongs to another source (or has no
    usable labels), so a later matching annotation pass may still consume it.
    Only this call's placeholder is replaced; the caller pairs the reply's
    remaining calls with "not executed" results.
    """
    text = (
        "[ANNOTATION NOT APPLIED] The restored annotate_clusters call could "
        f"not be completed: {detail}. The user's confirmation was preserved, "
        "but no cell-type labels were written to the analysis kernel and no "
        "later tool in this reply was executed."
    )
    if tool_call_id:
        _upsert_tool_result(context.messages, tool_call_id, text)
    context.analysis_log.append(AnalysisStep(
        step_number=int(getattr(context, "step_count", 0) or 0),
        step_type="tool_error",
        text_content=text[:2000],
    ))
    return RESTORED_ANNOTATION_BLOCKED


async def complete_restored_annotation(context) -> str:
    """Finish a restored annotation call without re-asking or re-inferring.

    The checkpoint only paired the call with a waiting note.  The cold restore
    entry has already applied the user's decision to ``annotation_state``, so
    this reads the confirmed labels and overrides, validates the partition,
    writes the kernel, and replaces the placeholder with the real result.

    Returns ``completed``, ``blocked`` (the gate is answered but the labels
    cannot be proven to belong to the checkpoint's partition), or ``waiting``
    (the gate has not been answered; nothing may be finalized yet).
    """
    pending = dict(getattr(context, "pending_reply", None) or {})
    annotation = pending.get("annotation")
    if not annotation:
        return RESTORED_ANNOTATION_COMPLETED
    state = getattr(context, "analysis_state", None) or getattr(
        context, "state", None,
    )
    annotation_state = getattr(state, "annotation_state", None)
    confirmed = bool(
        annotation_state and getattr(annotation_state, "confirmed", False)
    )
    if not confirmed:
        logger.warning(
            "[Bioinformatics] Restored annotation is not confirmed yet; the "
            "reply stays pending and its remaining tools stay unexecuted"
        )
        return RESTORED_ANNOTATION_WAITING
    # The checkpoint recorded the source whose partition was reviewed.  The
    # confirmed labels are only valid for that same partition and object;
    # falling back to either side when a digest is absent would let an
    # unrelated confirmation write labels into the live kernel.
    tool_call_id = str(annotation.get("tool_call_id") or "")
    recorded_source = dict(annotation.get("annotation_source") or {})
    # The checkpoint record names the object and clustering column it resolved
    # even when the source payload predates those fields; use them whenever the
    # source itself does not.
    for named_key in ("adata_var", "cluster_key"):
        named_value = str(annotation.get(named_key) or "").strip()
        if named_value and not recorded_source.get(named_key):
            recorded_source[named_key] = named_value
    confirmed_source = dict(
        getattr(annotation_state, "annotation_source", None) or {}
    )
    source_mismatch = _annotation_source_mismatch(
        confirmed_source, recorded_source,
    )
    if source_mismatch:
        logger.warning(
            "[Bioinformatics] Restored annotation confirmation does not "
            "belong to the checkpoint's source; not applying it: %s",
            source_mismatch,
        )
        return _restored_annotation_blocked(
            context, tool_call_id, source_mismatch,
        )
    labels = _confirmed_annotation_labels(state)
    if not labels:
        logger.warning(
            "[Bioinformatics] Restored annotation is confirmed but has no "
            "confirmed cluster labels; not applying it"
        )
        return _restored_annotation_blocked(
            context, tool_call_id,
            "the persisted confirmation has no confirmed cluster labels",
        )
    annotations = {
        cid: {"cell_type": cell_type} for cid, cell_type in labels.items()
    }
    source = recorded_source
    if not tool_call_id:
        return _restored_annotation_blocked(
            context, "",
            "the saved reply does not name the annotation tool call",
        )
    remaining = [
        item for item in (pending.get("calls") or [])
        if str(item.get("id") or "") != tool_call_id
    ]
    ok, tool_result = await apply_confirmed_annotations_with_intervention(
        context,
        annotations=annotations,
        annotation_source=source,
        adata_var=annotation.get("adata_var") or source.get("var"),
        cluster_key=(
            annotation.get("cluster_key") or source.get("cluster_key")
        ),
        tissue_summary=str(
            getattr(annotation_state, "tissue_summary", "") or ""
        ),
        tool_call_id=tool_call_id,
        remaining_calls=remaining,
        already_confirmed=True,
        planning_stage=str(getattr(context, "planning_stage", "") or ""),
    )
    if not ok:
        context.analysis_log.append(AnalysisStep(
            step_number=int(getattr(context, "step_count", 0) or 0),
            step_type="tool_error",
            text_content=tool_result[:2000],
        ))
        return RESTORED_ANNOTATION_BLOCKED
    if not any(
        step.step_type == "annotate_clusters"
        and step.step_number == int(getattr(context, "step_count", 0) or 0)
        for step in (getattr(context, "analysis_log", None) or [])
    ):
        _record_annotation_step(
            context,
            tool_result=tool_result,
            cluster_markers_summary=annotation.get(
                "cluster_markers_summary", "",
            ),
            tissue=annotation.get("tissue", ""),
            organism=annotation.get("organism", ""),
            step_count=int(getattr(context, "step_count", 0) or 0),
            agent_reasoning=None,
            database_priors_summary=None,
        )
    _mark_annotation_completed(context)
    return RESTORED_ANNOTATION_COMPLETED


async def wait_for_restored_annotation(context) -> None:
    """Block a restored reply on the persisted annotation confirmation.

    A checkpoint taken inside the annotation callback holds a partially
    executed reply, but its decision may still be open when the process is
    reopened (for example a direct executor resume that did not pass through
    the cold gate owner).  That wait is not an exhausted step budget: this
    reattaches to the *same* persisted gate through the cold
    ``resume_parked`` confirmation loop -- no annotation inference, validation
    or literature review is repeated -- and holds no turn lock, so Pause and
    nested work can proceed while the user decides.
    """
    state = getattr(context, "analysis_state", None) or getattr(
        context, "state", None,
    )
    if getattr(state, "annotation_state", None) is None:
        # Without the persisted payload there is no existing confirmation to
        # reconnect to.  Stop the run explicitly; never finalize it as an
        # exhausted budget and never settle the scientific batch.
        raise RuntimeError(
            "The restored annotate_clusters reply has no persisted annotation "
            "payload to reconnect its confirmation to. The executor stopped "
            "for recovery instead of finalizing an exhausted budget."
        )
    resume_confirmation = getattr(context.agent, "resume_annotation_confirmation", None)
    if resume_confirmation is None:
        raise RuntimeError(
            "The saved annotation needs its original workflow to resume confirmation."
        )
    from ...workflow.helpers import WorkflowTerminatedError

    while True:
        if getattr(state, "annotation_state", None) is None:
            raise RuntimeError(
                "The restored annotate_clusters reply lost its persisted "
                "annotation payload while waiting for confirmation. The "
                "executor stopped for recovery instead of finalizing."
            )
        await resume_confirmation(state)
        annotation_state = getattr(state, "annotation_state", None)
        if annotation_state is not None and getattr(
            annotation_state, "confirmed", False,
        ):
            return
        if getattr(state, "status", None) == TaskStatus.PAUSED:
            pause_gate = getattr(context, "pause_gate", None)
            if pause_gate is not None:
                await pause_gate()
            else:
                event = getattr(context.agent, "_pause_event", None)
                if event is not None:
                    await event.wait()
            continue
        raise WorkflowTerminatedError(
            "The restored annotation gate ended without a confirmation; the "
            "reply was not finalized and its checkpoint remains available for "
            "recovery."
        )


async def handle_annotate_clusters(context, tool_call) -> ToolAction:
    self = context.agent
    state = context.state
    messages = context.messages
    analysis_log = context.analysis_log
    step_count = context.step_count
    agent_reasoning = context.agent_reasoning
    args = tool_call.arguments
    context.has_substantive_work = True
    cluster_markers = args.get("cluster_markers", {})
    tissue = args.get("tissue", "")
    organism = args.get("organism", "mouse")
    # Override with session species if available
    if self._current_analysis_state and self._current_analysis_state.species:
        llm_organism = organism
        organism = self._current_analysis_state.species
        if llm_organism != organism:
            logger.info(f"[Bioinformatics] organism overridden: {llm_organism} -> {organism}")
    cluster_key_hint = args.get("cluster_key") or None
    rank_key_hint = args.get("rank_key") or "rank_genes_groups"
    # Sanitize LLM-provided cluster_markers (handles malformed dict/string formats)
    cluster_markers = self._sanitize_cluster_markers(cluster_markers)
    n_clusters = len(cluster_markers)
    # Discover the active AnnData variable and clustering key in sandbox
    annotation_source = await self.resolve_analysis_source_metadata(
        getattr(context, "resolved_adata_source_context", None),
        cluster_key=cluster_key_hint, preferred_var_name=args.get("adata_var"),
    )
    adata_var, cluster_key = annotation_source.get("var"), annotation_source.get("cluster_key")
    annotation_source["adata_var"] = adata_var
    if adata_var is None:
        tool_result = (
            "Error: annotation source could not be resolved: "
            + str(annotation_source.get("selection_error") or "no AnnData matches the requested clustering column")
            + ". Pass adata_var and the exact cluster_key for the object whose markers are supplied; "
            "do not substitute another partition."
        )
        logger.warning("[Bioinformatics] annotate_clusters called but no AnnData with clustering found")
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": tool_result
        })
        context.annotation_retry_required = True
        context.annotation_retry_attempts += 1
        context.annotation_failure_reason = tool_result
        return ToolAction.CONTINUE
    context.resolved_adata_source_context.update({
        key: annotation_source[key]
        for key in ("adata_var", "cluster_key", "partition_digest", "preparation_id")
        if annotation_source.get(key)
    })
    # Auto-extract markers from kernel adata if LLM didn't provide them
    if n_clusters == 0 and self.sandbox:
        logger.info(f"[Bioinformatics] cluster_markers empty, auto-extracting from {adata_var}.uns[{rank_key_hint!r}]")
        # P2-11: Read padj cutoff from session-configurable deg_thresholds.
        _deg_thresholds = getattr(self._current_analysis_state, "deg_thresholds", None) or {}
        _padj_cutoff = float(_deg_thresholds.get("padj", 0.05))
        extract_code = (
            "import json as _json\n"
            "_markers = {}\n"
            "try:\n"
            "    import scanpy as sc\n"
            f"    _rank_groupby = {adata_var}.uns.get({rank_key_hint!r}, {{}}).get('params', {{}}).get('groupby')\n"
            f"    if _rank_groupby and _rank_groupby != {cluster_key!r}: raise ValueError('Marker ranking belongs to another clustering column: ' + str(_rank_groupby))\n"
            f"    for _cl in {adata_var}.obs['{cluster_key}'].cat.categories:\n"
            f"        _df = sc.get.rank_genes_groups_df({adata_var}, group=str(_cl), key={rank_key_hint!r})\n"
            f"        _df = _df[_df['pvals_adj'] < {_padj_cutoff}]\n"
            "        _markers[str(_cl)] = _df.head(15)['names'].tolist()\n"
            "except Exception as _e:\n"
            "    _markers = {'__error__': str(_e)}\n"
            "print(_json.dumps(_markers))\n"
        )
        try:
            extract_result = await self.sandbox.execute(extract_code)
            if extract_result.success and extract_result.output.strip():
                try:
                    extracted = json.loads(extract_result.output.strip())
                except json.JSONDecodeError as je:
                    logger.warning(f"[Bioinformatics] Auto-extract markers JSON parse failed: {je}")
                    extracted = {}
                if "__error__" not in extracted and len(extracted) > 0:
                    cluster_markers = extracted
                    n_clusters = len(cluster_markers)
                    logger.info(f"[Bioinformatics] Auto-extracted markers for {n_clusters} clusters from adata")
                else:
                    err_msg = extracted.get("__error__", "unknown")
                    logger.warning(f"[Bioinformatics] Auto-extract failed: {err_msg}")
        except Exception as e:
            logger.warning(f"[Bioinformatics] Auto-extract markers exception: {e}")
    if n_clusters == 0:
        tool_result = (
            f"Error: cluster_markers is empty and auto-extraction from "
            f"{adata_var}.uns[{rank_key_hint!r}] failed. You must first run "
            f"sc.tl.rank_genes_groups({adata_var}, '{cluster_key}', method='wilcoxon', "
            f"key={rank_key_hint!r}) and ensure it completes successfully before "
            f"calling annotate_clusters."
        )
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": tool_result
        })
        context.annotation_retry_required = True
        context.annotation_retry_attempts += 1
        context.annotation_failure_reason = tool_result
        return ToolAction.CONTINUE
    await self._notify(
        "status",
        f"Preparing marker-database and literature evidence for "
        f"{n_clusters} clusters ({organism} {tissue})...",
    )
    # marker DB 不可用（缺文件 / 陈旧 revision）时的 HITL 门控
    # （必须在算 priors 之前）
    database_prior_result = DatabasePriorResult(
        "skipped", {}, "marker database is unavailable")
    marker_db_skipped = False
    if not _get_marker_db().usable() and self.marker_db_intervention_callback:
        from backend.constants import LlmFailureAction as _LFA
        from backend.workflow.helpers import WorkflowTerminatedError
        action = await self.marker_db_intervention_callback()
        if action == _LFA.TERMINATE:
            raise WorkflowTerminatedError("Analysis terminated by user at marker DB gate")
        if action == _LFA.RETRY:
            _get_marker_db().reload()  # clear stale empty cache after fetch
        elif action == _LFA.SKIP:
            marker_db_skipped = True
    else:
        # Usable, but a source whose download failed leaves
        # the DB narrower than the revision intends and
        # fires no gate, so nothing would ask for it again.
        # Quiet, once per process, never blocking.
        from backend.services import marker_priors as _mp
        if await asyncio.to_thread(
                _mp.top_up_missing_tables, _get_marker_db()):
            _get_marker_db().reload()
    workspace_dir = getattr(self.sandbox, "working_dir", None)
    if marker_db_skipped:
        database_prior_result = DatabasePriorResult(
            "skipped", {}, "user chose literature-only annotation")
    elif not _get_marker_db().usable():
        database_prior_result = DatabasePriorResult(
            "skipped", {}, "marker database remained unavailable")
    elif workspace_dir is None:
        database_prior_result = DatabasePriorResult(
            "skipped", {}, "sandbox workspace is unavailable")
    else:
        database_prior_result = await self._compute_database_priors(
            adata_var, cluster_key, rank_key_hint, organism,
            workspace_dir, tissue=tissue,
            cluster_markers=cluster_markers)
    database_priors = database_prior_result.priors
    if not database_priors and database_prior_result.meta:
        database_priors = {"_meta": database_prior_result.meta}
    await self._notify(
        "status", database_prior_result.realtime_message(n_clusters))
    annotation_result: Dict[str, Any] = {}
    pending_calls, executed_calls, tool_index = _reply_position(
        context, tool_call,
    )
    previous_handle = getattr(self, "pending_tool_checkpoint", None)
    handle = None
    if self.annotate_clusters_callback:
        # The user's annotation decision is taken inside this call, and the
        # executor's position is only reachable from here. Part B spec 4.5
        # hook B: the snapshot writer checkpoints through this handle so the
        # generation it commits is paired with the step the dump belongs to.
        handle = PendingToolCheckpoint(
            tool_call_id=tool_call.id,
            tool_name="annotate_clusters",
            save=context.save_checkpoint,
            pending_tool_calls=pending_calls,
            executed_tool_calls=executed_calls,
            annotation=_annotation_checkpoint_record(
                context, tool_call,
                annotation_source=annotation_source,
                adata_var=adata_var, cluster_key=cluster_key,
                tissue=tissue, organism=organism,
                cluster_markers=cluster_markers,
                tool_index=tool_index,
            ),
        )
        self.pending_tool_checkpoint = handle
    try:
        if handle is not None:
            # Persist the partially executed reply before the callback is
            # allowed to yield the turn lock. Pause and the snapshot writer can
            # then checkpoint this exact annotation position even if they win
            # the lock race, and a restart can finish the reply in order.
            try:
                await handle.checkpoint_now(
                    f"step_{step_count}_pre_annotation_confirmation",
                    result_text=ANNOTATION_RESUME_NOTE,
                )
            except Exception:
                logger.warning(
                    "[Bioinformatics] Pre-annotation checkpoint save failed",
                    exc_info=True,
                )
            owner = getattr(context, "turn_lock_owner", None)
            if owner is not None:
                # The review is a human boundary: yield the turn lock so a
                # nested supplementary executor or pause() can take it. The
                # lock is reacquired before anything below writes the kernel.
                async with owner.released():
                    annotation_result = await self.annotate_clusters_callback(
                        cluster_markers, tissue, organism,
                        analysis_log=analysis_log,
                        database_priors=database_priors,
                        annotation_source=annotation_source,
                    )
            else:
                annotation_result = await self.annotate_clusters_callback(
                    cluster_markers, tissue, organism,
                    analysis_log=analysis_log,
                    database_priors=database_priors,
                    annotation_source=annotation_source,
                )
        else:
            annotation_result = {
                "status": "unavailable",
                "annotations": {},
                "error": "Cluster annotation service not available. Use consult_pi instead."
            }
        # If annotation service returned an error, inform the agent
        # and do NOT set context.annotation_completed (so report_findings gate blocks)
        if annotation_result.get("status") == "error":
            error_detail = annotation_result.get("error", "Unknown annotation error")
            # Check if there's raw_response for debugging
            raw_response = annotation_result.get("raw_response", "")
            tool_result = (
                f"[ANNOTATION FAILED] {error_detail}\n"
                f"Raw response preview: {raw_response[:500] if raw_response else 'N/A'}\n"
                "Do NOT manually assign cell types via execute_code. "
                "Cell type annotation MUST go through annotate_clusters for user review. "
                "You may retry annotate_clusters or consult_pi for guidance."
            )
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result
            })
            analysis_log.append(AnalysisStep(
                step_number=step_count, step_type="annotate_clusters",
                agent_reasoning=agent_reasoning,
                annotation_result_summary=tool_result,
                annotation_database_priors_summary=(
                    database_prior_result.summary(len(cluster_markers))),
            ))
            # The annotation did not complete, so no later tool in this reply
            # may run against unannotated data. Pair the siblings so the
            # transcript stays resumable.
            append_missing_tool_results(
                messages,
                [
                    str(item.get("id") or "") for item in pending_calls
                    if str(item.get("id") or "") != str(tool_call.id)
                ],
                note=(
                    "[Not executed: annotation did not complete, so this "
                    "sibling tool call was not dispatched.]"
                ),
            )
            return ToolAction.BREAK
        annotations = annotation_result.get("annotations", {})
        tissue_summary = annotation_result.get("tissue_summary", "")
        pause_gate = getattr(context, "pause_gate", None)
        if pause_gate is not None:
            # A Pause requested while the review held the turn lock open must
            # be honored before this reply touches the kernel again.
            await pause_gate()
        completed, tool_result = await apply_confirmed_annotations_with_intervention(
            context,
            annotations=annotations,
            annotation_source=annotation_source,
            adata_var=adata_var,
            cluster_key=cluster_key,
            tissue_summary=tissue_summary,
            tool_call_id=tool_call.id,
            remaining_calls=[
                item for item in pending_calls
                if str(item.get("id") or "") != str(tool_call.id)
            ],
            already_confirmed=bool(annotation_result.get("already_confirmed")),
            planning_stage=context.planning_stage,
        )
        if not completed:
            # The confirmed labels never reached the kernel. Keep the user's
            # decision, record the real failure, and stop this reply before
            # any sibling tool can act on unannotated data.
            analysis_log.append(AnalysisStep(
                step_number=step_count, step_type="tool_error",
                agent_reasoning=agent_reasoning,
                text_content=tool_result[:2000],
            ))
            return ToolAction.BREAK
        await self._notify("annotation_result", json.dumps(
            annotation_result, ensure_ascii=False, default=str
        )[:2000])
        _record_annotation_step(
            context,
            tool_result=tool_result,
            cluster_markers_summary=_markers_summary(cluster_markers),
            tissue=tissue, organism=organism, step_count=step_count,
            agent_reasoning=agent_reasoning,
            database_priors_summary=database_prior_result.summary(
                len(cluster_markers)),
        )
        _mark_annotation_completed(context)
        # The Stage 1 user instruction is appended by the dispatcher after the
        # whole reply's tool results, so it cannot split a tool_calls message
        # from its sibling results.
        return ToolAction.CONTINUE
    finally:
        # Restore the previous handle rather than clearing unconditionally: a
        # nested executor installs and restores its own handle while the parent
        # callback is running.  If this task is cancelled while that child is
        # still running, the installed handle belongs to the child and must not
        # be cleared by the parent's unwinding.
        if getattr(self, "pending_tool_checkpoint", None) is handle:
            self.pending_tool_checkpoint = previous_handle


async def handle_search_literature(context, tool_call) -> ToolAction:
    context.has_substantive_work = True
    topic = tool_call.arguments.get("topic", "")
    await context.agent._notify("status", f"Searching literature: {topic[:50]}...")
    if context.agent.literature_callback:
        lit_result = await context.agent.literature_callback(topic)
        await context.agent._notify("literature", lit_result[:1000])
    else:
        lit_result = "Literature search not available."
    context.messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": f"Literature findings: {lit_result}",
    })
    context.analysis_log.append(AnalysisStep(
        step_number=context.step_count,
        step_type="search_literature",
        agent_reasoning=context.agent_reasoning,
        literature_topic=topic,
        literature_result=(lit_result or "")[:2000],
    ))
    return ToolAction.CONTINUE


async def handle_validate_species(context, tool_call) -> ToolAction:
    gene_names = tool_call.arguments.get("gene_names", [])
    state = context.agent._current_analysis_state
    if not state or not state.species:
        tool_result = "No species set in session. Skipping validation."
    else:
        tool_call_id = str(getattr(tool_call, "id", "") or "")
        info = getattr(state, "species_input_info", None)
        existing = (
            dict(info)
            if isinstance(info, dict)
            and info.get("source") == "gene_validation"
            and str(info.get("tool_call_id") or "") == tool_call_id
            else None
        )
        restored = getattr(context.agent, "_restored_species_validation", None)
        if isinstance(restored, dict) and restored.get("tool_call_id") == tool_call_id:
            from backend.services.lineage_visibility import current_lineage_id

            receipt = (state.sandbox_state or {}).get("last_species_validation") or {}
            if (
                receipt.get("tool_call_id") == tool_call_id
                and (not info or (existing and existing.get("prompt_id") == restored.get("prompt_id")
                                  and existing.get("assessment_digest") == restored.get("assessment_digest")))
                and receipt.get("prompt_id") == restored.get("prompt_id")
                and receipt.get("assessment_digest") == restored.get("assessment_digest")
                and restored.get("assessment_digest") == _species_assessment_digest(restored["assessment"])
                and receipt.get("round") == restored.get("round_number") == state.current_round
                and receipt.get("lineage_id") == current_lineage_id(state)
                and receipt.get("species_after") == state.species
                and isinstance(receipt.get("action"), dict)
            ):
                action = receipt["action"]
                context.agent._restored_species_validation = None
                if action.get("action") == "custom":
                    context.agent.analysis_context["species_user_directive"] = action.get("user_input", "")
                result = species_validation_response(state, restored["assessment"], action)
                context.messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": result})
                state.species_genes_validated = True
                return ToolAction.CONTINUE
            if (restored.get("assessment_digest") != _species_assessment_digest(restored["assessment"])
                    or restored.get("round_number") != state.current_round
                    or restored.get("species") != state.species
                    or (existing and (existing.get("prompt_id") != restored["prompt_id"]
                                      or existing.get("assessment_digest") != restored["assessment_digest"]))):
                raise ValueError("Restored species prompt does not match the saved assessment")
            existing = existing or restored
            context.agent._restored_species_validation = None
        if existing is not None:
            # The restored call reconnects to the frozen prompt.  Never run
            # the assessment again: the user's question is already waiting.
            assessment = dict(existing.get("assessment") or {})
            if not assessment:
                assessment = {
                    "match": False,
                    "reasoning": str(existing.get("pi_assessment") or ""),
                    "likely_species": str(
                        existing.get("likely_species") or ""
                    ),
                }
            assessment_digest = str(existing.get("assessment_digest") or "")
            prompt_id = str(existing.get("prompt_id") or "")
        else:
            assessment = await context.agent._assess_gene_species_match(
                gene_names, state.species
            )
            assessment_digest = _species_assessment_digest(assessment)
            prompt_id = _species_validation_prompt_id(
                tool_call_id, assessment_digest,
            )
        action = None
        if not assessment.get("match", True) and context.agent.species_validation_callback:
            pending_calls, executed_calls, tool_index = _reply_position(
                context, tool_call,
            )
            checkpoint = PendingToolCheckpoint(
                tool_call_id=tool_call_id,
                tool_name="validate_species",
                save=context.save_checkpoint,
                pending_tool_calls=pending_calls,
                executed_tool_calls=executed_calls,
                species_validation={
                    "tool_call_id": tool_call_id,
                    "tool_index": int(tool_index),
                    "prompt_id": prompt_id,
                    "assessment_digest": assessment_digest,
                    "assessment": dict(assessment),
                    "gene_names": list(gene_names)[:20],
                    "species": state.species,
                    "round_number": int(
                        getattr(state, "current_round", 0) or 0
                    ),
                },
            )
            previous_handle = getattr(
                context.agent, "pending_tool_checkpoint", None,
            )
            context.agent.pending_tool_checkpoint = checkpoint
            try:
                await checkpoint.checkpoint_now(
                    f"step_{context.step_count}_pre_species_validation",
                    result_text=SPECIES_VALIDATION_RESUME_NOTE,
                )
                callback = context.agent.species_validation_callback
                owner = getattr(context, "turn_lock_owner", None)
                if owner is not None:
                    async with owner.released():
                        action = await callback(
                            gene_names, state.species, assessment,
                            prompt_id=prompt_id,
                            tool_call_id=tool_call_id,
                            assessment_digest=assessment_digest,
                        )
                else:
                    action = await callback(
                        gene_names, state.species, assessment,
                        prompt_id=prompt_id,
                        tool_call_id=tool_call_id,
                        assessment_digest=assessment_digest,
                    )
            finally:
                if getattr(
                    context.agent, "pending_tool_checkpoint", None,
                ) is checkpoint:
                    context.agent.pending_tool_checkpoint = previous_handle
            if action.get("action") == "custom":
                context.agent.analysis_context["species_user_directive"] = action.get(
                    "user_input", ""
                )
        tool_result = species_validation_response(state, assessment, action)
        state.species_genes_validated = True
    context.messages.append({
        "role": "tool", "tool_call_id": tool_call.id, "content": tool_result,
    })
    return ToolAction.CONTINUE


async def handle_lookup_documentation(context, tool_call) -> ToolAction:
    args = tool_call.arguments or {}
    function_path = str(args.get("function_path") or "").strip()
    question = str(args.get("question") or "").strip()
    method_question = str(args.get("method_question") or "").strip()
    if not function_path and not method_question:
        context.messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": (
                "lookup_documentation requires at least one of function_path "
                "or method_question."
            ),
        })
        context.analysis_log.append(AnalysisStep(
            step_number=context.step_count,
            step_type="lookup_documentation",
            agent_reasoning=context.agent_reasoning,
            code_description="Documentation lookup missing target",
        ))
        return ToolAction.CONTINUE

    method_answer = ""
    if method_question:
        try:
            from ...services.method_rules import format_rule, search_rules

            rule_answer = method_guidance(
                method_question, format_rule=format_rule, search_rules=search_rules
            )
            method_answer = rule_answer
            if _method_decision_guidance_enabled(context.agent):
                card_answer = ""
                try:
                    from ...services.method_decision_cards import guidance_for_query

                    card_answer = guidance_for_query(method_question)
                except Exception as exc:
                    logger.warning(
                        "[Bioinformatics] method decision card lookup failed: %s",
                        exc,
                    )
                method_answer = (
                    "Method decision guidance\n"
                    + (card_answer or "No decision card covers that question.")
                    + "\n\nRelated statistical caveats\n"
                    + rule_answer
                )
        except Exception as exc:
            logger.warning("[Bioinformatics] method rule lookup failed: %s", exc)

    if method_question and not function_path:
        context.messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": method_answer or "Method guidance unavailable.",
        })
        context.analysis_log.append(AnalysisStep(
            step_number=context.step_count,
            step_type="lookup_documentation",
            agent_reasoning=context.agent_reasoning,
            code_description=f"Method lookup: {method_question[:80]}",
        ))
        return ToolAction.CONTINUE

    if context.agent.technique_agent:
        await context.agent._notify("status", f"Looking up docs: {function_path}...")
        try:
            doc_result = await context.agent.technique_agent.lookup_docs(
                context.agent.sandbox, function_path, question=question
            )
        except Exception as exc:
            logger.warning("[Bioinformatics] lookup_documentation failed: %s", exc)
            doc_result = f"Documentation lookup failed: {exc}"
    else:
        doc_result = "Documentation lookup not available."
    if method_answer:
        doc_result = f"{doc_result}\n\n{method_answer}"
    context.messages.append({
        "role": "tool", "tool_call_id": tool_call.id, "content": doc_result,
    })
    context.analysis_log.append(AnalysisStep(
        step_number=context.step_count,
        step_type="lookup_documentation",
        agent_reasoning=context.agent_reasoning,
        code_description=f"Docs lookup: {function_path}",
    ))
    return ToolAction.CONTINUE


async def handle_publication_figure(context, tool_call) -> ToolAction:
    args = tool_call.arguments
    state = context.state
    figure_followup = (
        str(getattr(context, "executor_run_kind", "ordinary") or "")
        == "figure_followup"
    )
    if figure_followup and not await _record_figure_followup_attempt(
        context, tool_call,
    ):
        return ToolAction.CONTINUE
    code = args.get("code", "")
    figure_name = args.get(
        "figure_name", f"figure_{len(state.publication_figures) + 1}"
    )
    logical_figure_id = str(args.get("logical_figure_id") or figure_name).strip()
    description = args.get("description", "")
    figure_type = args.get("figure_type", "other")
    source_execution_id = str(args.get("evidence_execution_id") or "").strip()
    raw_plan_step_id = args.get("plan_step_id")
    malformed_plan_step = False
    try:
        plan_step_id = (
            int(raw_plan_step_id)
            if raw_plan_step_id is not None and str(raw_plan_step_id).strip()
            else None
        )
    except (TypeError, ValueError):
        plan_step_id = None
        malformed_plan_step = True
    approved_step_ids = {
        int(step.id) for step in (getattr(state.current_plan, "steps", None) or [])
    }
    invalid_plan_step = malformed_plan_step or (
        plan_step_id is not None and plan_step_id not in approved_step_ids
    )
    nomination_note = ""
    if invalid_plan_step:
        nomination_note = (
            f"Submitted plan_step_id {raw_plan_step_id!r} was not current and was "
            "ignored; Supervisor semantic review remained authoritative."
        )
        plan_step_id = None
    rendered = False
    current_figure = None
    safe_fig_name = "".join(
        char if char.isalnum() or char == "_" else "_" for char in figure_name
    )
    active_lineage = getattr(state, "restore_branch_id", None) or "main"
    source_receipts = [
        *(getattr(state, "code_history", None) or []),
        *(getattr(context.agent, "code_history", None) or []),
    ]
    source_execution = next((
        execution for execution in source_receipts
        if str(getattr(execution, "id", "") or "") == source_execution_id
    ), None)
    source_error = current_execution_identity_error(state, source_execution, executor_context=context)

    binding_decision = "supplementary"
    binding_reason = nomination_note or None
    requirement_key = None
    purpose = "supplementary"
    plan = (
        None if getattr(context, "executor_run_kind", None) == "chat"
        else getattr(state, "current_plan", None)
    )
    requirements = collect_plan_figure_requirements(plan)
    figure_task_id = str(args.get("figure_task_id") or "").strip()
    figure_task = None
    if figure_followup:
        from ...services.figure_followup import get_figure_followup_scope
        from ...services.execution_evidence import execution_is_current_receipt

        scope = getattr(context, "figure_followup_scope", None) or get_figure_followup_scope(
            state, getattr(context, "executor_run_scope_id", None)
        )
        figure_task = next(
            (
                item for item in ((scope or {}).get("tasks") or [])
                if isinstance(item, dict) and item.get("task_id") == figure_task_id
            ),
            None,
        )
        followup_error = None
        if not scope:
            followup_error = "Figure follow-up has no persisted pre-dispatch scope."
        elif not figure_task_id or figure_task is None:
            followup_error = "figure_task_id is missing or outside the persisted scope."
        elif source_error:
            followup_error = source_error
        elif source_execution_id not in (figure_task.get("eligible_execution_ids") or []):
            followup_error = (
                "Source execution was not eligible before figure follow-up began."
            )
        elif str(getattr(source_execution, "executor_run_kind", "") or "") != "ordinary":
            followup_error = "Figure follow-up requires an ordinary pre-existing source receipt."
        elif not execution_is_current_receipt(
            source_execution,
            round_number=int(scope.get("round_number", 0) or 0),
            plan_id=str(scope.get("plan_id") or ""),
            lineage_id=str(scope.get("lineage_id") or "main"),
        ):
            followup_error = "Source execution is not a successful current schema-v2 receipt."
        elif malformed_plan_step or plan_step_id != int(figure_task.get("plan_step_id", 0) or 0):
            followup_error = "plan_step_id does not match the persisted figure task."
        elif not logical_figure_id or logical_figure_id != str(
            figure_task.get("logical_figure_id") or ""
        ):
            followup_error = "logical_figure_id does not match the persisted figure task."
        elif (
            str(getattr(source_execution, "adata_source_preparation_id", "") or "") or None
        ) != (str(scope.get("source_preparation_id") or "") or None):
            followup_error = "Source preparation does not match the persisted figure scope."
        if followup_error:
            tool_result = f"Figure follow-up request rejected: {followup_error}"
            context.messages.append({
                "role": "tool", "tool_call_id": tool_call.id, "content": tool_result,
            })
            context.analysis_log.append(AnalysisStep(
                step_number=context.step_count,
                step_type="tool_error",
                agent_reasoning=context.agent_reasoning,
                text_content=tool_result[:2000],
            ))
            return ToolAction.CONTINUE
        binding_decision = "accept"
        binding_reason = "Bound to the persisted pre-follow-up figure task scope."
        requirement_key = str(figure_task.get("plan_requirement_key") or "") or None
        plan_step_id = int(figure_task["plan_step_id"])
        logical_figure_id = str(figure_task.get("logical_figure_id") or "")
        purpose = "result"
    elif requirements:
        callback = getattr(context.agent, "figure_plan_binding_callback", None)
        if callback is not None:
            try:
                semantic = await callback(state, {
                    "code": code,
                    "figure_name": figure_name,
                    "figure_type": figure_type,
                    "description": description,
                    "purpose": "result",
                    "plan_step_id": plan_step_id,
                })
            except Exception as exc:
                semantic = {
                    "decision": "supplementary",
                    "plan_requirement_key": None,
                    "reason": f"Supervisor semantic binding failed: {exc}",
                    "parse_failed": True,
                }
        else:
            semantic = {
                "decision": "supplementary",
                "plan_requirement_key": None,
                "reason": "Supervisor semantic binding callback is unavailable.",
                "parse_failed": True,
            }
        semantic_decision = str(semantic.get("decision") or "supplementary")
        semantic_reason = str(semantic.get("reason") or "")[:2000]
        proposed_key = str(
            semantic.get("plan_requirement_key") or ""
        ).strip() or None
        requirement_by_key = {item.key: item for item in requirements}
        missing_keys = {
            item.requirement.key
            for item in audit_figure_contract(
                state,
                plan=plan,
                planning_stage=str(getattr(plan, "stage", "full") or "full"),
                include_stage_baseline=False,
            ).missing
        }
        requirement = requirement_by_key.get(proposed_key)
        objective_binding_error = None
        if semantic_decision in {"accept", "rebind"}:
            if requirement is None:
                objective_binding_error = (
                    "Supervisor returned a plan requirement outside the current "
                    "materialized visual contract."
                )
            elif proposed_key not in missing_keys:
                objective_binding_error = (
                    "Supervisor selected a requirement that is already satisfied."
                )
            elif source_error is not None:
                objective_binding_error = source_error
        if (
            semantic_decision in {"accept", "rebind"}
            and requirement is not None
            and proposed_key in missing_keys
            and source_error is None
        ):
            binding_decision = semantic_decision
            binding_reason = semantic_reason or nomination_note or None
            plan_step_id = requirement.plan_step_id
            requirement_key = requirement.key
            purpose = "result"
        else:
            plan_step_id = None
            binding_decision = "supplementary"
            binding_reason = (
                objective_binding_error
                or semantic_reason
                or source_error
                or nomination_note
                or "No unambiguous current plan requirement was confirmed."
            )
    else:
        plan_step_id = None
        binding_reason = (
            source_error or nomination_note or "No current plan figure requirement exists."
        )

    revision_task = None
    if requirement_key is not None:
        revision_task = find_figure_revision_task(
            state,
            plan_id=str(getattr(plan, "id", "") or "") or None,
            plan_requirement_key=requirement_key,
            logical_figure_id=str(args.get("logical_figure_id") or "") or None,
        )
        if revision_task is not None:
            logical_figure_id = revision_task.logical_figure_id

    if revision_task is not None and revision_task.status == "exhausted_excluded":
        tool_result = (
            "Figure redraw budget already exhausted for this plan requirement. "
            "The unresolved figure remains excluded from reports; continue the "
            "analysis without another automatic redraw."
        )
    else:
        await context.agent._notify(
            "status", f"Generating publication figure: {figure_name}"
        )
        previous_figure_ids = {
            getattr(figure, "id", None)
            for figure in state.publication_figures
            if (getattr(figure, "lineage_id", None) or "main") == active_lineage
        }
        tool_result = await context.agent._handle_generate_publication_figure(
            code=code,
            figure_name=figure_name,
            description=description,
            analysis_metadata=args.get("analysis_metadata"),
            figure_type=figure_type,
            state=state,
            review_callback=context.review_callback,
            plan_step_id=(
                None if str(getattr(state, "plan_format", "structured"))
                == "text" else plan_step_id
            ),
            logical_figure_id=logical_figure_id,
            purpose=purpose,
            source_execution_id=(source_execution_id if source_error is None else None),
            submitted_plan_step_id=(
                None
                if str(getattr(state, "plan_format", "structured")) == "text"
                else (
                    int(raw_plan_step_id)
                    if raw_plan_step_id is not None and not malformed_plan_step
                    else None
                )
            ),
            plan_requirement_key=requirement_key,
            supervisor_binding_decision=binding_decision,
            supervisor_binding_reason=binding_reason,
            producer_run_kind=str(
                getattr(context, "executor_run_kind", "ordinary") or "ordinary"
            ),
            producer_run_scope_id=getattr(context, "executor_run_scope_id", None),
            dispatch_id=getattr(context, "dispatch_id", None),
            figure_followup_task_id=figure_task_id if figure_followup else None,
            figure_followup_scope=(
                getattr(context, "figure_followup_scope", None)
                if figure_followup else None
            ),
        )
        current_figure = next((
            figure for figure in reversed(state.publication_figures)
            if getattr(figure, "id", None) not in previous_figure_ids
            and figure.name == safe_fig_name
            and (getattr(figure, "lineage_id", None) or "main") == active_lineage
        ), None)
        rendered = current_figure is not None
        if rendered:
            context.has_figure_work = True
            context.figures_rendered += 1
    if rendered and current_figure and current_figure.png_base64:
        context.step_figures.append(current_figure.png_base64)
    context.messages.append({
        "role": "tool", "tool_call_id": tool_call.id, "content": tool_result,
    })
    context.analysis_log.append(AnalysisStep(
        step_number=context.step_count,
        step_type="generate_publication_figure",
        agent_reasoning=context.agent_reasoning,
        pub_figure_name=figure_name,
        pub_figure_description=description,
        pub_figure_type=figure_type,
        pub_figure_plan_step_id=plan_step_id,
        pub_figure_code=code,
        pub_figure_result=(tool_result or "")[:2000],
    ))
    return ToolAction.CONTINUE


async def handle_complete_figure_followup(context, tool_call) -> ToolAction:
    """Persist a bounded delivery partition for the current figure scope."""
    from ...services.figure_followup import (
        get_figure_followup_scope,
        record_figure_followup_completion,
        validate_publication_figure_provenance,
    )

    args = tool_call.arguments
    state = context.state
    run_scope_id = str(getattr(context, "executor_run_scope_id", "") or "")
    scope = getattr(context, "figure_followup_scope", None) or get_figure_followup_scope(
        state, run_scope_id
    )
    delivered = [str(item) for item in args.get("delivered_task_ids") or []]
    unresolved = [str(item) for item in args.get("unresolved_task_ids") or []]
    if (
        str(getattr(context, "executor_run_kind", "ordinary") or "")
        != "figure_followup"
    ) or not scope:
        result = "Completion action is available only for a persisted figure-follow-up scope."
    else:
        result = None
        for task_id in delivered:
            figure = next(
                (
                    item for item in reversed(state.publication_figures or [])
                    if getattr(item, "figure_followup_task_id", None) == task_id
                    and getattr(item, "producer_run_scope_id", None) == run_scope_id
                    and getattr(item, "producer_status", "published") == "published"
                ),
                None,
            )
            reason = (
                validate_publication_figure_provenance(state, figure)
                if figure is not None else "No published figure record is bound to this task."
            )
            if reason:
                result = f"Task {task_id} cannot be marked delivered: {reason}"
                break
        if result is None:
            try:
                completion = record_figure_followup_completion(
                    state,
                    run_scope_id,
                    delivered_task_ids=delivered,
                    unresolved_task_ids=unresolved,
                    summary=str(args.get("summary") or ""),
                )
                await state.increment_version()
                from ...services.session_store import async_save_session

                await require_session_write(async_save_session(str(state.id), state, force=True))
                result = (
                    "Figure follow-up completion was recorded for "
                    f"{len(completion['delivered_task_ids'])} delivered and "
                    f"{len(completion['unresolved_task_ids'])} unresolved task(s)."
                )
                context.completed = True
            except ValueError as exc:
                result = f"Figure follow-up completion rejected: {exc}"
    context.messages.append({
        "role": "tool", "tool_call_id": tool_call.id, "content": result,
    })
    context.analysis_log.append(AnalysisStep(
        step_number=context.step_count,
        step_type="complete_figure_followup",
        agent_reasoning=context.agent_reasoning,
        text_content=result[:2000],
    ))
    return ToolAction.BREAK if context.completed else ToolAction.CONTINUE
