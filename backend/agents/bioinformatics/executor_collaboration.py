"""Shared response helpers for collaboration and lookup tools."""
from __future__ import annotations

import hashlib
import json
import logging
from uuid import uuid4

from .executor_dispatch import ToolAction
from .shared import current_execution_identity_error
from ...models.schemas import AnalysisStep
from ...utils.llm_client import UpstreamExhaustedError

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
    if acknowledged is False:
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
    await self._notify(
        "status", database_prior_result.realtime_message(n_clusters))
    annotation_result: Dict[str, Any] = {}
    if self.annotate_clusters_callback:
        # The user's annotation decision is taken inside this call, and the
        # executor's position is only reachable from here. Part B spec 4.5
        # hook B: the snapshot writer checkpoints through this handle so the
        # generation it commits is paired with the step the dump belongs to.
        from .executor_checkpoint import PendingToolCheckpoint

        self.pending_tool_checkpoint = PendingToolCheckpoint(
            tool_call_id=tool_call.id,
            tool_name="annotate_clusters",
            save=context.save_checkpoint,
        )
        try:
            annotation_result = await self.annotate_clusters_callback(
                cluster_markers, tissue, organism,
                analysis_log=analysis_log,
                database_priors=database_priors,
                annotation_source=annotation_source,
            )
        finally:
            self.pending_tool_checkpoint = None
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
        return ToolAction.CONTINUE
    # Format result for the agent to use in code
    annotations = annotation_result.get("annotations", {})
    tissue_summary = annotation_result.get("tissue_summary", "")
    # Build a code-friendly response
    result_lines = []
    if annotation_result.get("already_confirmed"):
        if context.planning_stage == "stage1":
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
    for cid, info in annotations.items():
        if isinstance(info, dict):
            cell_type = info.get("cell_type", "Unknown")
            confidence = info.get("confidence", "low")
            key_markers = info.get("key_markers", [])
            evidence = info.get("evidence", "")
            result_lines.append(
                f"  Cluster {cid}: {cell_type} (confidence: {confidence})"
            )
            if key_markers:
                result_lines.append(f"    Key markers: {', '.join(key_markers[:5])}")
            if evidence:
                result_lines.append(f"    Evidence: {evidence[:200]}")
    result_lines.append(f"\nTotal clusters annotated: {len(annotations)}")
    # Provide ready-to-use Python code snippet
    # Use json.dumps for safe serialization (prevents code injection via cell type names)
    cell_type_dict = {
        str(cid): (info.get("cell_type", "Unknown") if isinstance(info, dict) else "Unknown")
        for cid, info in annotations.items()
    }
    dict_str = json.dumps(cell_type_dict, ensure_ascii=False)
    result_lines.append(
        f"\nYou can now assign these annotations to {adata_var}.obs['cell_type'] using:\n"
        f"cluster_to_celltype = {dict_str}\n"
        f"{adata_var}.obs['cell_type'] = {adata_var}.obs['{cluster_key}'].astype(str).map(cluster_to_celltype).fillna('Unknown')"
    )
    tool_result = "\n".join(result_lines)
    # Auto-apply annotations to adata.obs['cell_type'] in sandbox
    # so the agent doesn't need to manually execute the mapping code
    if annotations and self.sandbox:
        current_source = await self.resolve_analysis_source_metadata(annotation_source)
        if (not current_source.get("var") or current_source.get("partition_digest") != annotation_source.get("partition_digest")):
            messages.append({"role": "tool", "tool_call_id": tool_call.id,
                             "content": "Error: annotation source or cluster partition changed during review; annotations were not applied. Re-resolve the source before retrying."})
            return ToolAction.CONTINUE
        cell_type_dict = {
            str(cid): (info.get("cell_type", "Unknown") if isinstance(info, dict) else "Unknown")
            for cid, info in annotations.items()
        }
        inject_code = (
            "import json as _json\n"
            f"_ct_map = _json.loads({json.dumps(json.dumps(cell_type_dict, ensure_ascii=False))})\n"
            f"{adata_var}.obs['cell_type'] = {adata_var}.obs['{cluster_key}'].astype(str).map(_ct_map).fillna('Unknown')\n"
            f"print(f'cell_type applied: {{{adata_var}.obs[\"cell_type\"].value_counts().to_dict()}}')\n"
        )
        try:
            inject_result = await self.sandbox.execute(inject_code)
            if inject_result.success:
                logger.info(f"[Bioinformatics] Auto-applied cell_type annotations to adata.obs")
            else:
                logger.warning(f"[Bioinformatics] Failed to auto-apply annotations: {inject_result.error}")
        except Exception as e:
            logger.warning(f"[Bioinformatics] Exception auto-applying annotations: {e}")
    await self._notify("annotation_result", json.dumps(
        annotation_result, ensure_ascii=False, default=str
    )[:2000])
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": tool_result
    })
    # Record annotate_clusters step in analysis log
    markers_summary = ", ".join(
        f"Cluster {k}: {', '.join(str(x) for x in v[:3]) if isinstance(v, list) else str(v)[:50]}"
        for k, v in list(cluster_markers.items())[:5]
    )
    if len(cluster_markers) > 5:
        markers_summary += f" ... ({len(cluster_markers)} clusters total)"
    analysis_log.append(AnalysisStep(
        step_number=step_count, step_type="annotate_clusters",
        agent_reasoning=agent_reasoning,
        cluster_markers_summary=markers_summary, annotation_tissue=tissue,
        annotation_organism=organism, annotation_result_summary=(tool_result or ""),
        annotation_database_priors_summary=database_prior_result.summary(
            len(cluster_markers)),
    ))
    context.annotation_completed = True
    context.annotation_retry_required = False
    context.annotation_retry_attempts = 0
    context.annotation_failure_reason = ""
    # The workflow renders and verifies baseline figures
    # immediately after this autonomous pass.
    if context.planning_stage == "stage1":
        messages.append({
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
            )
        })
    return ToolAction.CONTINUE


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
        assessment = await context.agent._assess_gene_species_match(
            gene_names, state.species
        )
        action = None
        if not assessment.get("match", True) and context.agent.species_validation_callback:
            action = await context.agent.species_validation_callback(
                gene_names, state.species, assessment
            )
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

                await async_save_session(str(state.id), state, force=True)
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
