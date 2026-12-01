"""Annotation literature, PI matching, and HITL callback phases."""
from __future__ import annotations

import asyncio
import time

from ...utils.llm_client import UpstreamExhaustedError
from ...agents.literature.research import literature_technical_failure
from ...services.gate_decisions import (
    apply_annotation_confirmation,
    begin_gate_context,
    bind_gate_mandate,
    effective_gate_mode,
    ensure_gate_context,
    gate_context,
    gate_decision_id,
    mark_gate_context,
    mark_gate_protocol_ready,
)
from ...services.gate_actions import GateActionError, apply_gate_action, validate_gate_action
from ...services.supplementary_budget import (
    SupplementaryBudgetError,
    is_terminal_supplementary_status,
)
from ...services.state_transaction import StateTransaction
from ...services.escalations import (
    apply_expiry_checks, enqueue_escalation, escalation_for_gate,
    open_escalation, promote_next_queued_escalation, rearm_paused_timer,
    recommended_timer_action, record_resolution, timer_action_for_gate, utcnow,
)
from ..gate_protocol import (
    attach_trigger_context,
    call_gate_model, decision_gate_context, escalation_for_decision,
    predecision_trigger, publish_gate_question,
    publish_native_presentation, republish_gate_question, send_decision_notice,
    pause_in_progress, wait_for_escalation_or_pause,
    wait_for_gate_presentation_or_pause, wait_until_resumed,
)
from ...models.schemas import GateDecision
from ...agents.bioinformatics.executor_checkpoint import (
    ANNOTATION_RESUME_NOTE as _ANNOTATION_RESUME_NOTE,
)

#: What the model reads when a restored session resumes into this tool call.
#: The call it made has no result yet -- the user is looking at the dialog --
#: so the checkpoint pairs it with this, and a resumed executor sees an
#: instruction rather than a truncated transcript. Calling annotate_clusters
#: again is cheap and deterministic: begin_annotation returns the confirmed
#: annotations straight from the state once the user has answered.


async def _capture_annotation_snapshot(self, state):
    """The restore point for the cell annotation decision. Never raises.

    Part B spec 1: this is the earliest decision an analysis makes and every
    later label depends on it, which is why it carries the highest retention
    rank. Taken before the dialog opens and before an unattended run accepts
    the annotations on the user's behalf -- with ``round_wait_seconds = 0``
    the PI decides, and at this layer that is the same decision made by a
    different party.
    """
    from backend.constants import GATE_ANNOTATION_CONFIRMATION
    from backend.services.round_snapshots.writer import capture_decision_snapshot

    context = ensure_gate_context(
        state,
        "annotation",
        round_number=state.current_round,
        stage=str(getattr(state.analysis_phase, "value", "") or ""),
    )
    instance_id = context.get("instance_id")

    pending = getattr(
        getattr(self, "bioinformatics_agent", None), "pending_tool_checkpoint", None,
    )
    prepare = None
    if pending is not None:
        async def prepare() -> None:
            await pending.checkpoint_now(
                "pre_annotation_confirmation", result_text=_ANNOTATION_RESUME_NOTE,
            )

    captured = await capture_decision_snapshot(
        self,
        state,
        gate=GATE_ANNOTATION_CONFIRMATION,
        workflow_state=getattr(self, "_current_graph_state", None),
        prepare=prepare,
    )
    mark_gate_context(
        state,
        "annotation",
        instance_id=instance_id,
        snapshot_id=captured if isinstance(captured, str) else None,
    )
    return captured


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )


def _annotation_review_clusters(annotation) -> list:
    """Complete structurally bounded cluster material for independent review."""
    return [
        {
            "cluster_id": str(getattr(cluster, "cluster_id", "") or ""),
            "cell_type": str(getattr(cluster, "cell_type", "") or ""),
            "subtypes": list(getattr(cluster, "subtypes", None) or [])[:12],
            "confidence": str(getattr(cluster, "confidence", "") or ""),
            "user_override": getattr(cluster, "user_override", None),
            "key_markers": list(
                getattr(cluster, "key_markers", None) or []
            )[:40],
            "evidence": str(getattr(cluster, "evidence", "") or "")[:1200],
            "alternative_cell_types": list(
                getattr(cluster, "alternative_cell_types", None) or []
            )[:12],
            "low_confidence_reason": str(
                getattr(cluster, "low_confidence_reason", "") or ""
            )[:800],
            "citations": [
                {
                    "title": str(getattr(citation, "title", "") or "")[:300],
                    "pmid": str(getattr(citation, "pmid", "") or ""),
                    "url": str(getattr(citation, "url", "") or "")[:500],
                }
                for citation in (getattr(cluster, "citations", None) or [])[:6]
            ],
            "citation_status": str(
                getattr(cluster, "citation_status", "") or ""
            ),
            "requires_reclustering": bool(
                getattr(cluster, "requires_reclustering", False)
            ),
            "reclustering_reason": str(
                getattr(cluster, "reclustering_reason", "") or ""
            )[:800],
        }
        for cluster in (
            getattr(annotation, "cluster_annotations", None) or []
        )
    ]


def _annotation_review_owner_cursor(state, validated) -> dict:
    annotation = getattr(state, "annotation_state", None)
    return {
        "validated": validated,
        "annotation_source": getattr(annotation, "annotation_source", None),
        "clusters": _annotation_review_clusters(annotation),
    }


async def _annotation_gate_action(self, state):
    """Return the next nonlegacy annotation action for this presentation."""
    context = gate_context(state, "annotation")
    instance_id = context.get("instance_id")
    row = escalation_for_gate(state, "annotation", instance_id)
    if row is not None:
        return {"kind": "escalation", "row": row}
    if context.get("terminal_recorded"):
        return {"kind": "terminal"}
    gate_ctx = decision_gate_context(state, "annotation")
    trigger = predecision_trigger(state, "annotation")
    from backend.services.research_mandate import observe_annotation_gate
    observe_annotation_gate(state, context, trigger)
    supplementary_blocked = bool(context.get("supplementary_budget_blocked"))
    if supplementary_blocked:
        trigger = {
            "code": "supplementary_budget_blocked",
            "detail": "The supplementary run reached its wall-clock limit. Decide using the available labels or stop.",
        }
    if getattr(state, "annotation_state", None) is None:
        trigger = trigger or {
            "code": "annotation_risk",
            "detail": "annotation state is absent; confirmation is unavailable",
        }
    decision = None
    if trigger is None:
        decision = await call_gate_model(
            self, state, "annotation", gate_ctx,
        )
    mode = effective_gate_mode(state, "annotation")
    if (
        mode == "tiered"
        and trigger is None
        and decision is not None
        and decision.outcome == "decide"
    ):
        try:
            validated = validate_gate_action(
                state, "annotation", decision.action, actor="co_pi",
            )
        except GateActionError:
            validated = None
        if validated is not None:
            review = None
            # Capture the prospective policy boundary even while disabled. The
            # service returns None and calls no provider for a disabled capture.
            if validated is not None:
                from backend.models.schema_parts.gate_decisions import (
                    EscalationOption,
                )
                from backend.services.independent_review import (
                    ledger_summary, review_decision, review_is_agreement,
                    review_question,
                )

                annotation = getattr(state, "annotation_state", None)
                # Every cluster is represented. Fields are bounded per item,
                # not by silently dropping affected clusters; the reviewer
                # service fails closed if the complete valid payload cannot
                # fit its bounded input.
                clusters = _annotation_review_clusters(annotation)
                review = await review_decision(
                    self,
                    state,
                    kind="annotation",
                    proposal={
                        "action": dict(validated),
                        "rationale": decision.rationale,
                    },
                    rationale=decision.rationale,
                    gate="annotation",
                    gate_instance_id=instance_id,
                    round_number=int(state.current_round or 0),
                    stage=str(getattr(state.analysis_phase, "value", "") or ""),
                    mandate=gate_ctx.get("mandate"),
                    source_record_ids=[
                        str(
                            (getattr(annotation, "annotation_source", None) or {}).get(
                                "partition_digest", ""
                            )
                        )
                    ],
                    ledger_summary=ledger_summary(state),
                    extra={
                        "annotation_source": getattr(
                            annotation, "annotation_source", None,
                        ),
                        "annotation_clusters": clusters,
                    },
                    owner_cursor={
                        "validated": validated,
                        "annotation_source": getattr(
                            annotation, "annotation_source", None,
                        ),
                        "clusters": clusters,
                    },
                )
                if review is not None and not review_is_agreement(review):
                    if validated["action"] == "supplementary":
                        proposed = {
                            "action": "supplementary",
                            "request_text": validated["request_text"],
                        }
                        alternate_text = (
                            "Address the reviewer's issues before confirming: "
                            + "; ".join(list(review.issues or [])[:6])
                        ).strip()
                    else:
                        proposed = {"action": "confirm", "overrides": []}
                        alternate_text = (
                            "Request annotation changes before confirming: "
                            + "; ".join(list(review.issues or [])[:6])
                        ).strip()
                    question = review_question(
                        text=(
                            "The independent reviewer did not agree with the "
                            "co-PI's annotation decision. How should the "
                            "annotation gate proceed?"
                        ),
                        options=[
                            EscalationOption(
                                label="Apply the co-PI annotation decision",
                                description=(
                                    "Use the co-PI proposal recorded in this "
                                    "question."
                                ),
                                action=proposed,
                            ),
                            EscalationOption(
                                label="Request annotation changes",
                                description=(
                                    "Ask for a bounded annotation revision "
                                    "before confirmation."
                                ),
                                action={
                                    "action": "supplementary",
                                    "request_text": alternate_text[:2000],
                                },
                            ),
                        ],
                        record=review,
                        impact=(
                            "Confirming fixes the labels used downstream; a "
                            "change request delays the gate."
                        ),
                    )
                    from backend.services.escalations import (
                        escalation_from_question,
                    )

                    reviewer_row = escalation_from_question(
                        state, "annotation", question,
                        mandate=gate_ctx.get("mandate"), context=gate_ctx,
                        proposed_category=decision.proposed_category,
                    )
                    if reviewer_row is None:
                        raise RuntimeError(
                            "The reviewer annotation question has no legal "
                            "user action."
                        )
                    reviewer_row.result_summary = {
                        **(reviewer_row.result_summary or {}),
                        "independent_review_id": review.id,
                        "reviewer_verdict": review.outcome,
                    }
                    review.escalation_id = reviewer_row.id
                    return {"kind": "escalation", "row": reviewer_row}
            if validated["action"] == "accept_pi_labels":
                return {
                    "kind": "auto_accept", "decision": decision,
                    "review": review,
                }
            if validated["action"] == "supplementary":
                return {
                    "kind": "supplementary",
                    "validated": validated,
                    "decision": decision,
                    "review": review,
                }
    row = escalation_for_decision(
        state, "annotation", gate_ctx, decision,
        hard_trigger=trigger, reason="annotation_policy",
        supplementary_blocked=supplementary_blocked,
    )
    attach_trigger_context(state, row, trigger)
    return {"kind": "escalation", "row": row}



def _sync_annotation_execution_receipts(state, agent) -> None:
    """Expose in-flight receipts before the annotation gate freezes its report."""
    existing_ids = {receipt.id for receipt in state.code_history}
    for receipt in getattr(agent, "code_history", ()):
        if receipt.id not in existing_ids:
            state.code_history.append(receipt)
            existing_ids.add(receipt.id)


async def _generate_annotation_brief(self, cluster_markers, organism, tissue, state):
    """Ask PI for a focused annotation Deep Research brief (None on failure/empty)."""
    return await safe_pi_brief(
        lambda: self.pi_agent.generate_annotation_research_brief(
            cluster_markers=cluster_markers,
            organism=organism,
            tissue=tissue,
            state=state,
        ),
        self.session_id,
        "annotation",
    )

async def begin_annotation(
    self, cluster_markers, tissue, organism, analysis_log=None,
    database_priors=None, annotation_source=None,
):
    n_clusters = len(cluster_markers)
    if n_clusters == 0:
        logger.warning(f"[{self.session_id}] annotate_clusters called with empty cluster_markers")
        return {
            "status": "error",
            "annotations": {},
            "error": "cluster_markers is empty. Run rank_genes_groups and extract markers first."
        }

    if self._current_analysis_state is None:
        raise RuntimeError(
            "_current_analysis_state must be set before annotate_clusters; "
            "this fallback was previously a silent ValidationError because user_id is required."
        )
    state = self._current_analysis_state

    # Early exit: if annotations were already confirmed, return cached results
    if state.annotation_state and state.annotation_state.confirmed:
        saved_source = getattr(state.annotation_state, "annotation_source", None)
        if annotation_source and (
            not saved_source or not saved_source.get("partition_digest")
            or saved_source.get("partition_digest") != annotation_source.get("partition_digest")
        ):
            return {"status": "error", "annotations": {}, "error":
                    "The confirmed annotations have no matching source partition identity. "
                    "Keep the historical confirmation and request an explicit annotation revision for this source."}
        logger.info(f"[{self.session_id}] Annotation already confirmed, returning cached annotations")
        cached_annotations = {}
        for ca in state.annotation_state.cluster_annotations:
            cached_annotations[ca.cluster_id] = {
                "cell_type": ca.user_override or ca.cell_type,
                "subtypes": ca.subtypes,
                "key_markers": ca.key_markers,
                "confidence": ca.confidence,
                "evidence": ca.evidence,
                "alternative_cell_types": ca.alternative_cell_types,
                "low_confidence_reason": ca.low_confidence_reason,
                "citations": [c.model_dump() for c in (ca.citations or [])],
                "citation_status": ca.citation_status,
            }
        return {
            "annotations": cached_annotations,
            "tissue_summary": state.annotation_state.tissue_summary or "",
            "already_confirmed": True,
        }

    # Decide the effective mode before any config refresh can construct clients.
    lit_mode = self.literature_agent.effective_mode(state=state)
    if lit_mode != "disabled":
        self.literature_agent.refresh_runtime_config_if_needed()

    # --- PI-guided annotation ---
    pi_search_guided = False
    pi_query = None
    pi_evaluate = None
    from backend.utils.llm_client_parts.retry import llm_timeout_seconds
    search_deadline = time.monotonic() + llm_timeout_seconds(
        getattr(self.literature_agent, "search_wall_clock_seconds", 600) or 600
    )

    # Step 0a: PI generates search query (only for pubmed_llm mode)
    if lit_mode == "pubmed_llm":
        try:
            pi_query = await asyncio.wait_for(
                self.pi_agent.generate_annotation_search_query(
                    cluster_markers=cluster_markers,
                    organism=organism,
                    tissue=tissue,
                    state=state,
                ),
                timeout=llm_timeout_seconds(search_deadline - time.monotonic()),
            )
            logger.info(f"[{self.session_id}] PI generated annotation query: {pi_query[:100]}")

            async def pi_evaluate(articles, search_history):
                return await self.pi_agent.evaluate_annotation_search_results(
                    cluster_markers=cluster_markers,
                    organism=organism,
                    tissue=tissue,
                    articles=articles,
                    search_history=search_history,
                    state=state,
                )

            pi_search_guided = True
            await self._send_message(
                "status",
                f"PI-guided literature search for {n_clusters} clusters in {organism} {tissue}...",
                AgentType.PI
            )
        except UpstreamExhaustedError:
            raise
        except Exception as e:
            logger.warning(f"[{self.session_id}] PI query generation failed, falling back to Literature Agent: {e}")
    else:
        logger.info(
            f"[{self.session_id}] Literature mode is '{lit_mode}', "
            f"PI will guide matching only (search handled by {lit_mode})"
        )

    if not pi_search_guided:
        await self._send_message(
            "status",
            f"Literature-based cluster annotation: {n_clusters} clusters in {organism} {tissue}...",
            AgentType.LITERATURE
        )

    # For deep-research modes, PI authors a focused annotation brief
    # (None → annotate_clusters falls back to its self-built focused topic).
    annotation_brief = None
    if lit_mode in ("gemini_deep_research", "deep_research"):
        annotation_brief = await self._generate_annotation_brief(
            cluster_markers, organism, tissue, state
        )

    # Step 1: Literature Agent executes search
    try:
        if pi_search_guided:
            result = await self.literature_agent.annotate_clusters(
                cluster_markers=cluster_markers,
                organism=organism,
                tissue=tissue,
                state=state,
                pi_initial_query=pi_query,
                pi_evaluate_fn=pi_evaluate,
                skip_matching=True,
                search_deadline=search_deadline,
            )
        elif lit_mode == "pubmed_llm":
            result = await self.literature_agent.annotate_clusters(
                cluster_markers=cluster_markers,
                organism=organism,
                tissue=tissue,
                state=state
            )
        else:
            result = await self.literature_agent.annotate_clusters(
                cluster_markers=cluster_markers,
                organism=organism,
                tissue=tissue,
                state=state,
                skip_matching=True,
                pi_research_brief=annotation_brief,
                pi_plan_fn=self.pi_agent.plan_literature_search,
                pi_review_fn=self.pi_agent.review_literature_search,
            )
    except UpstreamExhaustedError:
        raise
    except Exception as e:
        error_msg = f"Cluster annotation failed: {str(e)}"
        logger.error(f"[{self.session_id}] {error_msg}")
        await self._send_message("error", error_msg, AgentType.LITERATURE)
        result = self._build_fallback_annotations(cluster_markers, e)

    return {
        "_continue": True, "state": state, "n_clusters": n_clusters,
        "result": result, "annotation_brief": annotation_brief,
    }

async def match_annotations(
    self, ctx, cluster_markers, tissue, organism, database_priors=None,
):
    state = ctx["state"]
    n_clusters = ctx["n_clusters"]
    result = ctx["result"]
    annotation_brief = ctx["annotation_brief"]
    # Step 2: PI Agent matches clusters to cell types
    if result.get("status") == "literature_only":
        literature_report = result.get("literature_report", "")
        await self._send_message(
            "status",
            f"PI is matching {n_clusters} clusters to cell types using literature...",
            AgentType.PI
        )
        try:
            matching_result = await self.pi_agent.annotate_clusters_from_literature(
                cluster_markers=cluster_markers,
                organism=organism,
                tissue=tissue,
                literature_report=literature_report,
                triage=result.get("triage", {}),
                focused_evidence=result.get("focused_evidence", {}),
                database_priors=database_priors or {},
            )
            result["status"] = (
                "partial" if literature_technical_failure(result) else "completed"
            )
            result["matching_status"] = "completed"
            result["annotations"] = matching_result.get("annotations", {})
            result["tissue_summary"] = matching_result.get("tissue_summary", "")
        except UpstreamExhaustedError:
            raise
        except Exception as e:
            logger.warning(
                f"[{self.session_id}] PI matching failed, falling back to Literature Agent: {e}"
            )
            try:
                result = await self.literature_agent.annotate_clusters(
                    cluster_markers=cluster_markers,
                    organism=organism,
                    tissue=tissue,
                    state=state,
                    pi_research_brief=annotation_brief,
                    pi_plan_fn=self.pi_agent.plan_literature_search,
                    pi_review_fn=self.pi_agent.review_literature_search,
                )
            except UpstreamExhaustedError:
                raise
            except Exception as e2:
                logger.error(f"[{self.session_id}] Literature fallback also failed: {e2}")
                result = self._build_fallback_annotations(cluster_markers, e2)

    annotations = result.get("annotations", {})
    n_annotated = sum(
        1 for v in annotations.values()
        if isinstance(v, dict) and v.get("cell_type", "Unknown") != "Unknown"
    )
    await self._send_message(
        "status",
        f"Cluster annotation complete: {n_annotated}/{n_clusters} clusters identified",
        AgentType.LITERATURE
    )

    ctx["result"] = result
    ctx["annotations"] = annotations

async def review_and_confirm_annotations(
    self, ctx, cluster_markers, tissue, organism, analysis_log=None,
    database_priors=None, annotation_source=None, *, resume_parked=False,
):
    state = ctx["state"]
    result = ctx["result"]
    annotations = ctx["annotations"]
    # --- PI review + user confirmation ---
    if not (state.annotation_state and state.annotation_state.confirmed):
        from ...services.report.stage_reviews import build_stage_review
        from ...agents.bioinformatics.annotation_preview import render_candidate_annotation_preview

        if resume_parked:
            ann_state = state.annotation_state
            cluster_anns = ann_state.cluster_annotations
            analysis_summary = ann_state.analysis_summary
            report_html_url = None
            detailed_report_url = (
                f"/api/session/{self.session_id}/detailed-report/html"
                if state.detailed_report_html_path else None
            )
        else:
            for cid, info in annotations.items():
                if isinstance(info, dict) and cid in cluster_markers:
                    existing = info.get("key_markers", [])
                    if len(existing) < 10:
                        seen = set(existing)
                        supplemented = list(existing)
                        for gene in cluster_markers[cid]:
                            if gene not in seen:
                                supplemented.append(gene)
                                seen.add(gene)
                            if len(supplemented) >= 10:
                                break
                        info["key_markers"] = supplemented

            await self._send_message(
                "status",
                "PI is reviewing cluster annotations and assigning confidence scores...",
                AgentType.PI
            )
            try:
                pi_review = await self.pi_agent.review_cluster_annotations(
                    state, annotations, tissue, organism, triage=result.get("triage", {})
                )
                for cid, review in pi_review.items():
                    if cid in annotations and isinstance(review, dict):
                        annotations[cid].update(review)
                result["annotations"] = annotations
            except UpstreamExhaustedError:
                raise
            except Exception as e:
                logger.warning(f"[{self.session_id}] PI annotation review failed: {e}")

            # Annotation validation round: data-grounded checks + PI revision before user sees them.
            validation_meta = self._empty_validation_meta("not_run")
            try:
                annotations, validation_meta = await self._run_annotation_validation_round(
                    state, annotations, cluster_markers, tissue, organism,
                    triage=result.get("triage", {}), database_priors=database_priors,
                    focused_evidence=result.get("focused_evidence", {}),
                    literature_report=result.get("literature_report", ""),
                    annotation_source=annotation_source,
                )
                result["annotations"] = annotations
            except Exception as e:
                logger.warning(f"[{self.session_id}] annotation validation round failed (non-fatal): {e}")
                validation_meta = self._empty_validation_meta(
                    "failed", f"Annotation validation failed: {e}"
                )

            try:
                proportion_meta = await self.bioinformatics_agent.compute_cluster_group_proportions(state, annotation_source=annotation_source)
            except Exception as e:
                logger.warning(f"[{self.session_id}] cluster group proportion calculation failed (non-fatal): {e}")
                proportion_meta = {"group_labels": [], "proportions": {}, "column_used": None, "dimension": "group"}

            cluster_anns = self._build_cluster_annotations(annotations)
            self._apply_group_proportions(cluster_anns, proportion_meta)

            if state.annotation_state and state.annotation_state.confirmed:
                logger.info(f"[{self.session_id}] Annotation already confirmed, applying overrides directly")
                for ca in state.annotation_state.cluster_annotations:
                    if ca.user_override and ca.cluster_id in annotations:
                        annotations[ca.cluster_id]["cell_type"] = ca.user_override
                        logger.info(
                            f"[{self.session_id}] User override (restored): cluster {ca.cluster_id} "
                            f"→ {ca.user_override}"
                        )
                result["annotations"] = annotations
                await self._send_message(
                    "status",
                    "Annotation confirmed (restored), continuing analysis...",
                    AgentType.LITERATURE
                )
                return result

            original_log = state.analysis_log
            if analysis_log:
                state.analysis_log = analysis_log

            try:
                analysis_summary = self._build_annotation_context_report(state, self._current_graph_state)

                _sync_annotation_execution_receipts(state, self.bioinformatics_agent)
                preview = await render_candidate_annotation_preview(
                    getattr(self.bioinformatics_agent, "sandbox", None), annotation_source, cluster_anns,
                )
                report_html_url = await build_stage_review(
                    state, self.pi_agent, "stage1", summary=analysis_summary,
                    annotations=cluster_anns, graph_state=self._current_graph_state, validation=validation_meta,
                    annotation_preview=preview,
                )

                await self._build_and_save_detailed_segment(
                    state, "pre_annotation",
                    "Analysis Summary Before Cell Annotation",
                    graph_state=self._current_graph_state,
                )
                detailed_report_url = f"/api/session/{self.session_id}/detailed-report/html" if state.detailed_report_html_path else None
            finally:
                state.analysis_log = original_log

            ann_state = AnnotationConfirmationState(
                cluster_annotations=cluster_anns,
                annotation_source=annotation_source,
                tissue=tissue,
                organism=organism,
                tissue_summary=result.get("tissue_summary", ""),
                analysis_summary=analysis_summary,
                pending=True,
                proportion_group_labels=proportion_meta.get("group_labels", []),
                proportion_dimension=proportion_meta.get("dimension", "group"),
                **validation_meta,
            )
            state.annotation_state = ann_state


        # Step 3: Annotation confirmation loop
        original_status = state.status
        attempted_supplementary = set()
        # A Pause/Resume cycle keeps the re-armed clock; a new review round
        # (after an answer or supplementary analysis) publishes a fresh one.
        reuse_presentation = True
        while True:
            self._annotation_event.clear()
            terminal_context = gate_context(state, "annotation")
            if (
                terminal_context.get("terminal_recorded")
                and (
                    terminal_context.get("stop_recorded")
                    or (
                        state.annotation_state
                        and state.annotation_state.confirmed
                    )
                )
            ):
                for candidate in state.escalations:
                    if (
                        candidate.gate == "annotation"
                        and candidate.gate_instance_id == terminal_context.get(
                            "instance_id",
                        )
                        and candidate.status in ("answered", "timed_out")
                        and candidate.resolution_phase != "consumed"
                    ):
                        record_resolution(
                            candidate, "consumed",
                            candidate.result_summary or {},
                        )
                if not terminal_context.get("stop_recorded"):
                    state.status = original_status
                break
            recovered_supplementary = None
            context_now = gate_context(state, "annotation")
            timed_out_row = next(
                (
                    candidate for candidate in reversed(state.escalations)
                    if candidate.gate == "annotation"
                    and candidate.gate_instance_id == context_now.get(
                        "instance_id",
                    )
                    and candidate.status == "timed_out"
                    and candidate.resolution_phase != "consumed"
                ),
                None,
            )
            if timed_out_row is not None:
                action = timer_action_for_gate(
                    "annotation", timed_out_row.answer,
                )
                try:
                    from backend.services.escalations import validate_recovered_timer_action
                    validated = validate_recovered_timer_action(
                        state, "annotation", timed_out_row, action,
                    )
                except (GateActionError, TypeError):
                    recovery_transaction = StateTransaction(state)
                    from backend.services.escalations import reopen_invalid_timer_answer
                    reopen_invalid_timer_answer(state, timed_out_row)
                    mark_gate_protocol_ready(
                        state, "annotation", ready=False,
                        escalation_id=timed_out_row.id,
                        question_revision=timed_out_row.question_revision,
                        instance_id=context_now.get("instance_id"),
                    )
                    self._set_status(state, TaskStatus.WAITING_ANNOTATION)
                    await republish_gate_question(
                        self, state, "annotation", timed_out_row, recovery_transaction,
                    )
                    continue
                transaction = StateTransaction(state)
                try:
                    gate_result = apply_gate_action(
                        state, "annotation", validated,
                        actor="timer",
                        decision_id=gate_decision_id(
                            state, "annotation", "timer",
                        ),
                        effective_context=context_now,
                        escalation=timed_out_row,
                    )
                    timed_out_row.decision_id = (
                        gate_result.record.id if gate_result.record else None
                    )
                    mark_gate_protocol_ready(
                        state, "annotation", ready=False,
                    )
                    promoted = promote_next_queued_escalation(state)
                    if promoted is not None:
                        # The successor's open row, captured clock and ready
                        # projection are committed by this timer's forced save.
                        from ..agent_nodes.text_plan_batch import (
                            prepare_promoted_question,
                        )

                        prepare_promoted_question(
                            state, promoted, transaction,
                        )
                    record_resolution(
                        timed_out_row, "consumed",
                        timed_out_row.result_summary or {},
                    )
                    state.status = original_status
                    await self._send_state_sync(
                        state, "annotation_timer_decided",
                        raise_on_save_error=True,
                    )
                except BaseException as exc:
                    transaction.rollback(exc)
                    raise
                break
            for candidate in reversed(state.escalations):
                if (
                    candidate.gate == "annotation"
                    and candidate.gate_instance_id == context_now.get("instance_id")
                    and candidate.status == "answered"
                    and candidate.resolution_phase != "consumed"
                ):
                    summary = candidate.result_summary or {}
                    if summary.get("supplementary_request_id"):
                        recovered_supplementary = (
                            candidate, summary["supplementary_request_id"],
                        )
                    break
            if recovered_supplementary is None:
                from backend.workflow.gate_recovery import pending_gate_supplementary
                pending = [(key, value) for key, value in pending_gate_supplementary(state, "annotation", context_now)
                           if key not in attempted_supplementary]
                if pending:
                    recovered_supplementary = (None, pending[0][0])
            if recovered_supplementary is not None:
                recovered_row, request_id = recovered_supplementary
                ensure_gate_context(
                    state, "annotation",
                    round_number=state.current_round,
                    stage=str(getattr(state.analysis_phase, "value", "") or ""),
                )
                bind_gate_mandate(state, "annotation")
                self.signal_supplementary_analysis(
                    request_id, "annotation", request_id=request_id,
                )
                signaled = True
                pre_signaled = True
                row = None
                nonlegacy_action = {"kind": "recovered_supplementary"}
            else:
                pre_signaled = False
                row = None
                nonlegacy_action = None
            existing_row = None
            if recovered_supplementary is None:
                existing_row = escalation_for_gate(
                    state, "annotation",
                    gate_context(state, "annotation").get("instance_id"),
                )
                if existing_row is None:
                    current_context = gate_context(state, "annotation")
                    if (
                        current_context
                        and not current_context.get("terminal_recorded")
                    ):
                        # A supplementary/nonterminal re-park keeps the same
                        # presentation identity; only a genuinely new
                        # annotation review starts a fresh instance.
                        ensure_gate_context(
                            state,
                            "annotation",
                            round_number=state.current_round,
                            stage=str(
                                getattr(state.analysis_phase, "value", "") or ""
                            ),
                        )
                    else:
                        begin_gate_context(
                            state,
                            "annotation",
                            round_number=state.current_round,
                            stage=str(
                                getattr(state.analysis_phase, "value", "") or ""
                            ),
                        )
                else:
                    ensure_gate_context(
                        state,
                        "annotation",
                        round_number=state.current_round,
                        stage=str(getattr(state.analysis_phase, "value", "") or ""),
                    )
            bind_gate_mandate(state, "annotation")
            mode = effective_gate_mode(state, "annotation")
            if recovered_supplementary is None:
                nonlegacy_action = None
                row = None
                pre_signaled = False
            if mode != "legacy" and recovered_supplementary is None:
                nonlegacy_action = await _annotation_gate_action(self, state)
                if pause_in_progress(self, state):
                    await wait_until_resumed(self, state)
                    continue
                if (
                    gate_context(state, "annotation").get("stop_recorded")
                    or gate_context(state, "annotation").get(
                        "terminal_recorded",
                    )
                ):
                    continue
                publication_transaction = StateTransaction(state)
                kind = nonlegacy_action["kind"]
                if kind == "terminal":
                    state.status = original_status
                    break
                if kind == "auto_accept":
                    if not resume_parked:
                        await _capture_annotation_snapshot(self, state)
                    if pause_in_progress(self, state):
                        await wait_until_resumed(self, state)
                        continue
                    if (
                        gate_context(state, "annotation").get("stop_recorded")
                        or gate_context(state, "annotation").get(
                            "terminal_recorded",
                        )
                    ):
                        continue
                    review = nonlegacy_action.get("review")
                    if review is not None:
                        from backend.services.independent_review import (
                            validate_review_for_application,
                        )

                        await validate_review_for_application(
                            self, state, review,
                            owner_cursor=_annotation_review_owner_cursor(
                                state, nonlegacy_action["validated"],
                            ),
                            gate="annotation",
                            gate_instance_id=gate_context(
                                state, "annotation",
                            ).get("instance_id"),
                        )
                    decision_id = gate_decision_id(
                        state, "annotation", "co_pi",
                    )
                    transaction = StateTransaction(state)
                    try:
                        gate_result = apply_gate_action(
                            state, "annotation",
                            {"action": "accept_pi_labels"},
                            actor="co_pi", decision_id=decision_id,
                            rationale=nonlegacy_action["decision"].rationale,
                            effective_context=gate_context(state, "annotation"),
                        )
                        review = nonlegacy_action.get("review")
                        if review is not None:
                            from backend.services.independent_review import (
                                attach_review_to_gate_record,
                            )
                            attach_review_to_gate_record(
                                state, gate_result.record, review.id,
                                review.outcome,
                                gate="annotation",
                                gate_instance_id=gate_context(
                                    state, "annotation",
                                ).get("instance_id"),
                            )
                        state.status = original_status
                        await self._send_state_sync(
                            state, "annotation_co_pi_decided",
                            raise_on_save_error=True,
                        )
                    except BaseException as exc:
                        transaction.rollback(exc)
                        raise
                    await send_decision_notice(self, gate_result.record)
                    break
                if kind == "supplementary":
                    await _capture_annotation_snapshot(self, state)
                    if pause_in_progress(self, state):
                        await wait_until_resumed(self, state)
                        continue
                    if (
                        gate_context(state, "annotation").get("stop_recorded")
                        or gate_context(state, "annotation").get(
                            "terminal_recorded",
                        )
                    ):
                        continue
                    review = nonlegacy_action.get("review")
                    if review is not None:
                        from backend.services.independent_review import (
                            validate_review_for_application,
                        )

                        await validate_review_for_application(
                            self, state, review,
                            owner_cursor=_annotation_review_owner_cursor(
                                state, nonlegacy_action["validated"],
                            ),
                            gate="annotation",
                            gate_instance_id=gate_context(
                                state, "annotation",
                            ).get("instance_id"),
                        )
                    budget_refusal = None
                    transaction = StateTransaction(state)
                    try:
                        gate_result = apply_gate_action(
                            state, "annotation",
                            nonlegacy_action["validated"],
                            actor="co_pi", decision_id=None,
                            rationale=nonlegacy_action["decision"].rationale,
                            effective_context=gate_context(state, "annotation"),
                        )
                        review = nonlegacy_action.get("review")
                        if review is not None:
                            from backend.services.independent_review import (
                                attach_review_to_gate_record,
                            )
                            attach_review_to_gate_record(
                                state, gate_result.record, review.id,
                                review.outcome,
                                gate="annotation",
                                gate_instance_id=gate_context(
                                    state, "annotation",
                                ).get("instance_id"),
                            )
                        await self._send_state_sync(
                            state, "annotation_supplementary_queued",
                            raise_on_save_error=True,
                        )
                    except SupplementaryBudgetError as exc:
                        # An over-budget automatic supplement is a gate outcome,
                        # not a workflow failure: undo this apply and let the
                        # original gate ask the user (mirrors the 409 response).
                        transaction.rollback()
                        budget_refusal = exc
                    except BaseException as exc:
                        transaction.rollback(exc)
                        raise
                    if budget_refusal is not None:
                        trigger = {
                            "code": budget_refusal.code,
                            "detail": (
                                "The co-PI proposed a supplementary analysis, "
                                "but the shared budget refused it: "
                                f"{budget_refusal} "
                                "The decision returns to the original gate."
                            ),
                        }
                        row = existing_row
                        if row is None:
                            row = escalation_for_decision(
                                state, "annotation",
                                decision_gate_context(state, "annotation"),
                                None,
                                hard_trigger=trigger,
                                reason="annotation_policy",
                            )
                            row = enqueue_escalation(state, row)
                        attach_trigger_context(state, row, trigger)
                        row.result_summary = {
                            **(row.result_summary or {}),
                            "budget_blocked": budget_refusal.code,
                            "return_to_gate": True,
                        }
                        await self._send_message(
                            "status",
                            "Supplementary analysis was not started: "
                            f"{budget_refusal} "
                            "The decision returns to the original gate.",
                            AgentType.PI,
                        )
                        pre_signaled = False
                        signaled = False
                    else:
                        await send_decision_notice(self, gate_result.record)
                        if gate_result.supplementary_request_id:
                            self.signal_supplementary_analysis(
                                gate_result.supplementary_request_id, "annotation",
                                request_id=gate_result.supplementary_request_id,
                            )
                        pre_signaled = True
                        signaled = True
                else:
                    row = enqueue_escalation(state, nonlegacy_action["row"])

            if not pre_signaled:
                if row is not None:
                    if not gate_context(
                        state, "annotation",
                    ).get("protocol_ready"):
                        try:
                            self._set_status(
                                state, TaskStatus.WAITING_ANNOTATION,
                            )
                            await publish_gate_question(
                                self, state, "annotation", row,
                            )
                        except BaseException as exc:
                            publication_transaction.rollback(exc)
                            raise
                        await self._send_state_sync(
                            state, "gate_protocol_ready", persist=False,
                        )
                payload = self._build_annotation_confirmation_payload(
                    state, cluster_anns, tissue, organism,
                    result.get("tissue_summary", ""), analysis_summary,
                    report_html_url, detailed_report_url)
                if row is not None:
                    payload = {
                        **payload,
                        "escalation": row.model_dump(mode="json"),
                        "gate_protocol": state.public_gate_protocol(),
                    }
                    await self._send_message(
                        "annotation_confirmation", payload, AgentType.LITERATURE,
                    )
                elif mode == "legacy":
                    # Publish and persist this round's identity before the
                    # client can see it; the annotation gate deliberately
                    # opens a fresh revision per round.
                    self._set_status(state, TaskStatus.WAITING_ANNOTATION)
                    identity = await publish_native_presentation(
                        self,
                        state,
                        "annotation",
                        wait_seconds=int(state.round_wait_seconds),
                        reuse=reuse_presentation,
                        change_type="annotation_confirmation",
                    )
                    payload = {
                        **payload,
                        **identity,
                        "gate_protocol": state.public_gate_protocol(),
                    }
                    await self._send_message(
                        "annotation_confirmation", payload, AgentType.LITERATURE,
                    )
                if not resume_parked:
                    await _capture_annotation_snapshot(self, state)
                if mode == "legacy":
                    from ...services.run_budget import (
                        park as budget_park, resume as budget_resume,
                    )

                    annotation_wait_owner = str(
                        gate_context(state, "annotation").get("instance_id")
                        or state.current_round
                    )
                    budget_park(
                        state, "native_gate",
                        f"annotation:{annotation_wait_owner}",
                    )
                    try:
                        outcome = await wait_for_gate_presentation_or_pause(
                            self, self._annotation_event, state, "annotation",
                        )
                    finally:
                        budget_resume(
                            state, "native_gate",
                            f"annotation:{annotation_wait_owner}",
                        )
                    signaled = outcome == "signaled"
                else:
                    from ...services.run_budget import (
                        park as budget_park, resume as budget_resume,
                    )

                    annotation_wait_owner = str(
                        gate_context(state, "annotation").get("instance_id")
                        or getattr(row, "id", "")
                    )
                    budget_park(
                        state, "native_gate",
                        f"annotation:{annotation_wait_owner}",
                    )
                    if row is not None:
                        budget_park(state, "escalation", str(row.id))
                    waited_revision = row.question_revision
                    try:
                        outcome = await wait_for_escalation_or_pause(
                            self, self._annotation_event, state, row,
                        )
                    finally:
                        budget_resume(
                            state, "native_gate",
                            f"annotation:{annotation_wait_owner}",
                        )
                        if row is not None:
                            budget_resume(
                                state, "escalation", str(row.id),
                            )
                    if outcome == "paused":
                        # Re-arm only after a durable Resume actually released
                        # the Pause; yielding during the landing window would
                        # restart a timer the Pause had frozen.
                        await wait_until_resumed(self, state)
                        rearm_paused_timer(row, state)
                        continue
                    if outcome == "timeout":
                        from backend.state import get_receipt_lock, sessions
                        async with get_receipt_lock(str(state.id)):
                            ctx = gate_context(state, "annotation")
                            live = escalation_for_gate(state, "annotation", ctx.get("instance_id"))
                            owner = sessions.get(str(state.id))
                            if (owner is not None and owner is not state or live is not row
                                    or live.status != "open" or row.question_revision != waited_revision
                                    or state.round_loop.user_summary_requested or pause_in_progress(self, state)):
                                continue
                            expiry_transaction = StateTransaction(state)
                            hard = apply_expiry_checks(state, row)
                            recommended = recommended_timer_action(
                                row, "annotation",
                            )
                            if hard or recommended is None:
                                if recommended is None:
                                    row.deadline_at = None
                                    row.paused_remaining_seconds = None
                                    row.soft_timeout_seconds = None
                                row.question_revision += 1
                                await republish_gate_question(
                                    self, state, "annotation", row, expiry_transaction,
                                )
                                continue
                            try:
                                validated = validate_gate_action(
                                    state, "annotation", recommended,
                                    actor="timer",
                                )
                            except GateActionError:
                                row.deadline_at = None
                                await republish_gate_question(
                                    self, state, "annotation", row, expiry_transaction,
                                )
                                continue
                            transaction = StateTransaction(state)
                            try:
                                row.status = "timed_out"
                                row.answered_by = "timer"
                                row.answered_at = utcnow()
                                row.answer = dict(validated)
                                gate_result = apply_gate_action(
                                    state, "annotation",
                                    validated,
                                    actor="timer",
                                    decision_id=gate_decision_id(
                                        state, "annotation", "timer",
                                    ),
                                    effective_context=gate_context(
                                        state, "annotation",
                                    ),
                                    escalation=row,
                                )
                                row.decision_id = (
                                    gate_result.record.id if gate_result.record else None
                                )
                                mark_gate_protocol_ready(
                                    state, "annotation", ready=False,
                                )
                                promoted = promote_next_queued_escalation(state)
                                if promoted is not None:
                                    # Same forced save as the timer answer: open
                                    # row, deadline and ready projection together.
                                    from ..agent_nodes.text_plan_batch import (
                                        prepare_promoted_question,
                                    )

                                    prepare_promoted_question(
                                        state, promoted, transaction,
                                    )
                                record_resolution(
                                    row, "consumed", row.result_summary or {},
                                )
                                state.status = original_status
                                await self._send_state_sync(
                                    state, "annotation_timer_decided",
                                    raise_on_save_error=True,
                                )
                            except BaseException as exc:
                                transaction.rollback(exc)
                                raise
                            break
                    if outcome == "resolved":
                        row = escalation_for_gate(
                            state, "annotation",
                            gate_context(state, "annotation").get(
                                "instance_id",
                            ),
                        )
                    if state.annotation_state and state.annotation_state.confirmed:
                        state.status = original_status
                        await self._send_state_sync(state, "annotation_resumed")
                        break
                    signaled = outcome == "signaled"

            # Auto-skip (legacy) or a resolved timer. A nonlegacy
            # supplementary answer resolves the escalation nonterminally and
            # queues its durable request; run that queue instead of treating
            # the resolved wait as an auto-skip.
            if not signaled and not (
                self._supplementary_queue
                and self._supplementary_queue[0][1] == "annotation"
            ):
                if mode == "legacy" and state.annotation_state:
                    from backend.services.gate_decisions import native_human_reason
                    if native_human_reason(state, "annotation"):
                        continue
                    apply_gate_action(
                        state, "annotation",
                        {"action": "accept_pi_labels"},
                        actor="timer",
                        decision_id=gate_decision_id(
                            state, "annotation", "timer",
                        ),
                        effective_context=gate_context(state, "annotation"),
                    )
                state.status = original_status
                await self._send_state_sync(state, "annotation_auto_skipped")
                break

            if self._supplementary_queue and self._supplementary_queue[0][1] == "annotation":
                req, _target = self._supplementary_queue.popleft()
                request_map = dict(
                    (getattr(state, "sandbox_state", None) or {}).get(
                        "supplementary_requests_v1"
                    ) or {}
                )
                request_status = str(
                    (request_map.get(req) or {}).get("status") or ""
                )
                supplementary_row = next(
                    (
                        candidate for candidate in reversed(state.escalations)
                        if candidate.gate == "annotation"
                        and str(
                            (candidate.result_summary or {}).get(
                                "supplementary_request_id",
                            ) or ""
                        ) == req
                    ),
                    None,
                )
                if is_terminal_supplementary_status(request_status):
                    if supplementary_row is not None:
                        record_resolution(
                            supplementary_row, "consumed",
                            supplementary_row.result_summary or {},
                        )
                    reuse_presentation = False
                    continue
                state.annotation_supplementary_requests.append(req)
                state.status = TaskStatus.RUNNING
                await self._send_state_sync(state, "supplementary_running")

                attempted_supplementary.add(req)
                await self._run_supplementary_analysis(state, req, "annotation")
                if supplementary_row is not None:
                    record_resolution(
                        supplementary_row, "consumed",
                        supplementary_row.result_summary or {},
                    )

                if gate_context(state, "annotation").get("supplementary_budget_blocked"):
                    reuse_presentation = False
                    continue
                analysis_summary = self._build_annotation_context_report(state, self._current_graph_state)

                try:
                    pi_review = await self.pi_agent.review_cluster_annotations(
                        state, annotations, tissue, organism, triage=result.get("triage", {})
                    )
                    for cid, review in pi_review.items():
                        if cid in annotations and isinstance(review, dict):
                            annotations[cid].update(review)
                    result["annotations"] = annotations
                except UpstreamExhaustedError:
                    raise
                except Exception as e:
                    logger.warning(f"[{self.session_id}] PI re-review after supplementary failed: {e}")

                # Supplementary re-review changed labels -> re-validate (force past idempotency).
                try:
                    annotations, validation_meta = await self._run_annotation_validation_round(
                        state, annotations, cluster_markers, tissue, organism,
                        triage=result.get("triage", {}), database_priors=database_priors,
                        focused_evidence=result.get("focused_evidence", {}),
                        literature_report=result.get("literature_report", ""),
                        annotation_source=annotation_source,
                        force=True,
                    )
                    result["annotations"] = annotations
                    cluster_anns = self._build_cluster_annotations(annotations)
                except Exception as e:
                    logger.warning(f"[{self.session_id}] post-supplementary re-validation failed: {e}")
                    validation_meta = self._empty_validation_meta(
                        "failed", f"Post-supplementary annotation validation failed: {e}"
                    )

                try:
                    proportion_meta = await self.bioinformatics_agent.compute_cluster_group_proportions(state, annotation_source=annotation_source)
                except Exception as e:
                    logger.warning(f"[{self.session_id}] post-supplementary proportion calculation failed (non-fatal): {e}")
                    proportion_meta = {"group_labels": [], "proportions": {}, "column_used": None, "dimension": "group"}
                self._apply_group_proportions(cluster_anns, proportion_meta)

                _sync_annotation_execution_receipts(state, self.bioinformatics_agent)
                preview = await render_candidate_annotation_preview(
                    getattr(self.bioinformatics_agent, "sandbox", None), annotation_source, cluster_anns,
                )
                report_html_url = await build_stage_review(
                    state, self.pi_agent, "stage1", summary=analysis_summary,
                    annotations=cluster_anns, graph_state=self._current_graph_state, validation=validation_meta,
                    annotation_preview=preview,
                )

                detailed_report_url = f"/api/session/{self.session_id}/detailed-report/html" if state.detailed_report_html_path else None

                ann_state = AnnotationConfirmationState(
                    cluster_annotations=cluster_anns,
                    annotation_source=annotation_source,
                    tissue=tissue,
                    organism=organism,
                    tissue_summary=result.get("tissue_summary", ""),
                    analysis_summary=analysis_summary,
                    pending=True,
                    proportion_group_labels=proportion_meta.get("group_labels", []),
                    proportion_dimension=proportion_meta.get("dimension", "group"),
                    **validation_meta,
                )
                state.annotation_state = ann_state
                reuse_presentation = False
                continue
            else:
                logger.info(f"[{self.session_id}] Annotation confirmation received")
                if state.status == TaskStatus.PAUSED:
                    logger.info(f"[{self.session_id}] User paused during annotation wait, returning early")
                    return result
                state.status = original_status
                await self._send_state_sync(state, "annotation_resumed")
                break

        # Step 4: Apply user overrides
        confirmed = state.annotation_state
        if confirmed and confirmed.confirmed:
            for ca in confirmed.cluster_annotations:
                if ca.user_override and ca.cluster_id in annotations:
                    annotations[ca.cluster_id]["cell_type"] = ca.user_override
                    logger.info(
                        f"[{self.session_id}] User override: cluster {ca.cluster_id} "
                        f"→ {ca.user_override}"
                    )
            result["annotations"] = annotations

        if effective_gate_mode(state, "annotation") == "legacy" or (confirmed and confirmed.confirmed):
            await self._send_message(
                "status",
                "Annotation confirmed, continuing analysis...",
                AgentType.LITERATURE
            )

    return result


async def resume_parked_annotation_confirmation(workflow, state):
    """Reattach to an already-published annotation decision and wait.

    Cold restore must not repeat annotation inference, validation or the
    literature review: the user is being asked about evidence that was already
    published.  This mirrors the cold gate owner's resume path exactly, so both
    entries share one confirmation loop.
    """
    from ...workflow import annotation as annotation_facade

    bind_facade(annotation_facade)
    annotation = getattr(state, "annotation_state", None)
    if annotation is None:
        raise ValueError("A cold annotation decision has no saved annotation payload")
    annotations = workflow._annotations_from_cluster_annotations(
        annotation.cluster_annotations,
    )
    markers = {
        item.cluster_id: list(item.key_markers)
        for item in annotation.cluster_annotations
    }
    result = {
        "annotations": annotations,
        "tissue_summary": annotation.tissue_summary,
    }
    return await review_and_confirm_annotations(
        workflow,
        {"state": state, "result": result, "annotations": annotations},
        markers, annotation.tissue, annotation.organism,
        annotation_source=annotation.annotation_source, resume_parked=True,
    )


async def annotate_clusters_callback(
    self, cluster_markers, tissue, organism, analysis_log=None,
    database_priors=None, annotation_source=None,
):
    ctx = await begin_annotation(
        self, cluster_markers, tissue, organism, analysis_log, database_priors, annotation_source
    )
    if "_continue" not in ctx:
        return ctx
    await match_annotations(
        self, ctx, cluster_markers, tissue, organism, database_priors
    )
    return await review_and_confirm_annotations(
        self, ctx, cluster_markers, tissue, organism, analysis_log, database_priors, annotation_source
    )
