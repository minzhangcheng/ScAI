"""PI synthesis, persistence, and wait-gate phases."""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from backend.constants import (
    CONTINUE_SIGNAL, PI_DECIDE_SIGNAL, GATE_ROUND_WAIT,
    GATE_INTEGRATION_SELECTION,
)
from backend.services.round_snapshots.gates import round_boundary_gate, round_boundary_stage
from backend.services.round_snapshots.writer import capture_decision_snapshot
from backend.services.gate_decisions import (
    active_gate_context,
    begin_gate_context,
    bind_gate_mandate,
    effective_gate_mode,
    ensure_gate_context,
    gate_context,
    gate_decision_id,
    gate_kind_for_wait_gate,
    mark_gate_context,
    mark_gate_protocol_ready,
    record_gate_decision,
)
from backend.services.gate_actions import GateActionError, apply_gate_action, validate_gate_action
from backend.services.supplementary_budget import (
    SupplementaryBudgetError,
    is_terminal_supplementary_status,
)
from backend.services.state_transaction import StateTransaction, durable_state_commit_confirmed
from backend.services.escalations import (
    apply_expiry_checks, enqueue_escalation, escalation_for_gate,
    promote_next_queued_escalation, recommended_timer_action,
    record_resolution, rearm_paused_timer, timer_action_for_gate, utcnow,
)
from backend.workflow.gate_protocol import (
    wait_until_resumed, call_gate_model, decision_gate_context, early_stop_trigger, pending_answer_may_apply,
    escalation_for_decision, predecision_trigger,
    publish_gate_question, publish_native_presentation,
    republish_gate_question, send_decision_notice,
    wait_for_escalation_or_pause, wait_for_gate_presentation_or_pause,
)
from backend.utils.bioinformatics_evidence import render_evidence_briefs


_PATHOLOGY_IMAGE_PROJECTION_LIMIT = 20


async def _validate_reviewed_gate_decision(
    self,
    analysis_state,
    decision,
    *,
    gate_kind: str,
    gate_instance_id: Optional[str],
) -> None:
    """Revalidate a direction/integration reviewer agreement before apply."""
    review_id = getattr(decision, "independent_review_id", None)
    if not review_id:
        return
    from backend.services.independent_review import (
        ledger_summary, validate_review_for_application,
    )

    record = next(
        (
            item for item in (analysis_state.independent_reviews or [])
            if str(item.id) == str(review_id)
        ),
        None,
    )
    if record is None:
        raise RuntimeError("The reviewed gate decision record is missing")
    report = getattr(analysis_state, "exploration_report", None)
    candidates = list(
        getattr(report, "research_direction_candidates", None) or []
    )
    await validate_review_for_application(
        self, analysis_state, record,
        owner_cursor={
            "candidates": candidates,
            "ledger": ledger_summary(analysis_state),
            "decision_action": dict(getattr(decision, "action", None) or {}),
            "question_revision": (
                gate_context(analysis_state, gate_kind).get("question_revision")
            ),
        },
        gate=gate_kind,
        gate_instance_id=gate_instance_id,
    )


def _active_boundary_context(analysis_state, workflow_state):
    """Only this round's published boundary can suppress its continuation row."""
    gate, context = active_gate_context(analysis_state)
    if gate not in ("direction", "integration", "round_acceptance"):
        return None, {}
    if context.get("round_number") != analysis_state.current_round:
        return None, {}
    declared = gate_kind_for_wait_gate(workflow_state.get("semantic_gate"))
    if getattr(analysis_state, "restore_resume_kind", None) == "semantic_gate":
        declared = gate_kind_for_wait_gate(analysis_state.restore_resume_gate) or declared
    if declared and declared != gate:
        return None, {}
    return gate, context


def _boundary_resolved(analysis_state, workflow_state) -> bool:
    _, context = _active_boundary_context(analysis_state, workflow_state)
    return bool(context.get("presentation_resolved") or context.get("stop_recorded"))


def _has_real_pending_input(analysis_state) -> bool:
    text = str(getattr(analysis_state, "pending_human_input", "") or "").strip()
    has_text = bool(text and text not in (CONTINUE_SIGNAL, PI_DECIDE_SIGNAL))
    return has_text or bool(getattr(analysis_state, "pending_uploaded_files", None))


def _supplementary_decision_id(analysis_state, gate_kind: str, queue_key: str) -> str:
    """One audit id per durable supplementary request; fresh id for raw text."""
    sandbox_state = getattr(analysis_state, "sandbox_state", None) or {}
    request_map = sandbox_state.get("supplementary_requests_v1") if isinstance(
        sandbox_state, dict,
    ) else None
    if isinstance(request_map, dict) and str(queue_key) in request_map:
        return gate_decision_id(
            analysis_state, gate_kind, f"supplementary:{queue_key}",
        )
    return uuid.uuid4().hex


def _apply_stage1_same_round_continue(
    analysis_state, graph_state, *, action: str = "continue",
    already_applied: bool = False,
) -> bool:
    """Commit the Stage 1 -> Stage 2 transition owned by this gate answer.

    The terminal decision and the transition it owns must reach the same
    durable write; this runs immediately after the answer is recorded and
    before the caller saves or notifies.  The graph channels are updated here
    too, so re-entry reads the same transition.  An unprovable historical
    recommendation is left unconsumed for the archived-decision owner, which
    replaces it with an independent user-only recovery gate.
    """
    from backend.services.gate_actions import enter_stage2_after_round_continue
    from backend.workflow.agent_nodes.shared import stage2_continuation_updates

    if str(action or "") != "continue" or already_applied:
        # Stop consumes the recommendation itself; a supplementary answer
        # leaves the round gate open and must not transition it.  A replayed
        # decision already owned the recommendation it answered; a newer one
        # belongs to a different dispatch/review and to its own answer.
        return False
    if (
        graph_state.get("human_stop_requested")
        or graph_state.get("should_continue") is False
    ):
        return False
    if not enter_stage2_after_round_continue(analysis_state):
        return False
    graph_state.update(stage2_continuation_updates(
        graph_state.get("round_result"),
        graph_state.get("pi_instructions") or {},
    ))
    return True


async def _commit_legacy_continue(workflow, state, decision_gate, *, actor, resolved):
    """Commit the decision and its destination before notifying the waiting UI."""
    analysis_state = state["analysis_state"]
    change = "continue" if actor == "user" else "auto_continue"
    if decision_gate != GATE_ROUND_WAIT or resolved:
        if decision_gate == GATE_DIRECTION_SELECTION and not analysis_state.user_chosen_direction:
            if not resolved:
                mark_gate_context(analysis_state, "direction", delegated_by=actor)
            if actor == "timer":
                analysis_state.user_chosen_direction = PI_DECIDE_SIGNAL
                analysis_state.pending_human_input = PI_DECIDE_SIGNAL
        workflow._set_status(analysis_state, TaskStatus.RUNNING)
        await workflow._send_state_sync(analysis_state, change)
        return

    transaction = StateTransaction(state)
    try:
        context = gate_context(analysis_state, "round_acceptance")
        if not context.get("stop_recorded"):
            action = {"action": "continue"}
            if actor == "user":
                action["has_input"] = _has_real_pending_input(analysis_state)
            result = apply_gate_action(
                analysis_state, "round_acceptance", action, actor=actor,
                decision_id=gate_decision_id(analysis_state, "round_acceptance", "terminal"),
                effective_context=context,
            )
            _apply_stage1_same_round_continue(
                analysis_state, state, already_applied=result.already_applied,
            )
        workflow._set_status(analysis_state, TaskStatus.RUNNING)
        _consume_redrive_intent(
            analysis_state, "round_acceptance", "legacy_continue:round_acceptance",
            kinds={"cold_answer_redrive"},
        )
        await workflow._send_state_sync(analysis_state, change, raise_on_save_error=True)
    except BaseException as exc:
        if not durable_state_commit_confirmed(exc):
            transaction.rollback(exc)
        raise


def _pathology_image_projection(detailed_results):
    """Bounded per-image state for the PI prompt, without the tile prose.

    Returns ``(projected, counts)``. The counts matter: truncating at a limit
    without saying so hid every observation past the cap, and the PI had no way
    to know the list it was reading was partial.
    """
    if not isinstance(detailed_results, list):
        return [], {}
    projected = []
    for entry in detailed_results[:_PATHOLOGY_IMAGE_PROJECTION_LIMIT]:
        if not isinstance(entry, dict):
            continue
        validation = entry.get("tile_validation") or {}
        projected.append({
            "image_id": entry.get("image_id"),
            "image_type": entry.get("image_type"),
            "status": entry.get("status"),
            "severity_rubric_name": entry.get("severity_rubric_name"),
            "severity_score": entry.get("severity_score"),
            "severity_max": entry.get("severity_max"),
            "severity_basis": str(entry.get("severity_basis") or "")[:300],
            "tiles_analyzed": validation.get("valid_tiles"),
            "tiles_expected": validation.get("expected_tiles"),
            "tile_coverage_status": validation.get("status"),
            "severity_observations": entry.get("severity_observations") or [],
        })
    total = len([e for e in detailed_results if isinstance(e, dict)])
    counts = {
        "total_images": total,
        "projected_images": len(projected),
        "omitted_images": max(0, total - len(projected)),
    }
    if counts["omitted_images"]:
        counts["note"] = (
            f"{counts['omitted_images']} further image(s) were analysed but are not "
            "listed here; their findings are in the findings list and their full "
            "per-image detail is retained on the round result."
        )
    return projected, counts


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )

async def synthesize_agent_results(self, state):
    analysis_state = state["analysis_state"]

    provider = getattr(self, "_settings_provider", None)
    pathology_enabled = True
    if provider is not None:
        model = provider.get_model("pathology")
        pathology_enabled = bool(model and model.strip())
    file_dicts = [f.model_dump() for f in analysis_state.data_files]
    file_dicts.extend(analysis_state.pending_uploaded_files)
    modality_warning = build_disabled_pathology_warning(file_dicts, pathology_enabled)
    if modality_warning:
        await self._send_message("modality_warning", modality_warning, AgentType.PI)

    skip = await self._require_core_agent(state, "pi", "pi_synthesis")
    if skip is not None:
        return skip

    logger.info(f"[{self.session_id}] PI synthesis for round {analysis_state.current_round}")

    await self._send_message("status", "PI is synthesizing analysis results...", AgentType.PI)

    # Extract findings from each agent, including error/status info for PI awareness
    agent_results = {}
    for agent_name, result_key in [
        ("biochemistry", "biochemistry_result"),
        ("pathology", "pathology_result"),
        ("bioinformatics", "bioinformatics_result"),
        ("literature", "literature_result"),
    ]:
        raw_result = state.get(result_key)
        result = raw_result if isinstance(raw_result, dict) else {}
        findings = result.get("findings", [])
        error = result.get("error")
        status = result.get("status")

        # Build result string with error/status context so PI knows what happened
        if not result:
            agent_results[agent_name] = json.dumps(
                {"status": "not_run", "findings": []}, ensure_ascii=False
            )
        elif error:
            payload = {"error": error, "findings": findings}
            for key in (
                "evidence_verified",
                "evidence_linked_count",
                "evidence_total_count",
            ):
                if key in result:
                    payload[key] = result.get(key)
            agent_results[agent_name] = json.dumps(
                payload, ensure_ascii=False
            )
            logger.warning(f"[{self.session_id}] {agent_name} had error during this round: {error}")
        elif status in ("skipped", "no_data", "waiting_data"):
            payload = {"status": status, "findings": findings}
            for key in (
                "evidence_verified",
                "evidence_linked_count",
                "evidence_total_count",
            ):
                if key in result:
                    payload[key] = result.get(key)
            agent_results[agent_name] = json.dumps(
                payload, ensure_ascii=False
            )
        elif agent_name == "bioinformatics":
            # The plan audit and the executor's own suggestions are included so
            # the PI synthesizes against what the round actually ran, not only
            # against the findings it chose to report. An unmet approved step is
            # the strongest signal that a conclusion should stay hedged.
            review = result.get("post_execution_review") or {}
            audit = result.get("plan_audit") or {}
            # Three states, not two. `None` means the binding status was never
            # recorded — a cached result, a restored snapshot, or a path that did
            # not carry it — and it must not read as verified. Treating unknown
            # as verified is what told the PI its findings were bound to
            # successful executions on every round, whatever actually happened.
            evidence_verified = result.get("evidence_verified")
            evidence_linked_count = result.get("evidence_linked_count")
            evidence_total_count = result.get("evidence_total_count")
            if evidence_verified is True:
                evidence_note = "Findings are linked to successful execution records."
            elif evidence_verified is False:
                evidence_note = (
                    "One or more findings are not linked to a current successful "
                    "execution receipt; do not upgrade those claims to validated, "
                    "confirmed, or dominant wording."
                )
            else:
                evidence_note = (
                    "Execution linkage is unknown for these findings (not recorded); "
                    "do not upgrade them to validated, confirmed, or dominant wording."
                )
            if (
                isinstance(evidence_linked_count, int)
                and not isinstance(evidence_linked_count, bool)
                and isinstance(evidence_total_count, int)
                and not isinstance(evidence_total_count, bool)
            ):
                evidence_note += (
                    f" Linked findings: {evidence_linked_count}/"
                    f"{evidence_total_count}."
                )
            bio_payload = {
                    "status": status or "completed",
                    "findings": findings,
                    "evidence_verified": evidence_verified,
                    "evidence_linked_count": evidence_linked_count,
                    "evidence_total_count": evidence_total_count,
                    "evidence_execution_ids": result.get("evidence_execution_ids", []),
                    "cohort_identity": result.get("cohort_identity") or (
                        (analysis_state.sandbox_state or {}).get(
                            "cohort_identity_v1", {}
                        )
                    ),
                    "cohort_transition": result.get("cohort_transition") or (
                        (analysis_state.sandbox_state or {}).get(
                            "cohort_transition_notice", {}
                        )
                    ),
                    "evidence_note": evidence_note,
                    "agent_suggestions": result.get("agent_suggestions", []),
                    # n_unverifiable belongs here even though nothing acts on
                    # it: without it the counts do not sum to n_steps, and a
                    # coverage report that silently omits what it did not
                    # check reads as a completeness claim the audit never made.
                    "plan_coverage": {
                        k: audit.get(k)
                        for k in ("n_steps", "n_completed", "n_skipped", "n_unmet",
                                  "n_unverifiable", "n_awaiting_pi_decision",
                                  "unmet_titles", "unmet_families")
                        if audit.get(k) is not None
                    } or None,
                    "supplementary_pass": {
                        "status": review.get("review_status"),
                        "verdict": (review.get("assessment") or {}).get("verdict"),
                        "remaining_gaps": (review.get("assessment") or {}).get("remaining_gaps", []),
                    } if review.get("review_status") in ("completed", "partial", "failed") else None,
                }
            if str(getattr(analysis_state, "plan_format", "structured")) == "text":
                from ...services.review_history import bounded_review_projection
                continuation = analysis_state.round_loop.execution_review_continuation
                bio_payload.pop("plan_coverage", None)
                bio_payload.pop("supplementary_pass", None)
                bio_payload["pi_execution_reviews"] = bounded_review_projection(
                    analysis_state,
                    lineage_id=str(
                        getattr(analysis_state, "restore_branch_id", None)
                        or "main"
                    ),
                    limit=8,
                )
                bio_payload["continuation_reason"] = (
                    str(continuation.reason or "")[:1500]
                    if continuation is not None else ""
                )
                bio_payload["pi_round_status_decision"] = dict(
                    continuation.round_status_decision or {}
                ) if continuation is not None else {}
            agent_results[agent_name] = json.dumps(
                bio_payload,
                ensure_ascii=False,
            )
        else:
            # Observations recorded by a modality are for the PI to weigh; passing
            # only `findings` recorded them and then threw them away one step
            # before the agent that was supposed to read them.
            payload = {"findings": findings}
            if status:
                payload["status"] = status
            if agent_name == "literature":
                # Source category and retrieval activity must reach the PI, not
                # only the report HTML.  The categories say whether a record is
                # a PubMed record, a provider-returned citation, a body-text URL
                # or model knowledge; the activity says whether retrieval ran.
                for key in (
                    "source_provenance", "technical_failures",
                    "source_types", "retrieval_activity",
                ):
                    if result.get(key):
                        payload[key] = result[key]
            for key in (
                "abnormal_markers",          # biochemistry: status + basis per measurement
                "provenance_notes",          # biochemistry: group/sample conflicts
                "severity_observations",     # pathology: how a grade fails to hang together
            ):
                value = result.get(key)
                if value:
                    payload[key] = value
            # Pathology's detailed_results carries every tile's prose. Forwarding it
            # whole re-sends the tile descriptions the findings already summarise and
            # crowds the PI's context; the structured per-image state is what the PI
            # actually weighs. The full detail stays on the result, unmodified.
            images, image_counts = _pathology_image_projection(
                result.get("detailed_results")
            )
            if images:
                payload["images"] = images
                payload["image_counts"] = image_counts
            agent_results[agent_name] = json.dumps(payload, ensure_ascii=False, default=str)

        if agent_name == "bioinformatics" and result.get("finding_records"):
            # Partial/error outcomes may still retain useful measured evidence.
            payload = json.loads(agent_results[agent_name])
            payload["evidence_briefs"] = render_evidence_briefs(result["finding_records"])
            agent_results[agent_name] = json.dumps(payload, ensure_ascii=False)

    # Cross-modal audit (Gap 0/1/2 fix) — innovation rounds only, non-critical.
    cms = None
    if analysis_state.analysis_phase == AnalysisPhase.INNOVATION:
        try:
            current_agent_raw = {
                "bioinformatics": json.loads(agent_results["bioinformatics"]),
                "biochemistry": state.get("biochemistry_result") or {},
                "pathology": state.get("pathology_result") or {},
            }
            literature_context = self._build_literature_audit_context(state)
            biochemistry_raw = self._build_biochemistry_raw_context(state)
            cms = await self.pi_agent.build_cross_modal_synthesis(
                state=analysis_state,
                current_direction=analysis_state.current_round_direction,
                current_agent_raw=current_agent_raw,
                literature_context=literature_context,
                biochemistry_raw=biochemistry_raw,
            )
        except Exception as e:
            logger.warning(f"[{self.session_id}] cross-modal synthesis failed (non-critical): {e}")
            cms = None

    claim_proposals: List[Dict[str, Any]] = []
    claim_relations: List[Dict[str, Any]] = []
    round_result = await self.pi_agent.synthesize_round(
        analysis_state,
        pathology_result=agent_results["pathology"],
        bioinformatics_result=agent_results["bioinformatics"],
        biochemistry_result=agent_results["biochemistry"],
        literature_result=agent_results["literature"],
        research_direction=analysis_state.current_round_direction,
        cross_modal_context=(cms.matrix_markdown if cms else ""),
        claims_out=claim_proposals,
        claim_relations_out=claim_relations,
    )
    if cms is not None:
        round_result.cross_modal_synthesis = cms
    round_result.pathology_coverage = extract_pathology_coverage(
        state.get("pathology_result")
    )

    logger.info(f"[{self.session_id}] Round {round_result.round_number} synthesis complete: new_findings={round_result.new_findings}, {len(round_result.next_steps)} next steps")

    # Tag round with current phase and direction
    round_result.phase = analysis_state.analysis_phase
    round_result.direction = analysis_state.current_round_direction or ""
    bioinformatics_result = state.get("bioinformatics_result") or {}
    # Exploration candidate generation runs before final round persistence.
    round_result.bioinformatics_finding_records = list(
        bioinformatics_result.get("finding_records") or []
    )

    return {
        "state": state, "analysis_state": analysis_state,
        "round_result": round_result, "bioinformatics_result": bioinformatics_result,
        "modality_warning": modality_warning,
        "claim_proposals": claim_proposals,
        "claim_relations": claim_relations,
    }

async def build_exploration_result(self, ctx):
    state = ctx["state"]
    analysis_state = ctx["analysis_state"]
    round_result = ctx["round_result"]
    bioinformatics_result = ctx["bioinformatics_result"]
    # Exploration phase: generate structured Report A and transition to innovation.
    # Skip both the Report A generation and the phase transition when this
    # round's bioinformatics analysis failed — otherwise we'd produce an
    # exploration report from empty findings and lock the user into
    # INNOVATION phase next round with no path to retry stage 1.
    if (
        analysis_state.analysis_phase == AnalysisPhase.EXPLORATION
        and self._exploration_round_succeeded(state)
    ):
        continuation = analysis_state.round_loop.execution_review_continuation
        stage1_stop = bool(
            str(getattr(analysis_state, "plan_format", "structured")) == "text"
            and continuation is not None
            and continuation.action == "end_analysis"
            and continuation.resume_stage == "stage2"
        )
        if stage1_stop:
            # A Stage 1 end_analysis is provisional: it must not generate
            # direction candidates, change phase, pop a direction, or increment
            # the round.  The same-round Stage 2 continuation owns the final
            # synthesis identity.
            round_result.round_status = "partial"
            round_result.evidence_notes = [
                *list(round_result.evidence_notes or []),
                (
                    "Round status is provisional: Stage 1 ended with a stop "
                    "recommendation and the user gate may continue Stage 2 in "
                    "the same round."
                ),
            ]
        elif str(getattr(analysis_state, "plan_format", "structured")) == "text":
            prepared = analysis_state.direction_discovery_readiness
            if (
                prepared is None
                or prepared.consumed
                or prepared.round_number != round_result.round_number
                or prepared.lineage_id != current_lineage_id(analysis_state)
            ):
                raise RuntimeError(
                    "Text exploration synthesis requires the durable "
                    "direction-discovery preflight; no owner was called again."
                )
            if prepared.status != "ready":
                # A user-approved limitation close can reach synthesis with a
                # technically missing preparation.  Do not call the owners
                # again; disclose the missing facts on the report.
                from ...models.schemas import ExplorationReport

                exploration_report = ExplorationReport(
                    data_quality_warnings=list(prepared.missing or [])[:40],
                    pi_direction_assessment=(
                        "Direction discovery was incomplete when this close was "
                        "accepted; no direction candidates are asserted."
                    ),
                )
            else:
                from ...models.schemas import ExplorationReport

                exploration_report = ExplorationReport.from_llm_dict(
                    prepared.exploration_report or {}
                )
            prepared.consumed = True
            analysis_state.exploration_report = exploration_report
            round_result.exploration_report = exploration_report
            if prepared.status == "ready":
                analysis_state.analysis_phase = AnalysisPhase.INNOVATION
            ctx["text_exploration_announcement"] = {
                "report_a": exploration_report.model_dump(mode="json"),
                "round": round_result.round_number,
                "summary": round_result.pi_summary,
            }
        else:
            await self._send_message(
                "status",
                "Generating exploration report (Report A)...",
                AgentType.PI
            )
            report_generated = False
            try:
                exploration_report = await self._generate_evidence_gated_exploration_report(
                    state, analysis_state, round_result
                )
                analysis_state.exploration_report = exploration_report
                round_result.exploration_report = exploration_report

                from ...services.report.stage_reviews import build_stage_review
                html_url = await build_stage_review(
                    analysis_state, self.pi_agent, "stage2", graph_state=state,
                    round_result=round_result,
                )

                # Generate detailed report segment for exploration completion
                await self._build_and_save_detailed_segment(
                    state=analysis_state,
                    phase="exploration_complete",
                    title="Exploration Phase Complete - Analysis Summary",
                    graph_state=state,
                    round_result=round_result,
                )
                detailed_report_url = f"/api/session/{self.session_id}/detailed-report/html" if analysis_state.detailed_report_html_path else None

                await self._send_message("exploration_report", {
                    "report_a": exploration_report.model_dump(mode="json"),
                    "round": round_result.round_number,
                    "summary": round_result.pi_summary,
                    "html_url": html_url,
                    "detailed_report_url": detailed_report_url,
                }, AgentType.PI)
                report_generated = True
            except (WorkflowTerminatedError, WorkflowSupersededError):
                raise
            except ExplorationReportSkipped:
                await self._send_message(
                    "error",
                    "Exploration report generation was skipped by the user. "
                    "No exploration report or direction candidates are available; "
                    "the analysis remains in the exploration phase.",
                    AgentType.PI,
                )
            except Exception as e:
                logger.exception(f"[{self.session_id}] Exploration report generation failed")
                await self._send_message(
                    "error",
                    f"Exploration report generation failed: {e}. Staying in the exploration phase — please fix the issue and retry generating the exploration report and direction candidates.",
                    AgentType.PI
                )

            # Only advance to innovation when an exploration report was actually produced.
            if report_generated:
                analysis_state.analysis_phase = AnalysisPhase.INNOVATION
                logger.info(f"[{self.session_id}] Transitioning to innovation phase")
            else:
                logger.warning(
                    f"[{self.session_id}] Exploration report not generated; staying in EXPLORATION phase for retry"
                )

    elif analysis_state.analysis_phase == AnalysisPhase.EXPLORATION:
        # Exploration did NOT succeed (bioinformatics stage1 failed/incomplete).
        # Most often this means the uploaded data has a problem. Surface an
        # explicit prompt so the user can fix/re-upload data and retry stage 1,
        # rather than silently advancing rounds toward max_rounds.
        bio = state.get("bioinformatics_result") or {}
        reason_code = classify_exploration_failure(bio)
        await self._send_message(
            "exploration_failed",
            {
                "round": round_result.round_number,
                "reason": reason_code,
            },
            AgentType.PI,
        )
        logger.warning(
            f"[{self.session_id}] Exploration failed (reason={reason_code}; "
            f"raw_status={bio.get('status')!r} raw_error={bio.get('error')!r}); "
            f"staying in EXPLORATION, prompting user to check data"
        )

    bioinformatics_result = state.get("bioinformatics_result") or {}


def _apply_bioinformatics_evidence_fields(round_result, bioinformatics_result):
    """Copy receipt statistics from the node result onto the persisted round.

    ``evidence_linked_count``/``evidence_total_count`` are the node's canonical
    transient names; the RoundResult keeps its existing persisted field names.
    Missing intermediate keys stay ``None`` (unknown), never zero.
    """
    bioinformatics_result = bioinformatics_result or {}
    verified = bioinformatics_result.get("evidence_verified")
    linked = bioinformatics_result.get("evidence_linked_count")
    total = bioinformatics_result.get("evidence_total_count")
    round_result.bioinformatics_evidence_verified = (
        verified if isinstance(verified, bool) else None
    )
    round_result.bioinformatics_evidence_linked_count = (
        linked
        if isinstance(linked, int) and not isinstance(linked, bool)
        else None
    )
    round_result.bioinformatics_evidence_total_count = (
        total
        if isinstance(total, int) and not isinstance(total, bool)
        else None
    )
    return round_result


async def persist_round_result(
    self,
    ctx,
    *,
    raise_on_save_error: bool = False,
    transaction: Optional[StateTransaction] = None,
):
    owns_transaction = transaction is None
    transaction = transaction or StateTransaction(ctx["analysis_state"])
    deferred_combined_html = False
    state = ctx["state"]
    analysis_state = ctx["analysis_state"]
    round_result = ctx["round_result"]
    bioinformatics_result = ctx["bioinformatics_result"]
    round_result.data_driven_mechanism_programs = bioinformatics_result.get("mechanism_programs", [])
    round_result.bioinformatics_finding_records = list(
        bioinformatics_result.get("finding_records") or []
    )
    wait_seconds = analysis_state.round_wait_seconds
    round_result.wait_policy = (
        "no_wait" if wait_seconds == 0
        else "manual" if wait_seconds < 0
        else "countdown"
    )
    _apply_bioinformatics_evidence_fields(round_result, bioinformatics_result)
    round_result.evidence_gate_degraded = bool(
        bioinformatics_result.get("evidence_gate_degraded")
        or any(
            finding.get("forced_release")
            for finding in bioinformatics_result.get("evidence_gate_findings") or []
            if isinstance(finding, dict)
        )
    )
    round_result.evidence_execution_ids = list(
        bioinformatics_result.get("evidence_execution_ids") or []
    )
    round_result.evidence_gate_findings = list(
        bioinformatics_result.get("evidence_gate_findings") or []
    )
    for gate_finding in round_result.evidence_gate_findings:
        if not gate_finding.get("forced_release"):
            continue
        gate = gate_finding.get("gate") or "mandatory-evidence-gate"
        rule_id = gate_finding.get("rule_id") or "unregistered-rule"
        count = gate_finding.get("rejection_count", 0)
        limit = gate_finding.get("rejection_limit", 0)
        round_result.evidence_notes.append(
            f"Mandatory gate {gate} ({rule_id}) was force-released after "
            f"{count}/{limit} rejection attempts; affected findings are degraded."
        )
    if round_result.bioinformatics_evidence_verified is False:
        round_result.evidence_notes.append(
            "Bioinformatics findings were not fully bound to successful execution evidence; "
            "treat them as partial and unvalidated."
        )
    derive_round_completion_status(state, round_result)
    if (round_result.pi_stop_recommendation or {}).get("resume_stage") == "stage2":
        # Technical execution success does not finish the provisional Stage 1
        # round while its same-round Stage 2 decision is still outstanding.
        round_result.round_status = "partial"
    lineage_id = current_lineage_id(analysis_state)
    _plan_for_claims = getattr(analysis_state, "current_plan", None)
    claim_stage = str(getattr(_plan_for_claims, "stage", "") or "full")
    # A final Stage 2 synthesis replaces the Stage 1 provisional result rather
    # than appending a second chapter for the same round/lineage. Capture the
    # exact provisional result identity even when the final result itself also
    # carries an end_analysis recommendation.
    removed_provisional_identity_keys: List[str] = []
    if str(getattr(analysis_state, "plan_format", "structured")) == "text":
        round_number = int(round_result.round_number or 0)
        retained = []
        for existing in analysis_state.round_results:
            existing_stop = getattr(existing, "pi_stop_recommendation", None)
            provisional_stage1 = bool(
                claim_stage != "stage1"
                and isinstance(existing_stop, dict)
                and str(existing_stop.get("resume_stage") or "") == "stage2"
            )
            if (
                int(getattr(existing, "round_number", -1) or -1) == round_number
                and str(getattr(existing, "lineage_id", None) or "main")
                == lineage_id
                and (
                    provisional_stage1
                    or (
                        isinstance(existing_stop, dict)
                        and not round_result.pi_stop_recommendation
                    )
                )
            ):
                key = str(
                    getattr(existing, "result_identity_key", "") or ""
                )
                if key:
                    removed_provisional_identity_keys.append(key)
                continue
            retained.append(existing)
        if len(retained) != len(analysis_state.round_results):
            analysis_state.round_results = retained
    restored_from = restore_provenance_id(analysis_state)
    round_result = _upsert_round_result(
        analysis_state.round_results,
        round_result,
        lineage_id=lineage_id,
        branch_id=None if lineage_id == "main" else lineage_id,
        branch_label=analysis_state.restore_branch_label,
        restored_from_snapshot_id=restored_from,
    )
    ctx["round_result"] = round_result
    sandbox_state = getattr(analysis_state, "sandbox_state", None) or {}
    if not sandbox_state.get("report_only_report"):
        from ...services.claim_ledger import (
            apply_synthesis_claims,
            claim_visible_for_state,
            mark_provisional_claims_superseded,
            resolve_chapter_claim_ids,
            scope_for_state,
        )

        continuation = analysis_state.round_loop.execution_review_continuation
        provisional = bool(
            claim_stage == "stage1"
            and continuation is not None
            and continuation.action == "end_analysis"
            and continuation.resume_stage == "stage2"
        )
        ledger = apply_synthesis_claims(
            analysis_state,
            ctx.get("claim_proposals") or [],
            ctx.get("claim_relations") or [],
            round_result=round_result,
            lineage_id=lineage_id,
            round_number=int(round_result.round_number or 0),
            stage=claim_stage,
            scope=scope_for_state(analysis_state, claim_stage),
            source_id=(
                f"synthesis:{int(round_result.round_number or 0)}:"
                f"{lineage_id}:{claim_stage}"
            ),
            lifecycle="provisional" if provisional else "active",
            source_result_identity_key=str(
                getattr(round_result, "result_identity_key", "") or ""
            ),
        )
        round_result.claim_ids = list(ledger.claim_ids)
        mark_provisional_claims_superseded(
            analysis_state,
            round_number=int(round_result.round_number or 0),
            lineage_id=lineage_id,
            provisional_result_identity_keys=removed_provisional_identity_keys,
        )
        allowed_lifecycles = (
            {"active", "provisional"} if claim_stage == "stage1" else {"active"}
        )
        valid_claim_ids = {
            str(claim.id)
            for claim in (getattr(analysis_state, "claims", None) or [])
            if claim_visible_for_state(claim, analysis_state)
            and str(getattr(claim, "lifecycle", "active")) in allowed_lifecycles
        }
        resolve_chapter_claim_ids(
            round_result.report_chapter,
            key_map=ledger.claim_key_to_id,
            valid_ids=valid_claim_ids,
        )
        try:
            from ...services.conclusion_readiness import (
                assess_conclusion_readiness,
            )
            round_result.conclusion_readiness = assess_conclusion_readiness(
                analysis_state, round_result,
            )
        except Exception as exc:
            from ...services.conclusion_readiness import (
                assessment_unavailable_readiness,
            )

            round_result.conclusion_readiness = (
                assessment_unavailable_readiness(
                    analysis_state, round_result, exc,
                )
            )
            logger.warning(
                "Conclusion readiness assessment failed technically; the "
                "round is withheld as not ready",
                exc_info=True,
            )
    if restored_from is not None:
        consume_restore_provenance(analysis_state)
    from ..direction_coverage import active_batch_ready_for_integration
    if (
        analysis_state.analysis_phase == AnalysisPhase.INNOVATION
        and active_batch_ready_for_integration(analysis_state)
    ):
        analysis_state.pending_integration = True
        logger.info(
            f"[{self.session_id}] Direction batch fully attempted "
            "-> pending_integration=True"
        )
    # Mandatory round-boundary capture, after RoundResult upsert and before
    # state persistence / wait routing.  Capture success is not a gate.
    from ..adata_checkpoint_hooks import (
        capture_and_persist_boundary,
        clear_settlement_scope_callback,
    )
    from ...services.plan_scope import capture_accepted_foundation_inventory

    _plan = getattr(analysis_state, "current_plan", None)
    _prep_ids = []
    _evidence_ids = list(round_result.evidence_execution_ids or [])
    _by_id = {str(getattr(item, "id", "")): item for item in analysis_state.code_history}
    for _execution_id in _evidence_ids:
        _receipt = _by_id.get(str(_execution_id))
        _prep_id = getattr(_receipt, "adata_source_preparation_id", None)
        if _prep_id and _prep_id not in _prep_ids:
            _prep_ids.append(_prep_id)
    round_result.adata_source_preparation_ids = list(_prep_ids)
    _attempt_ids = list(
        bioinformatics_result.get("settlement_attempt_execution_ids") or []
    )
    _source_context = dict(
        bioinformatics_result.get("resolved_adata_source_context") or {}
    )
    if not _attempt_ids:
        _scope_id = str(
            bioinformatics_result.get("executor_settlement_scope_id") or ""
        )
        if _scope_id:
            _attempt_ids = list(
                (analysis_state.bioinformatics_settlement_attempt_ids or {}).get(
                    _scope_id, []
                )
                or []
            )
    _inventory_error = []
    _clear_settlement = clear_settlement_scope_callback(
        analysis_state,
        bioinformatics_result.get("executor_settlement_scope_id"),
    )

    def _settle_round_checkpoint(outcome):
        changed = _clear_settlement(outcome)
        if (
            int(analysis_state.current_round or 0) == 1
            and str(getattr(_plan, "stage", "full") or "full") == "full"
            and outcome.available
        ):
            try:
                capture_accepted_foundation_inventory(
                    analysis_state,
                    _plan,
                    outcome.record,
                    provenance="captured",
                )
                changed = True
            except Exception as exc:
                _inventory_error.append(str(exc)[:500])
                logger.warning(
                    "[%s] Round 1 full-plan foundation inventory capture failed: %s",
                    self.session_id,
                    exc,
                )
        return changed

    _capture_coro = capture_and_persist_boundary(
        self,
        analysis_state,
        boundary="round_complete",
        event_scope=str(round_result.result_identity_key or ""),
        round_number=int(analysis_state.current_round or 0),
        planning_stage=getattr(_plan, "stage", "full") or "full",
        phase=str(round_result.phase or ""),
        source_plan_id=getattr(_plan, "id", None),
        round_result=round_result,
        direction=round_result.direction or analysis_state.current_round_direction or "",
        research_label=(
            round_result.direction
            or getattr(_plan, "overview", "")
            or f"Round {analysis_state.current_round} output"
        ),
        summary_at_capture=str(round_result.pi_summary or ""),
        outcome_at_capture=str(round_result.round_status or ""),
        source_preparation_ids_at_capture=tuple(_prep_ids),
        active_source_preparation_id=(
            _source_context.get("active_source_preparation_id")
            or _source_context.get("preparation_id")
        ),
        source_scope_id_at_capture=(
            _source_context.get("active_source_scope_id")
            or _source_context.get("scope_id")
        ),
        executor_settlement_scope_id_at_capture=(
            bioinformatics_result.get("executor_settlement_scope_id")
        ),
        execution_ids_at_capture=tuple(_evidence_ids),
        attempt_execution_ids_at_capture=tuple(_attempt_ids),
        before_state_save=_settle_round_checkpoint,
        executor_checkpoint_name=bioinformatics_result.get(
            "executor_checkpoint_name"
        ),
        executor_checkpoint_names=bioinformatics_result.get(
            "executor_checkpoint_names"
        ),
        persist_state=False,
    )
    try:
        _capture_outcome = await _capture_coro
    except BaseException as exc:
        transaction.rollback(exc)
        raise
    if not _capture_outcome.available and _capture_outcome.disclosure:
        round_result.evidence_notes = list(round_result.evidence_notes or []) + [
            "No canonical AnnData checkpoint was captured at this boundary "
            f"({_capture_outcome.disclosure})."
        ]
    elif _inventory_error:
        round_result.evidence_notes = list(round_result.evidence_notes or []) + [
            "The Round 1 full-plan checkpoint was captured, but accepted foundation "
            "inventory could not be recorded; a later Innovation plan requires "
            "reconstruction from retained approved-plan and execution records. "
            + _inventory_error[0]
        ]
    if int(getattr(analysis_state, "current_round", 0) or 0) == 1 and not any(
        str(getattr(record, "boundary", "")) == "stage1_complete"
        and str(getattr(record, "status", "")) == "available"
        for record in (getattr(analysis_state, "adata_checkpoints", None) or [])
    ):
        round_result.evidence_notes = list(round_result.evidence_notes or []) + [
            "No separate Stage 1 baseline exists for this run."
        ]

    # Round is now canonical in round_results; clear the per-round cache
    # so a later snapshot-restored round can't replay stale agent outputs.
    analysis_state.current_round_cache = None



    # P1: innovation rounds also get an incremental detailed-report segment.
    # Exploration round is already covered at the exploration_complete call above.
    reusable_segment_id = _reusable_innovation_segment_id(analysis_state, round_result)
    if reusable_segment_id is not None:
        round_result.report_segment_id = reusable_segment_id
    elif round_result.phase == "innovation":
        try:
            await self._build_and_save_detailed_segment(
                analysis_state,
                f"innovation_round_{analysis_state.current_round}",
                f"Innovation Round {analysis_state.current_round} — Analysis Results",
                graph_state=state,
                round_result=round_result,
                defer_combined_html=True,
            )
            deferred_combined_html = True
        except Exception as e:
            logger.exception(
                f"[{self.session_id}] Innovation detailed segment generation failed"
            )

    # Save state after each round.  A durable loop transition cannot route on
    # an uncommitted RoundResult/recommendation.
    state_committed = False
    if raise_on_save_error:
        from ..agent_nodes.text_plan_batch import persist_review_state
        if not await persist_review_state(self, analysis_state):
            transaction.rollback()
            raise RuntimeError("round-boundary force-save refused")
        state_committed = True
    elif self.state_callback:
        try:
            saved = await self.state_callback(analysis_state)
            if saved is False:
                raise RuntimeError("round-boundary state save refused")
            state_committed = True
        except Exception as e:
            logger.exception("Failed to save state after round")
            if owns_transaction:
                transaction.rollback()
            if raise_on_save_error:
                raise

    if state_committed:
        ctx["_round_state_committed"] = True
        from ..adata_checkpoint_hooks import finalize_boundary_after_state_commit
        await finalize_boundary_after_state_commit(
            self,
            analysis_state,
            executor_checkpoint_name=bioinformatics_result.get(
                "executor_checkpoint_name"
            ),
            executor_checkpoint_names=bioinformatics_result.get(
                "executor_checkpoint_names"
            ),
        )
        try:
            if deferred_combined_html:
                from ...services.report import generate_combined_detailed_report_html
                generate_combined_detailed_report_html(analysis_state)
        except Exception:
            logger.warning(
                "Postcommit combined detailed report publication failed",
                exc_info=True,
            )

    # Bound long-running checkpoint growth at a semantic round boundary.
    # Pruning includes associated writes and dangling parent links; VACUUM
    # remains close-time maintenance because it takes a stronger SQLite
    # lock and is unnecessary on every round.
    try:
        await self._compact_checkpoints(vacuum=False)
    except Exception:
        logger.exception(
            "[%s] Failed to compact checkpoints at round boundary",
            self.session_id,
        )


async def finalize_synthesis(self, ctx):
    state = ctx["state"]
    analysis_state = ctx["analysis_state"]
    round_result = ctx["round_result"]
    modality_warning = ctx["modality_warning"]
    # Extract data requests from PI
    try:
        data_requests = await self.pi_agent.identify_data_needs(
            analysis_state,
            round_result
        )
    except Exception as e:
        logger.warning(f"Failed to identify data needs: {e}")
        data_requests = []

    # Send round summary with data requests
    effective_max_rounds = analysis_state.max_rounds if analysis_state.max_rounds > 0 else self.config.max_rounds
    cross_modal_candidates = []
    if round_result.cross_modal_synthesis:
        for c in round_result.cross_modal_synthesis.candidates:
            cross_modal_candidates.append(c.to_summary_dict())

    # The round-boundary gate instance must exist before the first externally
    # actionable wait announcement so a route can answer while the node is
    # still entering the wait. `_wait_for_user_input` ensures/reuses this same
    # instance; it never replaces it after an await.
    boundary_gate = round_boundary_gate(analysis_state, state)
    boundary_kind = gate_kind_for_wait_gate(boundary_gate)
    if boundary_kind:
        begin_gate_context(
            analysis_state,
            boundary_kind,
            round_number=analysis_state.current_round,
            stage=round_boundary_stage(analysis_state, boundary_kind),
        )

    from backend.services.gate_decisions import native_human_reason
    wait_seconds = analysis_state.round_wait_seconds
    if wait_seconds >= 0 and boundary_kind and native_human_reason(analysis_state, boundary_kind):
        wait_seconds = -1
    no_wait = wait_seconds == 0
    wait_policy = (
        "no_wait" if no_wait else "manual" if wait_seconds < 0 else "countdown"
    )
    round_summary = build_round_summary_payload(
        round_result, analysis_state, effective_max_rounds,
        data_requests=data_requests,
        cross_modal_candidates=cross_modal_candidates,
        status="completed" if no_wait else "waiting_input",
        wait_policy=wait_policy,
    )

    await self._send_message(
        "round_summary",
        round_summary,
        AgentType.PI
    )

    # Also send traditional result message for compatibility
    await self._send_message(
        "result",
        {
            "round": round_result.round_number,
            "summary": round_result.pi_summary,
            "next_steps": round_result.next_steps,
            "new_findings": round_result.new_findings
        },
        AgentType.PI
    )

    # Auto-snapshot before round wait HITL

    # Clear continue event BEFORE announcing waiting status to prevent race
    # condition where frontend signals between status message and event.wait()
    self._continue_event.clear()

    # No-wait mode must never advertise a transient user-input boundary.
    self._set_status(
        analysis_state,
        TaskStatus.RUNNING if no_wait else TaskStatus.WAITING_INPUT,
    )

    max_rounds = analysis_state.max_rounds if analysis_state.max_rounds > 0 else self.config.max_rounds
    is_last_round = analysis_state.current_round >= max_rounds
    if no_wait:
        await self._send_message(
            "status",
            f"Round {round_result.round_number} complete. No-wait mode is enabled; continuing automatically.",
            AgentType.PI,
        )
    elif is_last_round:
        await self._send_message(
            "status",
            f"Round {round_result.round_number} complete (final round). You can provide additional data to extend analysis, or skip to generate the final report.",
            AgentType.PI
        )
    else:
        await self._send_message(
            "status",
            f"Round {round_result.round_number} complete. Waiting for your input - you can provide additional data or instructions.",
            AgentType.PI
        )

    # Send state sync for round completion
    await self._send_state_sync(
        analysis_state, "round_complete", raise_on_save_error=True,
    )

    return {
        **state,
        "analysis_state": analysis_state,
        "round_result": round_result,
        "data_requests": data_requests
    }


async def run_pi_synthesis(self, state):
    ctx = await synthesize_agent_results(self, state)
    if "round_result" not in ctx:
        return ctx
    sandbox_state = getattr(ctx["analysis_state"], "sandbox_state", None) or {}
    if sandbox_state.get("report_only_report"):
        # Report-only regeneration builds the ordinary finding summary from
        # stored receipts but must not generate direction candidates, change
        # phase, consume continuations, or enter a round gate.
        await persist_round_result(self, ctx)
        result_state = {
            **ctx["state"],
            "analysis_state": ctx["analysis_state"],
            "bioinformatics_result": ctx.get("bioinformatics_result") or {},
            "round_result": ctx["round_result"],
        }
        return result_state
    transaction = StateTransaction(ctx["analysis_state"])
    try:
        await build_exploration_result(self, ctx)
        # Recommendation, prepared inputs and RoundResult share one commit.
        _apply_text_synthesis_continuation(ctx)
        await persist_round_result(
            self, ctx, raise_on_save_error=True, transaction=transaction,
        )
    except BaseException as exc:
        if not ctx.get("_round_state_committed"):
            transaction.rollback(exc)
        raise
    if ctx.get("text_exploration_announcement"):
        await self._send_message(
            "exploration_report", ctx["text_exploration_announcement"], AgentType.PI,
        )
    return await finalize_synthesis(self, ctx)


def _apply_text_synthesis_continuation(ctx):
    """Consume a text continuation only after its RoundResult is persisted."""
    analysis_state = ctx["analysis_state"]
    round_result = ctx["round_result"]
    loop = analysis_state.round_loop
    continuation = loop.execution_review_continuation
    if continuation is None:
        return
    if continuation.action == "end_analysis":
        recommendation = {
            "action": "end_analysis",
            "reason": str(continuation.reason or "")[:6000],
            "review_id": str(continuation.review_id or ""),
            "dispatch_id": str(continuation.dispatch_id or ""),
            "resume_stage": continuation.resume_stage,
        }
        loop.round_stop_recommendation = {
            "action": "end_analysis",
            "reason": recommendation["reason"],
            "review_id": recommendation["review_id"],
            "dispatch_id": recommendation["dispatch_id"],
            "resume_stage": continuation.resume_stage,
            "consumed": False,
            "round_number": int(round_result.round_number or 0),
            "lineage_id": str(
                getattr(analysis_state, "restore_branch_id", None) or "main"
            ),
        }
        from ...models.schema_parts.round_loop import RoundStopRecommendation

        loop.round_stop_recommendation = RoundStopRecommendation.model_validate(
            loop.round_stop_recommendation
        )
        round_result.pi_stop_recommendation = recommendation
        continuation.consumed = True
    elif continuation.action == "continue_workflow":
        continuation.consumed = True
    # stage2_planning is consumed when its approved plan and dispatch intent
    # are durable; it must survive synthesis/restart until then.


async def _save_round_boundary_runtime(self, analysis_state) -> None:
    """Attempt the round-boundary runtime save. Never raises.

    The logger is resolved locally rather than through ``bind_facade``: this is
    a failure path, and a helper whose only job is to swallow an exception must
    not itself raise ``NameError`` because the facade had not been bound.
    """
    import logging

    from backend.services.save_cadence import runtime_save_due

    log = logging.getLogger(__name__)
    sandbox = getattr(self, "sandbox", None)
    if sandbox is None or getattr(sandbox, "km", None) is None:
        return
    if not runtime_save_due(sandbox, "round_boundary"):
        return
    try:
        await sandbox.save_session()
    except Exception:
        log.warning(
            "[%s] Round-boundary runtime save failed; keeping the previous "
            "committed generation",
            self.session_id,
            exc_info=True,
        )
    finally:
        try:
            sandbox.sync_runtime_persistence_state(analysis_state)
        except Exception:
            log.warning(
                "[%s] Could not publish the runtime persistence record",
                self.session_id,
                exc_info=True,
            )


async def _apply_co_pi_wait_action(
    self,
    state,
    analysis_state,
    gate_kind,
    *,
    validated,
    decision,
    decision_id,
    escalation=None,
):
    """Apply one co-PI gate answer for every automatic entry point.

    The ordinary policy branch and the delegated "Let PI decide" branch share
    this apply and its failure semantics.  An over-budget supplementary answer
    is a gate outcome, not a workflow failure: the transaction is rolled back
    and the caller rebuilds the original gate as a hard question.  Decision
    notice and supplementary execution happen only after the answer's durable
    write.
    """
    if getattr(decision, "independent_review_id", None):
        await _validate_reviewed_gate_decision(
            self, analysis_state, decision,
            gate_kind=gate_kind,
            gate_instance_id=gate_context(
                analysis_state, gate_kind,
            ).get("instance_id"),
        )
    transaction = StateTransaction(state)
    try:
        result = apply_gate_action(
            analysis_state, gate_kind, validated,
            actor="co_pi", decision_id=decision_id,
            rationale=decision.rationale,
            effective_context=gate_context(analysis_state, gate_kind),
            escalation=escalation,
        )
        if getattr(decision, "independent_review_id", None):
            from backend.services.independent_review import (
                attach_review_to_gate_record,
            )
            attach_review_to_gate_record(
                analysis_state, result.record,
                decision.independent_review_id,
                getattr(decision, "reviewer_verdict", None),
                gate=gate_kind,
                gate_instance_id=gate_context(
                    analysis_state, gate_kind,
                ).get("instance_id"),
            )
        # This save is the first durable record of the co-PI answer: the
        # Stage 1 -> Stage 2 transition it owns must be in it, before any
        # notification.
        _apply_stage1_same_round_continue(
            analysis_state, state,
            action=str(validated.get("action") or ""),
            already_applied=result.already_applied,
        )
        if escalation is not None:
            record_resolution(
                escalation, "consumed", escalation.result_summary or {},
            )
        self._set_status(analysis_state, TaskStatus.RUNNING)
        await self._send_state_sync(
            analysis_state, "gate_co_pi_decided",
            raise_on_save_error=True,
        )
    except SupplementaryBudgetError as exc:
        transaction.rollback()
        return "budget_refused", exc
    except BaseException as exc:
        transaction.rollback(exc)
        raise
    await send_decision_notice(self, result.record)
    if result.supplementary_request_id:
        await self._run_supplementary_analysis(
            analysis_state, result.supplementary_request_id,
            "round" if gate_kind == "round_acceptance" else "direction",
        )
        return "supplementary", result
    return "applied", result


def _supplementary_refusal_followup(analysis_state, gate_kind, exc, decision):
    """Turn an over-budget supplementary proposal into the original gate.

    A wall-clock refusal parks the gate: the co-PI may not propose another
    supplement or a delegation, and the user only decides on current evidence
    or stops.  A cycle-only refusal keeps the co-PI's concrete proposal so the
    user can explicitly request exactly that supplement; a user request is
    exempt from the cycle count.
    """
    context = gate_context(analysis_state, gate_kind)
    wall_blocked = str(getattr(exc, "code", "")) == "wall_clock_budget_exhausted"
    context["supplementary_budget_blocked"] = wall_blocked
    if wall_blocked or decision is None:
        return ""
    action = decision.action if isinstance(decision.action, dict) else {}
    if str(action.get("action") or "") != "supplementary":
        return ""
    return str(action.get("request_text") or "")[:2000]


def _supplementary_refusal_trigger(exc):
    return {
        "code": str(getattr(exc, "code", "") or "supplementary_budget_refused"),
        "detail": (
            "The co-PI proposed a supplementary analysis, but the shared "
            f"budget refused it: {exc} The decision returns to the original "
            "gate."
        ),
    }


async def _apply_delegated_wait_decision(
    self, state, analysis_state, gate_kind, decision_gate, context, old_row,
):
    """Turn a nonlegacy user delegation into one policy-checked co-PI decision."""
    from backend.services.escalations import record_resolution

    trigger = predecision_trigger(analysis_state, gate_kind)
    decision = None
    refused_supplementary = ""
    if trigger is None and not context.get("supplementary_budget_blocked"):
        await wait_until_resumed(self, analysis_state)
        decision = await call_gate_model(
            self, analysis_state, gate_kind,
            decision_gate_context(analysis_state, gate_kind),
        )
    if context.get("supplementary_budget_blocked"):
        trigger = {
            "code": "supplementary_budget_blocked",
            "detail": (
                "The wall-clock budget is exhausted. Decide with the "
                "available evidence, or stop and report."
            ),
        }
    await wait_until_resumed(self, analysis_state)
    if context.get("stop_recorded") or context.get("terminal_recorded"):
        return "applied"
    mode = effective_gate_mode(analysis_state, gate_kind)
    if (
        mode == "tiered"
        and trigger is None
        and decision is not None
        and decision.outcome == "decide"
    ):
        try:
            validated = validate_gate_action(
                analysis_state, gate_kind, decision.action, actor="co_pi",
            )
        except GateActionError:
            validated = None
        if (
            validated is not None
            and validated.get("decision_outcome") == "tooling_failure"
        ):
            decision = None
            validated = None
        if validated is not None:
            if gate_kind in ("direction", "integration") and validated["action"] == "select":
                from backend.workflow.planning_parts.shared import (
                    _selected_directions_within_budget,
                )

                selected, deferred = _selected_directions_within_budget(
                    {
                        "selected_directions": validated["selections"],
                        "rejected_directions": validated.get(
                            "rejected_directions", [],
                        ),
                        "decision_outcome": validated.get(
                            "decision_outcome", "selected",
                        ),
                    },
                    analysis_state,
                )
                validated["selections"] = selected
                validated["deferred_directions"] = deferred
                if not selected:
                    validated["decision_outcome"] = "none_selected"
            early = early_stop_trigger(
                analysis_state, gate_kind, validated,
            )
            if not early:
                context.pop("delegation_requested", None)
                decision_id = (
                    None if validated["action"] == "supplementary"
                    else gate_decision_id(
                        analysis_state, gate_kind, "co_pi",
                    )
                )
                outcome, applied = await _apply_co_pi_wait_action(
                    self, state, analysis_state, gate_kind,
                    validated=validated, decision=decision,
                    decision_id=decision_id, escalation=old_row,
                )
                if outcome == "budget_refused":
                    refused_supplementary = _supplementary_refusal_followup(
                        analysis_state, gate_kind, applied, decision,
                    )
                    trigger = _supplementary_refusal_trigger(applied)
                    decision = None
                elif outcome == "supplementary":
                    return "continue"
                else:
                    return "applied"
            else:
                trigger = {
                    "code": "selected_directions_incomplete",
                    "detail": early,
                }
    transaction = StateTransaction(analysis_state)
    context.pop("delegation_requested", None)
    new_row = escalation_for_decision(
        analysis_state, gate_kind,
        decision_gate_context(analysis_state, gate_kind),
        decision, hard_trigger=trigger,
        reason=f"{gate_kind}_delegation",
        budget_refused_supplementary=refused_supplementary,
        supplementary_blocked=bool(
            gate_context(analysis_state, gate_kind).get(
                "supplementary_budget_blocked"
            )
        ),
    )
    new_row = enqueue_escalation(analysis_state, new_row)
    from backend.workflow.gate_protocol import attach_trigger_context

    attach_trigger_context(analysis_state, new_row, trigger)
    if getattr(decision, "independent_review_id", None):
        from backend.services.independent_review import (
            attach_review_escalation,
        )
        attach_review_escalation(
            analysis_state, decision.independent_review_id, new_row.id,
        )
    record_resolution(old_row, "consumed", old_row.result_summary)
    mark_gate_protocol_ready(
        analysis_state, gate_kind, ready=False,
        escalation_id=new_row.id,
        question_revision=new_row.question_revision,
        instance_id=context.get("instance_id"),
    )
    self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
    await republish_gate_question(self, analysis_state, gate_kind, new_row, transaction)
    if decision_gate == GATE_INTEGRATION_SELECTION:
        from backend.workflow.helpers import build_integration_gate_payload

        await self._send_message(
            "integration_gate",
            {
                **build_integration_gate_payload(
                    analysis_state, self.session_id,
                ),
                "escalation": new_row.model_dump(mode="json"),
                "gate_protocol": analysis_state.public_gate_protocol(),
            },
            AgentType.PI,
        )
    return new_row


async def _nonlegacy_wait_gate(
    self,
    state,
    analysis_state,
    decision_gate: str,
    gate_kind: str,
    *,
    context,
    active_resolved: bool,
):
    """Model-policy direction/round/integration gate; legacy path is separate."""
    from backend.services.escalations import open_escalation

    instance_id = context.get("instance_id")
    recovery_requires_user = bool(context.get("recovery_requires_user"))

    # The live timer and the persisted timed-out recovery are serialized with
    # answer acceptance, withdrawal and expiry by the per-session receipt lock
    # (§3.2).  They re-read the gate's current owner inside it, and they never
    # wait for a Resume while holding it.
    from backend.state import get_receipt_lock
    from backend.services.escalations import timer_remaining_seconds
    from backend.services.gate_receipts import (
        answer_scope_matches,
        pending_answer as pending_gate_answer,
    )
    from backend.workflow.gate_protocol import pause_in_progress

    receipt_lock_id = str(
        getattr(self, "session_id", "")
        or getattr(analysis_state, "id", "")
        or ""
    )

    def bind_current_display():
        nonlocal context, instance_id, recovery_requires_user, row
        context = gate_context(analysis_state, gate_kind)
        instance_id = context.get("instance_id")
        if not instance_id:
            from backend.workflow.helpers import WorkflowSupersededError

            raise WorkflowSupersededError("The gate presentation was removed during its timer wait")
        recovery_requires_user = bool(context.get("recovery_requires_user"))
        row = escalation_for_gate(analysis_state, gate_kind, instance_id)

    async def _decide_due_timer(waiting_row, waited_revision) -> str:
        """Apply an expired nonlegacy timer inside the shared receipt lock.

        Everything the wait observed is re-read under the lock against the
        gate's *current* owner: the row itself, its question revision, the
        Pause, a durable user answer that outranks the clock, and the deadline.
        Returns ``"wait"`` while a Pause owns the gate (the caller yields
        outside the lock), ``"terminal"`` when Stop/terminal resolution won,
        ``"resolved"`` when another owner already answered or retired this
        question, ``"retry"`` when this wake may not decide the still-open
        question (republished or re-armed clock), and ``"decided"`` once the
        timer answer and its effects are durable.
        """
        async with get_receipt_lock(receipt_lock_id):
            if gate_context(analysis_state, gate_kind).get("instance_id") != instance_id:
                return "replaced"
            if _boundary_resolved(analysis_state, state) or gate_context(
                analysis_state, gate_kind,
            ).get("terminal_recorded"):
                return "terminal"
            current_row = escalation_for_gate(
                analysis_state, gate_kind, instance_id,
            )
            if (
                current_row is None
                or str(current_row.id) != str(getattr(waiting_row, "id", ""))
                or current_row.status != "open"
            ):
                # The question was answered, retired or replaced while this
                # gate waited: its new owner decides it, not this wake.
                return "resolved"
            if waited_revision is None or int(
                current_row.question_revision or 0
            ) != int(waited_revision):
                # A republished presentation is a different question; this
                # wait was never timed against it.
                return "retry"
            answer = pending_gate_answer(analysis_state, gate_kind)
            if (
                answer is not None
                and answer_scope_matches(
                    answer, analysis_state, gate_kind,
                    gate_context(analysis_state, gate_kind),
                )
                and pending_answer_may_apply(self, analysis_state, answer)
            ):
                # A durable answer outranks the clock; its consumer applies it
                # in the loop after this lock is released.
                return "retry"
            if pause_in_progress(self, analysis_state):
                # A Pause that landed while the clock ran suspends it.  The
                # Resume re-arms the frozen remainder.
                return "wait"
            remaining = timer_remaining_seconds(current_row)
            if remaining is None or remaining > 0:
                return "retry"
            expiry_transaction = StateTransaction(analysis_state)
            recommended = recommended_timer_action(current_row, gate_kind)
            early = early_stop_trigger(
                analysis_state, gate_kind, recommended or {},
            )
            hard = apply_expiry_checks(
                analysis_state, current_row, early_stop_detail=early,
            )
            if hard or recommended is None:
                if recommended is None:
                    current_row.deadline_at = None
                    current_row.paused_remaining_seconds = None
                    current_row.soft_timeout_seconds = None
                current_row.question_revision += 1
                await republish_gate_question(
                    self, analysis_state, gate_kind, current_row,
                    expiry_transaction,
                )
                return "retry"
            try:
                validated = validate_gate_action(
                    analysis_state, gate_kind, recommended, actor="timer",
                )
            except GateActionError:
                current_row.deadline_at = None
                await republish_gate_question(
                    self, analysis_state, gate_kind, current_row,
                    expiry_transaction,
                )
                return "retry"
            transaction = StateTransaction(state)
            try:
                current_row.status = "timed_out"
                current_row.answered_by = "timer"
                current_row.answered_at = utcnow()
                current_row.answer = dict(validated)
                result = apply_gate_action(
                    analysis_state, gate_kind, validated,
                    actor="timer",
                    decision_id=gate_decision_id(
                        analysis_state, gate_kind,
                        "terminal" if gate_kind == "round_acceptance" else "timer",
                    ),
                    effective_context=gate_context(analysis_state, gate_kind),
                    escalation=current_row,
                )
                # This save is the first durable record of the timer answer:
                # the Stage 1 -> Stage 2 transition it owns must be in it.
                _apply_stage1_same_round_continue(
                    analysis_state, state,
                    action=str(validated.get("action") or ""),
                    already_applied=result.already_applied,
                )
                current_row.decision_id = (
                    result.record.id if result.record else None
                )
                mark_gate_protocol_ready(
                    analysis_state, gate_kind, ready=False,
                )
                promoted = promote_next_queued_escalation(analysis_state)
                if promoted is not None:
                    # Same forced save as the timer answer.
                    from ..agent_nodes.text_plan_batch import (
                        prepare_promoted_question,
                    )

                    prepare_promoted_question(
                        analysis_state, promoted, transaction,
                    )
                record_resolution(
                    current_row, "consumed", current_row.result_summary or {},
                )
                _consume_redrive_intent(
                    analysis_state, gate_kind,
                    f"gate_timer:{gate_kind}",
                    kinds={"cold_answer_redrive"},
                )
                self._set_status(analysis_state, TaskStatus.RUNNING)
                await self._send_state_sync(
                    analysis_state, "gate_timer_decided",
                    raise_on_save_error=True,
                )
            except BaseException as exc:
                transaction.rollback(exc)
                raise
            return "decided"

    async def consume_terminal_answers() -> None:
        transaction = StateTransaction(analysis_state)
        changed = False
        for candidate in reversed(analysis_state.escalations):
            if (
                candidate.gate == gate_kind
                and candidate.gate_instance_id == instance_id
                and candidate.status in ("answered", "timed_out")
                and candidate.resolution_phase != "consumed"
            ):
                record_resolution(
                    candidate, "consumed", candidate.result_summary or {},
                )
                changed = True
        consumed_intent = None
        if changed or (
            context.get("terminal_recorded")
            or context.get("presentation_resolved")
        ):
            # §6.5.2 (cold_answer_redrive): the gate applying/consuming the
            # recorded decision is the handoff.  It shares the save below.
            from backend.services.restart_intent import consume_restart_intent

            consumed_intent = consume_restart_intent(
                analysis_state,
                consumed_by=f"gate_decision_consumed:{gate_kind}",
                kinds={"cold_answer_redrive", "cold_gate_consumer"},
            )
        if changed or consumed_intent is not None:
            try:
                await self._send_state_sync(analysis_state, "gate_decision_consumed", raise_on_save_error=True)
            except BaseException as exc:
                transaction.rollback(exc)
                raise

    row = escalation_for_gate(analysis_state, gate_kind, instance_id)
    if row is None:
        # recover an answered-but-unconsumed row from this instance
        for candidate in reversed(analysis_state.escalations):
            if (
                candidate.gate == gate_kind
                and candidate.gate_instance_id == instance_id
                and candidate.status == "answered"
                and candidate.resolution_phase != "consumed"
            ):
                row = candidate
                break
    if active_resolved or (
        context.get("terminal_recorded") and row is None
    ):
        await consume_terminal_answers()
        return _nonlegacy_wait_result(
            analysis_state, state, decision_gate,
        )

    async def _recover_timed_out_row() -> str:
        """Apply one persisted timed-out row under the receipt lock (§3.2).

        The row is located inside the lock and the transaction snapshot is
        taken only after it, so a recovery never acts on a row an answer, a
        Stop or a Pause changed in the meantime.  A row already persisted as
        ``timed_out`` is the recorded timer decision and is recovered even when
        it carries no deadline.  Returns ``"none"``, ``"wait"`` (a Pause owns
        the gate; the caller yields outside the lock), ``"republished"`` (the
        row became a hard question in this commit) or ``"decided"``.
        """
        nonlocal row

        async with get_receipt_lock(receipt_lock_id):
            if gate_context(analysis_state, gate_kind).get("instance_id") != instance_id:
                return "replaced"
            timed_out_row = next(
                (
                    candidate
                    for candidate in reversed(analysis_state.escalations)
                    if (
                        candidate.gate == gate_kind
                        and candidate.gate_instance_id == instance_id
                        and candidate.status == "timed_out"
                        and candidate.resolution_phase != "consumed"
                    )
                ),
                None,
            )
            if timed_out_row is None:
                return "none"
            if pause_in_progress(self, analysis_state):
                return "wait"
            action = timer_action_for_gate(gate_kind, timed_out_row.answer)
            try:
                from backend.services.escalations import validate_recovered_timer_action
                validated = validate_recovered_timer_action(
                    analysis_state, gate_kind, timed_out_row, action,
                )
            except (GateActionError, TypeError):
                recovery_transaction = StateTransaction(analysis_state)
                try:
                    from backend.services.escalations import reopen_invalid_timer_answer
                    reopen_invalid_timer_answer(analysis_state, timed_out_row)
                    row = timed_out_row
                    mark_gate_protocol_ready(
                        analysis_state, gate_kind, ready=False,
                        escalation_id=timed_out_row.id,
                        question_revision=timed_out_row.question_revision,
                        instance_id=instance_id,
                    )
                    self._set_status(
                        analysis_state, TaskStatus.WAITING_INPUT,
                    )
                    await republish_gate_question(
                        self, analysis_state, gate_kind, timed_out_row,
                        recovery_transaction,
                    )
                except BaseException as exc:
                    recovery_transaction.rollback(exc)
                    raise
                return "republished"
            decision_id = gate_decision_id(
                analysis_state, gate_kind,
                "terminal" if gate_kind == "round_acceptance" else "timer",
            )
            transaction = StateTransaction(state)
            try:
                result = apply_gate_action(
                    analysis_state, gate_kind, validated,
                    actor="timer", decision_id=decision_id,
                    effective_context=gate_context(analysis_state, gate_kind),
                    escalation=timed_out_row,
                )
                # This save is the first durable record of the timer answer:
                # the Stage 1 -> Stage 2 transition it owns must be in it.
                _apply_stage1_same_round_continue(
                    analysis_state, state,
                    action=str(validated.get("action") or ""),
                    already_applied=result.already_applied,
                )
                timed_out_row.decision_id = (
                    result.record.id if result.record else None
                )
                mark_gate_protocol_ready(
                    analysis_state, gate_kind, ready=False,
                )
                promoted = promote_next_queued_escalation(analysis_state)
                if promoted is not None:
                    # Same forced save as the timer answer: the successor's
                    # open row, deadline and ready projection are committed
                    # together and are only exposed after it succeeds.
                    from ..agent_nodes.text_plan_batch import (
                        prepare_promoted_question,
                    )

                    prepare_promoted_question(
                        analysis_state, promoted, transaction,
                    )
                record_resolution(
                    timed_out_row, "consumed",
                    timed_out_row.result_summary or {},
                )
                _consume_redrive_intent(
                    analysis_state, gate_kind,
                    f"gate_timer:{gate_kind}",
                    kinds={"cold_answer_redrive"},
                )
                self._set_status(analysis_state, TaskStatus.RUNNING)
                await self._send_state_sync(
                    analysis_state, "gate_timer_decided",
                    raise_on_save_error=True,
                )
            except BaseException as exc:
                transaction.rollback(exc)
                raise
            return "decided"

    while True:
        recovered = await _recover_timed_out_row()
        if recovered == "replaced":
            bind_current_display()
            continue
        if recovered != "wait":
            break
        # The Pause is landing or in force: yield for the durable Resume
        # without holding the receipt lock, then re-read the row.
        await wait_until_resumed(self, analysis_state)
    if recovered == "decided":
        return _nonlegacy_wait_result(
            analysis_state, state, decision_gate,
        )

    # A co-PI supplementary request has an audit/ledger but no user question.
    # Recover it before asking the model for a second decision.
    from backend.workflow.gate_recovery import pending_gate_supplementary
    for request_id, request in pending_gate_supplementary(analysis_state, gate_kind, context):
        await self._run_supplementary_analysis(analysis_state, request_id, request["target"])
        transaction = StateTransaction(analysis_state)
        try:
            for answered in analysis_state.escalations:
                if (answered.gate_instance_id == instance_id and answered.status == "answered"
                        and (answered.result_summary or {}).get("supplementary_request_id") == request_id):
                    record_resolution(answered, "consumed", answered.result_summary or {})
            self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
            await self._send_state_sync(analysis_state, "supplementary_complete", raise_on_save_error=True)
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        row = escalation_for_gate(analysis_state, gate_kind, instance_id)

    while True:
        if _boundary_resolved(analysis_state, state) or gate_context(
            analysis_state, gate_kind,
        ).get("terminal_recorded"):
            await consume_terminal_answers()
            return _nonlegacy_wait_result(
                analysis_state, state, decision_gate,
            )
        captured = None
        mode = effective_gate_mode(analysis_state, gate_kind)
        if row is None:
            gate_ctx = decision_gate_context(analysis_state, gate_kind)
            supplementary_blocked = bool(
                gate_context(analysis_state, gate_kind).get(
                    "supplementary_budget_blocked"
                )
            )
            trigger = (
                None if recovery_requires_user
                else predecision_trigger(analysis_state, gate_kind)
            )
            decision = None
            if (
                trigger is None
                and not recovery_requires_user
                and not supplementary_blocked
            ):
                await wait_until_resumed(self, analysis_state)
                decision = await call_gate_model(
                    self, analysis_state, gate_kind, gate_ctx,
                )
            if supplementary_blocked and trigger is None:
                # A supplementary pass already used up the wall-clock
                # allowance.  No automatic re-decision: the original gate waits
                # for the user with only a current-evidence decision or Stop.
                trigger = {
                    "code": "supplementary_budget_blocked",
                    "detail": (
                        "The wall-clock budget is exhausted. Decide with the "
                        "available evidence, or stop and report."
                    ),
                }
            if recovery_requires_user:
                # The archived round answer cannot be proven: the co-PI must
                # not decide it, and the question never gets a timer or a
                # recommendation.  This is the dedicated user-only instance.
                trigger = {
                    "code": "recovery_requires_user",
                    "detail": (
                        "The archived round-stop recommendation cannot be "
                        "matched to exactly one recorded round decision. "
                        "Choose how the round should proceed."
                    ),
                }
            await wait_until_resumed(self, analysis_state)
            if gate_context(analysis_state, gate_kind).get("instance_id") != instance_id:
                return _nonlegacy_wait_result(analysis_state, state, decision_gate)
            if _boundary_resolved(analysis_state, state) or gate_context(
                analysis_state, gate_kind,
            ).get("terminal_recorded"):
                await consume_terminal_answers()
                return _nonlegacy_wait_result(
                    analysis_state, state, decision_gate,
                )
            # Analyse one potential automatic action.
            auto_action = None
            budget_refusal = None
            refused_supplementary = ""
            if (
                mode == "tiered"
                and trigger is None
                and decision is not None
                and decision.outcome == "decide"
            ):
                try:
                    validated = validate_gate_action(
                        analysis_state, gate_kind, decision.action,
                        actor="co_pi",
                    )
                except GateActionError:
                    validated = None
                if (
                    validated is not None
                    and validated.get("decision_outcome") == "tooling_failure"
                ):
                    decision = None
                    validated = None
                if validated is not None:
                    if gate_kind in ("direction", "integration") and validated["action"] == "select":
                        from backend.workflow.planning_parts.shared import (
                            _selected_directions_within_budget,
                        )

                        selection = {
                            "selected_directions": validated["selections"],
                            "rejected_directions": validated.get(
                                "rejected_directions", [],
                            ),
                            "decision_outcome": validated.get(
                                "decision_outcome", "selected",
                            ),
                        }
                        selected, deferred = _selected_directions_within_budget(
                            selection, analysis_state,
                        )
                        validated["selections"] = selected
                        validated["deferred_directions"] = deferred
                        if not selected:
                            validated["decision_outcome"] = "none_selected"
                    early = early_stop_trigger(
                        analysis_state, gate_kind, validated,
                    )
                    if early:
                        trigger = {
                            "code": "selected_directions_incomplete",
                            "detail": early,
                        }
                        auto_action = None
                    else:
                        auto_action = (validated, decision)
            if auto_action is not None:
                # Capture before apply, after any early resolution check.
                if not _boundary_resolved(analysis_state, state):
                    captured = await capture_decision_snapshot(
                        self, analysis_state, gate=decision_gate,
                        workflow_state=state,
                    )
                    mark_gate_context(
                        analysis_state, gate_kind,
                        instance_id=instance_id,
                        snapshot_id=captured if isinstance(captured, str) else None,
                    )
                if _boundary_resolved(analysis_state, state):
                    await consume_terminal_answers()
                    return _nonlegacy_wait_result(
                        analysis_state, state, decision_gate,
                    )
                await wait_until_resumed(self, analysis_state)
                if _boundary_resolved(analysis_state, state):
                    continue
                validated, decision = auto_action
                # A fresh supplementary has no durable gate decision id before
                # it is applied: the apply step records the decision and puts
                # its real id on the charge. Keep None instead of fabricating
                # an id; a caller that already owns one passes it through and
                # apply_gate_action replays onto the same request/charge.
                decision_id = (
                    None if validated["action"] == "supplementary"
                    else gate_decision_id(
                        analysis_state, gate_kind, "co_pi",
                    )
                )
                outcome, applied = await _apply_co_pi_wait_action(
                    self, state, analysis_state, gate_kind,
                    validated=validated, decision=decision,
                    decision_id=decision_id,
                )
                if outcome == "budget_refused":
                    refused_supplementary = _supplementary_refusal_followup(
                        analysis_state, gate_kind, applied, decision,
                    )
                    # An over-budget automatic supplement is a gate outcome,
                    # not a workflow failure: undo this apply and let the
                    # original gate ask the user, mirroring the user-route 409.
                    budget_refusal = applied
                    trigger = _supplementary_refusal_trigger(applied)
                    decision = None
                elif outcome == "supplementary":
                    row = None
                    continue
                else:
                    return _nonlegacy_wait_result(
                        analysis_state, state, decision_gate,
                    )
            transaction = StateTransaction(analysis_state)
            try:
                row = escalation_for_decision(
                    analysis_state, gate_kind, gate_ctx, decision,
                    hard_trigger=trigger, reason=f"{gate_kind}_policy",
                    budget_refused_supplementary=refused_supplementary,
                    supplementary_blocked=bool(
                        gate_context(analysis_state, gate_kind).get(
                            "supplementary_budget_blocked"
                        )
                    ),
                )
                row = enqueue_escalation(analysis_state, row)
                from backend.workflow.gate_protocol import (
                    attach_trigger_context,
                )
                attach_trigger_context(analysis_state, row, trigger)
                if budget_refusal is not None:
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
                if getattr(decision, "independent_review_id", None):
                    from backend.services.independent_review import (
                        attach_review_escalation,
                    )
                    attach_review_escalation(
                        analysis_state, decision.independent_review_id, row.id,
                    )
                if not _boundary_resolved(analysis_state, state):
                    captured = await capture_decision_snapshot(
                        self, analysis_state, gate=decision_gate,
                        workflow_state=state,
                    )
                    mark_gate_context(
                        analysis_state, gate_kind,
                        instance_id=instance_id,
                        snapshot_id=(
                            captured if isinstance(captured, str) else None
                        ),
                    )
                if _boundary_resolved(analysis_state, state):
                    await consume_terminal_answers()
                    return _nonlegacy_wait_result(
                        analysis_state, state, decision_gate,
                    )
                if analysis_state.status == TaskStatus.PAUSED:
                    await wait_until_resumed(self, analysis_state)
                    if _boundary_resolved(analysis_state, state):
                        await consume_terminal_answers()
                        return _nonlegacy_wait_result(
                            analysis_state, state, decision_gate,
                        )
                self._set_status(
                    analysis_state, TaskStatus.WAITING_INPUT,
                )
                await publish_gate_question(
                    self, analysis_state, gate_kind, row,
                )
            except BaseException as exc:
                transaction.rollback(exc)
                raise
            await self._send_state_sync(
                analysis_state, "gate_protocol_ready", persist=False,
            )
            if decision_gate == GATE_INTEGRATION_SELECTION:
                from backend.workflow.helpers import build_integration_gate_payload

                await self._send_message(
                    "integration_gate",
                    {
                        **build_integration_gate_payload(
                            analysis_state, self.session_id,
                        ),
                        "escalation": row.model_dump(mode="json"),
                        "gate_protocol": analysis_state.public_gate_protocol(),
                    },
                    AgentType.PI,
                )

        if (
            row is not None
            and not gate_context(
                analysis_state, gate_kind,
            ).get("protocol_ready")
        ):
            transaction = StateTransaction(analysis_state)
            try:
                self._set_status(
                    analysis_state, TaskStatus.WAITING_INPUT,
                )
                await publish_gate_question(
                    self, analysis_state, gate_kind, row,
                )
            except BaseException as exc:
                transaction.rollback(exc)
                raise
            await self._send_state_sync(
                analysis_state, "gate_protocol_ready", persist=False,
            )
        from backend.services.run_budget import park as budget_park
        from backend.services.run_budget import resume as budget_resume

        gate_wait_owner = f"{gate_kind}:{instance_id}"
        budget_park(analysis_state, "native_gate", gate_wait_owner)
        if gate_kind == "round_acceptance":
            budget_park(
                analysis_state, "round_wait",
                f"{int(analysis_state.current_round or 0)}:{instance_id}",
            )
        if row is not None:
            budget_park(analysis_state, "escalation", str(row.id))
        # The revision this wait is timed against: a republish retires it.
        waited_revision = (
            int(row.question_revision or 0) if row is not None else None
        )
        outcome = await wait_for_escalation_or_pause(
            self, self._continue_event, analysis_state, row,
        )
        budget_resume(analysis_state, "native_gate", gate_wait_owner)
        if gate_kind == "round_acceptance":
            budget_resume(
                analysis_state, "round_wait",
                f"{int(analysis_state.current_round or 0)}:{instance_id}",
            )
        if row is not None:
            budget_resume(analysis_state, "escalation", str(row.id))
        if outcome == "paused":
            await wait_until_resumed(self, analysis_state)
            rearm_paused_timer(row, analysis_state)
            continue
        if outcome == "timeout":
            # Nothing observed before the wait may be acted on afterwards: the
            # expiry is decided under the receipt lock against the gate's
            # current row (plan §3.2).
            timed = await _decide_due_timer(row, waited_revision)
            if timed == "replaced":
                bind_current_display()
                continue
            if timed == "wait":
                await wait_until_resumed(self, analysis_state)
                continue
            if timed == "terminal":
                await consume_terminal_answers()
                return _nonlegacy_wait_result(
                    analysis_state, state, decision_gate,
                )
            if timed == "decided":
                return _nonlegacy_wait_result(
                    analysis_state, state, decision_gate,
                )
            if timed != "resolved":
                # The same question is still open but this wake may not decide
                # it (republished or re-armed clock): wait on the new clock.
                continue
            # Another owner answered or retired the question while this gate
            # waited; the shared resolution handling below consumes it.
            row = (
                escalation_for_gate(analysis_state, gate_kind, instance_id)
                or row
            )
        # signaled / resolved answer
        _consume_signal_then_clear(self._continue_event)
        target = "round" if gate_kind == "round_acceptance" else "direction"
        if (
            self._supplementary_queue
            and self._supplementary_queue[0][1] == target
        ):
            req_id, _ = self._supplementary_queue.popleft()
            request_map = dict(
                (getattr(analysis_state, "sandbox_state", None) or {}).get(
                    "supplementary_requests_v1"
                ) or {}
            )
            request_status = str(
                (request_map.get(req_id) or {}).get("status") or ""
            )
            if is_terminal_supplementary_status(request_status):
                if row is not None and row.status == "answered":
                    record_resolution(
                        row, "consumed", row.result_summary or {},
                    )
                row = None
                continue
            await self._run_supplementary_analysis(
                analysis_state, req_id, target,
            )
            if row is not None and row.status == "answered":
                record_resolution(
                    row, "consumed", row.result_summary or {},
                )
            row = None
            self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
            await self._send_state_sync(
                analysis_state, "supplementary_complete",
            )
            continue
        row = escalation_for_gate(
            analysis_state, gate_kind, instance_id,
        ) or row
        if (
            row.status == "answered"
            and str((row.answer or {}).get("action")) == "let_pi_decide"
            and context.get("delegation_requested")
        ):
            delegated = await self._apply_delegated_wait_decision(
                state, analysis_state, gate_kind, decision_gate,
                context, row,
            )
            if delegated == "applied":
                return _nonlegacy_wait_result(
                    analysis_state, state, decision_gate,
                )
            if delegated == "continue":
                row = None
                continue
            row = delegated
            continue
        if row.status != "open":
            if row.status == "answered":
                summary = row.result_summary or {}
                if summary.get("supplementary_request_id"):
                    req_id = summary["supplementary_request_id"]
                    await self._run_supplementary_analysis(
                        analysis_state, req_id, target,
                    )
                    record_resolution(row, "consumed", summary)
                    row = None
                    self._set_status(
                        analysis_state, TaskStatus.WAITING_INPUT,
                    )
                    await self._send_state_sync(
                        analysis_state, "supplementary_complete",
                    )
                    continue
            # The row was answered elsewhere; this is the first save in the
            # graph that can own the Stage 1 -> Stage 2 transition, so it must
            # be included before the state sync is published.
            transaction = StateTransaction(state)
            try:
                if row.status == "answered":
                    record_resolution(row, "consumed", row.result_summary)
                    _consume_redrive_intent(
                        analysis_state, gate_kind,
                        f"gate_decision_consumed:{gate_kind}",
                        kinds={"cold_answer_redrive"},
                    )
                _apply_stage1_same_round_continue(
                    analysis_state, state,
                    action=str((row.answer or {}).get("action") or ""),
                )
                self._set_status(analysis_state, TaskStatus.RUNNING)
                await self._send_state_sync(analysis_state, "gate_decision_consumed", raise_on_save_error=True)
            except BaseException as exc:
                transaction.rollback(exc)
                raise
            return _nonlegacy_wait_result(
                analysis_state, state, decision_gate,
            )
        continue


def _consume_redrive_intent(
    analysis_state, gate_kind: str, consumer: str,
    kinds=("cold_answer_redrive", "cold_gate_consumer"),
) -> None:
    """Consume the cold gate owner in the decision's own commit (§6.5.2)."""
    from backend.services.restart_intent import consume_restart_intent

    consume_restart_intent(
        analysis_state,
        consumed_by=consumer,
        kinds=set(kinds),
    )


def _nonlegacy_wait_result(analysis_state, state, decision_gate):
    """Shared post-wait result for nonlegacy direction/round/integration."""
    from backend.constants import GATE_INTEGRATION_SELECTION

    if analysis_state.status == TaskStatus.STOPPED:
        return {**state, "analysis_state": analysis_state, "should_continue": False}
    if decision_gate == GATE_INTEGRATION_SELECTION:
        if analysis_state.consume_final_report_request():
            analysis_state.status = TaskStatus.RUNNING
            return {
                **state,
                "analysis_state": analysis_state,
                "should_continue": False,
                "semantic_gate": None,
            }
        if analysis_state.user_chosen_direction == PI_DECIDE_SIGNAL:
            analysis_state.analysis_phase = AnalysisPhase.INNOVATION
        analysis_state.status = TaskStatus.RUNNING
        return {
            **state,
            "analysis_state": analysis_state,
            "should_continue": True,
            "semantic_gate": None,
        }
    analysis_state.status = TaskStatus.RUNNING
    has_real_text = (
        analysis_state.pending_human_input
        and analysis_state.pending_human_input.strip()
        not in ("", "[CONTINUE]", "[PI_DECIDE]")
    )
    has_uploaded_files = bool(analysis_state.pending_uploaded_files)
    max_rounds = (
        analysis_state.max_rounds
        if analysis_state.max_rounds > 0 else 2
    )
    if (
        (has_real_text or has_uploaded_files)
        and analysis_state.current_round >= max_rounds
    ):
        analysis_state.max_rounds = analysis_state.current_round + 1
    return {**state, "analysis_state": analysis_state}


async def _commit_stage1_same_round_continue(self, state) -> None:
    """Persist the Stage 1 -> Stage 2 same-round answer before routing."""
    analysis_state = state["analysis_state"]
    loop = analysis_state.round_loop
    stop = loop.round_stop_recommendation
    if stop is None or stop.resume_stage != "stage2":
        return
    if state.get("human_stop_requested") or state.get("should_continue") is False:
        return
    if stop.consumed:
        # A structured HTTP answer can commit the transition while the graph
        # is waiting. Derive its in-memory channels just as cold recovery does.
        from backend.workflow.initialize import _pending_same_round_stage2, _stage2_repair_updates

        if not state.get("resume_stage2_same_round") and _pending_same_round_stage2(analysis_state):
            state.update(_stage2_repair_updates(state, analysis_state, stop))
        return
    transaction = StateTransaction(state)
    try:
        # The live answer owners already committed this transition in their
        # first save; this remains the owner for entries that arrive with the
        # decision recorded but no transition (e.g. a route-answered gate).
        if not _apply_stage1_same_round_continue(analysis_state, state):
            transaction.rollback()
            return
        await self._send_state_sync(
            analysis_state, "stage1_stage2_continue", raise_on_save_error=True,
        )
    except BaseException as exc:
        transaction.rollback(exc)
        raise


async def _consume_pending_round_answer(
    workflow, state, analysis_state, *, context, decision_gate, _locked=False,
) -> bool:
    """Apply one durable ``/human-input`` receipt in the gate's own save.

    The receipt carries the text, file references, queue intent and a
    preallocated decision id.  Applying it writes every effect, the audited
    user decision, the applied receipt and RUNNING together; a failed save
    rolls all of them back so the original pending answer stays retryable.

    Everything runs under the per-session receipt lock, shared with receipt
    acceptance, withdrawal and expiry.  That is what stops this consumer from
    reading a pending answer that the HTTP route has not committed to disk
    yet; the checks are repeated under the lock against the current owner.
    """
    from backend.models.schemas import TaskStatus
    from backend.services.gate_receipts import (
        answer_scope_matches,
        mark_answer_applied,
        pending_answer,
    )

    if decision_gate != GATE_ROUND_WAIT:
        return False
    if not _locked:
        from backend.state import get_receipt_lock

        lock_id = str(
            getattr(workflow, "session_id", "")
            or getattr(analysis_state, "id", "")
            or ""
        )
        async with get_receipt_lock(lock_id):
            return await _consume_pending_round_answer(
                workflow, state, analysis_state,
                context=context, decision_gate=decision_gate, _locked=True,
            )

    # Recheck the canonical owner and the current presentation now that the
    # receipt lock is held: the caller may hold a LangGraph copy or a context
    # retired by a withdrawal while it waited.
    from backend.state import sessions

    owner = sessions.get(str(getattr(analysis_state, "id", "") or ""))
    if owner is not None and owner is not analysis_state:
        return False
    current_context = gate_context(analysis_state, "round_acceptance")
    if not current_context:
        return False
    if (
        str(current_context.get("instance_id") or "")
        != str(context.get("instance_id") or "")
        or current_context.get("presentation_revision")
        != context.get("presentation_revision")
    ):
        return False
    context = current_context
    if context.get("terminal_recorded") or context.get("presentation_resolved"):
        return False
    answer = pending_answer(analysis_state, "round_acceptance")
    if not answer_scope_matches(
        answer, analysis_state, "round_acceptance", context,
    ):
        return False
    if not pending_answer_may_apply(workflow, analysis_state, answer):
        return False

    transaction = StateTransaction(state)
    try:
        text = str(answer.get("text") or "")
        files = [
            dict(item) for item in (answer.get("files") or [])
            if isinstance(item, dict)
        ]
        analysis_state.pending_human_input = text
        analysis_state.pending_uploaded_files = files
        analysis_state.human_input_requested = False
        if answer.get("clear_queue") and analysis_state.directions_queue:
            analysis_state.directions_queue = []
            analysis_state.max_rounds = analysis_state.current_round + 1
        action = {
            "action": "continue",
            "has_input": bool(text.strip() or files),
        }
        result = apply_gate_action(
            analysis_state,
            "round_acceptance",
            action,
            actor="user",
            decision_id=str(answer.get("decision_id") or "") or None,
            effective_context=context,
        )
        _apply_stage1_same_round_continue(
            analysis_state, state, already_applied=result.already_applied,
        )
        mark_answer_applied(
            analysis_state,
            "round_acceptance",
            answer,
            decision_id=(
                result.record.id if result.record
                else answer.get("decision_id")
            ),
        )
        # §6.5.2 (cold_gate_consumer): the gate applying the exact receipt is
        # the handoff, in this same save.  A suspended intent allows nobody to
        # reach here (pending_answer_may_apply refused it above).
        from backend.services.restart_intent import consume_restart_intent

        consume_restart_intent(
            analysis_state,
            consumed_by=(
                "gate_receipt:round_acceptance:"
                + str(answer.get("client_request_id")
                      or answer.get("decision_id") or "")
            ),
            kinds={"cold_gate_consumer"},
        )
        # The accepted decision retires this display; a later runtime recovery
        # can also use WAITING_INPUT and must not inherit its confirmation.
        context.pop("hard_wait", None)
        context.pop("hard_wait_reason", None)
        context.pop("requires_explicit_user", None)
        workflow._set_status(analysis_state, TaskStatus.RUNNING)
        await workflow._send_state_sync(
            analysis_state, "answer_applied", raise_on_save_error=True,
        )
    except BaseException as exc:
        if not durable_state_commit_confirmed(exc):
            transaction.rollback(exc)
        elif getattr(workflow, "_continue_event", None) is not None:
            workflow._continue_event.clear()
        raise
    if getattr(workflow, "_continue_event", None) is not None:
        workflow._continue_event.clear()
    return True


#: Actions returned by :func:`_decide_round_wake`.  The caller performs them
#: after the receipt lock is released: waiting, running a supplementary
#: analysis, or leaving the wait with the recorded outcome.
ROUND_WAKE_RECORDED = "recorded"
ROUND_WAKE_WAIT = "wait"
ROUND_WAKE_REWAIT = "re-wait"
ROUND_WAKE_APPLIED = "applied"
ROUND_WAKE_DECIDED = "decided"
ROUND_WAKE_SUPPLEMENTARY = "supplementary"
#: The retired supplemental request is already terminal: only its successor
#: publication (and, for the direction gate, its report) is left (§7.2.3).
ROUND_WAKE_FINISH = "finish_supplementary"


def _round_wait_identity(analysis_state) -> tuple:
    """The presentation identity a round wait is timed against (plan §4.3)."""
    context = gate_context(analysis_state, "round_acceptance")
    return (
        str(context.get("instance_id") or ""),
        context.get("presentation_revision"),
    )


def _supplementary_wake_target(workflow, decision_gate) -> Optional[str]:
    """The supplementary request this signal is allowed to start, if any.

    Step 3/6 of plan §4.3 keeps the existing supplementary queue handling at
    T1; the arbitration only reports that the queue head belongs to this gate.
    """
    queue = getattr(workflow, "_supplementary_queue", None)
    if not queue:
        return None
    target = "round" if decision_gate == GATE_ROUND_WAIT else "direction"
    try:
        request_id, queued_target = queue[0]
    except (IndexError, TypeError, ValueError):
        return None
    return str(request_id) if queued_target == target else None


def _promote_supplementary_queue_head(workflow, request_id: str, target: str) -> None:
    """Make the authorized request the head the existing execution block pops.

    A missing queue entry is re-enqueued from its durable record; no charge,
    request or budget record is created here (§7.2.5).
    """
    queue = getattr(workflow, "_supplementary_queue", None)
    if queue is None:
        return
    target_name = "round" if str(target or "") in {"round", "round_acceptance"} else "direction"
    items = [(str(key), value) for key, value in list(queue)]
    queue.clear()
    queue.append((str(request_id), target_name))
    for key, value in items:
        if key != str(request_id):
            queue.append((key, value))


def _drop_supplementary_queue_head(workflow, request_id: str) -> None:
    queue = getattr(workflow, "_supplementary_queue", None)
    if queue is None or not request_id:
        return
    items = [(str(key), value) for key, value in list(queue)]
    queue.clear()
    for key, value in items:
        if key != str(request_id):
            queue.append((key, value))


async def _arbitrate_round_supplement(workflow, analysis_state, context) -> Optional[str]:
    """Step 3/6 of §4.3: execute, finish or refuse the one supplementary owner.

    The gate acts only on the request the shared authority accepts: the one its
    display retired, a cold intent's request, or the exact round-2 match.  An
    unapproved queue item is never executed.
    """
    from backend.services.supplementary_authority import (
        bind_legacy_retirement, mark_executing_owner, presentation_retired,
        executing_owner, owner_marker,
        request_is_terminal, retirement_of, successor_published,
        supplementary_execution_authority, supplementary_request,
    )

    queued = _supplementary_wake_target(workflow, GATE_ROUND_WAIT)
    retirement = retirement_of(context)
    retired = (
        str(retirement.get("request_id") or "")
        if presentation_retired(context) and retirement is not None else ""
    )
    candidate = retired or str(queued or "")
    if not candidate:
        return None
    transaction = StateTransaction(analysis_state)
    if not retired and queued:
        # An old pre-retirement legacy request is bound to this display once,
        # in this save, by the same evidence the queue rebuild uses.
        bound = bind_legacy_retirement(
            analysis_state, "round_acceptance", context=context,
            request_id=queued,
        )
        if bound is not None:
            candidate = str(bound.get("request_id") or queued)
    verdict = supplementary_execution_authority(
        analysis_state, "round_acceptance", context, candidate,
    )
    if verdict.accepted and verdict.terminal:
        if successor_published(context, candidate):
            return ROUND_WAKE_REWAIT
        workflow._round_wake_supplement = candidate
        return ROUND_WAKE_FINISH
    if not verdict.accepted:
        # §4.3.6: not executed, diagnostic recorded, handed to recovery.
        _drop_supplementary_queue_head(workflow, str(queued or candidate))
        import logging as _logging

        _logging.getLogger(__name__).warning(
            "[%s] Supplementary request %s is not authorized at the round gate "
            "(%s); it was not executed",
            getattr(workflow, "session_id", ""), candidate, verdict.reason,
        )
        return ROUND_WAKE_REWAIT
    request = supplementary_request(analysis_state, candidate) or {}
    if request_is_terminal(request):
        return ROUND_WAKE_REWAIT
    marker = owner_marker("round_acceptance", context)
    already_claimed = executing_owner(request) == marker
    if already_claimed and getattr(workflow, "_round_wake_supplement", None) == candidate:
        return ROUND_WAKE_REWAIT
    if not already_claimed and not mark_executing_owner(analysis_state, "round_acceptance", context, candidate):
        return ROUND_WAKE_REWAIT
    try:
        # §6.5.2: the claim is *not* the handoff.  A durable
        # ``cold_gate_consumer`` intent that names this request stays the
        # authority until the request's one successor is actually published, so
        # a restart between this save and the finish (the request queued,
        # claimed, then the process died) can still find the consumer the intent
        # names and re-enter the finish instead of being stranded.  The shared
        # finish tail consumes it in the save that publishes the successor.
        await workflow._send_state_sync(analysis_state, "supplementary_authorized", raise_on_save_error=True)
    except BaseException as exc:
        transaction.rollback(exc)
        raise
    _promote_supplementary_queue_head(
        workflow, candidate, str(request.get("target") or "round"),
    )
    workflow._round_wake_supplement = candidate
    return ROUND_WAKE_SUPPLEMENTARY


async def _regenerate_supplement_report(
    workflow, analysis_state, request_id: str, wait_seconds: int,
) -> None:
    """§7.2.3: regenerate the direction report at most once for ``R``.

    A failure is recorded and the previous evidence is kept; it never blocks
    the successor publication, which is the request's actual outcome.
    """
    last_round = (
        analysis_state.round_results[-1]
        if analysis_state.round_results else None
    )
    if not (last_round and analysis_state.exploration_report):
        return
    try:
        from backend.models.schemas import AgentType

        graph_state = getattr(workflow, "_current_graph_state", None) or {
            "analysis_state": analysis_state,
        }
        exploration_report = await workflow._generate_evidence_gated_exploration_report(
            graph_state, analysis_state, last_round,
        )
        analysis_state.exploration_report = exploration_report
        from backend.services.report.stage_reviews import build_stage_review

        html_url = await build_stage_review(
            analysis_state, workflow.pi_agent, "stage2",
            graph_state=workflow._current_graph_state or {"analysis_state": analysis_state},
            round_result=last_round,
        )
        detailed_report_url = (
            f"/api/session/{workflow.session_id}/detailed-report/html"
            if analysis_state.detailed_report_html_path else None
        )
        await workflow._send_message("exploration_report", {
            "report_a": exploration_report.model_dump(mode="json"),
            "round": last_round.round_number,
            "summary": last_round.pi_summary,
            "html_url": html_url,
            "detailed_report_url": detailed_report_url,
        }, AgentType.PI)
    except Exception as exc:  # noqa: BLE001 - the successor still publishes
        from backend.services.report.stage_reviews import (
            record_stage_review_failure,
        )

        record_stage_review_failure(analysis_state, "stage2")
        import logging as _logging

        _logging.getLogger(__name__).error(
            "[%s] Supplementary %s report regeneration failed: %s",
            getattr(workflow, "session_id", ""), request_id, exc,
        )


async def _finish_round_supplement(
    workflow, analysis_state, request_id: str, wait_seconds: int,
    gate_kind: str = "round_acceptance",
) -> bool:
    """Publish the successor of a terminal retired request exactly once."""
    from backend.services.supplementary_authority import (
        finish_supplement_presentation,
    )

    async def regenerate(state, rid):
        await _regenerate_supplement_report(workflow, state, rid, wait_seconds)

    return await finish_supplement_presentation(
        workflow, analysis_state, gate_kind, request_id,
        wait_seconds=int(wait_seconds), regenerate_report=regenerate,
    )


async def _decide_round_wake(
    workflow, state, analysis_state, *, waited, outcome: str,
) -> str:
    """Arbitrate one wake of the legacy round gate (plan §4.3, T1).

    Implements steps 1, 2, 4, 5, 7 and 8 of §4.3; steps 3/6 keep the existing
    supplementary queue handling (the caller runs it after the lock).  The
    decision and the durable step it authorizes (applying the receipt, or the
    timer/zero-wait continue) happen under the per-session receipt lock, the
    same lock receipt acceptance, withdrawal and expiry hold.  Everything the
    caller does afterwards (waiting, running a supplement, routing) happens
    outside the lock.

    ``waited`` is the ``(instance_id, presentation_revision)`` captured before
    the caller blocked, so a presentation republished mid-wait is never
    decided by the retired wait.
    """
    from backend.services.supplementary_authority import presentation_retired
    from backend.services.gate_receipts import (
        ANSWER_APPLIED,
        ANSWER_WITHDRAWN,
        answer_projection,
        answer_scope_matches,
        pending_answer,
    )
    from backend.services.gate_decisions import gate_presentation_remaining
    from backend.state import get_receipt_lock
    from backend.workflow.gate_protocol import (
        pause_in_progress,
        pending_answer_may_apply,
    )

    lock_id = str(
        getattr(workflow, "session_id", "")
        or getattr(analysis_state, "id", "")
        or ""
    )
    async with get_receipt_lock(lock_id):
        context = gate_context(analysis_state, "round_acceptance")
        # 1. Stop / terminal outcome already recorded by its own owner.  A
        #    resolved display was also answered by its own owner (its answer
        #    or its supplement); this wake must not decide it a second time.
        if (
            _boundary_resolved(analysis_state, state)
            or context.get("stop_recorded")
            or context.get("terminal_recorded")
            or context.get("presentation_resolved")
        ):
            return ROUND_WAKE_RECORDED
        # A settled receipt for this exact display (applied or withdrawn) is
        # its owner's answer; the display has one result already.
        projection = answer_projection(analysis_state, "round_acceptance")
        if projection.get("answer_state") in (
            ANSWER_APPLIED, ANSWER_WITHDRAWN,
        ):
            return ROUND_WAKE_RECORDED
        answer = pending_answer(analysis_state, "round_acceptance")
        # 2. Pause: only this consumer's own resume grant, a valid intent
        #    naming this instance, or the exact cold intent that starts the
        #    retired supplementary request authorizes it to continue (§3.5).
        supplement_authorized = False
        if pause_in_progress(workflow, analysis_state):
            from backend.services.restart_intent import (
                AUTH_GRANTED, restart_authorization,
            )
            from backend.services.supplementary_authority import retirement_of

            supplement_authorized = bool(
                presentation_retired(context)
                and retirement_of(context) is not None
                and restart_authorization(
                    analysis_state,
                    gate="round_acceptance",
                    instance_id=context.get("instance_id"),
                ) == AUTH_GRANTED
            )
        if pause_in_progress(workflow, analysis_state) and not (
            supplement_authorized
            or (
                answer_scope_matches(answer, analysis_state, "round_acceptance", context)
                and pending_answer_may_apply(workflow, analysis_state, answer)
            )
        ):
            return ROUND_WAKE_WAIT
        # 4. The presentation this wake was timed against has been retired.
        #    (A zero-wait gate has no clock to retire, so it decides now.)
        if waited is not None:
            current = (
                str(context.get("instance_id") or ""),
                context.get("presentation_revision"),
            )
            if current != waited:
                return ROUND_WAKE_REWAIT
        # 5. A durable receipt bound to this presentation outranks both the
        #    timer and a bare signal.  A receipt owned by a Pause stays pending.
        if answer is not None and answer_scope_matches(
            answer, analysis_state, "round_acceptance", context,
        ):
            if not pending_answer_may_apply(workflow, analysis_state, answer):
                return ROUND_WAKE_WAIT
            if await _consume_pending_round_answer(
                workflow, state, analysis_state,
                context=context, decision_gate=GATE_ROUND_WAIT, _locked=True,
            ):
                return ROUND_WAKE_APPLIED
            return ROUND_WAKE_REWAIT
        # 3/6. Supplementary work is executed, finished or refused by the one
        #      shared authority (§7.2.5); an unapproved queue item is not run.
        if outcome == "signaled" or presentation_retired(context):
            supplement_decision = await _arbitrate_round_supplement(
                workflow, analysis_state, context,
            )
            if supplement_decision is not None:
                return supplement_decision
        # 7. The timer (or zero-wait) decides only the instance it was timed
        #    against, and only once its clock is truly due.
        if outcome in ("timeout", "no_wait"):
            from backend.services.gate_decisions import native_human_reason
            if native_human_reason(analysis_state, "round_acceptance"):
                return ROUND_WAKE_REWAIT
            if outcome == "timeout":
                if context.get("presentation_revision") is None:
                    return ROUND_WAKE_REWAIT
                remaining = gate_presentation_remaining(
                    analysis_state, "round_acceptance",
                )
                if remaining is None or remaining > 0:
                    return ROUND_WAKE_REWAIT
            await _commit_legacy_continue(
                workflow, state, GATE_ROUND_WAIT,
                actor="timer", resolved=False,
            )
            return ROUND_WAKE_DECIDED
        # 8. A signal without a receipt only wakes a published presentation.
        #    Only the identity-less legacy path may record a user continue.
        if context.get("presentation_revision") is not None:
            return ROUND_WAKE_REWAIT
        await _commit_legacy_continue(
            workflow, state, GATE_ROUND_WAIT,
            actor="user", resolved=False,
        )
        return ROUND_WAKE_DECIDED


async def _commit_selection_timeout(workflow, graph_state, gate, observed, *, no_wait):
    """Arbitrate a legacy selection expiry against Pause and native clicks."""
    from backend.services.gate_decisions import gate_presentation_remaining
    from backend.services.supplementary_authority import presentation_retired
    from backend.state import get_receipt_lock
    from backend.workflow.gate_protocol import pause_in_progress

    state = graph_state["analysis_state"]
    async with get_receipt_lock(str(state.id)):
        current = gate_context(state, gate)
        if pause_in_progress(workflow, state):
            return ROUND_WAKE_WAIT
        if (current.get("instance_id"), current.get("presentation_revision")) != observed:
            return ROUND_WAKE_REWAIT
        if (current.get("terminal_recorded") or current.get("presentation_resolved")
                or current.get("stop_recorded") or state.final_report_requested or state.user_chosen_direction):
            return ROUND_WAKE_RECORDED
        if presentation_retired(current):
            return ROUND_WAKE_REWAIT
        from backend.services.gate_decisions import native_human_reason
        if native_human_reason(state, gate):
            return ROUND_WAKE_REWAIT
        if not no_wait:
            remaining = gate_presentation_remaining(state, gate)
            if remaining is None or remaining > 0:
                return ROUND_WAKE_REWAIT
        # The delegated selection is this timer's decision at the gate.  Read
        # the disclosed quality limitations before the delegation mutates the
        # context, so the report names what this exact question disclosed.
        from backend.services.research_mandate import blocking_reasons

        quality_reasons = [
            reason for reason in blocking_reasons(state, {**current, "gate": gate})
            if reason.get("quality")
        ]
        transaction = StateTransaction(state)
        try:
            mark_gate_context(state, gate, delegated_by="timer", presentation_resolved=True)
            state.user_chosen_direction = PI_DECIDE_SIGNAL
            state.pending_human_input = PI_DECIDE_SIGNAL
            workflow._set_status(state, TaskStatus.RUNNING)
            if quality_reasons:
                from backend.services.conclusion_readiness import (
                    record_user_limitation_acceptance,
                )
                from backend.services.lineage_visibility import current_lineage_id

                round_number = int(
                    current.get("round_number")
                    or getattr(state, "current_round", 0) or 0
                )
                lineage_id = str(current_lineage_id(state))
                for reason in quality_reasons:
                    record_user_limitation_acceptance(
                        state,
                        trigger_code=reason["code"],
                        trigger_detail=reason["detail"],
                        round_number=round_number,
                        lineage_id=lineage_id,
                        decision_id="",
                        actor="timer",
                        policy_code="ordinary_timer",
                    )
            await workflow._send_state_sync(state, "auto_continue", raise_on_save_error=True)
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        return ROUND_WAKE_DECIDED


async def _wait_for_user_input(self, state: WorkflowState) -> WorkflowState:
    """Block between rounds, waiting for user input or continue signal from frontend.

    Behavior depends on analysis_state.round_wait_seconds (the user-facing
    "skip time" setting, unified across all HITL gates):
      -1  = manual mode: wait indefinitely for user signal
       0  = no-wait mode: proceed immediately without waiting
      >0  = countdown mode: the frontend and backend use the published deadline

    Auto-skip semantics for the post-exploration direction-selection gate:
    equivalent to "let PI decide" (sets user_chosen_direction = [PI_DECIDE]).
    """
    # A cold gate owner captured before entry replaces this graph copy with the
    # canonical state once, so the durable receipt/round/status is never
    # overwritten by the checkpoint's deserialized copy.
    from backend.services.supplementary_authority import presentation_retired
    from backend.workflow.gate_recovery import bind_cold_gate_state

    restored_state = bind_cold_gate_state(self, state, "wait_for_user_input")
    restored_gate = restored_state.get("semantic_gate") if restored_state is not state else None
    state = restored_state
    analysis_state = state["analysis_state"]

    pending_foundation = getattr(analysis_state, "foundation_evidence_pending", None)
    if (isinstance(pending_foundation, dict) and pending_foundation) or state.get("plan_scope_waiting_for_input"):
        from ...services.plan_scope import foundation_evidence_report

        # This is an unfinished planning round. Its normal end-of-round timer,
        # runtime snapshot and convergence decision do not apply.
        async def set_evidence_status(status, change):
            previous = (analysis_state.status, analysis_state.waiting_input_started_at,
                        analysis_state.state_version, analysis_state.last_sync_timestamp)
            self._set_status(analysis_state, status)
            try:
                await self._send_state_sync(analysis_state, change, raise_on_save_error=True)
            except Exception:
                (analysis_state.status, analysis_state.waiting_input_started_at,
                 analysis_state.state_version, analysis_state.last_sync_timestamp) = previous
                raise

        while not analysis_state.final_report_requested and not state.get("human_stop_requested"):
            report = foundation_evidence_report(analysis_state)
            if report["available"] or report.get("decision_available"):
                await set_evidence_status(TaskStatus.RUNNING, "plan_scope_evidence_available")
                return {**state, "plan_scope_waiting_for_input": True, "should_continue": True}
            # The public continue and human-input routes mark RUNNING when they wake us.
            if analysis_state.status != TaskStatus.WAITING_INPUT:
                await set_evidence_status(TaskStatus.WAITING_INPUT, "plan_scope_evidence_missing")
            await self._continue_event.wait()
            self._continue_event.clear()
        return {**state, "should_continue": False}

    # Spec 6.4's round boundary. The graph runs pi_synthesis -> this gate ->
    # check_convergence, so this is the last point at which a round's work is
    # complete and the next one has not started; an earlier point would skip the
    # user's decision, the integration and the report. Reached on every round,
    # gating or not.
    #
    # Spec 5.1 states the exposure bound in terms of this boundary, so it saves
    # unconditionally. A failure keeps the previous committed generation, is
    # recorded, and does not hold the gate: the user is about to be asked a
    # question and must not be blocked behind a dump.
    await _save_round_boundary_runtime(self, analysis_state)

    # Integration gate: auto-skip / timeout now triggers PI_DECIDE_SIGNAL
    # (instead of final_report_requested), so PI gets a chance to select
    # directions from integration candidates. User explicit finalize (via
    # /finalize-from-integration) still sets final_report_requested and
    # is handled first.
    # Which decision this boundary presents, answered once by the helper the
    # snapshot writer also asks (Part B spec 3.3). The node used to spell the
    # two predicates itself, forty lines apart; a capture that classified the
    # same boundary differently would restore a session onto the wrong dialog.
    recovery_context = gate_context(analysis_state, "round_acceptance")
    recovery_active = bool(
        recovery_context.get("recovery_requires_user")
        and int(recovery_context.get("round_number", -1) or -1)
        == int(analysis_state.current_round or 0)
    )
    decision_gate = (
        restored_gate if restored_gate in {GATE_DIRECTION_SELECTION, GATE_INTEGRATION_SELECTION, GATE_ROUND_WAIT}
        else round_boundary_gate(analysis_state, state)
    )
    if recovery_active:
        # The unprovable archive is always the round-acceptance decision; the
        # recovery presentation takes precedence over the ordinary gate kind.
        decision_gate = GATE_ROUND_WAIT
        active_gate, active_context = "round_acceptance", recovery_context
        active_resolved = bool(
            recovery_context.get("terminal_recorded")
            or recovery_context.get("stop_recorded")
        )
    else:
        active_gate, active_context = _active_boundary_context(
            analysis_state, state,
        )
        active_resolved = _boundary_resolved(analysis_state, state)
    gate_kind = gate_kind_for_wait_gate(decision_gate)
    if gate_kind is None:
        raise ValueError(f"unmapped round-boundary gate: {decision_gate!r}")
    if recovery_active:
        # The recovery instance owns this presentation; never replace it with
        # an ordinary context that would drop the user-only marker.
        context = recovery_context
    elif active_resolved:
        # The published gate was already answered while this node was waiting
        # (often during the round-boundary save). Keep the old routing and
        # capture below, but do not create a second boundary context or audit
        # row for a predicate that changed after the answer.
        context = active_context
    else:
        context = ensure_gate_context(
            analysis_state,
            gate_kind,
            round_number=analysis_state.current_round,
            stage=round_boundary_stage(analysis_state, gate_kind),
        )
        active_gate, active_context = gate_kind, context
    instance_id = context.get("instance_id") if active_gate == gate_kind else None
    if gate_context(analysis_state, gate_kind):
        bind_gate_mandate(analysis_state, gate_kind)
    if effective_gate_mode(analysis_state, gate_kind) != "legacy":
        result = await self._nonlegacy_wait_gate(
            state, analysis_state, decision_gate, gate_kind,
            context=context, active_resolved=active_resolved,
        )
        await _commit_stage1_same_round_continue(self, result)
        return result

    # Part B hook A. Before the gate acts -- before the dialog opens and before
    # an unattended run answers it for the user -- so a restored session lands
    # with the decision still to be made. The round-boundary save above has
    # just committed the generation this captures; the writer commits one
    # itself only if a chat-delegated cell has run since. The returned id is
    # attached only to the instance that existed before the await.
    captured = await capture_decision_snapshot(
        self, analysis_state, gate=decision_gate, workflow_state=state,
    )
    active_resolved = _boundary_resolved(analysis_state, state)
    if instance_id:
        mark_gate_context(
            analysis_state,
            gate_kind,
            instance_id=instance_id,
            snapshot_id=captured if isinstance(captured, str) else None,
        )

    from backend.services.gate_decisions import native_human_reason

    wait_setting = analysis_state.round_wait_seconds
    if wait_setting >= 0 and native_human_reason(analysis_state, gate_kind):
        wait_setting = -1
    is_integration_gate = decision_gate == GATE_INTEGRATION_SELECTION
    if is_integration_gate:
        wait_seconds = wait_setting
        from backend.services.run_budget import park as budget_park, resume as budget_resume
        from backend.workflow.gate_protocol import wait_until_resumed

        wait_owner = f"integration:{int(analysis_state.current_round or 0)}"
        if wait_seconds != 0 and not active_resolved:
            await publish_native_presentation(
                self, analysis_state, "integration", wait_seconds=int(wait_seconds),
                change_type="integration_gate",
            )
        budget_park(analysis_state, "native_gate", wait_owner)
        budget_park(analysis_state, "round_wait", f"{int(analysis_state.current_round or 0)}:{instance_id}")
        while not active_resolved:
            current = gate_context(analysis_state, "integration")
            observed = (current.get("instance_id"), current.get("presentation_revision"))
            if wait_seconds >= 0 and native_human_reason(analysis_state, "integration"):
                wait_seconds = -1
                await publish_native_presentation(self, analysis_state, "integration", wait_seconds=-1)
                continue
            outcome = "no_wait" if wait_seconds == 0 else await wait_for_gate_presentation_or_pause(
                self, self._continue_event, analysis_state, "integration",
            )
            if outcome == "signaled":
                _consume_signal_then_clear(self._continue_event)
                break
            if outcome == "paused":
                await wait_until_resumed(self, analysis_state)
                continue
            decision = await _commit_selection_timeout(self, state, "integration", observed, no_wait=outcome == "no_wait")
            if decision == ROUND_WAKE_WAIT:
                await wait_until_resumed(self, analysis_state)
                continue
            if decision != ROUND_WAKE_REWAIT:
                break
        budget_resume(analysis_state, "native_gate", wait_owner)
        budget_resume(analysis_state, "round_wait", f"{int(analysis_state.current_round or 0)}:{instance_id}")
        active_resolved = _boundary_resolved(analysis_state, state)

        # User explicit finalize (via /finalize-from-integration API) takes priority.
        if analysis_state.consume_final_report_request():
            self._set_status(analysis_state, TaskStatus.RUNNING)
            await self._send_state_sync(analysis_state, "integration_finalize")
            return {
                **state,
                "analysis_state": analysis_state,
                "should_continue": False,
                "semantic_gate": None,
            }

        # Robustness: a generic continue (e.g. /human-input with no direction,
        # or any signal that did not go through /choose-direction) leaves the
        # gate unresolved — phase still INTEGRATION with candidates populated.
        # Routing would then send the graph to initialize_round and start a
        # fresh round with no integration direction selected. Treat such a
        # continue as "let PI decide" (same default as auto-skip / no-wait) so
        # the gate always resolves. An explicit selection clears the candidates
        # (at_integration_gate becomes False) and is left untouched here.
        if analysis_state.user_chosen_direction != PI_DECIDE_SIGNAL and at_integration_gate(analysis_state):
            if not active_resolved:
                mark_gate_context(
                    analysis_state, "integration", delegated_by="user",
                )
            analysis_state.user_chosen_direction = PI_DECIDE_SIGNAL
            analysis_state.pending_human_input = PI_DECIDE_SIGNAL

        # Auto-skip set PI_DECIDE_SIGNAL, or user chose directions via API.
        # If PI_DECIDE_SIGNAL, switch to INNOVATION so pi_planning handles it.
        if analysis_state.user_chosen_direction == PI_DECIDE_SIGNAL:
            analysis_state.analysis_phase = AnalysisPhase.INNOVATION
        self._set_status(analysis_state, TaskStatus.RUNNING)
        await self._send_state_sync(analysis_state, "integration_continue")
        return {
            **state,
            "analysis_state": analysis_state,
            "should_continue": True,
            "semantic_gate": None,
        }

    # Note: _continue_event is cleared in _pi_synthesis before the waiting
    # status is announced, to prevent a race condition with signal_continue().

    # An unprovable archived answer is a dedicated user-only presentation: it
    # waits indefinitely in legacy mode, regardless of round_wait_seconds.
    recovery_requires_user = bool(context.get("recovery_requires_user"))
    wait_seconds = (
        -1 if recovery_requires_user or context.get("supplementary_budget_blocked")
        else wait_setting
    )  # -1=manual, 0=no wait, >0=countdown
    is_direction_gate = decision_gate == GATE_DIRECTION_SELECTION

    # Filter out empty/whitespace-only directions from queue
    if analysis_state.directions_queue:
        analysis_state.directions_queue = [
            d for d in analysis_state.directions_queue if d and d.get("direction", "").strip()
        ]

    # A durable /human-input receipt owns this gate. It wins over a zero-wait
    # timer and over a signal that woke this node, and it is applied before any
    # republish so the answer stays bound to the presentation it answered.
    if gate_kind == "round_acceptance" and not active_resolved:
        from backend.services.gate_receipts import (
            answer_scope_matches,
            pending_answer,
        )

        pending_now = pending_answer(analysis_state, "round_acceptance")
        if (
            answer_scope_matches(
                pending_now, analysis_state, "round_acceptance", context,
            )
            and not pending_answer_may_apply(
                self, analysis_state, pending_now,
            )
        ):
            # A Pause owns the gate.  Yield until a durable Resume (which also
            # records resume_requested_at) or a rollback releases it, instead
            # of letting a zero-wait timer consume the pending answer.
            from backend.workflow.gate_protocol import wait_until_resumed

            await wait_until_resumed(self, analysis_state)

    receipt_applied = False
    if gate_kind == "round_acceptance":
        receipt_applied = await _consume_pending_round_answer(
            self, state, analysis_state,
            context=context, decision_gate=decision_gate,
        )

    if receipt_applied:
        logger.info(
            "[%s] Applied the received human input for round %s",
            self.session_id, analysis_state.current_round,
        )
    else:
        # Publish the identity before the status sync so any answer that
        # arrives while the dialog is painting joins this presentation. If the
        # boundary was already answered during the save above there is no
        # dialog to present, and republishing would move the active gate away
        # from the answered one.  The unified publish persists the identity
        # (and any frozen clock) before announcing the wait.
        status_changed = analysis_state.status != TaskStatus.WAITING_INPUT
        if not active_resolved and wait_seconds != 0 and not presentation_retired(context):
            self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
            await publish_native_presentation(
                self,
                analysis_state,
                gate_kind,
                wait_seconds=int(wait_seconds),
                change_type="waiting_input",
            )
        elif status_changed and wait_seconds != 0 and not presentation_retired(context):
            self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
            await self._send_state_sync(analysis_state, "waiting_input")

        # P0-6: Do NOT clear _continue_event here. It was already cleared in
        # _pi_synthesis before WAITING_INPUT was announced; clearing again
        # would discard signals delivered during LangGraph's checkpoint I/O
        # window between the two nodes, forcing the user to click twice.
        while True:
            # A receipt saved while this node was already waiting (or restored
            # cold) is applied before the timer can consume the presentation.
            if gate_kind == "round_acceptance" and await _consume_pending_round_answer(
                self, state, analysis_state,
                context=gate_context(analysis_state, gate_kind),
                decision_gate=decision_gate,
            ):
                active_resolved = True
                break
            # Record the presentation this wait is about to be timed against;
            # a republish retires it (plan §4.3 step 4).
            if wait_seconds >= 0 and native_human_reason(analysis_state, gate_kind):
                wait_seconds = -1
                await publish_native_presentation(self, analysis_state, gate_kind, wait_seconds=-1)
                continue
            current = gate_context(analysis_state, gate_kind)
            waited = (current.get("instance_id"), current.get("presentation_revision"))
            from backend.services.run_budget import (
                park as budget_park, resume as budget_resume,
            )

            wait_owner = (
                f"{gate_kind}:{int(analysis_state.current_round or 0)}"
                f":{instance_id}"
            )
            budget_park(analysis_state, "native_gate", wait_owner)
            budget_park(
                analysis_state, "round_wait",
                f"{int(analysis_state.current_round or 0)}:{instance_id}",
            )
            current_context = gate_context(analysis_state, gate_kind)
            if presentation_retired(current_context):
                from backend.workflow.gate_protocol import pause_in_progress, wait_until_resumed
                from backend.services.restart_intent import active_restart_intent
                intent = active_restart_intent(analysis_state)
                retired = current_context["retired_for_supplement"]
                if pause_in_progress(self, analysis_state) and not (
                    intent and intent.kind == "cold_gate_consumer"
                    and intent.supplementary_request_id == retired.get("request_id")
                ):
                    await wait_until_resumed(self, analysis_state)
                    continue
                outcome = "signaled"
            elif wait_seconds == 0:
                outcome = "no_wait"
            else:
                outcome = await wait_for_gate_presentation_or_pause(
                    self, self._continue_event, analysis_state, gate_kind,
                )
            budget_resume(analysis_state, "native_gate", wait_owner)
            budget_resume(
                analysis_state, "round_wait",
                f"{int(analysis_state.current_round or 0)}:{instance_id}",
            )
            if outcome == "paused":
                await wait_until_resumed(self, analysis_state)
                continue
            if gate_kind == "round_acceptance":
                # Every wake of the legacy round gate -- timer, signal or the
                # zero-wait path above -- is arbitrated under the receipt lock
                # (plan §4.3).  Waiting, supplements and routing happen after.
                decision = await _decide_round_wake(
                    self, state, analysis_state, waited=waited, outcome=outcome,
                )
                if decision == ROUND_WAKE_WAIT:
                    from backend.workflow.gate_protocol import (
                        wait_until_resumed,
                    )

                    await wait_until_resumed(self, analysis_state)
                    continue
                if decision == ROUND_WAKE_REWAIT:
                    if outcome == "signaled":
                        _consume_signal_then_clear(self._continue_event)
                    # A retired revision has no deadline. A missing or
                    # already-claimed request must yield until its owner, Stop
                    # or Resume signals, rather than continually retrying it.
                    if presentation_retired(gate_context(analysis_state, gate_kind)):
                        await wait_for_gate_presentation_or_pause(
                            self, self._continue_event, analysis_state, gate_kind,
                        )
                    continue
                if decision == ROUND_WAKE_FINISH:
                    # The request is terminal; only its successor (and, for the
                    # direction gate, its report) is left.  Both are exactly
                    # once (§7.2.3).
                    request_id = str(
                        getattr(self, "_round_wake_supplement", "") or ""
                    )
                    self._round_wake_supplement = None
                    if request_id:
                        await _finish_round_supplement(
                            self, analysis_state, request_id,
                            int(wait_seconds), gate_kind,
                        )
                    _consume_signal_then_clear(self._continue_event)
                    active_resolved = _boundary_resolved(analysis_state, state)
                    continue
                if decision != ROUND_WAKE_SUPPLEMENTARY:
                    if decision in (ROUND_WAKE_APPLIED, ROUND_WAKE_RECORDED):
                        active_resolved = True
                    break
                # Steps 3/6: the shared authority already claimed this request
                # for this display and made it the queue head; the execution
                # block below owns the work itself.
                _consume_signal_then_clear(self._continue_event)
                active_resolved = _boundary_resolved(analysis_state, state)
            else:
                # Direction gates keep their existing semantics: their route
                # writes the choice before it signals.
                if outcome in {"timeout", "no_wait"}:
                    decision = await _commit_selection_timeout(
                        self, state, gate_kind, waited, no_wait=outcome == "no_wait",
                    )
                    if decision == ROUND_WAKE_WAIT:
                        await wait_until_resumed(self, analysis_state)
                        continue
                    if decision == ROUND_WAKE_REWAIT:
                        continue
                    break
                _consume_signal_then_clear(self._continue_event)
                active_resolved = _boundary_resolved(analysis_state, state)

            if gate_kind != "round_acceptance":
                # A terminal retired request at a direction/integration gate
                # has only its successor publication (and its report) left.
                # The round gate does the same through ROUND_WAKE_FINISH.
                from backend.services.supplementary_authority import (
                    presentation_retired, request_is_terminal, retirement_of,
                    successor_published, supplementary_request,
                )

                retired_context = gate_context(analysis_state, gate_kind)
                if presentation_retired(retired_context):
                    retired_id = str(
                        (retirement_of(retired_context) or {}).get(
                            "request_id",
                        ) or ""
                    )
                    if (
                        retired_id
                        and request_is_terminal(
                            supplementary_request(analysis_state, retired_id)
                        )
                        and not successor_published(
                            retired_context, retired_id,
                        )
                    ):
                        await _finish_round_supplement(
                            self, analysis_state, retired_id,
                            int(wait_seconds), gate_kind,
                        )
                        continue

            if self._supplementary_queue and self._supplementary_queue[0][1] == "direction":
                req, _target = self._supplementary_queue.popleft()
                _phase = "integration" if analysis_state.analysis_phase == AnalysisPhase.INTEGRATION else "exploration"
                _rec = get_or_open_direction_record(
                    analysis_state, round_number=analysis_state.current_round,
                    phase=_phase,
                    integration_cycle=analysis_state.integration_cycle if _phase == "integration" else None,
                )
                _rec.supplementary_requests.append(req)
                _supp_gate = "direction" if is_direction_gate else "round_acceptance"
                if (
                    active_gate in (
                        "direction", "integration", "round_acceptance",
                    )
                ):
                    _supp_gate = active_gate
                    _supp_context = active_context
                else:
                    _supp_context = gate_context(analysis_state, _supp_gate)
                # The user answered the presentation that was on screen; its
                # identity and expired clock must not decide anything while
                # the supplementary analysis runs.  The retirement record
                # replaces the generic "resolved" marker, so this display is
                # not mistaken for an answered one (§7.2.1).
                _shown_context = gate_context(analysis_state, gate_kind)
                if _shown_context:
                    from backend.services.lineage_visibility import (
                        current_lineage_id,
                    )
                    from backend.services.supplementary_authority import (
                        retire_for_supplement,
                    )

                    retire_for_supplement(
                        _shown_context,
                        request_id=req,
                        gate=gate_kind,
                        instance_id=_shown_context.get("instance_id"),
                        presentation_revision=_shown_context.get(
                            "presentation_revision",
                        ),
                        lineage_id=current_lineage_id(analysis_state),
                    )
                record_gate_decision(
                    analysis_state,
                    gate=_supp_gate,
                    actor="user",
                    action={"action": "supplementary"},
                    round_number=_supp_context.get(
                        "round_number", analysis_state.current_round,
                    ),
                    stage=str(
                        _supp_context.get("stage")
                        or round_boundary_stage(analysis_state, _supp_gate)
                    ),
                    decision_id=_supplementary_decision_id(
                        analysis_state, _supp_gate, req,
                    ),
                )
                self._set_status(analysis_state, TaskStatus.RUNNING)
                await self._send_state_sync(analysis_state, "supplementary_running", raise_on_save_error=True)

                await self._run_supplementary_analysis(analysis_state, req, "direction")

                # §7.2.3: one shared tail owns "reuse=False successor once, and
                # for the direction gate the report once" for every caller —
                # this live path and the cold restart.  Keeping a second,
                # inline copy here let the two disagree about the regeneration
                # marker and about who consumes the cold intent.
                await _finish_round_supplement(
                    self, analysis_state, req, int(wait_seconds), gate_kind,
                )
                continue
            elif self._supplementary_queue and self._supplementary_queue[0][1] == "round":
                req, _target = self._supplementary_queue.popleft()
                _supp_gate = "round_acceptance"
                _supp_context = gate_context(analysis_state, _supp_gate)
                if (
                    active_gate in (
                        "direction", "integration", "round_acceptance",
                    )
                ):
                    _supp_gate = active_gate
                    _supp_context = active_context
                _shown_context = gate_context(analysis_state, gate_kind)
                if _shown_context:
                    from backend.services.lineage_visibility import (
                        current_lineage_id,
                    )
                    from backend.services.supplementary_authority import (
                        retire_for_supplement,
                    )

                    retire_for_supplement(
                        _shown_context,
                        request_id=req,
                        gate=gate_kind,
                        instance_id=_shown_context.get("instance_id"),
                        presentation_revision=_shown_context.get(
                            "presentation_revision",
                        ),
                        lineage_id=current_lineage_id(analysis_state),
                    )
                record_gate_decision(
                    analysis_state,
                    gate=_supp_gate,
                    actor="user",
                    action={"action": "supplementary"},
                    round_number=_supp_context.get(
                        "round_number", analysis_state.current_round,
                    ),
                    stage=str(
                        _supp_context.get("stage")
                        or round_boundary_stage(
                            analysis_state, _supp_gate,
                        )
                    ),
                    decision_id=_supplementary_decision_id(
                        analysis_state, _supp_gate, req,
                    ),
                )
                self._set_status(analysis_state, TaskStatus.RUNNING)
                await self._send_state_sync(analysis_state, "supplementary_running", raise_on_save_error=True)

                await self._run_supplementary_analysis(analysis_state, req, "round")

                # Same shared tail as the direction gate: the successor is
                # published exactly once and a cold intent that named this
                # request is consumed in that same finish (§7.2.3/§6.5.2).
                await _finish_round_supplement(
                    self, analysis_state, req, int(wait_seconds), gate_kind,
                )
                continue
            else:
                from backend.state import get_receipt_lock

                receipt_lock_id = str(
                    getattr(self, "session_id", "")
                    or getattr(analysis_state, "id", "")
                    or ""
                )
                async with get_receipt_lock(receipt_lock_id):
                    # A durable receipt that landed after the signal was
                    # consumed still owns this presentation.
                    if gate_kind == "round_acceptance" and await _consume_pending_round_answer(
                        self, state, analysis_state,
                        context=gate_context(analysis_state, gate_kind),
                        decision_gate=decision_gate, _locked=True,
                    ):
                        active_resolved = True
                        break
                    await _commit_legacy_continue(
                        self, state, decision_gate, actor="user",
                        resolved=active_resolved,
                    )
                logger.info(f"[{self.session_id}] Continue signal received")
                break

    # If user provided real input (text or files) on the last round, extend max_rounds to allow one more
    has_real_text = (
        analysis_state.pending_human_input
        and analysis_state.pending_human_input.strip() not in ('', '[CONTINUE]', '[PI_DECIDE]')
    )
    has_uploaded_files = bool(analysis_state.pending_uploaded_files)
    max_rounds = analysis_state.max_rounds if analysis_state.max_rounds > 0 else self.config.max_rounds
    if (has_real_text or has_uploaded_files) and analysis_state.current_round >= max_rounds:
        # Don't extend if multi-direction mode has completed all directions
        # AND the user didn't provide real new input/files (only synthetic signals).
        # If the user explicitly typed instructions or uploaded files, honor their intent.
        innovation_rounds_done = count_innovation_rounds_done(analysis_state)
        multi_dir_completed = (
            len(analysis_state.user_chosen_directions) > 1
            and innovation_rounds_done >= len(analysis_state.user_chosen_directions)
        )
        if multi_dir_completed and not has_real_text:
            logger.info(f"[{self.session_id}] Multi-direction completed, not extending max_rounds")
        else:
            analysis_state.max_rounds = analysis_state.current_round + 1
            logger.info(f"[{self.session_id}] User input on last round (text={has_real_text}, files={has_uploaded_files}), extending max_rounds to {analysis_state.max_rounds}")

    result = {**state, "analysis_state": analysis_state}
    await _commit_stage1_same_round_continue(self, result)
    return result
