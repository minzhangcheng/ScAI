"""Domain callbacks invoked by sub-agents (literature search, PI consult, figure review)."""
import logging
from typing import Any, Dict, List, Optional

from ..constants import NO_OUTPUT_TOKEN_CAP, StateSyncChangeType, WaitInputReason
from ..models.schemas import AgentType, AnalysisState, ClusterAnnotation, PublicationFigure, TaskStatus
from ..utils.formatting import truncate_for_llm
from ..agents.pi.figure_text import parse_figure_review_response
from ..services.plan_book import (
    PROMPT_HISTORY_BUDGET_CHARS,
    active_plan_doc,
    get_plan_doc,
    history_prompt_section,
    markdown_has_steps,
    pending_markdown,
    record_change_decision,
    replace_pending,
)
from ..services.plan_runtime import change_revision_count
from ..services.report.artifacts import has_blocking_layout_defects
from .helpers import (
    wait_with_skip_time, reset_unattended_gate_budget,
    WorkflowTerminatedError, WorkflowSupersededError,
)
from ..constants import LlmFailureAction
from ..utils.llm_client import UpstreamExhaustedError

logger = logging.getLogger(__name__)


def _unavailable_figure_review(reason: str) -> Dict[str, Any]:
    """Return a bounded factual result when no visual verdict was obtained."""
    feedback = str(reason or "Figure review unavailable").strip()[:500]
    return {
        "approved": False,
        "quality_score": None,
        "review_unavailable": True,
        "feedback": feedback or "Figure review unavailable",
        "suggestions": [],
        "must_fix": [],
        "requires_reanalysis": False,
    }


def compact_figure_event_payload(
    figure: PublicationFigure,
    *,
    review_status: Optional[str] = None,
    pi_feedback: Optional[str] = None,
) -> Dict[str, Any]:
    """Return the live-event figure record without its potentially huge preview.

    Review events used to send only ``figure_id`` and ``figure_name`` at the top
    level.  The Results gallery consumes a nested figure record, so a newly
    rendered figure remained invisible until a later session reload or the
    integrated-report event.  Keep the nested record compact, but carry the
    approved-plan provenance needed to explain why the figure exists.
    """
    raw_status = review_status
    if raw_status is None:
        status = getattr(figure, "review_status", None)
        raw_status = str(getattr(status, "value", status) or "pending")
    return {
        "id": figure.id,
        "name": figure.name,
        "description": figure.description,
        "figure_type": figure.figure_type,
        "png_path": figure.png_path,
        "pdf_path": figure.pdf_path,
        "review_status": raw_status,
        "review_unavailable": bool(
            getattr(figure, "review_unavailable", False)
        ),
        "pi_degraded_acceptance": bool(
            getattr(figure, "pi_degraded_acceptance", False)
        ),
        "pi_degraded_acceptance_reason": getattr(
            figure, "pi_degraded_acceptance_reason", None
        ),
        "pi_feedback": (
            pi_feedback if pi_feedback is not None
            else getattr(figure, "pi_feedback", None)
        ),
        "revision_count": figure.revision_count,
        "plan_step_id": getattr(figure, "plan_step_id", None),
        "plan_id": getattr(figure, "plan_id", None),
        "plan_requirement_key": getattr(figure, "plan_requirement_key", None),
        "submitted_plan_step_id": getattr(
            figure, "submitted_plan_step_id", None
        ),
        "supervisor_binding_decision": getattr(
            figure, "supervisor_binding_decision", None
        ),
        "source_execution_id": getattr(figure, "source_execution_id", None),
        "purpose": getattr(figure, "purpose", "result") or "result",
        "round": getattr(figure, "round_number", 0) or None,
        "diagnostic": bool(getattr(figure, "diagnostic", False)),
        "layout_blocking": has_blocking_layout_defects(figure),
        "created_at": figure.created_at.isoformat(),
    }


from ..agents.vision_replay import replay_safe_vision_call


class CallbacksMixin:
    """Mixin providing callback methods invoked by sub-agents.

    Composed into SingleCellAnalysisWorkflow. Relies on self.session_id,
    self.pi_agent, self.literature_agent, self.bioinformatics_agent,
    self.supervisor_agent, self._current_analysis_state, self._current_graph_state,
    self._vision_settings, self._settings_provider, and messaging methods.
    """

    async def _literature_callback(self, topic: str) -> str:
        """Callback for bioinformatics agent to request literature support"""
        if self._current_analysis_state is None:
            raise RuntimeError(
                "_current_analysis_state must be set before _literature_callback; "
                "this fallback was previously a silent ValidationError because user_id is required."
            )
        state = self._current_analysis_state
        self.literature_agent.refresh_runtime_config_if_needed()
        result = await self.literature_agent.process(
            state,
            topic,
            use_deep_research=True,
            pi_plan_fn=self.pi_agent.plan_literature_search,
            pi_review_fn=self.pi_agent.review_literature_search,
            research_context=(
                f"Project question: {state.initial_instruction}\n"
                f"Current round: {state.current_round}"
            ),
        )
        report = str(result.get("report") or "")
        note = str(result.get("note") or result.get("source_provenance") or "")
        return f"{report}\n\nSource note: {note}".strip() if note else report

    async def _runtime_persistence_commit_callback(
        self, event: Dict[str, Any]
    ) -> None:
        """Publish a committed NotebookState generation into session state."""
        if str(event.get("session_id") or "") != self.session_id:
            logger.error(
                "[%s] Ignored runtime projection for foreign session %s",
                self.session_id,
                event.get("session_id"),
            )
            return
        # This projection carries runtime-persistence facts only, so it has to
        # land on whichever AnalysisState the session store currently treats as
        # authoritative. ``_current_analysis_state`` is a graph-side object --
        # ``_restore_entry`` deep-copies the state on entry, and a resume runs
        # on a checkpoint-hydrated copy while the pointer keeps the pre-resume
        # object -- and this callback fires from ``close()``, after the terminal
        # status has already been persisted. Publishing that pointer wrote the
        # pre-terminal status back over COMPLETED/FAILED, leaving a finished
        # analysis stuck in ``generating_report`` with its report unoffered.
        from ..state import sessions as live_sessions

        analysis_state = live_sessions.get(self.session_id)
        if analysis_state is None:
            analysis_state = getattr(self, "_current_analysis_state", None)
        if analysis_state is None:
            analysis_state = getattr(self, "_state", None)
        if analysis_state is None:
            # The sidecar remains authoritative. A later session load projects
            # it even when no live workflow state is available during shutdown.
            return

        persistence = dict(event.get("runtime_persistence") or {})
        event_generation = int(event.get("lifecycle_generation") or 0)
        state_generation = int(
            getattr(analysis_state, "lifecycle_generation", 0) or 0
        )
        if (
            event_generation
            and state_generation
            and event_generation != state_generation
        ):
            mismatch = dict(
                getattr(analysis_state, "runtime_persistence", None) or {}
            )
            mismatch.update({
                "status": "failed",
                "requires_recompute": True,
                "recommended_action": "restore_matching_lifecycle",
                "error_summary": (
                    f"Runtime commit lifecycle generation {event_generation} "
                    f"does not match session generation {state_generation}."
                ),
                "projection_status": "lifecycle_mismatch",
            })
            # A commit whose lifecycle generation does not match the session's
            # belongs to another incarnation, so it is recorded and disclosed
            # rather than installed. It is not a question for a dialog.
            analysis_state.runtime_persistence = mismatch
            await self._send_state_sync(
                analysis_state,
                StateSyncChangeType.RUNTIME_PERSISTENCE_FAILURE.value,
            )
            return

        analysis_state.runtime_persistence = persistence
        sandbox_state = dict(analysis_state.sandbox_state or {})
        sandbox_state.update({
            "runtime_revision": int(event.get("current_revision") or 0),
            "saved_runtime_revision": int(event.get("saved_revision") or 0),
            "runtime_persistence": persistence,
        })
        analysis_state.sandbox_state = sandbox_state
        await self._send_state_sync(
            analysis_state,
            StateSyncChangeType.RUNTIME_PERSISTENCE_COMMITTED.value,
        )

    async def _pi_callback(self, question: str, context: str) -> str:
        """Callback for bioinformatics agent to consult PI for biological decisions"""
        await self._send_message("status", "Bioinformatics consulting PI...", AgentType.BIOINFORMATICS)
        await self._send_message("pi_question", f"Question: {question}\nContext: {context}", AgentType.BIOINFORMATICS)

        # Build plan context from the living plan document when one is active
        plan_context = ""
        plan_progress = ""
        analysis_state = getattr(self, '_current_analysis_state', None)
        plan_doc = active_plan_doc(analysis_state) if analysis_state is not None else None
        if plan_doc is not None:
            plan_context = f"""

## Current Analysis Plan (for reference)
{truncate_for_llm(plan_doc.markdown, max_chars=16_000)}
"""
        # Earlier plans give the PI history; the active plan is already above.
        plan_history = ""
        if analysis_state is not None:
            plan_history = history_prompt_section(
                analysis_state,
                budget_chars=PROMPT_HISTORY_BUDGET_CHARS,
                exclude_key=plan_doc.key if plan_doc is not None else None,
                heading="## Earlier analysis plans",
            )
        # Build stage context so PI knows the agent's current constraints
        stage_context = ""
        graph_state = self._current_graph_state
        if graph_state:
            ps = graph_state.get("planning_stage", "full")
            if ps == "stage1":
                stage_context = (
                    "\n\nCURRENT STAGE: Stage 1 (QC + Clustering + Cell Type Annotation ONLY). "
                    "The bioinformatics agent should ONLY perform basic QC, clustering, and annotation. "
                    "Downstream analyses (DEG, GO/KEGG, cell communication, trajectory) are reserved "
                    "for Stage 2 and should NOT be performed now. "
                    "If the agent asks about downstream analysis, advise them to complete Stage 1 first "
                    "by calling report_findings."
                )
            elif ps == "stage2":
                stage_context = (
                    "\n\nCURRENT STAGE: Stage 2 (Downstream Analysis). "
                    "Stage 1 (QC + clustering + annotation) has been completed. "
                    "The agent is now executing the approved Stage 2 analysis plan."
                )

        # Keep reusable instructions and plan text ahead of per-call state.
        cache_prefix = f"""The bioinformatics analyst is asking for your guidance on a biological decision:

Please provide clear guidance on:
1. Your recommended decision/direction
2. The reasoning behind your recommendation
3. Any specific parameters, genes, or pathways to focus on
4. Potential pitfalls to avoid

Be specific and actionable in your response.

IMPORTANT: Respond in English only. Do not use any other language.
{stage_context}
{plan_context}{plan_history}
"""
        prompt = f"""{cache_prefix}{plan_progress}

CONTEXT FROM ANALYSIS:
{context}

QUESTION: {question}"""

        async def call_with_intervention(call, skipped):
            while True:
                try:
                    return await call()
                except UpstreamExhaustedError as error:
                    if analysis_state is None:
                        raise
                    action = await self._wait_for_llm_intervention(
                        error, "bioinformatics_analysis", analysis_state,
                    )
                    if action == LlmFailureAction.RETRY:
                        continue
                    if action == LlmFailureAction.TERMINATE:
                        raise WorkflowTerminatedError(
                            "User terminated PI consultation"
                        ) from error
                    return skipped

        reset_unattended_gate_budget(self, "bioinformatics_analysis")
        try:
            response = await call_with_intervention(
                lambda: self.pi_agent.chat_without_history(
                    prompt, temperature=self._settings_provider.get_temperature('pi'),
                    cache_prefix=cache_prefix,
                ),
                "PI consultation was skipped after an upstream failure. No PI judgment "
                "was obtained; the question remains unresolved. This is not approval "
                "to change the plan or proceed with a proposed decision.",
            )
            await self._send_message("pi_response", response, AgentType.PI)

            if analysis_state is not None:
                from ..models.schemas import PIDecisionRecord

                plan = getattr(analysis_state, "current_plan", None)
                graph_state = self._current_graph_state or {}
                analysis_state.pi_decision_records.append(PIDecisionRecord(
                    question=str(question or "")[:2000],
                    context=str(context or "")[:4000],
                    response=str(response or "")[:8000],
                    plan_id=str(getattr(plan, "id", "") or "") or None,
                    round_number=int(getattr(analysis_state, "current_round", 0) or 0),
                    planning_stage=str(graph_state.get("planning_stage") or "full"),
                ))
                analysis_state.pi_decision_records = analysis_state.pi_decision_records[-40:]

            return response
        except (UpstreamExhaustedError, WorkflowTerminatedError, WorkflowSupersededError):
            raise
        except Exception as e:
            error_msg = f"PI consultation failed: {str(e)}"
            await self._send_message("error", error_msg, AgentType.PI)
            return (
                "PI consultation failed technically. No PI judgment was obtained; "
                "the question remains unresolved. This is not approval to change "
                "the plan or proceed with a proposed decision."
            )

    async def _plan_change_callback(self, reason: str, proposal: str) -> Dict[str, str]:
        """Ask the PI to decide one proposed change to the pending plan steps.

        Returns ``{"decision", "message", "pending"}`` where ``decision`` is
        ``accept``, ``edit``, ``reject`` or ``escalate``. Accepted and edited
        proposals are written to the plan book here; escalated ones are held in
        the document for the user review gate.
        """
        analysis_state = getattr(self, "_current_analysis_state", None)
        doc = active_plan_doc(analysis_state) if analysis_state is not None else None
        if doc is None:
            return {
                "decision": "reject",
                "message": "No approved plan is active; continue with the current plan.",
                "pending": "",
            }
        reason = str(reason or "")
        proposal = str(proposal or "")
        if proposal.strip() and not markdown_has_steps(proposal):
            # Never ask the PI about, or write, a proposal with no steps: the
            # plan book would reject it after the model call.
            return {
                "decision": "reject",
                "message": (
                    "The proposal contains no checklist steps. Send the new "
                    "pending steps as a Markdown list (for example '1. Run DE'); "
                    "the current plan is unchanged."
                ),
                "pending": pending_markdown(doc),
            }
        config = getattr(self, "config", None)
        revision_limit = int(getattr(config, "plan_max_revisions", 5) or 5)
        allow_change = change_revision_count(doc) < revision_limit

        async def call_with_intervention(call, skipped):
            while True:
                try:
                    return await call()
                except UpstreamExhaustedError as error:
                    if analysis_state is None:
                        raise
                    action = await self._wait_for_llm_intervention(
                        error, "bioinformatics_analysis", analysis_state,
                    )
                    if action == LlmFailureAction.RETRY:
                        continue
                    if action == LlmFailureAction.TERMINATE:
                        raise WorkflowTerminatedError(
                            "User terminated plan change decision"
                        ) from error
                    return skipped

        skipped: Dict[str, Any] = {
            "decision": "reject",
            "pending_markdown": "",
            "guidance": "PI decision unavailable; continue with the current plan.",
        }
        reset_unattended_gate_budget(self, "bioinformatics_analysis")
        try:
            decision = await call_with_intervention(
                lambda: self.pi_agent.decide_plan_change(
                    analysis_state,
                    plan_markdown=doc.markdown,
                    reason=reason,
                    proposal=proposal,
                    allow_change=allow_change,
                ),
                skipped,
            )
        except (UpstreamExhaustedError, WorkflowTerminatedError, WorkflowSupersededError):
            raise
        except Exception as exc:
            logger.warning(
                "[%s] Plan change decision failed: %s", self.session_id, exc,
            )
            decision = skipped
        decision = decision if isinstance(decision, dict) else skipped
        decision_name = str(decision.get("decision") or "reject")
        guidance = str(decision.get("guidance") or "").strip()
        if decision_name in {"accept", "edit"} and not allow_change:
            # The revision budget is host-owned: a model that ignores the limit
            # still cannot change the plan.
            decision_name = "reject"
            guidance = guidance or (
                "The plan revision limit is already reached; continue with the "
                "current pending steps."
            )

        if decision_name in {"accept", "edit"}:
            pi_pending = str(decision.get("pending_markdown") or "").strip()
            use_pi_pending = bool(pi_pending) and markdown_has_steps(pi_pending)
            # An edit without usable steps falls back to the validated proposal
            # and is recorded as accepted; the proposal itself was checked above.
            new_pending = pi_pending if use_pi_pending else proposal
            recorded = (
                "edited"
                if decision_name == "edit" and use_pi_pending
                else "accepted"
            )
            replace_pending(
                doc,
                new_pending,
                reason=reason,
                proposed_by="bioinformatics",
                decided_by="pi",
                decision=recorded,
            )
            await self._publish_plan_update(analysis_state, doc, "revised")
            message = guidance or (
                "Plan change accepted."
                if decision_name == "accept"
                else "Plan change edited and accepted."
            )
        elif decision_name == "escalate":
            record_change_decision(
                doc,
                reason=reason,
                proposed_by="bioinformatics",
                decided_by="pi",
                decision="escalated",
                proposal=proposal,
            )
            doc.pending_proposal = proposal
            doc.pending_proposal_reason = reason
            await self._publish_plan_update(analysis_state, doc, "change_escalated")
            message = guidance or "The PI escalated this change to the user."
        else:
            record_change_decision(
                doc,
                reason=reason,
                proposed_by="bioinformatics",
                decided_by="pi",
                decision="rejected",
                proposal=proposal,
            )
            await self._publish_plan_update(analysis_state, doc, "change_rejected")
            message = guidance or (
                "The PI rejected this change; continue with the current plan."
            )
        return {
            "decision": decision_name,
            "message": message,
            "pending": pending_markdown(doc),
        }

    async def _plan_published_callback(
        self, change: str, plan_key: str | None = None
    ) -> None:
        """Publish the plan an executor mutation wrote to.

        Side runs (Chat, supplementary analysis) pass their own key so their
        document is published instead of the workflow's active plan.
        """
        analysis_state = getattr(self, "_current_analysis_state", None)
        if analysis_state is None:
            return
        if plan_key:
            doc = get_plan_doc(analysis_state, plan_key)
        else:
            doc = active_plan_doc(analysis_state)
        if doc is None:
            return
        await self._publish_plan_update(analysis_state, doc, str(change or "tick"))

    async def _figure_review_callback(self, figure: PublicationFigure) -> Dict[str, Any]:
        """
        Callback for bioinformatics agent to get PI review of generated figures.
        Routes to different reviewers based on vision capability settings.

        Args:
            figure: PublicationFigure to review

        Returns:
            Dict with review results (approved, feedback, suggestions)
        """
        pi_vision = self._vision_settings.get('pi', True)
        bio_vision = self._vision_settings.get('bioinformatics', True)
        self.ensure_agent_ready("supervisor")
        sup_vision = (
            self._vision_settings.get('supervisor', True)
            if self.supervisor_agent else False
        )

        # This callback supplies a review opinion only.  The producer owns the
        # final state because deterministic layout checks can legitimately
        # overrule an approving reviewer.  Emit a pending event here so the UI
        # can show that review started, then let ``FiguresMixin`` publish the
        # authoritative approved/revision event after all gates have run.
        await self._send_message(
            "figure_review",
            {
                "figure_id": figure.id,
                "figure_name": figure.name,
                "figure_type": figure.figure_type,
                "description": figure.description,
                "revision_count": figure.revision_count,
                "status": "reviewing",
                "figure": compact_figure_event_payload(
                    figure, review_status="pending"
                ),
            },
            AgentType.PI,
        )

        # 4.1: All models in the chain lack vision → no review verdict exists
        if not pi_vision and not bio_vision and not sup_vision:
            logger.info(
                f"[{self.session_id}] No vision-capable figure reviewer: {figure.name}"
            )
            return _unavailable_figure_review(
                "Figure review unavailable: no vision-capable model in pipeline"
            )

        # 4.3.2: PI has no vision
        if not pi_vision:
            if bio_vision:
                # Bioinformatics agent self-reviews its own figure
                logger.info(f"[{self.session_id}] PI lacks vision, bio agent self-reviewing figure: {figure.name}")
                review = await self._bio_self_figure_review(figure)
            elif sup_vision and self.supervisor_agent:
                # 4.3.3: Both PI and bio lack vision → supervisor guides review
                logger.info(f"[{self.session_id}] PI and bio lack vision, supervisor reviewing figure: {figure.name}")
                review = await self._supervisor_figure_review(figure)
            else:
                review = _unavailable_figure_review(
                    "Figure review unavailable: no vision-capable reviewer"
                )

            return review

        # Default: PI reviews with vision (existing flow)
        logger.info(f"[{self.session_id}] PI reviewing figure: {figure.name}")

        if self._current_analysis_state is None:
            raise RuntimeError(
                "_current_analysis_state must be set before figure review callback; "
                "this fallback was previously a silent ValidationError because user_id is required."
            )
        state = self._current_analysis_state

        try:
            review_context = getattr(self, "_figure_review_context", "")
            return await self.pi_agent.review_figure(
                state,
                figure,
                figure.png_base64,
                **({"review_context": review_context} if review_context else {}),
            )
        except Exception as exc:
            logger.warning(
                "[%s] PI figure review failed: %s", self.session_id, exc
            )
            return _unavailable_figure_review(
                f"PI vision review failed: {str(exc)[:400]}"
            )

    async def _vision_figure_review(
        self,
        agent,
        figure: PublicationFigure,
        prompt: str,
        image_b64: str,
        temperature: float = 0.3,
        label: str = "agent",
        **vision_kwargs,
    ) -> Dict[str, Any]:
        """Shared helper: call an agent's vision API to review a figure and parse the result."""
        review_context = getattr(self, "_figure_review_context", "")
        if review_context:
            prompt += f"\n\n{review_context}"
        try:
            agent._set_llm_context()
            # Shared by every agent's figure review; without a replay each
            # of them records an unavailable verdict for a stream that was
            # merely cut short.
            response = await replay_safe_vision_call(
                agent.llm_client,
                agent_name=label,
                model=getattr(agent, "model", ""),
                text_prompt=prompt,
                images=[image_b64],
                temperature=temperature,
                prefer_stream=True,
                **vision_kwargs,
            )
            response_text = response.content if response and response.content else ""
        except Exception as e:
            logger.warning(f"[{self.session_id}] {label} figure review vision failed: {e}")
            return _unavailable_figure_review(
                f"{label} vision review failed: {str(e)[:400]}"
            )

        if hasattr(agent, '_safe_parse_json'):
            data = agent._safe_parse_json(response_text, default={})
        elif hasattr(agent, '_parse_supervisor_response'):
            data = agent._parse_supervisor_response(response_text) if response_text else {}
        else:
            data = {}
        result, parse_error = parse_figure_review_response(
            data, default_quality_score=7
        )
        if result is None:
            return _unavailable_figure_review(
                parse_error or "Figure review response could not be parsed"
            )
        return result

    async def _bio_self_figure_review(self, figure: PublicationFigure) -> Dict[str, Any]:
        """Bioinformatics agent self-reviews its own figure using vision."""
        prompt = f"""## Figure Self-Review for Publication Quality

You generated this figure and now need to review it for publication quality.

**Figure Information:**
- Name: {figure.name}
- Type: {figure.figure_type}
- Description: {figure.description}
- Revision count: {figure.revision_count}

**Review Criteria:**
1. Scientific Accuracy: Does the figure accurately represent the data?
2. Clarity: Are labels clear and readable?
3. Aesthetics: Is the color scheme appropriate and layout clean?
4. Completeness: Are all necessary elements present (legend, axis labels, titles)?
5. Publication Quality: Would this be acceptable in a high-impact journal?

**Respond in JSON format:**
```json
{{
    "approved": true/false,
    "quality_score": 1-10,
    "feedback": "Detailed assessment",
    "suggestions": ["suggestion 1"],
    "must_fix": ["critical issue"],
    "requires_reanalysis": false
}}
```
Be strict but fair. Approve if quality_score >= 7."""

        return await self._vision_figure_review(
            self.bioinformatics_agent, figure, prompt, figure.png_base64,
            temperature=0.3, label="Bio self-review",
        )

    async def _supervisor_figure_review(self, figure: PublicationFigure) -> Dict[str, Any]:
        """Supervisor agent reviews figure using vision.

        The supervisor's explicit verdict is binding even when it is the sole
        reviewer (PI and bio both lack vision). A score never overrides that
        verdict: an explicit rejection stays a rejection, and feedback plus
        suggestions travel to the producer unchanged. Only the producer's loop
        owns revision attempts and the eventual report-eligibility decision.

        Retry exhaustion is NOT decided here.  The producer's own review loop
        (``figures.py``: ``revision_count = 0`` then ``while revision_count <= 3``)
        owns it, and it is the only scope that can: this method is re-entered per
        render, so a counter kept on the orchestrator outlives the loop it would
        bound and merely starves later renders of revisions they never used.
        A low visual score is also not evidence about the upstream analysis, so
        it is never promoted to ``requires_reanalysis`` -- that stamps the figure
        REVISION_REQUESTED, which is not report-eligible, and the figure can then
        never satisfy the plan's visual contract.
        """
        compressed = self.supervisor_agent._compress_base64_figure(figure.png_base64)

        # Determine if supervisor is the sole reviewer (PI and bio both lack vision)
        pi_vision = self._vision_settings.get('pi', True)
        bio_vision = self._vision_settings.get('bioinformatics', True)
        supervisor_is_sole_reviewer = not pi_vision and not bio_vision

        prompt = f"""## Figure Quality Review

Review this figure for publication quality.
- Name: {figure.name}
- Type: {figure.figure_type}
- Description: {figure.description}

Check for: blank/empty plots, missing labels, overlapping text, poor color choices,
missing legends, unreadable fonts. Score 1-10.

Respond in JSON:
```json
{{
    "approved": true/false,
    "quality_score": 1-10,
    "feedback": "assessment",
    "suggestions": ["suggestion"],
    "must_fix": ["critical issue"]
}}
```
Approve if quality_score >= 7."""

        review = await self._vision_figure_review(
            self.supervisor_agent, figure, prompt, compressed,
            temperature=0.2, label="Supervisor", max_tokens=NO_OUTPUT_TOKEN_CAP,
        )

        if review.get("review_unavailable") is True:
            return review

        # --- Supervisor-as-sole-reviewer disclosure ---
        # A score is not a verdict. It used to overwrite an explicit
        # ``approved: false`` with ``True``, which let a rejection pass every
        # downstream gate. The reviewer's feedback and suggestions are retained
        # unchanged; the producer's loop owns revision attempts, and any
        # must-fix, reanalysis, or measured layout defect remains binding.
        if supervisor_is_sole_reviewer:
            logger.info(
                "[%s] Supervisor-only mode: %s verdict retained for %s "
                "(score=%s); feedback remains attached",
                self.session_id,
                "approval" if review.get("approved") is True else "rejection",
                figure.name,
                review.get("quality_score"),
            )

        return review

    async def _species_validation_callback(
        self,
        gene_names: List[str],
        species: str,
        assessment: Dict[str, Any],
    ) -> Dict[str, Any]:
        """HITL callback for gene-species mismatch. Returns action dict."""
        analysis_state = self._current_analysis_state
        if analysis_state is None:
            return {"action": "keep", "user_input": ""}

        analysis_state.species_input_info = {
            "source": "gene_validation",
            "species": species,
            "sample_genes": gene_names[:20],
            "pi_assessment": assessment.get("reasoning", ""),
            "likely_species": assessment.get("likely_species", ""),
            "suggestions": [
                f"Change species to {assessment.get('likely_species', 'unknown')}",
                "Keep current species and continue",
            ],
        }

        original_status = analysis_state.status
        try:
            self._species_event.clear()
            self._species_user_response = None
            analysis_state.wait_input_reason = WaitInputReason.GENE_SPECIES_MISMATCH.value
            self._set_status(analysis_state, TaskStatus.WAITING_SPECIES_INPUT)
            await self._send_state_sync(analysis_state, StateSyncChangeType.GENE_SPECIES_MISMATCH.value)

            signaled = await wait_with_skip_time(
                self._species_event,
                -1,
                self.session_id,
                "gene_species_mismatch",
            )

            if not signaled:
                analysis_state.species_input_info = None
                analysis_state.wait_input_reason = None
                self._set_status(analysis_state, original_status)
                await self._send_state_sync(analysis_state, StateSyncChangeType.SPECIES_AUTO_SKIPPED.value)
                return {"action": "keep", "user_input": ""}

            user_input = self._species_user_response or ""
            analysis_state.species_input_info = None
            analysis_state.wait_input_reason = None
            self._set_status(analysis_state, original_status)
            await self._send_state_sync(
                analysis_state,
                "species_input_received",
            )

            try:
                action = await self.pi_agent.decide_species_action(user_input, species, assessment)
            except Exception:
                action = {"action": "keep", "user_input": user_input}

            if action.get("action") == "change_species" and action.get("new_species"):
                analysis_state.species = action["new_species"]
                analysis_state.species_resolved = True
                await self._send_message(
                    "status",
                    f"Species updated to {action['new_species']} (per user input)",
                    AgentType.PI,
                )

            await self._send_state_sync(
                analysis_state,
                StateSyncChangeType.SPECIES_RESOLVED.value,
            )
            return {**action, "user_input": user_input}
        finally:
            analysis_state.species_input_info = None
            analysis_state.wait_input_reason = None
            self._set_status(analysis_state, original_status)
