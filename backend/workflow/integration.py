"""Integration round: cross-direction synthesis + new-direction gate.

Orchestrates PI (cumulative integration + candidate generation + scoring) and
Literature (open search + novelty gate). Does NOT run bioinformatics/pathology/
biochemistry agents. See docs/HANDOVER.md for workflow routing.
"""
import asyncio
import logging
from typing import List

from backend.services.restart_intent import settle_host_answer
from ..models.schemas import AnalysisPhase, TaskStatus, RoundResult, AgentType
from ..services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    effective_gate_mode,
)
from ..utils.direction_payload import merge_unpursued_candidates
from ..models.schema_parts.round_report import RoundReportBlock, RoundReportChapter
from .helpers import build_integration_gate_payload
from ..utils.direction_evidence import build_fallback_direction_evidence
from .retry import with_retry
from .state import WorkflowState
from ..utils.llm_client import UpstreamExhaustedError
from .helpers import WorkflowSupersededError, WorkflowTerminatedError

logger = logging.getLogger(__name__)


def _require_integration_owner(
    workflow, analysis_state, what: str, *, allow_terminal: bool = False,
) -> None:
    """Reject a graph copy whose canonical session owner was replaced.

    Matching lifecycle/branch/round identity does not authorize overwriting a
    replacement cache object. Pause on the same owner is handled by the wait.
    """
    from backend.state import sessions

    if getattr(workflow, "_restore_superseded", False) is True:
        raise WorkflowSupersededError(f"{what} workflow was replaced")
    current = sessions.get(str(analysis_state.id))
    if current is not None and current is not analysis_state:
        if (
            current.round_loop.user_summary_requested
            or current.status == TaskStatus.STOPPED
        ):
            raise WorkflowTerminatedError(
                f"The current session stopped {what}"
            )
        raise WorkflowSupersededError(
            f"The current session replaced {what}"
        )
    if not allow_terminal and analysis_state.status in {
        TaskStatus.STOPPED,
        TaskStatus.GENERATING_REPORT,
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
    }:
        raise WorkflowSupersededError(f"{what} is no longer running")


async def _commit_integration_question(
    workflow, analysis_state, row, *, summary, running: bool = False,
    allow_terminal: bool = False, input_action: str = "", missing=(),
) -> None:
    """Consume one integration question durably before routing on it."""
    from ..services.escalations import record_resolution
    from ..services.state_transaction import StateTransaction

    _require_integration_owner(
        workflow, analysis_state, "integration question",
        allow_terminal=allow_terminal,
    )
    transaction = StateTransaction(analysis_state)
    try:
        if input_action == "stop_integration":
            from ..services.execution_cycles import record_user_summary_request

            record_user_summary_request(analysis_state, reason="User stopped at integration input readiness.")
        elif input_action == "integrate_available":
            sandbox = dict(analysis_state.sandbox_state or {})
            sandbox["integration_scope_waivers"] = sorted(set(sandbox.get("integration_scope_waivers", []) or []) | set(missing))
            analysis_state.sandbox_state = sandbox
        if input_action:
            from ..services.gate_decisions import mark_gate_protocol_ready

            mark_gate_protocol_ready(analysis_state, "integration", ready=False)
            summary = {**summary, "applied": True}
        if running:
            workflow._set_status(analysis_state, TaskStatus.RUNNING)
        record_resolution(row, "consumed", summary)
        await workflow._send_state_sync(
            analysis_state, "integration_gate_consumed",
            raise_on_save_error=True,
        )
    except BaseException as exc:
        transaction.rollback(exc)
        raise


async def _wait_for_integration_answer(
    workflow, analysis_state, row, *, what: str,
) -> str:
    """Wait for an explicit answer, preserving Pause, Stop and queue ownership."""
    from ..services.escalations import promote_next_queued_escalation
    from ..services.state_transaction import StateTransaction

    while True:
        if analysis_state.round_loop.user_summary_requested:
            return "stopped"
        _require_integration_owner(workflow, analysis_state, what)
        pause_event = getattr(workflow, "_pause_event", None)
        if analysis_state.status == TaskStatus.PAUSED or (
            pause_event is not None and not pause_event.is_set()
        ):
            await asyncio.sleep(0.05)
            continue
        if row.status == "withdrawn":
            return "stopped"
        if row.status == "timed_out":
            from backend.services.unattended_policy import receipt_matches, reopen_unverified_receipt
            if await reopen_unverified_receipt(workflow, analysis_state, row):
                continue
            if not receipt_matches(analysis_state, row):
                raise WorkflowSupersededError("The stored integration timer cannot be verified")
            return "answered"
        if row.status == "answered" and row.answer:
            return "answered"
        if row.status not in {"queued", "open"}:
            raise WorkflowSupersededError("Integration has no valid user answer")
        if row.status == "queued":
            from ..services.escalations import next_promotable_escalation

            # A pure read decides whether a promotion is pending; an idle,
            # ownerless queue must not snapshot the session every poll.
            if next_promotable_escalation(analysis_state) is None:
                event = getattr(workflow, "_batch_review_event", None)
                if event is not None:
                    try:
                        await asyncio.wait_for(event.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
                    else:
                        event.clear()
                else:
                    await asyncio.sleep(0.5)
                continue
            transaction = StateTransaction(analysis_state)
            promoted = promote_next_queued_escalation(analysis_state)
            if promoted is None:
                transaction.rollback()
                await asyncio.sleep(0.5)
                continue
            # The shared queue may promote a row owned by another gate
            # node.  Reuse the common publisher so the promoted row and
            # its owner-specific readiness projection are committed
            # together; the publisher rolls the promotion back exactly once
            # when the save fails, and a notification failure after a
            # committed save must not roll the durable promotion back.
            if promoted is row:
                analysis_state.status = TaskStatus.WAITING_INPUT
            from .agent_nodes.text_plan_batch import (
                publish_promoted_question,
            )

            await publish_promoted_question(
                workflow, analysis_state, promoted, transaction,
            )
            continue
        from backend.services.unattended_policy import expire_host_question
        if await expire_host_question(workflow, analysis_state, row):
            return "answered"
        event = getattr(workflow, "_batch_review_event", None)
        if event is None:
            raise WorkflowSupersededError("Integration question has no live answer owner")
        try:
            await asyncio.wait_for(event.wait(), timeout=1.0)
        except asyncio.TimeoutError:
            continue
        event.clear()
        answer = getattr(workflow, "_batch_review_answer", None)
        if isinstance(answer, dict) and str(answer.get("escalation_id") or "") == str(row.id):
            workflow._batch_review_answer = None


async def _apply_integration_conclusion_action(
    workflow, analysis_state, row, result, readiness, action: str,
) -> None:
    """Apply the user's exact conclusion choice and consume it durably."""
    from ..services.conclusion_readiness import (
        record_user_limitation_acceptance,
    )
    from ..services.escalations import record_resolution
    from ..services.state_transaction import StateTransaction

    _require_integration_owner(
        workflow, analysis_state, "integration conclusion readiness",
    )
    if analysis_state.round_loop.user_summary_requested:
        raise WorkflowTerminatedError(
            "The user stopped the integration conclusion"
        )
    transaction = StateTransaction(analysis_state)
    try:
        if action == "finalize_with_limitations":
            actor = row.answered_by or "user"
            policy_code = str((row.result_summary or {}).get("policy_code") or "") if actor == "timer" else ""
            authority = f"the timer ({policy_code}) finalized" if actor == "timer" else "the user explicitly finalized"
            limitation = (
                "Conclusion readiness was incomplete at the integration "
                f"cap/no-candidate path; {authority} with limitations: "
                + "; ".join(list(readiness.missing or [])[:20])
            )[:4000]
            notes = list(getattr(result, "evidence_notes", None) or [])
            if limitation not in notes:
                notes.append(limitation)
                result.evidence_notes = notes
            # The answer route records this for live answers; recording it
            # here too gives a cold answered row the same provenance.
            record_user_limitation_acceptance(
                analysis_state,
                actor=actor, policy_code=policy_code,
                trigger_code="conclusion_not_ready",
                trigger_detail=str(
                    (row.result_summary or {}).get("trigger_detail") or ""
                ),
                round_number=int(row.round_number or 0),
                lineage_id=str(
                    (row.result_summary or {}).get("lineage_id") or "main"
                ),
            )
        record_resolution(
            row, "consumed",
            {
                **(row.result_summary or {}),
                "action": action,
                "applied": True,
            },
        )
        settle_host_answer(analysis_state, row)
        analysis_state.final_report_requested = True
        analysis_state.integration_gate_candidates = []
        analysis_state.integration_gate_literature_evidence = []
        workflow._set_status(analysis_state, TaskStatus.RUNNING)
        await workflow._send_state_sync(
            analysis_state, "integration_conclusion_readiness_consumed",
            raise_on_save_error=True,
        )
    except BaseException as exc:
        transaction.rollback(exc)
        raise


async def _finish_integration_conclusion(
    workflow, analysis_state, row, result, readiness,
) -> str:
    """Park for the exact conclusion answer and apply it when present."""
    from ..services.run_budget import (
        park as budget_park, resume as budget_resume,
    )

    budget_park(analysis_state, "escalation", str(row.id))
    budget_park(
        analysis_state, "native_gate",
        f"integration_conclusion:{row.gate_instance_id}",
    )
    try:
        outcome = await _wait_for_integration_answer(
            workflow, analysis_state, row,
            what="integration conclusion readiness",
        )
    finally:
        budget_resume(analysis_state, "escalation", str(row.id))
        budget_resume(
            analysis_state, "native_gate",
            f"integration_conclusion:{row.gate_instance_id}",
        )
    if outcome == "stopped":
        # A Stop leaves no actionable question behind: withdraw it before the
        # consumption save so no client can answer it after the stop.
        if row.status in {"open", "queued"}:
            row.status = "withdrawn"
        await _commit_integration_question(
            workflow, analysis_state, row,
            summary=row.result_summary or {},
            allow_terminal=True,
        )
        return "stopped"
    if analysis_state.round_loop.user_summary_requested:
        # Stop may have arrived after the answer was stored.
        if row.status in {"open", "queued"}:
            row.status = "withdrawn"
        await _commit_integration_question(
            workflow, analysis_state, row,
            summary=row.result_summary or {},
            allow_terminal=True,
        )
        return "stopped"
    action = str((row.answer or {}).get("action") or "")
    if action not in {"finalize_with_limitations", "stop_integration"}:
        raise WorkflowSupersededError("The integration conclusion answer is invalid")
    await _apply_integration_conclusion_action(
        workflow, analysis_state, row, result, readiness, action,
    )
    return action


async def _resume_integration_conclusion(
    workflow, state, analysis_state, row, result, readiness,
):
    """Finish a persisted conclusion gate without repeating synthesis."""
    _require_integration_owner(
        workflow, analysis_state, "integration conclusion readiness",
    )
    if (
        row.status in {"open", "queued"}
        and not analysis_state.round_loop.user_summary_requested
    ):
        # Re-expose the exact durable question. The state sync force-saves and
        # acknowledges a host question before it becomes actionable.
        await workflow._send_state_sync(
            analysis_state, "integration_conclusion_readiness",
            raise_on_save_error=True,
        )
    if row.resolution_phase != "consumed":
        await _finish_integration_conclusion(workflow, analysis_state, row, result, readiness)
    analysis_state.final_report_requested = True
    analysis_state.integration_gate_candidates = []
    analysis_state.integration_gate_literature_evidence = []
    return {
        **state,
        "analysis_state": analysis_state,
        # Consume any one-shot resume target that opened this node; the durable
        # conclusion gate owns this transition.
        "_resume_loop_target": None,
        "integration_next": "stop",
        "should_continue": False,
    }


class IntegrationMixin:
    """integration_synthesis node + _after_integration routing decision."""

    session_id: str

    def _cumulative_innovation_rounds(self, analysis_state) -> List[RoundResult]:
        from .direction_coverage import (
            current_lineage_id,
            normalize_legacy_round_result,
        )

        lineage = current_lineage_id(analysis_state)
        by_identity: dict[str, RoundResult] = {}
        for raw in analysis_state.round_results:
            result = normalize_legacy_round_result(raw)
            if result.phase != "innovation" or result.lineage_id != lineage:
                continue
            # Replayed/retried synthesis can leave duplicate legacy records.
            # The last retained record is the canonical upsert result.
            by_identity[result.result_identity_key] = result
        return list(by_identity.values())

    async def _ask_integration_readiness(
        self, state, analysis_state, readiness, directions_with_results,
    ) -> str:
        """Park missing integration inputs at the existing gate protocol."""
        import uuid

        from ..models.schemas import TaskStatus
        from ..models.schema_parts.escalations import EscalationRequest
        from ..models.schema_parts.gate_decisions import (
            EscalationOption, EscalationQuestion,
        )
        from ..services.escalations import enqueue_escalation
        from ..services.gate_decisions import (
            begin_gate_context, bind_gate_mandate, effective_gate_mandate,
            gate_context, mark_gate_protocol_ready,
        )

        existing_context = gate_context(analysis_state, "integration")
        context = (
            existing_context
            if existing_context.get("integration_readiness")
            else begin_gate_context(
                analysis_state, "integration",
                round_number=analysis_state.current_round,
                stage=str(getattr(analysis_state.analysis_phase, "value", "") or ""),
            )
        )
        bind_gate_mandate(analysis_state, "integration")
        mandate = effective_gate_mandate(analysis_state, "integration")
        available = bool(
            (readiness.prepared or {}).get("available")
            if isinstance(readiness.prepared, dict) else False
        )
        options = [EscalationOption(
            label="Retry the integration input check",
            description="Recheck persisted direction results without a model call or cycle.",
            action={"action": "retry_integration_readiness"},
        )]
        if available:
            options.append(EscalationOption(
                label="Integrate available results with a disclosed missing scope",
                description=(
                    "Limits integration to the persisted results listed in the "
                    "question and records every missing required direction."
                ),
                action={"action": "integrate_available"},
            ))
        options.append(EscalationOption(
            label="Stop and report stored results",
            description="Do not create an integration result or narrow scope silently.",
            action={"action": "stop_integration"},
        ))
        context_extra = {
            "subcontext": "integration_readiness",
            "missing": list(readiness.missing),
            "input_fingerprint": readiness.fingerprint,
            "available": list(readiness.prepared.get("available") or [])
            if isinstance(readiness.prepared, dict) else [],
            "required": list(readiness.prepared.get("required") or [])
            if isinstance(readiness.prepared, dict) else [],
        }
        row = next(
            (
                item for item in analysis_state.escalations
                if item.context == "gate"
                and item.gate == "integration"
                and item.gate_instance_id == context.get("instance_id")
                and (item.result_summary or {}).get("subcontext")
                == "integration_readiness"
                and item.status in {"open", "queued", "answered"}
                and item.resolution_phase != "consumed"
            ),
            None,
        )
        if row is not None and (
            str((row.result_summary or {}).get("input_fingerprint") or "") != str(readiness.fingerprint)
            and (row.answer or {}).get("action") != "stop_integration"
        ):
            # The input scope changed while parked. Retire the stale question;
            # a new durable question revision is required for the new facts.
            row.status = "withdrawn"
            row = None
        if row is None:
            row = EscalationRequest(
                id=uuid.uuid4().hex,
                context="gate",
                gate="integration",
                gate_instance_id=context.get("instance_id"),
                round_number=analysis_state.current_round,
                stage=str(getattr(analysis_state.analysis_phase, "value", "") or ""),
                question=EscalationQuestion(
                    text=(
                        "Integration inputs are incomplete for the directions "
                        "this cycle must draw on. Choose how to proceed."
                    ),
                    options=options,
                    recommended=None,
                    why_asking=(
                        "Missing persisted direction results: "
                        + ", ".join(list(readiness.missing)[:12])
                    )[:2000],
                    impact_if_wrong=(
                        "Integrating a subset narrows the study scope; retry does "
                        "not spend a cycle; stop reports only stored work."
                    ),
                ),
                hard_trigger="execution_readiness",
                category="hard",
                mode=mandate.autonomy,
                mandate_version=int(mandate.version),
                mandate_snapshot=mandate.model_copy(deep=True),
                result_summary={**context_extra, "phase": "published"},
            )
            enqueue_escalation(analysis_state, row)
        context["integration_readiness"] = True
        context["protocol_ready"] = False
        mark_gate_protocol_ready(
            analysis_state, "integration", ready=False,
            escalation_id=row.id if row.status == "open" else None,
            instance_id=context.get("instance_id"),
        )
        if row.status == "open":
            self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
        # The row creation is always durable before the wait.  A queued row
        # must not publish a ready identity: its promotion (with the same
        # forced save as the preceding answer) is what opens it.
        await self._send_state_sync(
            analysis_state, "integration_readiness", raise_on_save_error=True,
        )
        if row.status == "open":
            # Acknowledge-before-ready: one persisted publication, then the
            # in-memory ready projection at the same state version.
            mark_gate_protocol_ready(
                analysis_state, "integration", ready=True,
                escalation_id=row.id,
                instance_id=context.get("instance_id"),
            )
            await self._send_state_sync(
                analysis_state, "gate_protocol_ready", persist=False,
            )
        from ..services.run_budget import (
            park as budget_park, resume as budget_resume,
        )

        budget_park(analysis_state, "escalation", str(row.id))
        budget_park(
            analysis_state, "native_gate",
            f"integration_readiness:{context.get('instance_id')}",
        )
        try:
            outcome = await _wait_for_integration_answer(
                self, analysis_state, row, what="integration readiness",
            )
        finally:
            budget_resume(analysis_state, "escalation", str(row.id))
            budget_resume(
                analysis_state, "native_gate",
                f"integration_readiness:{context.get('instance_id')}",
            )
        if outcome == "stopped":
            if row.status in {"open", "queued"}:
                row.status = "withdrawn"
            await _commit_integration_question(
                self, analysis_state, row, summary=row.result_summary or {},
                allow_terminal=True,
            )
            return "stop"
        action = str((row.answer or {}).get("action") or "")
        if action not in {
            "retry_integration_readiness", "integrate_available", "stop_integration",
        }:
            raise WorkflowSupersededError("The integration readiness answer is invalid")
        await _commit_integration_question(
            self, analysis_state, row, summary=row.result_summary or {},
            running=True, input_action=action, missing=readiness.missing,
        )
        if action == "retry_integration_readiness":
            return "retry"
        if action == "integrate_available":
            return "integrate_available"
        return "stop"

    async def _ask_integration_conclusion_readiness(
        self, state, analysis_state, result, readiness,
    ) -> str:
        """User authority for a cap/no-candidate integration with incomplete readiness."""
        import uuid

        from ..models.schemas import TaskStatus
        from ..models.schema_parts.escalations import EscalationRequest
        from ..models.schema_parts.gate_decisions import (
            EscalationOption, EscalationQuestion,
        )
        from ..services.escalations import enqueue_escalation
        from ..services.gate_decisions import effective_gate_mandate

        mandate = effective_gate_mandate(analysis_state, "integration")
        instance_id = "integration_conclusion_" + uuid.uuid4().hex[:16]
        missing = list(readiness.missing or [])
        row = EscalationRequest(
            id=uuid.uuid4().hex,
            context="gate",
            gate="integration",
            gate_instance_id=instance_id,
            round_number=analysis_state.current_round,
            stage="integration",
            question=EscalationQuestion(
                text=(
                    "The integration cap or no-candidate path would finalize the "
                    "report, but conclusion readiness is incomplete. Choose how "
                    "to proceed."
                ),
                options=[
                    EscalationOption(
                        label="Finalize with the readiness limitations disclosed",
                        description=(
                            "Uses the user's authority to finalize the stored "
                            "report and records every missing item; readiness is "
                            "never marked true."
                        ),
                        action={"action": "finalize_with_limitations"},
                    ),
                    EscalationOption(
                        label="Stop and report stored results",
                        description=(
                            "Stops without inventing a completed integration "
                            "result or narrowing the missing scope."
                        ),
                        action={"action": "stop_integration"},
                    ),
                ],
                recommended=None,
                why_asking=(
                    "Conclusion readiness missing: "
                    + "; ".join(missing[:20])
                    + f" [fingerprint={readiness.fingerprint}; "
                    f"targets={', '.join(readiness.target_claim_ids[:20])}]"
                )[:2000],
                impact_if_wrong=(
                    "Finalizing accepts a disclosed limitation; stopping retains "
                    "stored work without a new scientific conclusion."
                ),
            ),
            hard_trigger="conclusion_not_ready",
            category="hard",
            mode=mandate.autonomy,
            mandate_version=int(mandate.version),
            mandate_snapshot=mandate.model_copy(deep=True),
            result_summary={
                "subcontext": "integration_conclusion_readiness",
                "phase": "published",
                "missing": missing,
                "target_claim_ids": list(readiness.target_claim_ids),
                "fingerprint": str(readiness.fingerprint),
                "trigger_code": "conclusion_not_ready",
                "trigger_detail": "; ".join(missing[:20])[:1800],
                "round_number": int(analysis_state.current_round or 0),
                "lineage_id": str(readiness.lineage_id or "main"),
                "result_identity": str(
                    getattr(result, "result_identity_key", "") or ""
                ),
            },
        )
        enqueue_escalation(analysis_state, row)
        if row.status == "open":
            # A queued host row belongs to another active question's wait
            # status until its own promotion opens it; only an open host
            # question owns WAITING_INPUT now.
            self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
        await self._send_state_sync(
            analysis_state, "integration_conclusion_readiness",
            raise_on_save_error=True,
        )
        return await _finish_integration_conclusion(
            self, analysis_state, row, result, readiness,
        )

    @with_retry("integration_synthesis")
    async def _integration_synthesis(self, state: WorkflowState) -> WorkflowState:
        """Integration round: cross-direction synthesis + new-direction gate.

        When the user chooses new directions at the integration gate and those
        directions complete, a subsequent integration cycle will have fresh
        round_results to analyze. If the user does NOT choose new directions
        (or the PI cannot generate novel ones), the integration cycle may
        produce a report identical to the previous one because the underlying
        data has not changed. This is by design — the cycle cap
        (max_integration_cycles) prevents infinite repetition.
        """
        from .gate_recovery import bind_cold_gate_state

        state = bind_cold_gate_state(self, state, "integration_synthesis")
        analysis_state = state["analysis_state"]
        session_id = self.session_id
        if analysis_state.round_loop.user_summary_requested:
            _require_integration_owner(self, analysis_state, "integration stop", allow_terminal=True)
            return {**state, "_resume_loop_target": None, "integration_next": "stop", "should_continue": False}
        # Cold/restart recovery of an unfinished conclusion gate happens before
        # any budget check or model call. The committed integration result,
        # claims, counters, report and the exact question already exist; only
        # the user's answer and its durable consumption remain.
        from .gate_recovery import pending_integration_conclusion_owner

        conclusion_owner = pending_integration_conclusion_owner(analysis_state)
        if conclusion_owner is not None:
            return await _resume_integration_conclusion(
                self, state, analysis_state, *conclusion_owner,
            )
        from ..services.run_budget import check_run_budget
        from ..services.run_budget_gate import build_run_budget_row, run_budget_row
        from ..services.lineage_visibility import current_lineage_id
        from ..services.execution_cycles import budget_scope

        pending_budget = run_budget_row(analysis_state)
        if pending_budget is not None:
            return {
                **state,
                "analysis_state": analysis_state,
                "_resume_loop_target": "run_budget_gate",
                "should_continue": True,
            }
        lineage = current_lineage_id(analysis_state)
        integration_issues = check_run_budget(
            analysis_state,
            mandate=analysis_state.research_mandate,
            admission_identity=(
                lineage, int(analysis_state.current_round or 0),
            ),
            new_direction=False,
        )
        if integration_issues:
            from ..services.escalations import enqueue_escalation

            row = build_run_budget_row(
                analysis_state,
                issues=integration_issues,
                admission_identity=(
                    lineage, int(analysis_state.current_round or 0),
                ),
                resume_target="integration_synthesis",
                plan_id=str(
                    getattr(analysis_state.current_plan, "id", "") or ""
                ),
                budget_scope=budget_scope(analysis_state),
                stage=str(
                    getattr(analysis_state.current_plan, "stage", "") or "full"
                ),
            )
            enqueue_escalation(analysis_state, row)
            self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
            await self._send_state_sync(
                analysis_state, "run_budget_gate",
                raise_on_save_error=True,
            )
            return {
                **state,
                "analysis_state": analysis_state,
                "_resume_loop_target": "run_budget_gate",
                "should_continue": True,
            }
        logger.info(f"[{session_id}] Integration round (cycle {analysis_state.integration_cycle + 1})")
        await self._send_message("status", "PI is integrating results across all research directions...", AgentType.PI)

        from .synthesis import (
            _build_directions_with_results_for_correlation,
            _integration_inputs_are_partial,
        )
        directions_with_results = _build_directions_with_results_for_correlation(analysis_state)
        from ..services.execution_readiness import assess_integration_readiness

        while True:
            readiness = assess_integration_readiness(
                analysis_state, directions_with_results,
            )
            if readiness.ready:
                break
            answer = await self._ask_integration_readiness(
                state, analysis_state, readiness, directions_with_results,
            )
            if answer == "retry":
                continue
            if answer == "integrate_available":
                waivers = set(
                    (getattr(analysis_state, "sandbox_state", None) or {}).get(
                        "integration_scope_waivers", []
                    ) or []
                )
                waivers.update(readiness.missing)
                sandbox_state = dict(analysis_state.sandbox_state or {})
                sandbox_state["integration_scope_waivers"] = sorted(waivers)
                analysis_state.sandbox_state = sandbox_state
                break
            # Stop: report stored results without creating an integration
            # RoundResult or drawing on a narrowed scope.
            analysis_state.final_report_requested = True
            analysis_state.status = TaskStatus.RUNNING
            return {
                **state,
                "analysis_state": analysis_state,
                "integration_next": "stop",
                "should_continue": False,
            }
        source_inputs_partial = _integration_inputs_are_partial(directions_with_results)
        integration_report = await self.pi_agent.analyze_direction_correlations(
            analysis_state, directions_with_results
        )

        disabled_check = getattr(self.literature_agent, "is_literature_disabled", None)
        checked_disabled = (
            disabled_check(state=analysis_state) if callable(disabled_check) else None
        )
        if isinstance(checked_disabled, bool):
            literature_is_disabled = checked_disabled
        elif isinstance(disabled_check, bool):
            literature_is_disabled = disabled_check
        else:
            effective = getattr(self.literature_agent, "effective_mode", None)
            effective_value = (
                effective(state=analysis_state) if callable(effective) else None
            )
            literature_is_disabled = (
                effective_value == "disabled"
                if isinstance(effective_value, str)
                else str(getattr(self.literature_agent, "literature_mode", "")).strip().lower()
                == "disabled"
            )
        literature_disabled_notice = (
            "本轮文献验证已禁用 (literature verification is disabled for this round). "
            "Candidate generation continues from the existing scientific inputs; "
            "no literature model or PubMed search was used."
        )
        if literature_is_disabled:
            await self._send_message(
                "status", literature_disabled_notice, AgentType.PI
            )
            new_literature = literature_disabled_notice
        else:
            try:
                new_literature = await self.literature_agent.integration_literature_search(
                    analysis_state,
                    integration_report,
                    pi_plan_fn=self.pi_agent.plan_literature_search,
                    pi_review_fn=self.pi_agent.review_literature_search,
                )
            except (UpstreamExhaustedError, WorkflowSupersededError, WorkflowTerminatedError, asyncio.CancelledError):
                raise
            except Exception as e:
                logger.warning(f"[{session_id}] Integration literature search failed (non-critical): {e}")
                new_literature = ""

        cumulative_rounds = self._cumulative_innovation_rounds(analysis_state)
        raw_candidates = await self.pi_agent.generate_integration_direction_candidates(
            analysis_state, cumulative_rounds, integration_report, new_literature
        )
        # An empty candidate list has two causes and only one of them is a
        # scientific statement. Capture the tooling failure immediately: further
        # down, an empty list is otherwise reported as "no sufficiently novel
        # research direction was found".
        candidate_failure = getattr(
            self.pi_agent, "last_candidate_generation_error", None
        )
        if candidate_failure:
            latest_round = analysis_state.get_latest_round()
            if latest_round is not None:
                notes = list(getattr(latest_round, "evidence_notes", []) or [])
                if candidate_failure not in notes:
                    notes.append(candidate_failure)
                    latest_round.evidence_notes = notes

        # Only now bring back what earlier gates left unpursued. A direction
        # deferred at an earlier gate is otherwise never reconsidered: generation
        # sees only the integration report, and the prerequisite that blocked it
        # may have completed rounds ago. Recycling before the check above would
        # have made a generation failure look like a successful proposal.
        raw_candidates = merge_unpursued_candidates(analysis_state, raw_candidates)
        carried_only = bool(raw_candidates) and bool(candidate_failure)
        if carried_only:
            logger.warning(
                f"[{session_id}] Candidate generation failed; the gate is being offered "
                f"{len(raw_candidates)} candidate(s) carried from earlier gates only"
            )

        scored_candidates = []
        literature_evidence = []
        if raw_candidates:
            if literature_is_disabled:
                literature_evidence = build_fallback_direction_evidence(
                    raw_candidates,
                    status="skipped",
                    reason=literature_disabled_notice,
                    limitations=[
                        "Direction-level literature verification was disabled; candidates were retained."
                    ],
                )
            else:
                try:
                    literature_evidence = await self.literature_agent.evaluate_direction_literature_search(
                        raw_candidates,
                        state=analysis_state,
                        pi_plan_fn=self.pi_agent.plan_direction_literature_search,
                        pi_review_fn=self.pi_agent.review_direction_literature_search,
                        intervention_fn=self._wait_for_llm_intervention,
                        phase="integration",
                    )
                except (UpstreamExhaustedError, WorkflowSupersededError, WorkflowTerminatedError, asyncio.CancelledError):
                    raise
                except Exception as e:
                    logger.warning(f"[{session_id}] Integration novelty gate failed: {e}")
                    checkpoint_projection = getattr(
                        self.literature_agent, "direction_evidence_from_checkpoint", None
                    )
                    literature_evidence = (
                        checkpoint_projection(raw_candidates, analysis_state, phase="integration")
                        if callable(checkpoint_projection)
                        else build_fallback_direction_evidence(
                            raw_candidates,
                            status="failed",
                            reason=f"Direction-level literature verification failed technically: {e}",
                            limitations=["PI-directed literature assessment was unavailable; candidates were retained."],
                        )
                    )
            scored_candidates = await self.pi_agent.score_integration_directions_with_evidence(
                analysis_state, raw_candidates, literature_evidence
            )
            scoring_failure = getattr(
                self.pi_agent, "last_candidate_scoring_error", None
            )
            if scoring_failure:
                latest_round = analysis_state.get_latest_round()
                if latest_round is not None:
                    notes = list(getattr(latest_round, "evidence_notes", []) or [])
                    if scoring_failure not in notes:
                        notes.append(scoring_failure)
                        latest_round.evidence_notes = notes

        integration_claims: List[dict] = []
        integration_claim_relations: List[dict] = []
        integration_claim_error = ""
        try:
            proposal = await self.pi_agent.propose_integration_claims(
                analysis_state,
                directions_with_results,
                integration_report,
                integration_claims,
                integration_claim_relations,
            )
            integration_claim_error = str(
                (proposal or {}).get("error") or ""
            )
        except (UpstreamExhaustedError, WorkflowSupersededError,
                WorkflowTerminatedError, asyncio.CancelledError):
            raise
        except Exception as exc:
            integration_claim_error = f"{type(exc).__name__}: {exc}"[:1000]

        # Matching generation/branch/round does not authorize overwriting a
        # replacement cache object with a late proposal.
        _require_integration_owner(
            self, analysis_state, "integration after claim proposal",
        )
        if analysis_state.round_loop.user_summary_requested:
            raise WorkflowTerminatedError("Integration stopped after claim proposal")
        if analysis_state.status in {
            TaskStatus.PAUSED, TaskStatus.STOPPED,
            TaskStatus.GENERATING_REPORT, TaskStatus.COMPLETED,
            TaskStatus.FAILED,
        }:
            raise WorkflowSupersededError(
                "Integration owner changed after claim proposal"
            )

        from ..services.state_transaction import StateTransaction
        transaction = StateTransaction({
            "analysis_state": analysis_state, "graph_state": state,
        })
        analysis_state.current_round += 1
        analysis_state.integration_cycle += 1
        analysis_state.last_integrated_round = analysis_state.current_round
        analysis_state.integration_reports.append(integration_report)
        analysis_state.multi_direction_correlation = integration_report
        analysis_state.pending_integration = False

        # Create RoundResult for the integration cycle
        from .synthesis import _upsert_round_result, build_round_summary_payload, derive_round_completion_status, current_lineage_id
        summary_preview = integration_report or "Integration analysis completed."
        if len(summary_preview) > 2000:
            summary_preview = (
                summary_preview[:2000]
                + "\n\n[Condensed preview; the complete integration report is retained.]"
            )
        integration_result = RoundResult(
            round_number=analysis_state.current_round,
            phase="integration",
            pi_summary=summary_preview,
            integration_report_summary=integration_report or "",
            report_chapter=RoundReportChapter(
                title=f"Integration Cycle {analysis_state.integration_cycle}",
                blocks=[RoundReportBlock(text=integration_report or summary_preview)],
            ),
            integration_candidates=list(scored_candidates) if scored_candidates else [],
            round_status="completed",
            evidence_status="substantive" if integration_report else "empty",
            wait_policy=(
                "no_wait" if analysis_state.round_wait_seconds == 0
                else "manual" if analysis_state.round_wait_seconds < 0
                else "countdown"
            ),
        )
        derive_round_completion_status({"analysis_state": analysis_state}, integration_result)
        if literature_is_disabled:
            integration_result.evidence_notes.append(literature_disabled_notice)
        if source_inputs_partial:
            integration_result.round_status = "partial"
            integration_result.evidence_notes.append(
                "This integration includes one or more partial direction attempts; "
                "its synthesis is limited to available findings and recorded gaps."
            )
        lineage_id = current_lineage_id(analysis_state)
        from .provenance import consume_restore_provenance, restore_provenance_id
        restored_from = restore_provenance_id(analysis_state)
        integration_result = _upsert_round_result(
            analysis_state.round_results,
            integration_result,
            lineage_id=lineage_id,
            branch_id=None if lineage_id == "main" else lineage_id,
            branch_label=analysis_state.restore_branch_label,
            restored_from_snapshot_id=restored_from,
        )
        if restored_from is not None:
            consume_restore_provenance(analysis_state)

        from ..services.claim_ledger import (
            apply_synthesis_claims,
            claim_visible_for_state,
            resolve_chapter_claim_ids,
        )
        ledger = apply_synthesis_claims(
            analysis_state,
            integration_claims,
            integration_claim_relations,
            round_result=integration_result,
            lineage_id=lineage_id,
            round_number=int(integration_result.round_number or 0),
            stage="integration",
            scope="integration",
            source_id=(
                f"synthesis:{int(integration_result.round_number or 0)}:"
                f"{lineage_id}:integration"
            ),
            lifecycle="active",
            source_result_identity_key=str(
                integration_result.result_identity_key or ""
            ),
        )
        integration_result.claim_ids = list(ledger.claim_ids)
        resolve_chapter_claim_ids(
            integration_result.report_chapter,
            key_map=ledger.claim_key_to_id,
            valid_ids={
                str(claim.id)
                for claim in (getattr(analysis_state, "claims", None) or [])
                if claim_visible_for_state(claim, analysis_state)
            },
        )
        try:
            from ..services.conclusion_readiness import (
                assess_conclusion_readiness,
            )
            integration_result.conclusion_readiness = (
                assess_conclusion_readiness(
                    analysis_state,
                    integration_result,
                    direction_sources=directions_with_results,
                )
            )
        except Exception as exc:
            from ..services.conclusion_readiness import (
                assessment_unavailable_readiness,
            )

            integration_result.conclusion_readiness = (
                assessment_unavailable_readiness(
                    analysis_state, integration_result, exc,
                )
            )
            logger.warning(
                "Integration conclusion readiness assessment failed; the "
                "result is withheld as not ready",
                exc_info=True,
            )
        if integration_claim_error:
            integration_result.evidence_notes = list(
                integration_result.evidence_notes or []
            ) + [
                "Integration claim extraction failed technically "
                f"({integration_claim_error}); no integration claims were fabricated."
            ]

        # Integration is a recorded round even when it produces only text.
        # Capture its canonical boundary before any gate/report exit; no kernel
        # is started merely to create a backup.
        from .adata_checkpoint_hooks import capture_and_persist_boundary

        _capture_coro = capture_and_persist_boundary(
            self,
            analysis_state,
            boundary="round_complete",
            event_scope=str(integration_result.result_identity_key or "integration"),
            round_number=int(integration_result.round_number or 0),
            planning_stage="full",
            phase="integration",
            source_plan_id=None,
            round_result=integration_result,
            direction=integration_result.direction or "integration",
            summary_at_capture=str(integration_result.pi_summary or ""),
            outcome_at_capture=str(integration_result.round_status or ""),
            source_preparation_ids_at_capture=tuple(
                integration_result.adata_source_preparation_ids or []
            ),
            persist_state=False,
        )
        try:
            _capture_outcome = await _capture_coro
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        try:
            await self._send_state_sync(
                analysis_state, "integration_round_complete",
                raise_on_save_error=True,
            )
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        from .adata_checkpoint_hooks import finalize_boundary_after_state_commit
        await finalize_boundary_after_state_commit(self, analysis_state)
        if not _capture_outcome.available and _capture_outcome.disclosure:
            integration_result.evidence_notes = list(
                integration_result.evidence_notes or []
            ) + [
                "No canonical AnnData checkpoint was captured at this integration "
                f"boundary ({_capture_outcome.disclosure})."
            ]

        try:
            await self._build_and_save_detailed_segment(
                analysis_state,
                f"integration_cycle_{analysis_state.integration_cycle}",
                f"Integration Cycle {analysis_state.integration_cycle} — Cross-Direction Analysis",
                graph_state=state,
                round_result=integration_result,
            )
        except Exception as e:
            logger.warning(f"[{session_id}] Integration detailed segment failed: {e}")

        # Send round_summary so the frontend shows this integration round
        effective_max_rounds = analysis_state.max_rounds if analysis_state.max_rounds > 0 else self.config.max_rounds
        no_wait = analysis_state.round_wait_seconds == 0
        wait_policy = (
            "no_wait" if no_wait
            else "manual" if analysis_state.round_wait_seconds < 0
            else "countdown"
        )
        round_summary = build_round_summary_payload(
            integration_result, analysis_state, effective_max_rounds,
            status="completed" if no_wait else "waiting_input",
            wait_policy=wait_policy,
        )
        await self._send_message("round_summary", round_summary, AgentType.PI)

        try:
            from ..services.report import generate_integration_report_html
            html_path = generate_integration_report_html(
                analysis_state,
                candidates=list(scored_candidates) if scored_candidates else [],
                literature_evidence=list(literature_evidence or []),
            )
            analysis_state.integration_report_html_path = html_path
            logger.info(f"[{session_id}] Integration report HTML saved to: {html_path}")
        except Exception as html_err:
            logger.error(f"[{session_id}] Integration report HTML generation failed: {html_err}")

        cap_reached = analysis_state.integration_cycle >= analysis_state.max_integration_cycles
        # The integration node has completed regardless of whether it opens a
        # new-direction gate or proceeds directly to the final report. Persist
        # the actual terminal phase before either branch returns.
        analysis_state.analysis_phase = AnalysisPhase.INTEGRATION
        if cap_reached or not scored_candidates:
            readiness = integration_result.conclusion_readiness
            if readiness is None:
                from ..services.conclusion_readiness import assessment_unavailable_readiness

                readiness = assessment_unavailable_readiness(
                    analysis_state, integration_result,
                    RuntimeError("conclusion_readiness_assessment_unavailable"),
                )
                integration_result.conclusion_readiness = readiness
            if not readiness.ready:
                decision = await self._ask_integration_conclusion_readiness(
                    state, analysis_state, integration_result, readiness,
                )
                if decision != "finalize_with_limitations":
                    # Stop reports stored work without accepting limitations.
                    analysis_state.final_report_requested = True
                    analysis_state.integration_gate_candidates = []
                    analysis_state.integration_gate_literature_evidence = []
                    return {
                        **state,
                        "analysis_state": analysis_state,
                        "integration_next": "stop",
                        "should_continue": False,
                    }
            if cap_reached:
                reason = "Reached the integration analysis limit; proceeding to the final report."
            elif candidate_failure:
                reason = (
                    "Direction-candidate generation was unavailable, so no new direction could "
                    "be proposed; proceeding to the final report. This is a tooling failure, "
                    "not a finding that no novel direction remains."
                )
            else:
                reason = (
                    "No sufficiently novel research direction was found; proceeding to the "
                    "final report."
                )
            analysis_state.integration_gate_candidates = []
            analysis_state.integration_gate_literature_evidence = []
            html_url = f"/api/session/{session_id}/integration-report/html" if analysis_state.integration_report_html_path else None
            await self._send_message("integration_complete", {
                "cycle": analysis_state.integration_cycle, "reason": reason,
                "html_url": html_url,
            }, AgentType.PI)
            return {**state, "analysis_state": analysis_state,
                    "integration_next": "stop", "should_continue": False}

        return await self._publish_integration_gate(
            state, analysis_state, scored_candidates, literature_evidence,
            no_wait=no_wait,
        )

    async def _publish_integration_gate(
        self, state, analysis_state, scored_candidates, literature_evidence,
        *, no_wait: bool,
    ):
        """Publish the integration gate after establishing its durable instance."""
        session_id = self.session_id
        # This publication is a gate presentation of its own; it does not run
        # through _pi_synthesis. Establish the instance before status/message so
        # a route that answers during publication joins the same instance.
        begin_gate_context(
            analysis_state,
            "integration",
            round_number=analysis_state.current_round,
            stage="integration",
        )
        bind_gate_mandate(analysis_state, "integration")
        analysis_state.integration_gate_candidates = scored_candidates
        analysis_state.integration_gate_literature_evidence = list(literature_evidence or [])
        self._continue_event.clear()
        mode = effective_gate_mode(analysis_state, "integration")
        if mode != "legacy":
            self._set_status(analysis_state, TaskStatus.RUNNING)
            await self._send_message(
                "status",
                "Integration complete. The co-PI is reviewing the integration "
                "gate before the PI is asked.",
                AgentType.PI,
            )
            return {
                **state, "analysis_state": analysis_state,
                "integration_next": "gate",
            }
        from backend.services.gate_decisions import native_human_reason

        no_wait = no_wait and not native_human_reason(analysis_state, "integration")
        self._set_status(
            analysis_state,
            TaskStatus.RUNNING if no_wait else TaskStatus.WAITING_INPUT,
        )
        if no_wait:
            await self._send_message(
                "status",
                "Integration complete. No-wait mode is enabled; PI selection "
                "will continue automatically.",
                AgentType.PI,
            )
        else:
            from .gate_protocol import publish_native_presentation

            # Persist the identity and frozen clock before the client can see
            # the gate; a failed save rolls back and never announces it.
            identity = await publish_native_presentation(
                self,
                analysis_state,
                "integration",
                wait_seconds=int(analysis_state.round_wait_seconds),
                change_type="integration_gate",
            )
            await self._send_message(
                "integration_gate",
                {
                    **build_integration_gate_payload(
                        analysis_state, session_id,
                    ),
                    **identity,
                    "gate_protocol": analysis_state.public_gate_protocol(),
                },
                AgentType.PI,
            )
        return {**state, "analysis_state": analysis_state, "integration_next": "gate"}

    def _after_integration(self, state: WorkflowState) -> str:
        if state.get("_resume_loop_target") == "run_budget_gate":
            return "budget_gate"
        return "gate" if state.get("integration_next") == "gate" else "stop"
