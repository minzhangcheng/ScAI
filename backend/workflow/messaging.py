"""WebSocket messaging and state-sync helpers."""
import asyncio
import logging
from typing import Any, List, Optional, TYPE_CHECKING

from ..agents.supervisor_agent import SupervisorEvalResult
from ..models.schemas import AgentType, AnalysisStep, AnalysisState, WebSocketMessage
from ..services.state_transaction import (
    durable_state_commit_confirmed,
    mark_state_commit_confirmed,
)
from ..utils.asyncio_tasks import await_with_deferred_cancellation

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

async def _force_state_write(callback, state):
    """Drain the owned write and distinguish cancellation after a positive receipt."""
    task = asyncio.ensure_future(callback(state, force=True))
    try:
        saved = await await_with_deferred_cancellation(task)
    except asyncio.CancelledError as exc:
        durable = False
        if task.done() and not task.cancelled():
            failure = task.exception()
            if failure is None:
                durable = task.result() is True
            else:
                # A callback that lost only its caller confirms its own write.
                durable = durable_state_commit_confirmed(failure)
        if durable:
            mark_state_commit_confirmed(exc)
        raise
    if saved is not True:
        raise RuntimeError("State callback did not acknowledge persistence")


class MessagingMixin:
    """Mixin providing messaging and state-sync methods.

    These methods are mixed into SingleCellAnalysisWorkflow and rely on
    self.message_callback, self.state_callback, self.session_id (declared in core).
    """

    async def _send_message(self, msg_type: str, content: Any, agent: Optional[AgentType] = None):
        """Send message through callback"""
        if self.message_callback:
            msg = WebSocketMessage(
                type=msg_type,
                agent=agent,
                content=content
            )
            try:
                await self.message_callback(msg)
            except Exception as e:
                logger.exception("[Workflow] Failed to send message")

    async def _send_state_sync(
        self,
        analysis_state: AnalysisState,
        change_type: str,
        *,
        raise_on_save_error: bool = False,
        persist: bool = True,
    ):
        """Send unified state synchronization message after state changes"""
        # Increment version for synchronization
        from backend.constants import StateSyncChangeType

        if persist and change_type != StateSyncChangeType.RUNTIME_PERSISTENCE_COMMITTED.value:
            from backend.services.run_budget import heartbeat, start_active_clock

            # Publication/idle syncs are not execution. Starting the wall
            # clock here charged completed, failed, paused and gate-waiting
            # sessions for time in which no work ran.
            if str(getattr(analysis_state.status, "value", analysis_state.status)) == "running":
                start_active_clock(analysis_state)
                heartbeat(analysis_state)
            await analysis_state.increment_version()

        from backend.services.escalations import acknowledge_host_questions, host_question_ready

        publishing_host_question = any(
            row.status == "open"
            and (row.result_summary or {}).get("subcontext") in {
                "run_budget", "integration_conclusion_readiness",
            }
            and not host_question_ready(row)
            for row in analysis_state.escalations or []
        )
        require_ack = raise_on_save_error or publishing_host_question
        committed = False
        cancellation = None
        if persist and self.state_callback:
            try:
                if require_ack:
                    await _force_state_write(self.state_callback, analysis_state)
                    committed = True
                else:
                    await self.state_callback(analysis_state)
            except asyncio.CancelledError as exc:
                if not durable_state_commit_confirmed(exc):
                    raise
                committed = True
                cancellation = exc
            except Exception:
                logger.exception(f"[{self.session_id}] State callback failed")
                if require_ack:
                    raise
        elif persist and require_ack:
            raise RuntimeError("No state callback is available for persistence")

        try:
            if persist and publishing_host_question:
                from backend.state import sessions

                current = sessions.get(str(analysis_state.id))
                if current is not None and current is not analysis_state:
                    raise RuntimeError("The host-question owner changed during publication")
                acknowledge_host_questions(analysis_state)
            await self._publish_state_sync(analysis_state, change_type)
        except BaseException as exc:
            if committed:
                mark_state_commit_confirmed(exc)
            raise

        if cancellation is not None:
            raise cancellation

    async def _publish_state_sync(self, analysis_state, change_type):
        """Publish the projection after the durable owner has acknowledged the save."""
        from backend.services.escalations import escalation_projection

        if self.message_callback:
            open_row = next(
                (
                    row for row in (analysis_state.escalations or [])
                    if row.status == "open"
                ),
                None,
            )
            sync_msg = WebSocketMessage(
                type="state_sync",
                agent=None,
                content={
                    "change_type": change_type,
                    "version": analysis_state.state_version,
                    "status": analysis_state.status.value,
                    "current_round": analysis_state.current_round,
                    "analysis_phase": analysis_state.analysis_phase,
                    "timestamp": analysis_state.last_sync_timestamp.isoformat(),
                    "unresolved_errors": len(analysis_state.get_unresolved_errors()),
                    "wait_input_reason": analysis_state.wait_input_reason,
                    "llm_failure_info": analysis_state.llm_failure_info,
                    "agent_disabled_info": analysis_state.agent_disabled_info,
                    "species_input_info": analysis_state.species_input_info,
                    "gate_protocol": analysis_state.public_gate_protocol(live=True),
                    "round_loop_public": analysis_state.public_loop_projection(),
                    "plan_read_only": analysis_state.public_loop_projection().get(
                        "read_only"
                    ),
                    "plan_format": analysis_state.plan_format,
                    "plan_versions": analysis_state._bounded_plan_version_projection(),
                    "batch_reviews": analysis_state._bounded_batch_review_projection(),
                    "cohort_declarations": analysis_state._bounded_cohort_projection(),
                    "batch_summaries": analysis_state.batch_summaries(),
                    "batch_review_public": (
                        analysis_state.public_batch_review_projection()
                    ),
                    "mid_batch_public": (
                        analysis_state.public_mid_batch_park_projection()
                    ),
                    "unified_activity": analysis_state.public_loop_projection().get(
                        "phase"
                    ),
                    "unified_review_history": (
                        __import__(
                            "backend.services.review_history",
                            fromlist=["bounded_review_projection"],
                        ).bounded_review_projection(
                            analysis_state,
                            lineage_id=analysis_state.restore_branch_id or "main",
                            limit=8,
                        )
                    ),
                    "gate_decision_records": [
                        record.model_dump(mode="json")
                        for record in analysis_state.gate_decision_records
                    ],
                    "open_escalation": (
                        escalation_projection(analysis_state, open_row) if open_row else None
                    ),
                    "escalations": [
                        escalation_projection(analysis_state, row)
                        for row in (analysis_state.escalations or [])[-50:]
                    ],
                    "snapshot_failure": analysis_state.snapshot_failure,
                    "snapshot_transaction": analysis_state.snapshot_transaction,
                    "runtime_persistence": dict(
                        analysis_state.runtime_persistence or {}
                    ),
                    "integrated_report_generation_id": (
                        analysis_state.integrated_report_state.published.generation_id
                        if analysis_state.integrated_report_state.published
                        else None
                    ),
                    "integrated_report_publication_revision": (
                        analysis_state.integrated_report_state.published.publication_revision
                        if analysis_state.integrated_report_state.published
                        else 0
                    ),
                    "pending_integrated_report_generation_id": (
                        analysis_state.integrated_report_state.pending.generation_id
                        if analysis_state.integrated_report_state.pending
                        else None
                    ),
                }
            )
            try:
                await self.message_callback(sync_msg)
            except Exception as e:
                logger.exception(f"[{self.session_id}] Failed to send state sync")

    async def _agent_message_callback(self, msg_type: str, content: str):
        """Callback for agent messages"""
        await self._send_message(msg_type, content, AgentType.BIOINFORMATICS)

    async def _supervisor_message_callback(self, msg_type: str, content: str):
        """Callback for supervisor agent messages"""
        await self._send_message(msg_type, content, AgentType.SUPERVISOR)

    async def _technique_message_callback(self, msg_type: str, content: str):
        """Callback for technique agent messages"""
        await self._send_message(msg_type, content, AgentType.TECHNIQUE)

    async def _supervisor_handoff_callback(self, request: dict):
        """Generate one run handoff; fail-open when Supervisor is unavailable."""
        if not self.ensure_agent_ready("supervisor"):
            return None
        try:
            step_ids = {str(value) for value in (request.get("step_ids") or [])}
            records = []
            for record in self.supervisor_agent.supervision_log:
                if not getattr(record, "analysis_step_id", None):
                    continue
                if str(record.analysis_step_id) not in step_ids:
                    continue
                records.append({
                    "step_id": record.analysis_step_id,
                    "execution_id": record.execution_id,
                    "step_number": record.step_number,
                    "step_type": record.step_type,
                    "code": (record.code or "")[-2000:],
                    "code_output": (record.code_output or "")[-2000:],
                    "code_error": (record.code_error or "")[-1200:],
                    "agent_reasoning": (record.agent_reasoning or "")[:1200],
                    "technical_issues": list(record.technical_issues or [])[:12],
                })
            return await self.supervisor_agent.generate_run_handoff({
                **request,
                "records": records,
            })
        except Exception:
            logger.warning("[Workflow] Supervisor handoff failed open", exc_info=True)
            return None

    async def _supervisor_callback(self, step: AnalysisStep, figures: Optional[List[str]] = None) -> SupervisorEvalResult:
        """Bridge bioinformatics agent's supervisor_callback to SupervisorAgent."""
        if not self.ensure_agent_ready("supervisor"):
            return SupervisorEvalResult()
        try:
            return await self.supervisor_agent.evaluate_step(step, figures or [])
        except Exception as e:
            logger.warning(f"[{self.session_id}] Supervisor callback failed: {e}")
            return SupervisorEvalResult()
