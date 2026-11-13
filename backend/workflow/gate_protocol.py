"""Workflow-level Phase 1 gate helpers (nonlegacy only)."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from backend.models.schemas import AnalysisState, GateDecision, TaskStatus
from backend.constants import LlmFailureAction
from backend.services.escalations import (
    answer_digest,
    build_safe_escalation,
    escalation_from_question,
    open_escalation,
    timer_remaining_seconds,
    utcnow,
)
from backend.services.gate_decisions import (
    effective_gate_mandate,
    gate_context,
)
from backend.services.research_mandate import (
    early_stop_detail,
    evaluate_predecision_triggers,
)
from backend.utils.llm_client import UpstreamExhaustedError

logger = logging.getLogger(__name__)


def decision_gate_context(state: AnalysisState, gate: str) -> Dict[str, Any]:
    context = dict(gate_context(state, gate))
    context["mandate"] = effective_gate_mandate(state, gate)
    return context


def predecision_trigger(state: AnalysisState, gate: str) -> Optional[Dict[str, Any]]:
    mandate = effective_gate_mandate(state, gate)
    return evaluate_predecision_triggers(state, gate, mandate)


def early_stop_trigger(
    state: AnalysisState, gate: str, action: Dict[str, Any],
) -> Optional[str]:
    from backend.workflow.direction_coverage import (
        active_batch_has_unattempted_directions,
        active_batch_incomplete,
        completed_innovation_direction_keys,
        selected_direction_keys,
    )
    from backend.utils.direction_payload import investigated_direction_texts
    from backend.utils.direction_payload import normalize_direction_text

    selected = set(selected_direction_keys(state))
    selected |= set(selected_direction_keys(
        state, directions=list(state.active_direction_batch or []),
    ))
    for text in investigated_direction_texts(state):
        key = normalize_direction_text(text)
        if key:
            selected.add(key)
    completed = set(completed_innovation_direction_keys(state))
    return early_stop_detail(
        gate=gate,
        action=action,
        selected_keys=selected,
        completed_keys=completed,
        active_batch_incomplete=active_batch_incomplete(state),
        active_batch_has_unattempted=active_batch_has_unattempted_directions(state),
    )


async def call_gate_model(
    workflow,
    state: AnalysisState,
    gate: str,
    context: Dict[str, Any],
) -> Optional[GateDecision]:
    pi = getattr(workflow, "pi_agent", None)
    if pi is None:
        return None
    while True:
        try:
            if gate in {"plan_review", "plan_revision"}:
                return await pi.review_bioinfo_plan(
                    state, state.current_plan,
                    int(context.get("round_number", state.current_round)),
                    gate_context=context,
                )
            if gate == "annotation":
                ann = state.annotation_state
                return await pi.review_cluster_annotations(
                    state,
                    {},
                    str(getattr(ann, "tissue", "") or ""),
                    str(getattr(ann, "organism", "") or ""),
                    gate_context=context,
                )
            if gate == "direction":
                return await pi.select_best_directions(
                    state, gate_context=context,
                )
            if gate == "integration":
                report = (
                    state.integration_reports[-1]
                    if state.integration_reports else ""
                ) or state.integrated_report or ""
                return await pi.select_integration_directions(
                    state,
                    list(state.integration_gate_candidates or []),
                    report,
                    gate_context=context,
                )
            if gate == "round_acceptance":
                return await pi.review_round_acceptance(
                    state, gate_context=context,
                )
        except UpstreamExhaustedError as exc:
            if getattr(exc, "failure_kind", "") in (
                "parse_error", "tool_protocol_failure",
            ):
                logger.warning(
                    "[%s] gate %s model output invalid: %s",
                    getattr(workflow, "session_id", ""), gate, exc,
                )
                return None
            action = await workflow._wait_for_llm_intervention(
                exc, f"gate_{gate}", state,
            )
            if action == LlmFailureAction.RETRY:
                continue
            if action == LlmFailureAction.TERMINATE:
                from backend.workflow.helpers import WorkflowTerminatedError

                raise WorkflowTerminatedError(
                    f"User terminated the {gate} gate after LLM failure"
                ) from exc
            return None
        return None


def escalation_for_decision(
    state: AnalysisState,
    gate: str,
    context: Dict[str, Any],
    decision: Optional[GateDecision],
    *,
    hard_trigger: Optional[Dict[str, Any]] = None,
    reason: str = "",
) -> Any:
    mandate = context["mandate"]
    if decision is not None and decision.outcome == "escalate" and decision.question:
        row = escalation_from_question(
            state, gate, decision.question,
            mandate=mandate,
            context=context,
            hard_trigger=hard_trigger["code"] if hard_trigger else None,
            proposed_category=decision.proposed_category,
            recommendation=decision.action or None,
        )
        if row is not None:
            return row
    recommendation = (
        decision.action if decision is not None and decision.outcome == "decide"
        else None
    )
    if decision is not None and not decision.rationale and reason:
        decision = decision.model_copy(update={"rationale": reason})
    why = (
        (decision.rationale if decision is not None else "")
        or (hard_trigger or {}).get("detail", "")
        or reason
        or f"The {gate} gate requires the PI's decision."
    )
    question_text = (
        decision.question.text
        if decision is not None and decision.question is not None
        else f"The {gate.replace('_', ' ')} gate needs the PI's decision."
    )
    if hard_trigger:
        why = (
            f"{hard_trigger.get('detail', '')} {why}"
        ).strip()
    return build_safe_escalation(
        state, gate,
        reason=reason or "gate_policy",
        recommendation=recommendation,
        hard_trigger=hard_trigger["code"] if hard_trigger else None,
        mandate=mandate,
        context=context,
        proposed_category=(
            decision.proposed_category if decision is not None else None
        ),
        why_asking=why,
        question_text=question_text,
    )


async def publish_gate_question(
    workflow,
    state: AnalysisState,
    gate: str,
    row,
    *,
    change_type: str = "gate_protocol_ready",
) -> None:
    """Acknowledge the question before making its cached projection actionable.

    Readiness is an acknowledgement, not a second pending write. Restart may
    reload ready=False and safely republish the same durable question. Callers
    send the ready projection outside their rollback block, so a later answer
    cannot be undone by failure of a second publication save.
    """
    from backend.services.gate_decisions import (
        gate_context,
        mark_gate_protocol_ready,
    )

    context = gate_context(state, gate)
    mark_gate_protocol_ready(state, gate, ready=False)
    await workflow._send_state_sync(
        state, "gate_preparing_committed", raise_on_save_error=True,
    )
    mark_gate_protocol_ready(
        state, gate, ready=True,
        escalation_id=row.id,
        question_revision=row.question_revision,
        instance_id=row.gate_instance_id or context.get("instance_id"),
    )


async def republish_gate_question(workflow, state, gate, row, transaction):
    """Commit a changed question atomically, then publish its ready projection."""
    try:
        await publish_gate_question(workflow, state, gate, row)
    except BaseException:
        transaction.rollback()
        raise
    await workflow._send_state_sync(state, "gate_escalation_reopened", persist=False)


async def wait_for_escalation_or_pause(
    workflow,
    gate_event: asyncio.Event,
    state: AnalysisState,
    row,
) -> str:
    """Wait for gate signal, pause transition, deadline, or durable resolution."""
    while True:
        if row.status != "open":
            return "resolved"
        context = gate_context(state, row.gate or "")
        if context.get("terminal_recorded") or context.get("presentation_resolved"):
            return "resolved"
        if state.status == TaskStatus.PAUSED:
            await workflow._pause_event.wait()
            return "paused"
        remaining = timer_remaining_seconds(row)
        timeout = remaining if remaining is not None else None
        gate_task = asyncio.create_task(gate_event.wait())
        pause_task = asyncio.create_task(workflow._pause_transition_event.wait())
        try:
            done, pending = await asyncio.wait(
                {gate_task, pause_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in (gate_task, pause_task):
                if not task.done():
                    task.cancel()
        if gate_event.is_set():
            return "signaled"
        if workflow._pause_transition_event.is_set():
            return "paused"
        if not done:
            return "timeout"
        await asyncio.sleep(0)
    return "timeout"


async def send_decision_notice(workflow, record) -> None:
    if record is None or getattr(record, "actor", None) != "co_pi":
        return
    content = {
        "gate": record.gate,
        "round_number": record.round_number,
        "stage": record.stage,
        "rationale": (record.rationale or "")[:280],
        "decision_id": record.id,
        "mode": record.mode,
        "mandate_version": record.mandate_version,
        "delegated_by": record.delegated_by,
        "record": record.model_dump(mode="json"),
    }
    await workflow._send_message("co_pi_gate_decision", content, None)
