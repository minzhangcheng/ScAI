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
    gate_presentation_deadline,
    gate_presentation_remaining,
    publish_gate_presentation,
)
from backend.services.research_mandate import (
    early_stop_detail,
    evaluate_predecision_triggers,
)
from backend.utils.llm_client import UpstreamExhaustedError

logger = logging.getLogger(__name__)

#: How long a gate may stay blocked behind a Pause before the wait reports it
#: once.  It keeps waiting: a slow durable save must never be mistaken for
#: progress, and no answer or timer may be consumed while it runs.
PAUSE_WAIT_DIAGNOSTIC_SECONDS = 30.0
#: Yield interval while the pause event is already set but the landing or
#: rollback has not cleared the pause condition yet.
PAUSE_LANDING_YIELD_SECONDS = 0.1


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
                decision = await pi.select_best_directions(
                    state, gate_context=context,
                )
                if decision is not None and decision.outcome == "decide":
                    from backend.models.schema_parts.gate_decisions import (
                        EscalationOption, GateDecision,
                    )
                    from backend.services.independent_review import (
                        ledger_summary, review_decision, review_is_agreement,
                        review_metadata, review_question,
                    )

                    mandate = context.get("mandate")
                    report = getattr(state, "exploration_report", None)
                    candidates = list(
                        getattr(report, "research_direction_candidates", None)
                        or []
                    )
                    baseline = {
                        "action": dict(getattr(decision, "action", None) or {}),
                        "claim_ids": list(
                            getattr(decision, "claim_ids", None) or []
                        ),
                        "rationale": str(
                            getattr(decision, "rationale", "") or ""
                        ),
                    }
                    decision_action = dict(
                        getattr(decision, "action", None) or {}
                    )
                    review = await review_decision(
                        workflow,
                        state,
                        kind="direction",
                        proposal=baseline,
                        rationale=str(
                            getattr(decision, "rationale", "") or ""
                        ),
                        gate="direction",
                        gate_instance_id=context.get("instance_id"),
                        round_number=int(
                            context.get("round_number", state.current_round) or 0
                        ),
                        stage=str(context.get("stage") or ""),
                        mandate=mandate,
                        source_record_ids=list(
                            getattr(decision, "claim_ids", None) or []
                        ),
                        ledger_summary=ledger_summary(state),
                        extra={
                            # Preserve every candidate considered by the
                            # decision. The reviewer service fails closed if
                            # the complete structural payload cannot fit.
                            "direction_candidates": candidates,
                            "selected_directions": list(
                                decision_action.get("selections") or []
                            ),
                            "rejected_directions": list(
                                decision_action.get("rejected_directions") or []
                            ),
                        },
                        owner_cursor={
                            "candidates": candidates,
                            "ledger": ledger_summary(state),
                            "decision_action": decision_action,
                            "question_revision": context.get("question_revision"),
                        },
                    )
                    if review is None:
                        return decision
                    if review_is_agreement(review):
                        return decision.model_copy(update=review_metadata(review))
                    proposal_action = dict(decision_action)
                    options = [
                        EscalationOption(
                            label="Accept the co-PI direction proposal",
                            description=(
                                "Select the same directions the co-PI proposed."
                            ),
                            action=proposal_action,
                        ),
                        EscalationOption(
                            label="Select no new directions",
                            description=(
                                "Close direction selection without starting a "
                                "new direction; existing results are retained."
                            ),
                            action={"action": "select", "selections": []},
                        ),
                        EscalationOption(
                            label="Request a supplementary direction check",
                            description=(
                                "Ask for a bounded supplementary check before "
                                "selecting directions."
                            ),
                            action={
                                "action": "supplementary",
                                "request_text": (
                                    "Recheck the direction candidates and the "
                                    "reviewer's issues before selecting."
                                ),
                            },
                        ),
                    ]
                    return GateDecision(
                        gate="direction",
                        outcome="escalate",
                        rationale=(
                            "Independent review did not agree; the user decides."
                        ),
                        proposed_category=decision.proposed_category,
                        **review_metadata(review),
                        question=review_question(
                            text=(
                                "The independent reviewer did not agree with the "
                                "co-PI's direction decision. How should direction "
                                "selection proceed?"
                            ),
                            options=options,
                            record=review,
                            impact=(
                                "Accepting starts the proposed direction work; "
                                "selecting none may end direction discovery."
                            ),
                        ),
                    )
                return decision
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
            if getattr(decision, "independent_review_id", None):
                row.result_summary = {
                    **(row.result_summary or {}),
                    "independent_review_id": decision.independent_review_id,
                    "reviewer_verdict": decision.reviewer_verdict,
                }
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
    trigger_code = str((hard_trigger or {}).get("code") or "")
    host_options = None
    if gate == "round_acceptance" and trigger_code in {
        "conclusion_not_ready", "core_claim_contradiction",
    }:
        host_options = [
            {
                "label": "Continue with the disclosed limitation",
                "description": (
                    "Records the user's authority to continue while the "
                    "readiness/contradiction disclosure remains unresolved. "
                    "The claim/result content is not rewritten."
                ),
                "action": {"action": "continue", "has_input": False},
            },
            {
                "label": "Request supplementary analysis",
                "description": (
                    "Spend one bounded supplementary request before the next "
                    "round, without changing claim status here."
                ),
                "action": {
                    "action": "supplementary",
                    "request_text": (
                        "Address the disclosed conclusion-readiness or core-claim "
                        "contradiction before the next direction round."
                    ),
                },
            },
            {
                "label": "Stop and report stored results",
                "description": (
                    "Retains the unresolved disclosure in the stored report."
                ),
                "action": {"action": "stop"},
            },
        ]
        question_text = (
            "The round cannot be accepted autonomously because "
            + (
                "its conclusion readiness is incomplete."
                if trigger_code == "conclusion_not_ready"
                else "a core claim has an attributed contradiction."
            )
            + " How should the round gate proceed?"
        )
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
        options=host_options,
    )


def attach_trigger_context(state: AnalysisState, row, trigger) -> None:
    if row is None or not trigger:
        return
    row.result_summary = {
        **(row.result_summary or {}),
        "trigger_code": str(trigger.get("code") or ""),
        "trigger_detail": str(trigger.get("detail") or "")[:1800],
        "trigger_details": list(trigger.get("all_details") or [])[:40],
    }
    if str(trigger.get("code") or "") == "core_claim_contradiction":
        from backend.services.ledger_triggers import attach_trigger_escalation
        from backend.services.lineage_visibility import current_lineage_id

        attach_trigger_escalation(
            state,
            str(getattr(row, "id", "") or ""),
            round_number=int(getattr(row, "round_number", 0) or 0),
            lineage_id=current_lineage_id(state),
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
        publish_gate_presentation,
    )

    context = gate_context(state, gate)
    if gate in ("plan_review", "plan_revision"):
        # Nonlegacy expiry is owned by the escalation row's timer; the
        # presentation itself never expires on the client, so no countdown
        # origin can answer it.  The identity below is what the user saw.
        # The trigger material and question revision are passed here so a
        # cold-side republish (``plan_gate_presentation_spec``) rebuilds the
        # exact same ``presentation_prepared_key`` and keeps the frozen
        # deadline instead of restarting the clock (A03/A13).
        hard = bool(
            getattr(row, "category", "") in ("hard", "authority")
            or getattr(row, "hard_trigger", None)
        )
        reason = str(
            getattr(row, "hard_trigger", "")
            or getattr(row, "category", "")
            or ""
        )
        publish_gate_presentation(
            state,
            gate,
            wait_seconds=-1,
            plan_id=(
                str(context.get("plan_id") or "")
                or str(getattr(row, "plan_id", "") or "")
            ),
            hard_wait=hard,
            hard_wait_reason=reason,
            trigger={"code": reason, "detail": ""} if hard else None,
            question_revision=row.question_revision,
        )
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


def publish_gate_identity(
    state: AnalysisState,
    gate: str,
    *,
    wait_seconds: int,
    plan_id: Any = None,
) -> Dict[str, Any]:
    """Publish the server-owned presentation for a legacy native gate.

    The caller embeds the returned identity in the gate message; answers must
    carry it back, and the deadline (not a client countdown) owns expiry.
    """
    publish_gate_presentation(
        state,
        gate,
        wait_seconds=int(wait_seconds),
        plan_id=plan_id,
    )
    context = gate_context(state, gate)
    return {
        "gate_instance_id": context.get("instance_id"),
        "presentation_revision": context.get("presentation_revision"),
        "plan_id": context.get("presentation_plan_id"),
        "deadline_at": gate_presentation_deadline(state, gate),
        "remaining_seconds": gate_presentation_remaining(state, gate),
        "wait_seconds": int(wait_seconds),
        "origin_required": True,
    }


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
        if pause_in_progress(workflow, state):
            await wait_until_resumed(workflow, state)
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
        if pause_in_progress(workflow, state):
            # An ordinary answer/timer signal that arrived while the Pause was
            # landing or in force is deferred.  Report "paused" immediately so
            # the caller waits for Resume and re-arms the frozen timer before
            # any signal or expiry can be consumed.
            return "paused"
        if gate_event.is_set():
            return "signaled"
        if not done:
            return "timeout"
        await asyncio.sleep(0)
    return "timeout"


def pause_in_progress(workflow, state: AnalysisState) -> bool:
    """True while the session Pause is landing or still in force.

    ``pre_pause_status`` is persisted restart bookkeeping (which WAITING state
    to restore); it is not evidence that a Pause is active.  Treating it as one
    made waiters spin on an already-set ``_pause_event`` and froze the backend.
    The in-memory landing marker, set synchronously by the Pause route before
    it freezes the clock, owns the landing window instead.  A set transition
    event is pause authority in its own right: only a durable Resume (or the
    explicit rollback) clears it.
    """
    transition = getattr(workflow, "_pause_transition_event", None)
    return bool(
        getattr(state, "status", None) == TaskStatus.PAUSED
        or getattr(workflow, "_pause_landing", False)
        or (transition is not None and transition.is_set())
    )


def clear_pause_markers(
    state: AnalysisState,
    workflow=None,
    *,
    clear_pre_pause_status: bool = True,
) -> None:
    """Clear the in-memory landing marker and a stale persisted pause field."""
    if clear_pre_pause_status:
        state.pre_pause_status = None
    if workflow is not None:
        workflow._pause_landing = False


async def wait_until_resumed(workflow, state: AnalysisState) -> None:
    """Yield until the Pause has landed and a durable Resume released it.

    An already-set ``_pause_event`` must never be awaited in a loop: that
    returns immediately without yielding and blocks the whole event loop.  The
    landing/rollback window therefore sleeps, and a wait that stays paused past
    the diagnostic threshold is logged once without being treated as progress.
    """
    if not pause_in_progress(workflow, state):
        return
    pause_event = getattr(workflow, "_pause_event", None)
    loop = asyncio.get_running_loop()
    started = loop.time()
    reported = False
    while pause_in_progress(workflow, state):
        elapsed = loop.time() - started
        if not reported and elapsed >= PAUSE_WAIT_DIAGNOSTIC_SECONDS:
            reported = True
            logger.error(
                "[%s] Pause has not released this gate after %.0fs; it stays "
                "paused and will not consume an answer or start a timer.",
                getattr(workflow, "session_id", ""),
                elapsed,
            )
        if pause_event is not None and not pause_event.is_set():
            timeout = (
                None
                if reported
                else max(0.0, PAUSE_WAIT_DIAGNOSTIC_SECONDS - elapsed)
            )
            try:
                await asyncio.wait_for(pause_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
        else:
            # The event is already set but the pause is still landing or
            # rolling back: yield instead of spinning on it.
            await asyncio.sleep(PAUSE_LANDING_YIELD_SECONDS)


async def wait_for_gate_presentation_or_pause(
    workflow,
    gate_event: asyncio.Event,
    state: AnalysisState,
    gate: str,
) -> str:
    """Wait on the persisted presentation deadline, Pause, or a gate signal.

    The deadline was frozen when the presentation was published; nothing here
    adds a grace period.  A Pause that lands while the clock runs suspends the
    clock and this wait blocks until Resume re-arms the same remainder.
    """
    transition = getattr(workflow, "_pause_transition_event", None)
    while True:
        # Pause owns every ordinary gate signal: even an already-set answer or
        # timer event must wait for a durable Resume (or the explicit Pause
        # rollback).  Stop/cancel/withdraw are lifecycle paths, not this event.
        if pause_in_progress(workflow, state):
            await wait_until_resumed(workflow, state)
            if gate_event.is_set():
                return "signaled"
            continue
        if gate_event.is_set():
            return "signaled"
        remaining = gate_presentation_remaining(state, gate)
        timeout = None if remaining is None else max(0.0, float(remaining))
        waiters = [asyncio.create_task(gate_event.wait())]
        pause_task = (
            asyncio.create_task(transition.wait())
            if transition is not None and not transition.is_set()
            else None
        )
        if pause_task is not None:
            waiters.append(pause_task)
        try:
            done, pending = await asyncio.wait(
                waiters,
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in waiters:
                if not task.done():
                    task.cancel()
        if pause_in_progress(workflow, state):
            # The Pause landed while this wait was scheduled.  Its release,
            # not the signal, decides when the answer may be consumed.
            await wait_until_resumed(workflow, state)
            if gate_event.is_set():
                return "signaled"
            continue
        if gate_event.is_set():
            return "signaled"
        if not done:
            return "timeout"
        await asyncio.sleep(0)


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
