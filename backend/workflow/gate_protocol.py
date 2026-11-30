"""Workflow-level Phase 1 gate helpers (nonlegacy only)."""
from __future__ import annotations

import asyncio
import copy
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
    PRESENTATION_EXPIRED,
    PRESENTATION_HARD_WAIT,
    PRESENTATION_MANUAL,
    PRESENTATION_NO_WAIT,
    PRESENTATION_PAUSED,
    PRESENTATION_RUNNING,
    PRESENTATION_UNVERIFIABLE,
    effective_gate_mandate,
    gate_context,
    gate_presentation_deadline,
    gate_presentation_remaining,
    presentation_prepared_key,
    presentation_timing_status,
    publish_gate_presentation,
)
from backend.services.research_mandate import (
    early_stop_detail,
    evaluate_predecision_triggers,
)
from backend.services.gate_presentation import plan_question_trigger, sample_conflict_hints
from backend.services.state_transaction import durable_state_commit_confirmed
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
    budget_refused_supplementary: Optional[str] = None,
    supplementary_blocked: bool = False,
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
        authority_question=decision.question if decision else None,
        question_text=question_text,
        options=host_options,
        budget_refused_supplementary=budget_refused_supplementary,
        supplementary_blocked=supplementary_blocked,
    )


def attach_trigger_context(state: AnalysisState, row, trigger) -> None:
    if row is None or not trigger:
        return
    from backend.services.research_mandate import presented_acknowledgements

    row.presented_acknowledgements = presented_acknowledgements(trigger)
    row.acknowledgement_question_revision = row.question_revision
    row.result_summary = {
        **(row.result_summary or {}),
        "trigger_code": str(trigger.get("code") or ""),
        "trigger_detail": str(trigger.get("detail") or "")[:1800],
        "trigger_details": list(trigger.get("all_details") or [])[:40],
        "trigger_reasons": list(trigger.get("reasons") or []),
    }
    if trigger.get("code") == "core_claim_contradiction" or any(
        reason["code"] == "core_claim_contradiction" for reason in trigger.get("reasons") or []
    ):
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

    The ready flag and clock share the row's durable write. While the write
    is pending the live projection and answer routes hold back the question.
    Callers send the ready notification after this function returns.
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
        trigger = plan_question_trigger(row)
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
            hard_wait=bool(trigger),
            hard_wait_reason=reason,
            trigger=trigger,
            question_revision=row.question_revision,
        )
    from backend.services.unattended_policy import arm
    arm(state, row)
    with row.publishing():
        mark_gate_protocol_ready(
            state, gate, ready=row.status == "open",
            escalation_id=row.id,
            question_revision=row.question_revision,
            instance_id=row.gate_instance_id or context.get("instance_id"),
        )
        await workflow._send_state_sync(
            state, "gate_preparing_committed", raise_on_save_error=True,
        )


def gate_presentation_identity(
    state: AnalysisState,
    gate: str,
    *,
    wait_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    """The identity and provenance every gate message carries.

    ``state_version`` lets the client reject a presentation older than the one
    it already knows; ``lineage_id`` keeps a message from another branch from
    being rendered in this session (plan §6.3).
    """
    context = gate_context(state, gate)
    from backend.services.research_mandate import blocking_reasons

    if wait_seconds is None:
        raw_wait = context.get("wait_seconds")
        try:
            wait_seconds = int(raw_wait) if raw_wait is not None else None
        except (TypeError, ValueError):
            wait_seconds = None
    return {
        "gate": gate,
        "gate_instance_id": context.get("instance_id"),
        "instance_id": context.get("instance_id"),
        "presentation_revision": context.get("presentation_revision"),
        "plan_id": context.get("presentation_plan_id") or context.get("plan_id"),
        "deadline_at": gate_presentation_deadline(state, gate),
        "remaining_seconds": gate_presentation_remaining(state, gate),
        "wait_seconds": wait_seconds,
        "origin_required": True,
        "hard_wait": bool(context.get("hard_wait")),
        "hard_wait_reason": str(context.get("hard_wait_reason") or ""),
        "trigger_code": str(context.get("trigger_code") or ""),
        "trigger_detail": str(context.get("trigger_detail") or "")[:1800],
        "reasons": blocking_reasons(state, {**context, "gate": gate}),
        "sample_conflicts": sample_conflict_hints(state, gate),
        "timing_source": str(context.get("timing_source") or ""),
        "state_version": int(getattr(state, "state_version", 0) or 0),
        "lineage_id": str(getattr(state, "restore_branch_id", None) or "main"),
        "identity": {
            "gate": gate,
            "instance_id": context.get("instance_id"),
            "presentation_revision": context.get("presentation_revision"),
            "plan_id": context.get("presentation_plan_id") or context.get("plan_id"),
            "state_version": int(getattr(state, "state_version", 0) or 0),
            "lineage_id": str(
                getattr(state, "restore_branch_id", None) or "main"
            ),
        },
    }


def publish_gate_identity(
    state: AnalysisState,
    gate: str,
    *,
    wait_seconds: int,
    plan_id: Any = None,
    supplement_id: Optional[str] = None,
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
        supplement_id=supplement_id,
    )
    return gate_presentation_identity(state, gate, wait_seconds=int(wait_seconds))


def _presentation_seen_markers(workflow) -> set:
    seen = getattr(workflow, "_native_presentation_seen", None)
    if not isinstance(seen, set):
        seen = set()
        try:
            setattr(workflow, "_native_presentation_seen", seen)
        except (AttributeError, TypeError):
            pass
    return seen


def _native_presentation_key(
    state: AnalysisState,
    gate: str,
    *,
    wait_seconds: int,
    plan_id: Optional[str],
    hard_wait: bool,
    hard_wait_reason: str,
    trigger: Optional[Dict[str, Any]],
    question_revision: Optional[int],
    supplement_id: Optional[str],
) -> str:
    context = gate_context(state, gate)
    return presentation_prepared_key(
        gate=gate,
        plan_id=str(plan_id or context.get("plan_id") or ""),
        round_number=int(context.get("round_number") or 0),
        stage=str(context.get("stage") or ""),
        wait_seconds=int(wait_seconds),
        hard_wait=bool(hard_wait),
        hard_wait_reason=str(hard_wait_reason or ""),
        trigger=trigger,
        question_revision=question_revision,
        supplement_id=(
            supplement_id
            if supplement_id is not None
            else context.get("presentation_supplement_id")
        ),
    )


async def publish_native_presentation(
    workflow,
    state: AnalysisState,
    gate: str,
    *,
    wait_seconds: int,
    material: Optional[Dict[str, Any]] = None,
    reuse: bool = True,
    plan_id: Optional[str] = None,
    hard_wait: bool = False,
    hard_wait_reason: str = "",
    trigger: Optional[Dict[str, Any]] = None,
    question_revision: Optional[int] = None,
    supplement_id: Optional[str] = None,
    change_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Publish one native presentation durably before its message is sent.

    The single owner of "publish then persist then announce" for the native
    gates (plan, annotation, direction/round, integration).  ``reuse=True``
    keeps an existing frozen clock for a running gate: an untrustworthy
    finite clock becomes a manual wait, and a clock that expired while this
    workflow was not running becomes a manual wait too (D1).  A save failure
    rolls the publication (and the state it touched) back and raises, so no
    message is ever sent for a presentation that is not durable.
    """
    source = material or {}
    if plan_id is None:
        plan_id = source.get("plan_id")
    if trigger is None:
        trigger = source.get("trigger")
    if question_revision is None:
        question_revision = source.get("question_revision")
    if supplement_id is None:
        supplement_id = source.get("supplement_id")

    context_now = gate_context(state, gate)
    # §7.2.2: a display retired by an admitted supplementary request is not
    # re-presented while that request still owns the outcome.  Minting a new
    # revision here would let the user answer next to work that is running and
    # would strand the request; the gate keeps the retired identity and waits.
    from backend.services.supplementary_authority import (
        presentation_retired, retirement_of, successor_published,
    )

    if presentation_retired(context_now):
        retired = retirement_of(context_now) or {}
        retired_id = str(retired.get("request_id") or "")
        successor_for_retired = bool(
            retired_id and str(supplement_id or "") == retired_id
        )
        if (
            retired_id
            and not successor_for_retired
            and not successor_published(context_now, retired_id)
        ):
            return gate_presentation_identity(
                state, gate, wait_seconds=context_now.get("wait_seconds"),
            )
    if not hard_wait and not question_revision:
        from backend.services.gate_decisions import native_human_reason

        if reason := native_human_reason(state, gate, trigger, include_clock_uncertainty=False):
            wait_seconds, hard_wait, hard_wait_reason = -1, True, reason["code"]
            if context_now.get("wait_seconds") != -1:
                reuse = False
    if context_now.get("supplementary_budget_blocked"):
        wait_seconds = -1
        if context_now.get("wait_seconds") != -1 and not context_now.get("pending_answer"):
            reuse = False
    status = presentation_timing_status(state, gate)
    seen = _presentation_seen_markers(workflow)
    instance_key = (str(gate), str(context_now.get("instance_id") or ""))
    already_seen = instance_key in seen

    # §3.10: a received-but-unapplied answer freezes its presentation.  While
    # it exists the gate must return the same identity (its consumer applies
    # it), never mint a revision that would strand the receipt.
    try:
        from backend.services.gate_receipts import pending_answer

        pending_receipt = pending_answer(state, gate)
    except Exception:
        pending_receipt = None
    if (
        reuse
        and pending_receipt is not None
        and context_now.get("presentation_revision") is not None
    ):
        seen.add(instance_key)
        return gate_presentation_identity(
            state, gate, wait_seconds=context_now.get("wait_seconds"),
        )

    reuse_existing = False
    if (
        reuse
        and context_now.get("presentation_revision") is not None
        and not context_now.get("presentation_resolved")
    ):
        if status in (
            PRESENTATION_HARD_WAIT,
            PRESENTATION_MANUAL,
            PRESENTATION_PAUSED,
            PRESENTATION_NO_WAIT,
        ):
            reuse_existing = True
        elif status == PRESENTATION_RUNNING:
            reuse_existing = (
                context_now.get("presentation_prepared_key")
                == _native_presentation_key(
                    state,
                    gate,
                    wait_seconds=wait_seconds,
                    plan_id=plan_id,
                    hard_wait=hard_wait,
                    hard_wait_reason=hard_wait_reason,
                    trigger=trigger,
                    question_revision=question_revision,
                    supplement_id=supplement_id,
                )
            )
        elif status == PRESENTATION_EXPIRED:
            # This workflow has been waiting on this clock in this process, so
            # normal expiry (the server timer) owns it.  On first entry after a
            # restart the session was offline when it expired (D1).
            reuse_existing = already_seen

    if reuse_existing:
        seen.add(instance_key)
        # The stored presentation owns its clock: the caller's current wait
        # setting must not make an offline-expired manual wait look finite
        # again on the next live message.
        return gate_presentation_identity(state, gate)

    previous_context = copy.deepcopy(state.pending_gate_context or {})
    previous_status = getattr(state, "status", None)
    previous_waiting_started = getattr(
        state, "waiting_input_started_at", None,
    )
    reason = ""
    effective_wait = int(wait_seconds)
    effective_hard = bool(hard_wait)
    effective_reason = str(hard_wait_reason or "")
    effective_trigger = trigger
    presentation_open = not context_now.get("presentation_resolved")
    if reuse and not effective_hard and presentation_open and status == PRESENTATION_UNVERIFIABLE:
        reason = "unverifiable"
        effective_wait, effective_hard, effective_reason = -1, False, ""
        effective_trigger = None
    elif (
        reuse
        and not effective_hard
        and presentation_open
        and status == PRESENTATION_EXPIRED
        and not already_seen
    ):
        reason = "offline_expired"
        effective_wait, effective_hard, effective_reason = -1, False, ""
        effective_trigger = None
    try:
        published = publish_gate_presentation(
            state,
            gate,
            wait_seconds=effective_wait,
            plan_id=plan_id,
            hard_wait=effective_hard,
            hard_wait_reason=effective_reason,
            trigger=effective_trigger,
            question_revision=question_revision,
            supplement_id=supplement_id,
        )
        if reason:
            published["timing_source"] = reason
        await workflow._send_state_sync(
            state,
            change_type or gate,
            raise_on_save_error=True,
        )
    except BaseException as exc:
        if durable_state_commit_confirmed(exc):
            seen.add((str(gate), str(published.get("instance_id") or "")))
        else:
            state.pending_gate_context = previous_context
            state.status = previous_status
            state.waiting_input_started_at = previous_waiting_started
        raise
    seen.add((str(gate), str(gate_context(state, gate).get("instance_id") or "")))
    return gate_presentation_identity(state, gate, wait_seconds=effective_wait)


async def republish_gate_question(workflow, state, gate, row, transaction):
    """Commit a changed question atomically, then publish its ready projection."""
    try:
        await publish_gate_question(workflow, state, gate, row)
    except BaseException as exc:
        transaction.rollback(exc)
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
        observed_deadline = row.deadline_at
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
            if row.deadline_at != observed_deadline:
                continue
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


def pending_answer_may_apply(workflow, analysis_state, answer) -> bool:
    """Whether the gate may consume its durable answer right now (§3.5/§6.2.5).

    Two different authorizations, never mixed:

    * **Not PAUSED** - the round-2 live rule.  A live Pause (landing marker or
      its transition event) owns the gate; otherwise the live consumer applies
      its receipt.  No intent is needed.
    * **PAUSED** - a *technical* PAUSED authorizes exactly the consumer named by
      a valid, unsuspended ``cold_gate_consumer`` intent.  A *user* PAUSED (no
      intent, or a suspended one) authorizes nobody.

    ``resume_requested_at`` is no longer an authorization source: a session from
    an older build that only carries that flag stays unauthorized until an
    explicit Resume writes an intent.
    """
    if not pause_in_progress(workflow, analysis_state):
        return True
    if getattr(analysis_state, "status", None) != TaskStatus.PAUSED:
        return False
    if getattr(workflow, "_pause_landing", False):
        return False
    from backend.services.restart_intent import intent_names_receipt

    return intent_names_receipt(analysis_state, answer)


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
        workflow._pause_landing_capture = None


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


def native_click_committed_event(workflow, state, gate: str) -> Optional[asyncio.Event]:
    """Notify the matching live native waiter after the click reaches disk."""
    if gate not in {"annotation", "direction", "integration"}:
        return None
    context = gate_context(state, gate)
    identity = (context.get("instance_id"), context.get("presentation_revision"))
    if not all(value is not None for value in identity):
        return None
    events = getattr(workflow, "_committed_native_clicks", None)
    if not isinstance(events, dict):
        events = workflow._committed_native_clicks = {}
    entry = events.get(gate)
    if entry is None or entry[0] != identity:
        entry = events[gate] = (identity, asyncio.Event())
    return entry[1]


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
    click = native_click_committed_event(workflow, state, gate)
    while True:
        # Pause owns every ordinary gate signal: even an already-set answer or
        # timer event must wait for a durable Resume (or the explicit Pause
        # rollback).  Stop/cancel/withdraw are lifecycle paths, not this event.
        if pause_in_progress(workflow, state):
            await wait_until_resumed(workflow, state)
            if gate_event.is_set() or (click is not None and click.is_set()):
                return "signaled"
            continue
        if gate_event.is_set() or (click is not None and click.is_set()):
            return "signaled"
        observed_deadline = gate_context(state, gate).get("deadline_at")
        remaining = gate_presentation_remaining(state, gate)
        timeout = None if remaining is None else max(0.0, float(remaining))
        waiters = [asyncio.create_task(gate_event.wait())]
        if click is not None:
            waiters.append(asyncio.create_task(click.wait()))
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
            if gate_event.is_set() or (click is not None and click.is_set()):
                return "signaled"
            continue
        if gate_event.is_set() or (click is not None and click.is_set()):
            return "signaled"
        if not done:
            if gate_context(state, gate).get("deadline_at") != observed_deadline:
                continue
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
