"""Plan approval, review gate, and dialogue presentation helpers."""
from __future__ import annotations

import copy
import uuid
from ...services.gate_decisions import (
    bind_gate_mandate,
    ensure_gate_context,
    effective_gate_mandate,
    effective_gate_mode,
    gate_context,
    gate_decision_id,
    mark_gate_context,
    mark_gate_protocol_ready,
    record_gate_decision,
)
from ...services.gate_actions import (
    GateActionError,
    apply_gate_action,
    validate_gate_action,
)
from ...services.plan_approval import (
    PlanCohortTriggerError,
    PlanPreparationError,
    complete_text_plan_approval,
    prepare_plan_approval,
)
from ...services.state_transaction import StateTransaction
from ...services.escalations import (
    apply_expiry_checks, escalation_for_gate, open_escalation,
    recommended_timer_action, record_resolution, timer_action_for_gate,
    promote_next_queued_escalation, timer_remaining_seconds, utcnow,
)
from ..gate_protocol import (
    call_gate_model, decision_gate_context, early_stop_trigger,
    escalation_for_decision, predecision_trigger, publish_gate_question,
    publish_native_presentation, republish_gate_question,
    send_decision_notice, wait_for_escalation_or_pause,
    wait_for_gate_presentation_or_pause, pause_in_progress,
    wait_until_resumed,
)
from ..helpers import WorkflowTerminatedError


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )

def _plan_gate_name(analysis_state, plan=None, state=None) -> str:
    """The UI reuses plan review; revision decisions keep their own gate."""
    if isinstance(state, dict) and state.get("plan_revision_gate"):
        return "plan_revision"
    revision = gate_context(analysis_state, "plan_revision")
    if (
        revision
        and not revision.get("terminal_recorded")
        and (
            plan is None
            or not revision.get("plan_id")
            or str(revision.get("plan_id")) == str(getattr(plan, "id", "") or "")
        )
    ):
        return "plan_revision"
    if (
        getattr(plan, "revision_of", None)
        and getattr(analysis_state.round_loop, "pending_execution_review", None)
        is not None
    ):
        return "plan_revision"
    return "plan_review"


async def _report_direction_coverage_gaps(self, analysis_state) -> None:
    """Surface direction requirements the settled plan does not address.

    Direction coverage elsewhere answers "did a round run for this
    direction". It cannot tell the user that the plan about to execute
    dropped the questions the direction was selected to resolve — which is
    what a long revision dialogue tends to produce. Reported at the plan
    review gate so the user can add them back before execution starts.
    """
    plan = analysis_state.current_plan
    if plan is None or not getattr(plan, "steps", None):
        return
    try:
        gaps = uncovered_direction_requirements(analysis_state, plan)
    except Exception:
        logger.warning(
            "[%s] Direction coverage check failed", self.session_id, exc_info=True
        )
        return
    if not gaps:
        return
    logger.warning(
        "[%s] Settled plan does not address %d direction requirement(s)",
        self.session_id, len(gaps),
    )
    preview = "\n".join(f"- {item}" for item in gaps[:8])
    await self._send_message(
        "status",
        "Plan review: the following questions this direction was selected to "
        f"resolve are not addressed by the plan ({len(gaps)} total):\n{preview}",
        AgentType.PI,
    )

def _forced_plan_hard_trigger(analysis_state, gate: str) -> dict:
    """Hard-wait reason recorded when an automatic revision returned to the gate.

    Authority/red-line citations and reserved decisions must keep their native
    hard wait after the dialogue hands the revision back to the user; a mere
    status message would let the legacy countdown auto-skip it.
    """
    from ...services.gate_decisions import gate_context

    context = gate_context(analysis_state, gate) or {}
    forced = context.get("forced_hard_trigger")
    return dict(forced) if isinstance(forced, dict) else {}


def _plan_declaration_baseline(analysis_state, plan, mandate):
    """Latest user-accepted declaration baseline for this plan version."""
    from ...services.cohort_design import accepted_declaration_baseline

    return accepted_declaration_baseline(
        analysis_state,
        stage=str(getattr(plan, "stage", "") or ""),
        lineage_id=str(
            getattr(analysis_state, "restore_branch_id", None) or "main"
        ),
        mandate_version=int(getattr(mandate, "version", 0) or 0),
    )


def _legacy_plan_hard_wait(analysis_state, gate: str, plan) -> dict:
    """Cohort or reserved-decision reasons a plan gate needs an explicit answer.

    Sample-count conflicts are advisory here: they do not stop the legacy
    countdown.  Declaration exclusions/regrouping that the captured mandate
    does not authorize do, because approving them would widen the bench.
    """
    from ...services.cohort_design import (
        evaluate_plan_cohort_trigger,
        validate_declaration,
    )
    from ...services.plan_versions import cohort_declaration_for_plan

    forced = _forced_plan_hard_trigger(analysis_state, gate)
    if forced:
        return forced
    mandate = effective_gate_mandate(analysis_state, gate)
    reserved = {
        str(kind)
        for kind in (getattr(mandate, "reserved_decisions", None) or [])
    }
    # "reserved plan_review" covers the initial review and revisions.
    if gate in reserved or (
        gate == "plan_revision" and "plan_review" in reserved
    ):
        return {
            "code": "reserved_decision",
            "detail": (
                f"The captured mandate reserves {gate} for an explicit "
                "user decision."
            ),
        }
    if plan is None or str(getattr(analysis_state, "plan_format", "")) != "text":
        return {}
    try:
        declaration = cohort_declaration_for_plan(analysis_state, plan)
        if declaration is None:
            declaration = validate_declaration(
                analysis_state,
                plan,
                getattr(plan, "cohort_declaration_draft", None),
            )
        return evaluate_plan_cohort_trigger(
            analysis_state,
            plan,
            declaration,
            baseline=_plan_declaration_baseline(analysis_state, plan, mandate),
            mandate=mandate,
        ) or {}
    except Exception:
        # An invalid declaration is reported by the approval transaction,
        # not disguised as a hard wait at presentation time.
        return {}


def _record_plan_gate_decision(analysis_state, *, applied: bool, gate=None):
    """Record the consumed terminal review action for this gate instance.

    Direct ``_approve_plan`` calls without a review context do not invent an
    event.  A Stop & Summarize record written by the lifecycle route is the
    authority for that instance and is never rewritten by approval.
    """
    gate = gate or _plan_gate_name(analysis_state)
    context = gate_context(analysis_state, gate)
    if context.get("stop_recorded"):
        return None
    actor = context.get("pending_actor")
    action = context.get("pending_action")
    if actor not in ("user", "timer", "co_pi") or not isinstance(action, dict):
        return None
    payload = dict(action)
    if not applied:
        payload["applied"] = False
    record = record_gate_decision(
        analysis_state,
        gate=gate,
        actor=actor,
        action=payload,
        round_number=context.get("round_number", analysis_state.current_round),
        stage=str(context.get("stage") or ""),
        decision_id=gate_decision_id(analysis_state, gate, "terminal"),
    )
    mark_gate_context(
        analysis_state,
        gate,
        pending_actor=None,
        pending_action=None,
        terminal_recorded=True,
    )
    return record


async def _approve_plan(
    self, state: WorkflowState, plan, analysis_state, action: str,
    *, allow_legacy_approved: bool = False, escalation=None,
) -> bool:
    gate = _plan_gate_name(analysis_state, plan, state)
    durable = effective_gate_mode(analysis_state, gate) != "legacy"
    transaction = StateTransaction(state) if durable else None
    try:
        context = gate_context(analysis_state, gate)
        if durable and context.get("terminal_recorded") and plan.status == "approved":
            # The durable action already prepared provenance and approved_at.
            if escalation is not None and escalation.resolution_phase != "consumed":
                record_resolution(escalation, "consumed", escalation.result_summary or {})
                await self._send_state_sync(
                    analysis_state, "gate_decision_consumed", raise_on_save_error=True,
                )
            state["plan_approved"] = True
            return True
        return await _approve_plan_impl(
            self, state, plan, analysis_state, action,
            allow_legacy_approved=allow_legacy_approved, escalation=escalation,
        )
    except BaseException:
        if transaction is not None:
            transaction.rollback()
        raise

async def _approve_plan_impl(
    self,
    state: WorkflowState,
    plan,
    analysis_state,
    action: str,
    *,
    allow_legacy_approved: bool = False,
    escalation=None,
) -> bool:
    """Mark plan as approved and notify frontend."""
    gate = _plan_gate_name(analysis_state, plan, state)
    context = gate_context(analysis_state, gate)
    durable = effective_gate_mode(analysis_state, gate) != "legacy"
    try:
        prepare_plan_approval(
            analysis_state, plan,
            allow_legacy_approved=allow_legacy_approved,
        )
    except PlanPreparationError as exc:
        detail = str(exc)[:1200]
        state["plan_approved"] = False
        state["user_plan_feedback"] = (
            "Host technical validation requires a corrected Innovation scope "
            f"declaration: {detail}"
        )
        if not durable:
            await self._send_message(
                "error",
                "This Innovation plan was not approved because its structured foundation "
                f"references are invalid: {detail}. The planner will make one bounded correction.",
                AgentType.PI,
            )
        self._set_status(analysis_state, TaskStatus.RUNNING)
        _record_plan_gate_decision(analysis_state, applied=False, gate=gate)
        await self._send_state_sync(
            analysis_state, "plan_scope_validation_failed",
            **({"raise_on_save_error": True} if durable else {}),
        )
        if durable:
            await self._send_message(
                "error",
                "This Innovation plan was not approved because its structured foundation "
                f"references are invalid: {detail}. The planner will make one bounded correction.",
                AgentType.PI,
            )
        return False

    actor = context.get("pending_actor")
    pending_action = context.get("pending_action")
    approval_actor = actor if actor in ("user", "co_pi", "timer") else "user"
    text_plan = str(getattr(analysis_state, "plan_format", "structured")) == "text"
    prepared_apply_action = None
    if text_plan:
        from ...services.gate_decisions import effective_gate_mandate

        decision_id = gate_decision_id(analysis_state, gate, "terminal")
        mandate = effective_gate_mandate(analysis_state, gate)
        if actor in ("user", "co_pi", "timer"):
            prepared_apply_action = {
                "action": "skip" if action == "skipped" else "approve",
            }
            try:
                validate_gate_action(
                    analysis_state, gate, prepared_apply_action,
                    actor=actor,
                )
            except GateActionError:
                if durable:
                    raise
                state["plan_approved"] = False
                _record_plan_gate_decision(analysis_state, applied=False, gate=gate)
                self._set_status(analysis_state, TaskStatus.RUNNING)
                await self._send_state_sync(
                    analysis_state, "plan_scope_validation_failed",
                )
                return False
        try:
            complete_text_plan_approval(
                analysis_state,
                plan,
                actor=approval_actor,
                decision_id=decision_id,
                mandate=mandate,
                planning_stage=str(
                    state.get("planning_stage")
                    or getattr(plan, "stage", "")
                    or "full"
                ),
                escalation_id=(
                    getattr(escalation, "id", None)
                    if escalation is not None else None
                ),
            )
        except PlanCohortTriggerError as exc:
            state["plan_approved"] = False
            state["user_plan_feedback"] = str(exc)
            self._set_status(analysis_state, TaskStatus.RUNNING)
            _record_plan_gate_decision(analysis_state, applied=False, gate=gate)
            await self._send_state_sync(
                analysis_state, "plan_cohort_trigger",
                **({"raise_on_save_error": True} if durable else {}),
            )
            return False
        except PlanPreparationError as exc:
            detail = str(exc)[:1200]
            state["plan_approved"] = False
            state["user_plan_feedback"] = (
                "The plan's cohort declaration is invalid: " + detail
            )
            self._set_status(analysis_state, TaskStatus.RUNNING)
            _record_plan_gate_decision(analysis_state, applied=False, gate=gate)
            await self._send_state_sync(
                analysis_state, "plan_scope_validation_failed",
                **({"raise_on_save_error": True} if durable else {}),
            )
            return False
    if actor in ("user", "co_pi", "timer"):
        record_action = (
            dict(pending_action)
            if isinstance(pending_action, dict)
            else {"action": "skip" if action == "skipped" else "approve"}
        )
        apply_action = prepared_apply_action or {
            "action": "skip" if action == "skipped" else "approve",
        }
        record_id = gate_decision_id(analysis_state, gate, "terminal")
        try:
            apply_gate_action(
                analysis_state,
                gate,
                apply_action,
                actor=actor,
                decision_id=record_id,
                rationale=str(context.get("pending_rationale") or ""),
                effective_context=context,
                record_action=record_action,
                escalation=escalation,
            )
        except GateActionError:
            if durable:
                raise
            state["plan_approved"] = False
            _record_plan_gate_decision(analysis_state, applied=False, gate=gate)
            self._set_status(analysis_state, TaskStatus.RUNNING)
            await self._send_state_sync(
                analysis_state, "plan_scope_validation_failed",
            )
            return False
    else:
        # Direct internal calls without a gate presentation keep Phase 0's
        # status-only behavior and do not invent an audit row.
        plan.status = "approved"
        plan.approved_at = datetime.now()
        plan.approved_by = approval_actor
        analysis_state.current_plan = plan
    if text_plan:
        state["plan_revision_needed"] = False
        state["plan_revision_resume"] = False
        state["plan_revision_gate"] = False
        state["plan_revision_gate_instance_id"] = None
    if durable and escalation is not None:
        decision_id = gate_decision_id(analysis_state, gate, "terminal")
        record = next((r for r in analysis_state.gate_decision_records if r.id == decision_id), None)
        escalation.decision_id = decision_id
        record_resolution(escalation, "consumed", {
            **dict(escalation.result_summary or {}),
            "applied": True, "decision_id": decision_id,
            "record": record.model_dump(mode="json") if record else None,
        })
        mark_gate_protocol_ready(analysis_state, gate, ready=False)
    self._set_status(analysis_state, TaskStatus.RUNNING)
    await self._send_state_sync(
        analysis_state, "plan_approved",
        **({"raise_on_save_error": True} if durable else {}),
    )
    await self._send_message("plan_approved", {
        "plan_id": plan.id,
        "action": action,
    }, AgentType.PI)
    state["plan_approved"] = True
    if state.get("plan_revision_needed"):
        state["plan_revision_resume"] = True
        state["plan_revision_needed"] = False
    return True

async def _user_review_gate(self, state: WorkflowState) -> WorkflowState:
    """Present the analysis plan to the user for review and approval.

    Blocks until the user responds (approve/skip/modify).
    For modification requests, loops back to planning_dialogue.
    """
    analysis_state = state["analysis_state"]
    plan = analysis_state.current_plan
    gate = _plan_gate_name(analysis_state, plan, state)

    plan_has_required_content = bool(
        plan is not None
        and (
            str(getattr(plan, "body", "") or "").strip()
            or getattr(plan, "steps", None)
        )
    )
    if not plan_has_required_content:
        logger.error(
            f"[{self.session_id}] No plan (or empty plan with {len(plan.steps) if plan else 0} "
            f"steps) to review; planning aborted, routing to final report"
        )
        await self._send_message(
            "error",
            "Planning failed: no valid plan is available.",
            AgentType.PI,
        )
        state["failed_node"] = "planning_dialogue"
        state["planning_result"] = {
            "error": "No valid analysis plan is available",
            "findings": [],
            "status": "failed",
        }
        state["should_continue"] = False
        analysis_state.status = TaskStatus.FAILED
        await self._send_state_sync(analysis_state, "planning_aborted")
        return state

    allow_legacy_approved = (
        str(getattr(plan, "status", "")) == "approved"
        and getattr(plan, "scope_contract_version", None) is None
    )

    def _apply_summary_stop() -> None:
        """Leave the plan unapproved and route to the report exit."""
        state["plan_approved"] = False
        state["should_continue"] = False
        state["human_stop_requested"] = True
        self._plan_review_action = None
        self._plan_review_event.clear()

    current_action = getattr(self, "_plan_review_action", None)
    if (
        isinstance(current_action, dict)
        and str(current_action.get("action") or "") == "summarize"
    ):
        _apply_summary_stop()
        return state

    retained = gate_context(analysis_state, gate)
    if (
        effective_gate_mode(analysis_state, gate) != "legacy"
        and retained.get("plan_id") == str(plan.id)
        and retained.get("round_number") == analysis_state.current_round
        and retained.get("stage") == str(state.get("planning_stage", "full") or "")
        and retained.get("terminal_recorded")
    ):
        transaction = StateTransaction(state)
        try:
            state["plan_approved"] = plan.status == "approved" and not retained.get("stop_recorded")
            if retained.get("stop_recorded"):
                state["should_continue"] = False
                state["human_stop_requested"] = True
            pending = [row for row in analysis_state.escalations
                       if row.gate == gate and row.gate_instance_id == retained.get("instance_id")
                       and row.status in {"answered", "timed_out"} and row.resolution_phase != "consumed"]
            for row in pending:
                record_resolution(row, "consumed", row.result_summary or {})
            if pending:
                if state["plan_approved"]:
                    self._set_status(analysis_state, TaskStatus.RUNNING)
                await self._send_state_sync(analysis_state, "gate_decision_consumed", raise_on_save_error=True)
        except BaseException:
            transaction.rollback()
            raise
        return state

    ensure_gate_context(
        analysis_state,
        gate,
        round_number=analysis_state.current_round,
        stage=str(state.get("planning_stage", "full") or ""),
        plan_id=str(getattr(plan, "id", "") or ""),
        fresh_on_terminal=True,
    )
    revision_mandate = None
    pending_review = getattr(analysis_state.round_loop, "pending_execution_review", None)
    if gate == "plan_revision" and pending_review is not None:
        revision_mandate = pending_review.revision_mandate_snapshot
    bind_gate_mandate(analysis_state, gate, mandate=revision_mandate)
    if effective_gate_mode(analysis_state, gate) != "legacy":
        return await self._nonlegacy_plan_review_gate(
            state, plan, analysis_state,
            allow_legacy_approved=allow_legacy_approved,
        )

    async def approve_reviewed_plan(action: str) -> None:
        kwargs = (
            {"allow_legacy_approved": True}
            if allow_legacy_approved
            else {}
        )
        await self._approve_plan(
            state, plan, analysis_state, action, **kwargs
        )

    # Wipe any action/event left behind by a previous gate invocation in the
    # same workflow (e.g. stage1's approve still sitting in the slot when
    # stage2's gate is entered). Without this, the `prev_action` capture
    # below would consume the stale value and skip waiting for the user.
    self._plan_review_action = None
    self._plan_review_event.clear()

    # Main review loop — continues until user approves or skips.
    # Generate dialogue HTML once — it doesn't change during the review loop.
    dialogue_html = self._build_plan_dialogue_html(
        analysis_state.plan_dialogue_history
    )
    ensure_gate_context(
        analysis_state,
        gate,
        round_number=analysis_state.current_round,
        stage=str(state.get("planning_stage", "full") or ""),
        plan_id=str(getattr(plan, "id", "") or ""),
        fresh_on_terminal=True,
    )
    while True:
        # Set plan status and notify frontend
        plan.status = "user_reviewing"

        # Start the server-owned clock before the user can see the gate.  The
        # deadline is persisted, so a reload or a pause/resume never restarts
        # it and the client never decides how long the user may take.
        hard_trigger = _legacy_plan_hard_wait(analysis_state, gate, plan)
        hard_wait = bool(hard_trigger)
        wait_seconds = (
            -1 if hard_wait else resolve_plan_review_wait(analysis_state)
        )
        # Publish, then force-persist, then announce.  The client must never
        # receive a plan_review message whose deadline could be lost by a
        # crash before the throttled sync: a failed save rolls the published
        # identity back and raises, so no message is sent.
        previous_status = analysis_state.status
        previous_waiting_started_at = getattr(
            analysis_state, "waiting_input_started_at", None,
        )
        previous_gate_context = copy.deepcopy(
            analysis_state.pending_gate_context or {}
        )
        self._set_status(analysis_state, TaskStatus.WAITING_PLAN_REVIEW)
        try:
            presentation = await publish_native_presentation(
                self,
                analysis_state,
                gate,
                wait_seconds=wait_seconds,
                plan_id=str(getattr(plan, "id", "") or ""),
                hard_wait=hard_wait,
                hard_wait_reason=str(hard_trigger.get("code") or ""),
                trigger=hard_trigger or None,
                change_type=gate,
            )
        except BaseException:
            analysis_state.pending_gate_context = previous_gate_context
            analysis_state.status = previous_status
            analysis_state.waiting_input_started_at = (
                previous_waiting_started_at
            )
            raise
        await self._send_message("plan_review", {
            "plan": plan.model_dump(mode="json"),
            "dialogue_html": dialogue_html,
            "phase": analysis_state.analysis_phase.value,
            "round": analysis_state.current_round,
            "stage": state.get("planning_stage", "full"),
            **presentation,
            "hard_wait": hard_wait,
            "hard_wait_reason": str(hard_trigger.get("code") or ""),
            "requires_explicit_user": hard_wait,
            "trigger_detail": str(hard_trigger.get("detail") or ""),
        }, AgentType.PI)

        # Block and wait for user (with 1-hour timeout to prevent permanent hang)
        # Save and reset action before clearing event to close race window
        # where signal_plan_review arrives between clarify continue and event.clear()
        #
        # TOCTOU note: The clear() → None → wait() sequence (lines below) is safe
        # in asyncio because lines 589-591 are synchronous (no `await`), so no
        # other coroutine can interleave between event.clear() and event.wait().
        # The only yield point is the `await` in wait_for() on the line after.
        prev_action = self._plan_review_action
        self._plan_review_event.clear()
        self._plan_review_action = None
        injected_by_timer = False
        if not prev_action:
            from ...services.run_budget import (
                park as budget_park, resume as budget_resume,
            )

            wait_owner = (
                f"{gate}:{int(getattr(analysis_state, 'current_round', 0) or 0)}"
            )
            budget_park(analysis_state, "native_gate", wait_owner)
            try:
                while True:
                    outcome = await wait_for_gate_presentation_or_pause(
                        self,
                        self._plan_review_event,
                        analysis_state,
                        gate,
                    )
                    if outcome == "timeout" and pause_in_progress(
                        self, analysis_state,
                    ):
                        # The clock may have reached zero while Pause was
                        # landing.  Do not inject a timer answer behind the
                        # pause and do not jump to the top of the loop, which
                        # would publish a new full window: wait for the resume
                        # that re-arms the persisted remainder.
                        await wait_until_resumed(self, analysis_state)
                        continue
                    break
            finally:
                budget_resume(analysis_state, "native_gate", wait_owner)
            if outcome == "timeout":
                # Auto-skip on timeout regardless of auto_approve_plans,
                # since the user chose a finite wait via round_wait_seconds
                # or plan_review_wait_seconds — same semantics as round-wait.
                injected_by_timer = True
                self._plan_review_action = {"action": "skip", "user_input": ""}
            action = self._plan_review_action or {}
        else:
            logger.info(f"[{self.session_id}] Plan review action already received, skipping wait")
            action = prev_action

        # Consume: clear the slot + event so the next loop iteration (clarify
        # path) or the next gate invocation starts from a clean state.
        self._plan_review_action = None
        self._plan_review_event.clear()
        # This presentation has been answered.  A clarify loop that re-shows
        # the gate must publish a fresh revision with its own full window,
        # never reuse the clock the user just answered.
        mark_gate_context(
            analysis_state, gate, presentation_resolved=True,
        )

        action_type = action.get("action", "skip")
        user_input = action.get("user_input", "")
        # A browser countdown that fired the frozen default action is the
        # server timer deciding, not the user.
        countdown_origin = (
            str(action.get("origin") or "") == "client_countdown"
        )

        if action_type == "skip" and hard_wait:
            # A hard wait cannot be answered by a countdown or by skipping the
            # decision; the only exits are approve/modify/Stop & Summarize.
            logger.warning(
                f"[{self.session_id}] Ignoring skip while {gate} is a hard wait"
            )
            continue

        if action_type == "summarize" or gate_context(
            analysis_state, gate,
        ).get("stop_recorded"):
            _apply_summary_stop()
            break

        if action_type == "approve":
            mark_gate_context(
                analysis_state,
                gate,
                pending_actor="user",
                pending_action={"action": "approve"},
            )
            await approve_reviewed_plan("approved")
            break

        elif action_type == "skip":
            mark_gate_context(
                analysis_state,
                gate,
                pending_actor=(
                    "timer" if (injected_by_timer or countdown_origin) else "user"
                ),
                pending_action={"action": "skip"},
            )
            await approve_reviewed_plan("skipped")
            break

        elif action_type == "modify" and user_input:
            # User wants modifications → PI judges intent
            state["user_plan_feedback"] = user_input
            self._set_status(analysis_state, TaskStatus.RUNNING)
            await self._send_state_sync(
                analysis_state,
                "plan_feedback_processing",
            )
            while True:
                try:
                    pi_judgment = await self.pi_agent.process_user_plan_feedback(
                        user_input=user_input,
                        current_plan=plan,
                    )
                    break
                except UpstreamExhaustedError as exc:
                    resolution = await self._wait_for_llm_intervention(
                        exc, "user_review_gate", analysis_state,
                    )
                    if resolution == LlmFailureAction.RETRY:
                        continue
                    if resolution == LlmFailureAction.TERMINATE:
                        raise WorkflowTerminatedError("User terminated plan feedback processing") from exc
                    # Preserve the pending change and let the user review again.
                    pi_judgment = None
                    break
            if pi_judgment is None:
                continue

            if pi_judgment["action"] == "proceed_to_execution":
                state["user_plan_feedback"] = None
                mark_gate_context(
                    analysis_state,
                    gate,
                    pending_actor="user",
                    pending_action={
                        "action": "modify",
                        "outcome": "proceed",
                    },
                )
                await approve_reviewed_plan("approved_after_clarification")
                break

            elif pi_judgment["action"] == "clarify_with_user":
                # PI needs to clarify — notify user and wait again
                await self._send_message("status",
                    pi_judgment.get("clarification_question", "Could you clarify?"),
                    AgentType.PI)
                continue  # Re-show the review gate

            else:  # revise_with_bioinfo
                # PI will incorporate user feedback into plan revision
                guidance = pi_judgment.get("guidance_for_bioinfo", user_input)
                state["user_plan_feedback"] = guidance
                state["plan_approved"] = False
                if state.get("plan_revision_needed"):
                    state["plan_revision_resume"] = True
                    state["plan_revision_needed"] = False
                break

    return state


async def _nonlegacy_plan_review_gate(
    self, state: WorkflowState, plan, analysis_state,
    *, allow_legacy_approved: bool,
) -> WorkflowState:
    """Model-policy plan gate; legacy loop is untouched."""
    from ...services.escalations import (
        enqueue_escalation, rearm_paused_timer,
    )

    gate = _plan_gate_name(analysis_state, plan, state)
    if gate_context(analysis_state, gate).get("stop_recorded"):
        state["plan_approved"] = False
        state["should_continue"] = False
        state["human_stop_requested"] = True
        self._plan_review_action = None
        self._plan_review_event.clear()
        return state

    dialogue_html = self._build_plan_dialogue_html(
        analysis_state.plan_dialogue_history
    )
    if str(getattr(analysis_state, "plan_format", "structured")) == "text":
        from ...services.cohort_design import (
            evaluate_plan_cohort_trigger,
            validate_declaration,
        )
        from ...services.gate_decisions import effective_gate_mandate
        from ...services.plan_versions import cohort_declaration_for_plan

        # Preview the declaration for the cohort trigger without binding it.
        # The immutable declaration is persisted by the approval transaction
        # itself, so a failed question publication cannot leave a declaration
        # behind for a plan that was never approved or even asked about.
        declaration = cohort_declaration_for_plan(analysis_state, plan)
        if declaration is None:
            try:
                declaration = validate_declaration(
                    analysis_state,
                    plan,
                    getattr(plan, "cohort_declaration_draft", None),
                )
            except Exception as exc:
                state["plan_approved"] = False
                state["user_plan_feedback"] = (
                    "The plan's cohort declaration is invalid: " + str(exc)[:1200]
                )
                self._set_status(analysis_state, TaskStatus.RUNNING)
                await self._send_state_sync(
                    analysis_state, "plan_scope_validation_failed",
                    raise_on_save_error=True,
                )
                return state
        gate_mandate = effective_gate_mandate(analysis_state, gate)
        cohort_trigger = evaluate_plan_cohort_trigger(
            analysis_state,
            plan,
            declaration,
            baseline=_plan_declaration_baseline(
                analysis_state, plan, gate_mandate,
            ),
            mandate=gate_mandate,
        )
    else:
        cohort_trigger = None

    async def consume_answer(row) -> str:
        answer = dict(row.answer or {})
        action = str(answer.get("action") or "")
        if action in ("approve", "skip"):
            transaction = StateTransaction(state)
            try:
                mark_gate_context(
                    analysis_state, gate, pending_actor="user",
                    pending_action={"action": action},
                )
                await self._approve_plan(
                    state, plan, analysis_state,
                    "approved" if action == "approve" else "skipped",
                    allow_legacy_approved=allow_legacy_approved, escalation=row,
                )
            except BaseException:
                transaction.rollback()
                raise
            return "terminal"
        if action == "modify":
            user_input = str(answer.get("user_input") or "")
            row.decision_id = None
            durable = (
                effective_gate_mode(analysis_state, gate) != "legacy"
            )
            stored = dict(row.result_summary or {})
            if not (
                stored.get("action") == "modify"
                and stored.get("outcome")
            ):
                processing = StateTransaction(analysis_state)
                self._set_status(analysis_state, TaskStatus.RUNNING)
                try:
                    await self._send_state_sync(
                        analysis_state, "plan_feedback_processing", raise_on_save_error=durable,
                    )
                except BaseException:
                    processing.rollback()
                    raise
                pi_judgment = None
                while True:
                    try:
                        pi_judgment = await self.pi_agent.process_user_plan_feedback(
                            user_input=user_input, current_plan=plan,
                        )
                        break
                    except UpstreamExhaustedError as exc:
                        resolution = await self._wait_for_llm_intervention(
                            exc, "user_review_gate", analysis_state,
                        )
                        if resolution == LlmFailureAction.RETRY:
                            continue
                        if resolution == LlmFailureAction.TERMINATE:
                            raise WorkflowTerminatedError(
                                "User terminated plan feedback processing"
                            ) from exc
                        break
                context_now = gate_context(analysis_state, gate)
                if (
                    analysis_state.status == TaskStatus.PAUSED
                ):
                    await self._pause_event.wait()
                if (
                    context_now.get("stop_recorded")
                    or context_now.get("terminal_recorded")
                ):
                    if context_now.get("stop_recorded"):
                        state["plan_approved"] = False
                        state["should_continue"] = False
                    return "terminal"
                transaction = StateTransaction(analysis_state)
                if pi_judgment is None:
                    stored = {
                        "action": "modify", "outcome": "skipped",
                    }
                elif pi_judgment["action"] == "proceed_to_execution":
                    stored = {
                        "action": "modify", "outcome": "proceed",
                    }
                elif pi_judgment["action"] == "clarify_with_user":
                    stored = {
                        "action": "modify", "outcome": "clarify",
                        "clarification_question": pi_judgment.get(
                            "clarification_question", "",
                        ),
                    }
                else:
                    stored = {
                        "action": "modify", "outcome": "revise",
                        "guidance": pi_judgment.get(
                            "guidance_for_bioinfo", user_input,
                        ),
                    }
                row.result_summary = dict(stored)
                row.resolution_phase = "applied"
                try:
                    await self._send_state_sync(
                        analysis_state, "plan_modify_result",
                        **({"raise_on_save_error": True} if durable else {}),
                    )
                except BaseException:
                    transaction.rollback()
                    raise
            outcome = str(stored.get("outcome") or "")
            if outcome == "proceed":
                context_now = gate_context(analysis_state, gate)
                if not context_now.get("terminal_recorded"):
                    transaction = StateTransaction(state)
                    state["user_plan_feedback"] = None
                    mark_gate_context(
                        analysis_state, gate,
                        pending_actor="user",
                        pending_action={
                            "action": "modify", "outcome": "proceed",
                        },
                    )
                    try:
                        await self._approve_plan(
                            state, plan, analysis_state,
                            "approved_after_clarification",
                            allow_legacy_approved=allow_legacy_approved,
                            escalation=row,
                        )
                    except BaseException:
                        transaction.rollback()
                        raise
                return "terminal"
            if outcome == "clarify":
                transaction = StateTransaction(analysis_state)
                try:
                    record_resolution(row, "consumed", stored)
                    if durable:
                        await self._send_state_sync(
                            analysis_state, "plan_modify_consumed", raise_on_save_error=True,
                        )
                except BaseException:
                    transaction.rollback()
                    raise
                await self._send_message(
                    "status",
                    stored.get("clarification_question")
                    or "Could you clarify?",
                    AgentType.PI,
                )
                return "clarify"
            if outcome == "skipped":
                transaction = StateTransaction(analysis_state)
                try:
                    record_resolution(row, "consumed", stored)
                    if durable:
                        await self._send_state_sync(
                            analysis_state, "plan_modify_consumed", raise_on_save_error=True,
                        )
                except BaseException:
                    transaction.rollback()
                    raise
                return "clarify"
            state["user_plan_feedback"] = stored.get("guidance", user_input)
            state["plan_approved"] = False
            if state.get("plan_revision_needed"):
                state["plan_revision_resume"] = True
                state["plan_revision_needed"] = False
            if row.resolution_phase != "consumed":
                transaction = StateTransaction(analysis_state)
                record_resolution(row, "consumed", stored)
                try:
                    if durable:
                        await self._send_state_sync(
                            analysis_state, "plan_modify_consumed", raise_on_save_error=True,
                        )
                except BaseException:
                    transaction.rollback()
                    raise
            return "revise"
        return "wait"

    # Recovery before any new question.
    async def recover_timed_out(row) -> bool:
        context_now = gate_context(analysis_state, gate)
        if context_now.get("terminal_recorded"):
            record_resolution(row, "consumed", row.result_summary or {})
            return True
        action = timer_action_for_gate(gate, row.answer)
        try:
            validated = validate_gate_action(
                analysis_state, gate, action,
                actor="timer",
            )
        except (GateActionError, TypeError):
            transaction = StateTransaction(analysis_state)
            row.status = "open"
            row.category = "hard"
            row.hard_trigger = "timer_recovery_invalid"
            row.deadline_at = None
            row.paused_remaining_seconds = None
            row.soft_timeout_seconds = None
            row.question.recommended = None
            row.question_revision += 1
            mark_gate_protocol_ready(
                analysis_state, gate, ready=False,
                escalation_id=row.id,
                question_revision=row.question_revision,
                instance_id=context_now.get("instance_id"),
            )
            self._set_status(
                analysis_state, TaskStatus.WAITING_PLAN_REVIEW,
            )
            await republish_gate_question(
                self, analysis_state, gate, row, transaction,
            )
            return False
        context_now["answer_escalation_id"] = row.id
        transaction = StateTransaction(analysis_state)
        try:
            mark_gate_context(
                analysis_state, gate,
                pending_actor="timer",
                pending_action=validated,
            )
            mark_gate_protocol_ready(
                analysis_state, gate, ready=False,
            )
            promoted = promote_next_queued_escalation(analysis_state)
            if promoted is not None:
                # The successor opens and starts its captured clock inside the
                # same save that records this timer answer.
                from ..agent_nodes.text_plan_batch import (
                    prepare_promoted_question,
                )

                prepare_promoted_question(
                    analysis_state, promoted, transaction,
                )
            record_resolution(
                row, "consumed", row.result_summary or {},
            )
            await self._approve_plan(
                state, plan, analysis_state,
                "skipped" if validated["action"] == "skip" else "approved",
                allow_legacy_approved=allow_legacy_approved,
                escalation=row,
            )
            row.decision_id = gate_decision_id(
                analysis_state, gate, "terminal",
            )
        except BaseException:
            transaction.rollback()
            raise
        return True

    row = escalation_for_gate(
        analysis_state, gate,
        gate_context(analysis_state, gate).get("instance_id"),
    )
    if row is None:
        context_now = gate_context(analysis_state, gate)
        for candidate in reversed(analysis_state.escalations):
            if (
                candidate.gate == gate
                and candidate.gate_instance_id == context_now.get("instance_id")
                and candidate.status in ("answered", "timed_out")
                and (
                    candidate.resolution_phase != "consumed"
                    or (
                        (candidate.result_summary or {}).get("outcome") == "revise"
                        and not context_now.get("stop_recorded")
                        and context_now.get("plan_id") == str(plan.id)
                    )
                )
            ):
                row = candidate
                break
    if row is not None and row.status == "answered":
        outcome = await consume_answer(row)
        if outcome in ("terminal", "revise"):
            return state
    elif row is not None and row.status == "timed_out":
        if await recover_timed_out(row):
            return state

    while True:
        context = gate_context(analysis_state, gate)
        if context.get("terminal_recorded"):
            if context.get("stop_recorded"):
                state["plan_approved"] = False
                state["should_continue"] = False
                state["human_stop_requested"] = True
            return state
        row = escalation_for_gate(
            analysis_state, gate, context.get("instance_id"),
        )
        mode = effective_gate_mode(analysis_state, gate)
        if row is None:
            gate_ctx = decision_gate_context(analysis_state, gate)
            trigger = predecision_trigger(analysis_state, gate)
            if trigger is None:
                trigger = _forced_plan_hard_trigger(analysis_state, gate) or None
            if trigger is None and cohort_trigger is not None:
                trigger = cohort_trigger
            decision = None
            if trigger is None:
                decision = await call_gate_model(
                    self, analysis_state, gate, gate_ctx,
                )
            if analysis_state.status == TaskStatus.PAUSED:
                await self._pause_event.wait()
                continue
            current_context = gate_context(analysis_state, gate)
            if (
                current_context.get("stop_recorded")
                or current_context.get("terminal_recorded")
            ):
                if current_context.get("stop_recorded"):
                    state["plan_approved"] = False
                    state["should_continue"] = False
                    state["human_stop_requested"] = True
                return state
            auto_applied = False
            if (
                mode == "tiered"
                and trigger is None
                and decision is not None
                and decision.outcome == "decide"
            ):
                try:
                    validated = validate_gate_action(
                        analysis_state, gate, decision.action,
                        actor="co_pi",
                    )
                except GateActionError:
                    decision = None
                else:
                    transaction = StateTransaction(analysis_state)
                    try:
                        mark_gate_context(
                            analysis_state, gate,
                            pending_actor="co_pi",
                            pending_action=validated,
                            pending_rationale=decision.rationale,
                        )
                        ok = await self._approve_plan(
                            state, plan, analysis_state,
                            "skipped" if validated["action"] == "skip" else "approved",
                            allow_legacy_approved=allow_legacy_approved,
                        )
                        if ok:
                            aid = gate_decision_id(
                                analysis_state, gate, "terminal",
                            )
                            record = next(
                                (
                                    item for item in analysis_state.gate_decision_records
                                    if item.id == aid
                                ),
                                None,
                            )
                            await send_decision_notice(self, record)
                    except BaseException:
                        transaction.rollback()
                        raise
                    auto_applied = True
            if auto_applied:
                return state
            transaction = StateTransaction(analysis_state)
            try:
                row = escalation_for_decision(
                    analysis_state, gate, gate_ctx, decision,
                    hard_trigger=trigger, reason="plan_review_policy",
                )
                row = enqueue_escalation(analysis_state, row)
                mark_gate_context(
                    analysis_state, gate,
                    presentation_resolved=False,
                )
                self._set_status(
                    analysis_state, TaskStatus.WAITING_PLAN_REVIEW,
                )
                await publish_gate_question(
                    self, analysis_state, gate, row,
                )
            except BaseException:
                transaction.rollback()
                raise
            await self._send_state_sync(
                analysis_state, "gate_protocol_ready", persist=False,
            )
            await self._send_message("plan_review", {
                "plan": plan.model_dump(mode="json"),
                "dialogue_html": dialogue_html,
                "phase": analysis_state.analysis_phase.value,
                "round": analysis_state.current_round,
                "stage": state.get("planning_stage", "full"),
                "wait_seconds": -1,
                "escalation": row.model_dump(mode="json"),
                "gate_protocol": analysis_state.public_gate_protocol(),
            }, AgentType.PI)

        if (
            row is not None
            and not gate_context(
                analysis_state, gate,
            ).get("protocol_ready")
        ):
            transaction = StateTransaction(analysis_state)
            try:
                self._set_status(
                    analysis_state, TaskStatus.WAITING_PLAN_REVIEW,
                )
                await publish_gate_question(
                    self, analysis_state, gate, row,
                )
            except BaseException:
                transaction.rollback()
                raise
            await self._send_state_sync(
                analysis_state, "gate_protocol_ready", persist=False,
            )
        outcome = await wait_for_escalation_or_pause(
            self, self._plan_review_event, analysis_state, row,
        )
        if outcome == "paused":
            await self._pause_event.wait()
            rearm_paused_timer(row)
            continue
        if outcome == "timeout":
            expiry_transaction = StateTransaction(analysis_state)
            early = early_stop_trigger(
                analysis_state, gate, row.answer or {},
            )
            hard = apply_expiry_checks(
                analysis_state, row, early_stop_detail=early,
            )
            recommended = recommended_timer_action(
                row, gate,
            )
            if hard or recommended is None:
                if recommended is None:
                    row.deadline_at = None
                    row.paused_remaining_seconds = None
                    row.soft_timeout_seconds = None
                row.question_revision += 1
                await republish_gate_question(
                    self, analysis_state, gate, row, expiry_transaction,
                )
                continue
            try:
                validated = validate_gate_action(
                    analysis_state, gate, recommended, actor="timer",
                )
            except GateActionError:
                row.deadline_at = None
                await republish_gate_question(
                    self, analysis_state, gate, row, expiry_transaction,
                )
                continue
            transaction = StateTransaction(analysis_state)
            try:
                row.status = "timed_out"
                row.answered_by = "timer"
                row.answered_at = utcnow()
                row.answer = dict(validated)
                gate_context(analysis_state, gate)[
                    "answer_escalation_id"
                ] = row.id
                mark_gate_context(
                    analysis_state, gate,
                    pending_actor="timer",
                    pending_action=validated,
                )
                mark_gate_protocol_ready(
                    analysis_state, gate, ready=False,
                )
                promoted = promote_next_queued_escalation(analysis_state)
                if promoted is not None:
                    # Committed with this timer answer in the same save.
                    from ..agent_nodes.text_plan_batch import (
                        prepare_promoted_question,
                    )

                    prepare_promoted_question(
                        analysis_state, promoted, transaction,
                    )
                record_resolution(
                    row, "consumed", row.result_summary or {},
                )
                await self._approve_plan(
                    state, plan, analysis_state,
                    "skipped" if validated["action"] == "skip" else "approved",
                    allow_legacy_approved=allow_legacy_approved,
                    escalation=row,
                )
                row.decision_id = gate_decision_id(
                    analysis_state, gate, "terminal",
                )
            except BaseException:
                transaction.rollback()
                raise
            return state
        if outcome == "resolved":
            row = escalation_for_gate(
                analysis_state, gate,
                gate_context(analysis_state, gate).get("instance_id"),
            ) or row
            if row is None or row.status != "answered":
                return state
        # signaled or answered during capture
        self._plan_review_event.clear()
        self._plan_review_action = None
        row = escalation_for_gate(
            analysis_state, gate,
            gate_context(analysis_state, gate).get("instance_id"),
        ) or row
        if row is None:
            continue
        if row.status == "answered":
            result = await consume_answer(row)
            if result == "terminal":
                return state
            if result == "revise":
                return state
            continue
    return state


def _build_plan_dialogue_html(dialogue_history: List[Dict]) -> str:
    """Build an HTML document from the PI↔Bioinfo planning dialogue.

    Includes step-level diff between consecutive rounds to highlight changes.
    """
    html_parts = [
        "<html><head><meta charset='utf-8'><title>Analysis Plan Dialogue</title>",
        "<style>body{font-family:sans-serif;max-width:900px;margin:0 auto;padding:20px;}",
        ".round{border:1px solid #ccc;margin:10px 0;padding:15px;border-radius:8px;}",
        ".approved{background:#e8f5e9}.revise{background:#fff3e0}.reject{background:#ffebee}",
        ".step{margin:5px 0;padding:8px;border-radius:4px;}",
        ".step-added{background:#e8f5e9;border-left:4px solid #4caf50}",
        ".step-removed{background:#ffebee;border-left:4px solid #f44336;text-decoration:line-through}",
        ".step-modified{background:#fff3e0;border-left:4px solid #ff9800}",
        ".step-unchanged{background:#f5f5f5}",
        "</style></head><body><h1>Analysis Plan Dialogue</h1>",
    ]

    prev_steps = None
    for entry in dialogue_history:
        round_num = entry["round"]
        decision = _html_escape(entry.get("pi_decision", ""))
        css_class = {"approved": "approved", "revise": "revise", "reject": "reject"}.get(decision, "")

        html_parts.append(f"<div class='round {css_class}'>")
        html_parts.append(f"<h2>Round {round_num} — PI Decision: {decision.upper()}</h2>")
        html_parts.append(f"<p><strong>PI Feedback:</strong> {_html_escape(entry.get('pi_feedback', ''))}</p>")

        plan = entry.get("plan", {})
        body = str(plan.get("body") or "")
        if body.strip():
            html_parts.append("<h3>Plan Document:</h3>")
            html_parts.append(
                f"<pre style='white-space:pre-wrap'>{_html_escape(body)}</pre>"
            )
            change_explanation = str(plan.get("change_explanation") or "")
            if change_explanation.strip():
                html_parts.append(
                    "<p><strong>Change explanation:</strong> "
                    f"{_html_escape(change_explanation)}</p>"
                )
            approved_by = str(plan.get("approved_by") or "")
            if approved_by.strip():
                html_parts.append(
                    f"<p><strong>Approved by:</strong> {_html_escape(approved_by)}</p>"
                )
        curr_steps = plan.get("steps", [])
        step_diffs = _diff_plan_steps(prev_steps, curr_steps) if prev_steps else {}

        if prev_steps is not None and curr_steps:
            has_changes = any(d != 'unchanged' for d in step_diffs.values())
            if has_changes:
                html_parts.append("<h3>Changes from Previous Round:</h3>")
                changes = []
                for sid, status in step_diffs.items():
                    if status == 'added':
                        step_data = next((s for s in curr_steps if s.get('id') == sid), {})
                        changes.append(f"<span style='color:#4caf50'>+ Added Step {sid}: {_html_escape(step_data.get('title',''))}</span>")
                    elif status == 'removed':
                        step_data = next((s for s in prev_steps if s.get('id') == sid), {})
                        changes.append(f"<span style='color:#f44336'>- Removed Step {sid}: {_html_escape(step_data.get('title',''))}</span>")
                    elif status == 'modified':
                        changes.append(f"<span style='color:#ff9800'>~ Modified Step {sid}</span>")
                html_parts.append("<br>".join(changes))

        if curr_steps:
            html_parts.append("<h3>Plan Steps:</h3>")
            for step in curr_steps:
                sid = step.get('id', '')
                diff_status = step_diffs.get(sid, 'unchanged')
                css = f"step-{diff_status}"
                label = _DIFF_LABELS.get(diff_status, '')
                html_parts.append(
                    f"<div class='step {css}'><strong>Step {_html_escape(str(sid))}: {_html_escape(step.get('title', ''))}</strong> {label}<br>"
                    f"Method: {_html_escape(step.get('method', ''))}<br>"
                    f"Rationale: {_html_escape(step.get('rationale', ''))}</div>"
                )

        html_parts.append("</div>")
        prev_steps = curr_steps

    html_parts.append("</body></html>")
    return "\n".join(html_parts)
