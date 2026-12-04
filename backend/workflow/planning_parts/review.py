"""Plan approval, review gate, and dialogue presentation helpers."""
from __future__ import annotations

import asyncio
import copy
import logging
import uuid
from typing import Optional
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
    PlanDeclarationError,
    PlanHostIntegrityError,
    PlanPreparationError,
    PlanScopeApprovalError,
    complete_text_plan_approval,
    prepare_plan_approval,
)
from ...services.state_transaction import StateTransaction, durable_state_commit_confirmed, mark_state_commit_confirmed
from ...services.escalations import (
    apply_expiry_checks, escalation_for_gate, open_escalation,
    recommended_timer_action, record_resolution, timer_action_for_gate,
    promote_next_queued_escalation, timer_remaining_seconds, utcnow,
)
from ..gate_protocol import (
    attach_trigger_context, call_gate_model, decision_gate_context, early_stop_trigger, gate_presentation_identity,
    escalation_for_decision, predecision_trigger, publish_gate_question,
    publish_native_presentation, republish_gate_question,
    send_decision_notice, wait_for_escalation_or_pause,
    wait_for_gate_presentation_or_pause, pause_in_progress,
    wait_until_resumed, pending_answer_may_apply,
)
from ..helpers import WorkflowTerminatedError

logger = logging.getLogger(__name__)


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


def _record_plan_gate_decision(
    analysis_state, *, applied: bool, gate=None, action: Optional[dict] = None,
):
    """Record the consumed terminal review action for this gate instance.

    Direct ``_approve_plan`` calls without a review context do not invent an
    event.  A Stop & Summarize record written by the lifecycle route is the
    authority for that instance and is never rewritten by approval.

    ``action`` overrides the pending answer for a Host-chosen terminal outcome
    (for example "replan"), so the audit row says what actually happened
    instead of repeating the answer that could not be applied.
    """
    gate = gate or _plan_gate_name(analysis_state)
    context = gate_context(analysis_state, gate)
    if context.get("stop_recorded"):
        return None
    actor = context.get("pending_actor")
    pending_action = context.get("pending_action")
    if action is not None:
        if actor not in ("user", "timer", "co_pi"):
            actor = "user"
        payload = dict(action)
    else:
        if actor not in ("user", "timer", "co_pi") or not isinstance(pending_action, dict):
            return None
        payload = dict(pending_action)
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


def _append_scope_approval_record(analysis_state, record: dict) -> None:
    records = list(
        getattr(analysis_state, "plan_scope_approval_records", None) or []
    )
    identity = (
        record.get("budget_context_key"),
        record.get("status"),
        record.get("inventory_id"),
    )
    records = [
        existing for existing in records
        if not (
            isinstance(existing, dict)
            and (
                existing.get("budget_context_key"),
                existing.get("status"),
                existing.get("inventory_id"),
            ) == identity
        )
    ]
    analysis_state.plan_scope_approval_records = (records + [record])[-16:]


async def _approve_plan(
    self, state: WorkflowState, plan, analysis_state, action: str,
    *, allow_legacy_approved: bool = False, escalation=None,
    receipt_answer: Optional[dict] = None,
    receipt_result: Optional[dict] = None,
    lineage_override: Optional[str] = None,
) -> bool:
    gate = _plan_gate_name(analysis_state, plan, state)
    durable = effective_gate_mode(analysis_state, gate) != "legacy"
    _plan_gate_trace(
        "approve_enter", gate=gate, plan=str(getattr(plan, "id", "")),
        plan_status=getattr(plan, "status", None), action=action,
        durability=durable,
        plan_format=str(getattr(analysis_state, "plan_format", "structured")),
    )
    # Legacy (text) approvals must also roll back atomically when the durable
    # commit fails: a failed save may never expose a half-applied approval or
    # a fresh revision that masks the retained receipt.
    text_plan = str(getattr(analysis_state, "plan_format", "structured")) == "text"
    # A durable receipt must never be half-applied, even on a structured
    # legacy plan whose gate policy itself is legacy.
    transactional = durable or text_plan or receipt_answer is not None
    transaction = StateTransaction([state, analysis_state]) if transactional else None
    # Notices are sent only once the approval (or its recorded rejection) is
    # durably committed; a disconnect while notifying may never roll that back.
    post_commit: list = []
    try:
        context = gate_context(analysis_state, gate)
        if durable and context.get("terminal_recorded") and plan.status == "approved":
            # The durable action already prepared provenance and approved_at.
            state["plan_approved"] = True
            if escalation is not None and escalation.resolution_phase != "consumed":
                record_resolution(escalation, "consumed", escalation.result_summary or {})
                await self._send_state_sync(
                    analysis_state, "gate_decision_consumed", raise_on_save_error=True,
                )
            return True
        result = await _approve_plan_impl(
            self, state, plan, analysis_state, action,
            allow_legacy_approved=allow_legacy_approved, escalation=escalation,
            receipt_answer=receipt_answer,
            receipt_result=receipt_result,
            post_commit=post_commit,
            lineage_override=lineage_override,
        )
    except BaseException as exc:
        # A cancelled/failed notification after the acknowledged save has
        # already published this approval to disk and cache.  Rolling the
        # in-memory graph back to its draft snapshot would strand the session
        # on a decision the durable state has already applied.
        if transaction is not None:
            transaction.rollback(exc)
        raise
    try:
        for notice in post_commit:
            await self._send_message(*notice)
    except BaseException as exc:
        if transactional:
            mark_state_commit_confirmed(exc)
        raise
    return result


async def _approve_plan_impl(
    self,
    state: WorkflowState,
    plan,
    analysis_state,
    action: str,
    *,
    allow_legacy_approved: bool = False,
    escalation=None,
    receipt_answer: Optional[dict] = None,
    receipt_result: Optional[dict] = None,
    post_commit: list,
    lineage_override: Optional[str] = None,
) -> bool:
    """Mark plan as approved and notify frontend.

    Manual approval and timeout auto-approval both arrive here. One typed
    decision distinguishes a repairable Host identity mismatch, missing Round 1
    evidence, and an executable plan. The auto-correction and recovery paths are
    each bounded independently of the executor revision budget.
    """
    from ...services.plan_format import ensure_plan_writable

    # Structured sessions are read-only history. Reject them before any scope
    # decision can mutate state for a session that can never execute again.
    ensure_plan_writable(analysis_state)
    gate = _plan_gate_name(analysis_state, plan, state)
    context = gate_context(analysis_state, gate)
    durable = effective_gate_mode(analysis_state, gate) != "legacy"
    # The fresh-override approval deliberately drops the old revision pointer.
    # Keep it for the terminal audit row and for the Host error message.
    original_revision_of = str(getattr(plan, "revision_of", "") or "")
    # Text plans carry the user's durable answer.  Their approval transaction
    # must be atomic even when the gate policy itself is legacy: a refused save
    # may not expose a half-applied approval or consume the receipt.
    text_plan = str(getattr(analysis_state, "plan_format", "structured")) == "text"
    commit_durable = durable or text_plan
    record_id = None
    async def save_rejection(change: str, *, waiting: bool = False) -> None:
        record = _record_plan_gate_decision(analysis_state, applied=False, gate=gate)
        if not waiting:
            self._set_status(analysis_state, TaskStatus.RUNNING)
        if receipt_answer is None:
            await self._send_state_sync(
                analysis_state, change,
                **({"raise_on_save_error": True} if commit_durable else {}),
            )
            return
        from ...services.gate_receipts import mark_answer_applied
        result = {
            "action": (receipt_result or {}).get("action"), "applied": False,
            "outcome": "revise", "guidance": state.get("user_plan_feedback"),
        }
        mark_answer_applied(
            analysis_state, gate, receipt_answer,
            decision_id=getattr(record, "id", None), result=result,
        )
        if escalation is not None:
            record_resolution(escalation, "consumed", {**(escalation.result_summary or {}), **result})
        await _save_plan_answer(self, analysis_state, change)
    from ...services.plan_scope import (
        PlanScopeStatus,
        PlanScopeValidationResult,
        plan_scope_correction_key,
        validate_plan_scope_for_approval,
    )

    state["plan_scope_save_failed"] = False
    try:
        decision = validate_plan_scope_for_approval(
            analysis_state,
            plan,
            allow_legacy_approved=allow_legacy_approved,
        )
    except Exception as exc:
        # A malformed declaration must produce the same typed rejection path,
        # not escape into a generic node failure that offers no correction.
        detail = str(exc)[:1200]
        decision = PlanScopeValidationResult(
            status=PlanScopeStatus.INVALID,
            errors=[detail],
            error_codes=["plan_scope_validation_error"],
            detail=detail,
        )
    state["plan_scope_status"] = decision.status.value
    state["plan_scope_missing"] = list(decision.missing)
    state["plan_scope_available_sources"] = list(decision.available_sources)
    state["plan_scope_next_action"] = decision.next_action
    state["plan_scope_correction_used"] = (
        decision.corrected_by == "bounded_correction"
    )

    if not decision.valid:
        detail = (decision.detail or "\n".join(decision.errors))[:1200]
        waiting = decision.evidence_missing
        state["plan_scope_waiting_for_input"] = waiting
        state["plan_scope_failure"] = decision.to_dict()
        state["plan_approved"] = False
        if waiting:
            missing_text = "\n".join(
                f"- {item}" for item in (decision.missing or ["Round 1 evidence"])
            )
            sources_text = "\n".join(
                f"- {item}" for item in decision.available_sources
            ) or "- (none recorded)"
            feedback = (
                "Plan approval is waiting for real Round 1 evidence. Missing:\n"
                f"{missing_text}\nAvailable Host sources:\n{sources_text}"
            )
            analysis_state.foundation_evidence_pending = decision.to_dict()
            notification = (
                "This Innovation plan cannot be approved because the accepted "
                "Round 1 foundation evidence is incomplete.\n"
                f"Missing:\n{missing_text}\n"
                f"Available sources:\n{sources_text}\n"
                "No model correction will be attempted; supply one of the "
                "listed sources and approve again."
            )
            change_type = "plan_scope_evidence_missing"
        else:
            feedback = (
                "Host technical validation requires a corrected Innovation scope "
                f"declaration: {detail}"
            )
            notification = (
                "This Innovation plan was not approved because its structured "
                f"foundation references are invalid: {detail}. "
                + (
                    "The Host applied its one bounded automatic correction; "
                    "the same validation still failed."
                    if decision.corrected else
                    (
                        "The one-shot automatic scope correction for this "
                        "lineage/round/stage/task was already spent; revise "
                        "the declaration before approving again."
                        if "scope_correction_exhausted"
                        in (decision.error_codes or [])
                        else "The planner will make one bounded correction."
                    )
                )
            )
            change_type = "plan_scope_validation_failed"
        _append_scope_approval_record(analysis_state, {
            **decision.to_dict(),
            "failure_category": (
                "plan_scope_evidence_missing" if waiting
                else "plan_scope_validation"
            ),
            "sources": list(decision.available_sources),
            "budget": {
                "scope_correction_attempts": int(
                    (
                        getattr(
                            analysis_state,
                            "plan_scope_correction_attempts",
                            None,
                        ) or {}
                    ).get(
                        plan_scope_correction_key(analysis_state, plan), 0
                    )
                ),
                "scope_correction_limit": 1,
                "scope_correction_remaining": max(
                    0,
                    1 - int(
                        (
                            getattr(
                                analysis_state,
                                "plan_scope_correction_attempts",
                                None,
                            ) or {}
                        ).get(
                            plan_scope_correction_key(analysis_state, plan),
                            0,
                        )
                    ),
                ),
            },
            "budget_context_key": plan_scope_correction_key(
                analysis_state, plan
            ),
            "action": action,
            "recorded_at": datetime.now().isoformat(),
        })
        state["user_plan_feedback"] = feedback if not waiting else None
        self._set_status(
            analysis_state,
            TaskStatus.WAITING_INPUT if waiting else TaskStatus.RUNNING,
        )
        rejection_notice = ("error", notification, AgentType.PI)
        if not commit_durable:
            await self._send_message(*rejection_notice)
        await save_rejection(change_type, waiting=waiting)
        if commit_durable:
            # The recorded rejection is durable now; notify after the commit
            # boundary so a disconnect cannot undo it.
            post_commit.append(rejection_notice)
        return False

    # The typed scope decision is executable. Clear the evidence wait and
    # prepare the plan for the approval writes below.
    analysis_state.foundation_evidence_pending = None
    state["plan_scope_waiting_for_input"] = False
    state["plan_scope_failure"] = None
    try:
        prepare_plan_approval(
            analysis_state, plan,
            allow_legacy_approved=allow_legacy_approved,
        )
    except PlanHostIntegrityError:
        # The model cannot repair Host lineage/identity damage.  Roll back the
        # whole approval and let the gate ask the user how to proceed.
        raise
    except PlanPreparationError as exc:
        detail = str(exc)[:1200]
        state["plan_approved"] = False
        state["user_plan_feedback"] = (
            "The plan could not be approved: " + detail
        )
        rejection_notice = (
            "error",
            "The plan could not be approved: " + detail,
            AgentType.PI,
        )
        if not commit_durable:
            await self._send_message(*rejection_notice)
        await save_rejection("plan_scope_validation_failed")
        if commit_durable:
            # The recorded rejection is durable now; notify after the commit
            # boundary so a disconnect cannot undo it.
            post_commit.append(rejection_notice)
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
                if commit_durable:
                    raise
                state["plan_approved"] = False
                _record_plan_gate_decision(analysis_state, applied=False, gate=gate)
                self._set_status(analysis_state, TaskStatus.RUNNING)
                await self._send_state_sync(
                    analysis_state, "plan_scope_validation_failed",
                )
                return False
        approval_scope_transaction = StateTransaction([state, analysis_state])
        try:
            from ...services.plan_scope import plan_scope_correction_key

            declaration_key = (
                plan_scope_correction_key(analysis_state, plan)
                + ":declaration"
            )
        except Exception:  # pragma: no cover - diagnostic key only
            declaration_key = None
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
                allow_legacy_approved=allow_legacy_approved,
                lineage_override=lineage_override,
            )
        except PlanHostIntegrityError:
            # Approval is still atomic: the surrounding _approve_plan
            # transaction rolls the attempted writes back, the gate context
            # stays non-terminal and the receipt stays pending.  The caller
            # shows the Host-integrity question outside the receipt lock.
            raise
        except PlanCohortTriggerError as exc:
            state["plan_approved"] = False
            state["user_plan_feedback"] = str(exc)
            await save_rejection("plan_cohort_trigger")
            return False
        except PlanScopeApprovalError as exc:
            # The pre-validation above normally catches this first. If the
            # shared boundary still refuses, undo any approval write before
            # recording the rejection so an approved state can never persist.
            approval_scope_transaction.rollback()
            detail = str(
                exc.decision.detail or "\n".join(exc.decision.errors or [])
            )[:1200]
            state["plan_approved"] = False
            state["user_plan_feedback"] = (
                "Host technical validation rejected the Innovation scope: "
                + detail
            )
            await save_rejection("plan_scope_validation_failed")
            return False
        except PlanDeclarationError as exc:
            # The model can repair a malformed cohort declaration, but only a
            # bounded number of times.  Count consecutive failures per stable
            # scope key; after the budget is spent the Host asks the user
            # instead of feeding the model the same error forever.
            from ...services.plan_scope import plan_scope_correction_key

            approval_scope_transaction.rollback()
            detail = str(exc)[:1200]
            key = (
                plan_scope_correction_key(analysis_state, plan)
                + ":declaration"
            )
            rejections = analysis_state.plan_declaration_rejections
            count = int(rejections.get(key, 0)) + 1
            rejections[key] = count
            state["plan_approved"] = False
            if count >= 3:
                state["plan_declaration_exhausted"] = {
                    "key": key,
                    "detail": detail,
                    "count": count,
                }
            else:
                state["user_plan_feedback"] = (
                    "The plan's cohort declaration is invalid: " + detail
                )
            await save_rejection("plan_scope_validation_failed")
            return False
        except PlanPreparationError as exc:
            # A declaration-shaped failure (or another repairable boundary
            # refusal) must not leave a half-applied approval behind.
            approval_scope_transaction.rollback()
            detail = str(exc)[:1200]
            state["plan_approved"] = False
            state["user_plan_feedback"] = (
                "The plan's cohort declaration is invalid: " + detail
            )
            await save_rejection("plan_scope_validation_failed")
            return False
        else:
            # A successful approval clears the consecutive declaration budget
            # and any user grant for this scope context.
            if declaration_key:
                analysis_state.plan_declaration_rejections.pop(
                    declaration_key, None,
                )
                analysis_state.plan_declaration_grants.pop(
                    declaration_key, None,
                )
    if actor in ("user", "co_pi", "timer"):
        record_action = (
            dict(pending_action)
            if isinstance(pending_action, dict)
            else {"action": "skip" if action == "skipped" else "approve"}
        )
        if lineage_override == "fresh":
            # The user explicitly chose to treat an unresolvable revision as a
            # brand-new plan.  Keep the forensic evidence in the audit row.
            record_action["lineage_override"] = "fresh"
            record_action["unresolved_revision_of"] = original_revision_of
        apply_action = prepared_apply_action or {
            "action": "skip" if action == "skipped" else "approve",
        }
        record_id = gate_decision_id(analysis_state, gate, "terminal")
        _plan_gate_trace("approve_apply_gate_action", gate=gate,
                         action=apply_action, decision_id=record_id)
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
            if commit_durable:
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
    if receipt_answer is not None:
        # The receipt, the approval effects and the audited decision share the
        # save below.  On a refused save the outer transaction restores the
        # pending answer, so the node (or a cold owner) retries it unchanged.
        from ...services.gate_receipts import mark_answer_applied

        _plan_gate_trace("approve_mark_answer_applied", gate=gate)
        mark_answer_applied(
            analysis_state,
            gate,
            receipt_answer,
            decision_id=record_id or receipt_answer.get("decision_id"),
            result=dict(receipt_result or {}),
        )
        context.pop("hard_wait", None)
        context.pop("hard_wait_reason", None)
        context.pop("requires_explicit_user", None)
    self._set_status(analysis_state, TaskStatus.RUNNING)
    # Graph flags describe the same committed state as the plan and receipt,
    # so they are part of the save below (and roll back with it on refusal).
    _append_scope_approval_record(analysis_state, {
        **decision.to_dict(),
        "failure_category": None,
        "sources": [],
        "next_action": "execute",
        "budget": {
            "scope_correction_attempts": int(
                (
                    getattr(
                        analysis_state,
                        "plan_scope_correction_attempts",
                        None,
                    ) or {}
                ).get(
                    plan_scope_correction_key(analysis_state, plan), 0
                )
            ),
            "scope_correction_limit": 1,
        },
        "budget_context_key": plan_scope_correction_key(analysis_state, plan),
        "action": action,
        "recorded_at": datetime.now().isoformat(),
    })
    state["plan_approved"] = True
    if state.get("plan_revision_needed"):
        state["plan_revision_resume"] = True
        state["plan_revision_needed"] = False
    # §6.5.2: the gate that applied the cold answer/decision consumes its intent
    # in the same save as the approval (a refused save rolls it back with the
    # rest of the transaction).
    from ...services.restart_intent import consume_restart_intent

    consume_restart_intent(
        analysis_state,
        consumed_by=f"plan_decision:{record_id or gate}",
        kinds={"cold_answer_redrive", "cold_gate_consumer"},
    )
    if receipt_answer is not None:
        await _save_plan_answer(self, analysis_state, "plan_approved")
    else:
        await self._send_state_sync(
            analysis_state, "plan_approved",
            **({"raise_on_save_error": True} if commit_durable else {}),
        )
    # Frontend notification is transport, not commit: the caller sends it once
    # the durable transaction above is sealed.
    post_commit.append((
        "plan_approved",
        {"plan_id": plan.id, "action": action},
        AgentType.PI,
    ))
    return True

def _pending_plan_action(answer):
    """The plan action carried by a durable answer receipt."""
    raw = answer.get("action") if isinstance(answer, dict) else None
    if isinstance(raw, dict):
        data = dict(raw)
    elif isinstance(raw, str) and raw:
        data = {"action": raw}
    else:
        data = {}
    return str(data.get("action") or ""), data


def _plan_gate_trace(reason: str, build=None, **fields) -> None:
    """Opt-in trace of why a plan-gate receipt is or is not applied.

    Enabled with SCAI_PLAN_GATE_TRACE=1; off by default so the production log
    is unchanged.  Kept because the accepted/rejected receipt path is otherwise
    invisible: a silently dropped answer produces an endless gate loop with no
    diagnostic in the log.  Tracing must never change behavior: a bad receipt
    shape or a failed repr is swallowed after the switch is on.
    """
    import os

    if os.environ.get("SCAI_PLAN_GATE_TRACE", "").lower() not in ("1", "true", "yes"):
        return
    try:
        if callable(build):
            built = build()
            if isinstance(built, dict):
                fields = {**built, **fields}
        detail = " ".join(f"{key}={value!r}" for key, value in fields.items())
        logger.info("[plan-gate] %s %s", reason, detail)
    except Exception:  # pragma: no cover - diagnostics must never break a gate
        logger.debug("[plan-gate] could not format trace %s", reason, exc_info=True)


def _plan_answer_extra(answer) -> dict:
    extra = answer.get("extra") if isinstance(answer, dict) else None
    return extra if isinstance(extra, dict) else {}

def _plan_pending_answer(analysis_state, gate: str, plan):
    """The durable answer a plan gate may apply right now, if any."""
    from ...services.gate_receipts import answer_scope_matches, pending_answer

    answer = pending_answer(analysis_state, gate)
    if answer is None:
        _plan_gate_trace("no_receipt", gate=gate)
        return None
    context = gate_context(analysis_state, gate)
    if context.get("terminal_recorded") or context.get("stop_recorded"):
        _plan_gate_trace(
            "context_closed", gate=gate,
            terminal_recorded=context.get("terminal_recorded"),
            stop_recorded=context.get("stop_recorded"),
        )
        return None
    answer_plan = str(answer.get("plan_id") or "")
    current_plan = str(getattr(plan, "id", "") or "")
    if answer_plan and current_plan and answer_plan != current_plan:
        # A receipt for another plan version is not authority for this one.
        _plan_gate_trace("plan_mismatch", gate=gate, receipt_plan=answer_plan,
                         current_plan=current_plan)
        return None
    if not answer_scope_matches(answer, analysis_state, gate, context):
        _plan_gate_trace("scope_mismatch", gate=gate,
                         instance=context.get("instance_id"),
                         receipt_instance=(answer.get("instance_id")
                                           or _plan_answer_extra(answer).get("instance_id")),
                         revision=context.get("presentation_revision"),
                         receipt_revision=answer.get("presentation_revision"))
        return None
    _plan_gate_trace(
        "receipt_usable", gate=gate, plan=current_plan,
        build=lambda: {
            "action": _pending_plan_action(answer)[0],
            "actor": answer.get("actor"),
        },
    )
    return answer


def _plan_context_hard_wait(context) -> bool:
    """Whether the displayed plan presentation demands explicit approval."""
    if not isinstance(context, dict):
        return False
    return bool(
        context.get("hard_wait") or context.get("requires_explicit_user")
    )


def _pending_plan_answer_allowed(answer, action: str, context) -> bool:
    """A hard presentation still requires the explicit trigger confirmation."""
    hard = _plan_context_hard_wait(context)
    if not hard:
        return True
    extra = answer.get("extra") if isinstance(answer.get("extra"), dict) else {}
    confirmed = bool(extra.get("hard_wait_confirmed")) or bool(
        answer.get("hard_wait_confirmed")
    )
    if action == "skip":
        return False
    if action == "approve":
        return confirmed and answer.get("actor") == "user"
    return True


def _plan_answer_actor(answer) -> str:
    actor = str(answer.get("actor") or "user")
    return actor if actor in ("user", "co_pi", "timer") else "user"


def _plan_context_revision(context) -> int:
    try:
        return int(context.get("presentation_revision") or 0)
    except (TypeError, ValueError):
        return 0


def _plan_receipt_identity(answer) -> tuple:
    """Everything that must still be true when an interpretation is applied."""
    return (
        str(answer.get("gate") or ""),
        str(answer.get("instance_id") or ""),
        _plan_context_revision(answer),
        str(answer.get("plan_id") or ""),
        str(answer.get("client_request_id") or ""),
        str(answer.get("digest") or ""),
    )


def _plan_feedback_outcome(pi_judgment, *, user_input: str, hard: bool) -> dict:
    """One interpretation of a modify request shared by every plan path.

    On a hard gate an interpreted ``proceed_to_execution`` is a clarification,
    never an approval: only the user's explicitly confirmed click may approve
    the plan (R5 §8.2).
    """
    if pi_judgment is None:
        return {
            "action": "modify", "outcome": "skipped",
            "user_input": user_input,
        }
    action = str(pi_judgment.get("action") or "")
    if action == "proceed_to_execution":
        if hard:
            return {
                "action": "modify", "outcome": "clarify",
                "clarification_question": str(
                    pi_judgment.get("clarification_question") or ""
                ),
                "user_input": user_input,
            }
        return {"action": "modify", "outcome": "proceed"}
    if action == "clarify_with_user":
        return {
            "action": "modify", "outcome": "clarify",
            "clarification_question": str(
                pi_judgment.get("clarification_question") or ""
            ),
            "user_input": user_input,
        }
    return {
        "action": "modify", "outcome": "revise",
        "guidance": str(
            pi_judgment.get("guidance_for_bioinfo") or user_input
        ),
    }


async def _interpret_plan_feedback(self, analysis_state, plan, user_input: str):
    """Apply explicit checklist edits or ask the PI to interpret ordinary feedback."""
    from backend.models.schema_parts.session import plan_checklist_edit

    edit = plan_checklist_edit(user_input)
    if edit is not None:
        if edit.plan_id != plan.id:
            return {"action": "clarify_with_user", "clarification_question": "Reopen the current plan before editing its checklist."}
        return {"action": "modify", "guidance_for_bioinfo": user_input}
    while True:
        try:
            return await self.pi_agent.process_user_plan_feedback(
                user_input=user_input, current_plan=plan,
            )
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
            return None


def _plan_receipt_save_failure(exc: BaseException) -> bool:
    """Whether a failed apply is a refused save that leaves the receipt pending."""
    from ..helpers import WorkflowSupersededError

    if durable_state_commit_confirmed(exc) or isinstance(exc, (WorkflowSupersededError, WorkflowTerminatedError)):
        return False
    if isinstance(exc, (OSError, TimeoutError)):
        return True
    if isinstance(exc, RuntimeError):
        text = str(exc).lower()
        return any(
            marker in text
            for marker in (
                "persist", "save", "acknowledg", "refused", "callback",
                "could not be saved", "could not save",
            )
        )
    return False


async def _commit_plan_modify_outcome(
    self, state, analysis_state, gate: str, result: dict, *,
    receipt_answer: Optional[dict] = None,
    previous_feedback=None,
    escalation=None,
) -> None:
    """Commit one interpretation and its receipt in a single forced save."""
    from ...services.gate_receipts import mark_answer_applied

    transaction = StateTransaction(state)
    try:
        mark_gate_context(
            analysis_state, gate, presentation_resolved=True,
        )
        if receipt_answer is not None:
            mark_answer_applied(
                analysis_state, gate, receipt_answer,
                decision_id=receipt_answer.get("decision_id"),
                result=dict(result),
            )
        if escalation is not None:
            # The row requested this receipt; consuming it here keeps the two
            # views of the same decision in one durable result.
            record_resolution(escalation, "consumed", dict(result))
        outcome = str(result.get("outcome") or "")
        if outcome == "revise":
            state["user_plan_feedback"] = result.get("guidance")
            state["plan_approved"] = False
            if state.get("plan_revision_needed"):
                state["plan_revision_resume"] = True
                state["plan_revision_needed"] = False
            # RUNNING is written by the same save that consumed the answer;
            # no earlier save may claim the gate left its waiting state.
            self._set_status(analysis_state, TaskStatus.RUNNING)
        elif outcome == "clarify":
            # Keep the user's own words while the same gate is shown again as
            # a fresh revision; the follow-up question must not erase them.
            state["user_plan_feedback"] = (
                result.get("user_input") or previous_feedback
            )
            state["plan_approved"] = False
        else:  # skipped
            state["user_plan_feedback"] = (
                result.get("user_input") or previous_feedback
            )
            state["plan_approved"] = False
        # §6.5.2 (cold_answer_redrive / cold_gate_consumer): applying the
        # receipt is the handoff, in this same save.
        from ...services.restart_intent import consume_restart_intent

        consume_restart_intent(
            analysis_state, consumed_by=f"plan_modify:{gate}",
            kinds={"cold_answer_redrive", "cold_gate_consumer"},
        )
        await _save_plan_answer(self, analysis_state, "plan_modify_result")
    except BaseException as exc:
        transaction.rollback(exc)
        raise

async def _wait_for_plan_receipt_retry(self, analysis_state, gate: str) -> None:
    """Wait for Resume, withdrawal or Stop without running a countdown."""
    if pause_in_progress(self, analysis_state):
        await wait_until_resumed(self, analysis_state)
        return
    if gate_context(analysis_state, gate).get("stop_recorded"):
        return
    await self._plan_review_event.wait()
    self._plan_review_event.clear()


async def _process_plan_wake_action(
    self, state, plan, analysis_state, gate: str, action: dict, *,
    injected_by_timer: bool, hard_wait: bool, allow_legacy_approved: bool, presentation: dict,
    lineage_override: Optional[str] = None,
) -> str:
    """Apply one legacy in-memory signal or the server timer under the lock.

    The receipt lock makes the answer-vs-timer decision atomic even when no
    receipt existed at the first read.  A receipt that committed meanwhile
    always wins; the in-memory signal is then only a wake-up.  Model
    interpretation runs outside the lock and its result is revalidated against
    the exact presentation before any effect is written.
    """
    from backend.state import get_receipt_lock, sessions

    lock_id = str(
        getattr(self, "session_id", "")
        or getattr(analysis_state, "id", "")
        or ""
    )
    async with get_receipt_lock(lock_id):
        owner = sessions.get(str(getattr(analysis_state, "id", "") or ""))
        if owner is not None and owner is not analysis_state:
            return ""
        if _plan_pending_answer(analysis_state, gate, plan) is not None:
            return ""
        context = gate_context(analysis_state, gate)
        if context.get("stop_recorded") or context.get("terminal_recorded"):
            if context.get("stop_recorded"):
                state["plan_approved"] = False
                state["should_continue"] = False
                state["human_stop_requested"] = True
            return "terminal"
        if (pause_in_progress(self, analysis_state)
                or presentation.get("gate_instance_id") != context.get("instance_id")
                or presentation.get("presentation_revision") != context.get("presentation_revision")):
            return ""
        action_type = str(action.get("action") or "")
        user_input = str(action.get("user_input") or "")
        if action_type == "summarize":
            state["plan_approved"] = False
            state["should_continue"] = False
            state["human_stop_requested"] = True
            return "terminal"
        hard_now = bool(hard_wait) or _plan_context_hard_wait(context)
        if action_type == "skip" and hard_now:
            logger.warning(
                "[%s] Ignoring skip while %s is a hard wait",
                self.session_id, gate,
            )
            if injected_by_timer:
                # A persisted zero clock must never decide a hard gate.  Retire
                # the expired display so the loop publishes a hard wait again.
                mark_gate_context(
                    analysis_state, gate, presentation_resolved=True,
                )
                return "refresh"
            return ""
        if action_type == "approve" and hard_now:
            # A bare in-memory approval carries no explicit confirmation.
            logger.warning(
                "[%s] Ignoring unconfirmed approval while %s is a hard wait",
                self.session_id, gate,
            )
            return ""
        if action_type in ("approve", "skip"):
            countdown_origin = (
                str(action.get("origin") or "") == "client_countdown"
            )
            mark_gate_context(
                analysis_state, gate,
                presentation_resolved=True,
                pending_actor=(
                    "timer"
                    if (injected_by_timer or countdown_origin)
                    else "user"
                ),
                pending_action={"action": action_type},
            )
            try:
                await self._approve_plan(
                    state, plan, analysis_state,
                    "approved" if action_type == "approve" else "skipped",
                    **({"allow_legacy_approved": True} if allow_legacy_approved else {}),
                    **({"lineage_override": lineage_override} if lineage_override else {}),
                )
            except BaseException as exc:
                if not _plan_receipt_save_failure(exc):
                    raise
                await _notify_plan_receipt_retry(self, gate, exc)
                return "retry"
            return "terminal"
        if action_type != "modify" or not user_input:
            return ""
        identity = (
            str(context.get("instance_id") or ""),
            _plan_context_revision(context),
        )
        previous_feedback = state.get("user_plan_feedback")
        # The interpreter and the intervention dialog still see the user's
        # words, but nothing durable is written until the answer is applied.
        state["user_plan_feedback"] = user_input
        hard = hard_now

    pi_judgment = await _interpret_plan_feedback(
        self, analysis_state, plan, user_input,
    )

    async with get_receipt_lock(lock_id):
        owner = sessions.get(str(getattr(analysis_state, "id", "") or ""))
        if owner is not None and owner is not analysis_state:
            state["user_plan_feedback"] = previous_feedback
            return ""
        if _plan_pending_answer(analysis_state, gate, plan) is not None:
            # A durable answer committed while the model ran; discard the
            # in-memory interpretation instead of overwriting the receipt.
            state["user_plan_feedback"] = previous_feedback
            return ""
        context_now = gate_context(analysis_state, gate)
        if identity != (
            str(context_now.get("instance_id") or ""),
            _plan_context_revision(context_now),
        ):
            state["user_plan_feedback"] = previous_feedback
            return ""
        if context_now.get("stop_recorded") or context_now.get("terminal_recorded"):
            state["user_plan_feedback"] = previous_feedback
            if context_now.get("stop_recorded"):
                state["plan_approved"] = False
                state["should_continue"] = False
                state["human_stop_requested"] = True
            return "terminal"
        result = _plan_feedback_outcome(
            pi_judgment, user_input=user_input, hard=hard,
        )
        if result["outcome"] == "proceed":
            state["user_plan_feedback"] = None
            mark_gate_context(
                analysis_state, gate,
                presentation_resolved=True,
                pending_actor="user",
                pending_action={"action": "modify", "outcome": "proceed"},
            )
            try:
                await self._approve_plan(
                    state, plan, analysis_state,
                    "approved_after_clarification",
                    **({"allow_legacy_approved": True} if allow_legacy_approved else {}),
                    **({"lineage_override": lineage_override} if lineage_override else {}),
                )
            except BaseException as exc:
                if not durable_state_commit_confirmed(exc):
                    state["user_plan_feedback"] = previous_feedback
                if not _plan_receipt_save_failure(exc):
                    raise
                await _notify_plan_receipt_retry(self, gate, exc)
                return "retry"
            return "terminal"
        try:
            await _commit_plan_modify_outcome(
                self, state, analysis_state, gate, result,
                previous_feedback=previous_feedback,
            )
        except BaseException as exc:
            if not _plan_receipt_save_failure(exc):
                raise
            await _notify_plan_receipt_retry(self, gate, exc)
            return "retry"

    outcome = str(result.get("outcome") or "")
    if outcome == "clarify":
        await self._send_message(
            "status",
            result.get("clarification_question") or "Could you clarify?",
            AgentType.PI,
        )
    if outcome in ("clarify", "skipped"):
        return "clarify"
    return "revise"


async def _notify_plan_receipt_retry(self, gate: str, exc: BaseException) -> None:
    """A refused apply keeps the answer pending; tell the user how to retry."""
    logger.error(
        "[%s] The %s answer could not be committed: %s",
        self.session_id, gate, exc, exc_info=True,
    )
    await self._send_message(
        "error",
        "Your plan answer is saved but could not be applied. The session is "
        "still waiting at the plan review; fix the cause and Resume to retry "
        "the same answer, or withdraw it before choosing a different one.",
        AgentType.PI,
    )


class _PlanAnswerSaveError(RuntimeError):
    """The previously accepted receipt remains on disk."""


class _PlanAnswerWithdrawn(Exception):
    """The parked plan answer was withdrawn while it could not be saved.

    The gate must wait for a new decision instead of approving without a
    receipt or dropping back into planning.
    """


async def _save_plan_answer(workflow, analysis_state, change):
    from ..helpers import WorkflowSupersededError
    # Opening the next question belongs to the commit that applied this answer.
    from ...services.escalations import promote_next_queued_escalation
    from ..agent_nodes.text_plan_batch import prepare_promoted_question
    promoted = promote_next_queued_escalation(analysis_state)
    if promoted is not None:
        prepare_promoted_question(analysis_state, promoted)
    _plan_gate_trace("save_plan_answer_enter", change=change,
                     promoted=bool(promoted))
    try:
        await workflow._send_state_sync(analysis_state, change, raise_on_save_error=True)
    except (WorkflowSupersededError, WorkflowTerminatedError):
        raise
    except Exception as exc:
        if durable_state_commit_confirmed(exc):
            raise
        raise _PlanAnswerSaveError("Could not save the plan decision") from exc


async def _consume_pending_plan_answer(self, state, plan, analysis_state, gate, **kwargs):
    """Keep the existing gate parked until an explicit retry, withdrawal or Stop.

    A refused save is not a workflow failure: the receipt is still pending, the
    gate stays waiting, and only the same original answer can be retried.  The
    wait releases every lock so Pause, Resume, Stop and withdrawal remain
    serviceable.
    """
    previous_feedback = state.get("user_plan_feedback")
    while True:
        try:
            return await _apply_pending_plan_answer(
                self, state, plan, analysis_state, gate, **kwargs,
            )
        except _PlanAnswerSaveError as exc:
            self._plan_review_event.clear()
            self._plan_review_action = None
            state["user_plan_feedback"] = previous_feedback
            await _notify_plan_receipt_retry(self, gate, exc)
            if _plan_pending_answer(analysis_state, gate, plan) is None:
                return ""
            await _wait_for_plan_receipt_retry(self, analysis_state, gate)
            context = gate_context(analysis_state, gate)
            if context.get("stop_recorded"):
                state.update(
                    plan_approved=False, should_continue=False,
                    human_stop_requested=True,
                )
                return "terminal"
            previous_feedback = state.get("user_plan_feedback")


async def _apply_pending_plan_answer(
    self, state, plan, analysis_state, gate: str, *,
    allow_legacy_approved: bool = False,
    escalation=None,
    lineage_override: Optional[str] = None,
) -> str:
    """Apply one durable plan-gate receipt in the node's own save.

    Everything happens under the per-session receipt lock shared with receipt
    acceptance and withdrawal: the canonical owner and the current
    presentation are rechecked there, so a receipt committed by the HTTP route
    is either fully applied here or stays pending for a retry.  Returns
    ``""`` when there is no applicable receipt, ``terminal``/``revise`` when
    the caller must leave the gate, and ``clarify`` when the gate is re-shown.

    ``escalation`` is the durable row that requested this receipt.  Its
    consumption and audited result join the same save as the receipt and the
    approval effects, so the row and the receipt can never disagree about
    whether the answer was applied.
    """
    from backend.state import get_receipt_lock, sessions

    if _plan_pending_answer(analysis_state, gate, plan) is None:
        return ""
    lock_id = str(
        getattr(self, "session_id", "")
        or getattr(analysis_state, "id", "")
        or ""
    )
    async with get_receipt_lock(lock_id):
        owner = sessions.get(str(getattr(analysis_state, "id", "") or ""))
        if owner is not None and owner is not analysis_state:
            # A canonical owner exists elsewhere; let that copy consume it.
            return ""
        answer = _plan_pending_answer(analysis_state, gate, plan)
        if answer is None:
            return ""
        action, action_data = _pending_plan_action(answer)
        actor = _plan_answer_actor(answer)
        context = gate_context(analysis_state, gate)
        allowed = _pending_plan_answer_allowed(answer, action, context)
        _plan_gate_trace(
            "apply_attempt", gate=gate, action=action, actor=actor, allowed=allowed,
            hard_wait=_plan_context_hard_wait(context),
            terminal_recorded=context.get("terminal_recorded"),
        )
        if not allowed:
            # Not valid authority for this display (hard skip, unconfirmed
            # hard approval, foreign actor).  Keep it pending: only a
            # withdrawal or a fresh answer may change it.
            return "retry"
        if not pending_answer_may_apply(self, analysis_state, answer):
            _plan_gate_trace("apply_blocked_pause", gate=gate)
            return "retry"
        if action in ("approve", "skip"):
            mark_gate_context(
                analysis_state, gate,
                pending_actor=actor,
                pending_action={"action": action},
            )
            await self._approve_plan(
                state, plan, analysis_state,
                "approved" if action == "approve" else "skipped",
                allow_legacy_approved=allow_legacy_approved,
                escalation=escalation,
                receipt_answer=answer,
                receipt_result={"action": action},
                lineage_override=lineage_override,
            )
            # A validation refusal also leaves the gate through its own saved
            # transition; a refused save raises and keeps the receipt pending.
            return "terminal"
        if action != "modify":
            return "retry"
        user_input = str(
            action_data.get("user_input") or answer.get("text") or ""
        )
        if not user_input.strip():
            return "retry"
        identity = _plan_receipt_identity(answer)
        hard = _plan_context_hard_wait(context)
        previous_feedback = state.get("user_plan_feedback")
        # The interpreter and the intervention dialog still see the user's
        # words, but nothing durable is written until the answer is applied.
        state["user_plan_feedback"] = user_input

    # A model may take minutes or need intervention. Leave the receipt on
    # disk and release its lock so Stop, Pause, Resume and withdrawal can
    # take effect.
    pi_judgment = await _interpret_plan_feedback(
        self, analysis_state, plan, user_input,
    )

    async with get_receipt_lock(lock_id):
        owner = sessions.get(str(getattr(analysis_state, "id", "") or ""))
        if owner is not None and owner is not analysis_state:
            state["user_plan_feedback"] = previous_feedback
            return ""
        current = _plan_pending_answer(analysis_state, gate, plan)
        if current is None or _plan_receipt_identity(current) != identity:
            # Withdrawn, retired by a newer presentation, or replaced by a
            # newer answer: never write this stale interpretation over it.
            state["user_plan_feedback"] = previous_feedback
            return ""
        context_now = gate_context(analysis_state, gate)
        if context_now.get("stop_recorded") or context_now.get("terminal_recorded"):
            state["user_plan_feedback"] = previous_feedback
            if context_now.get("stop_recorded"):
                state.update(
                    plan_approved=False, should_continue=False,
                    human_stop_requested=True,
                )
            return "terminal"
        if not pending_answer_may_apply(self, analysis_state, current):
            state["user_plan_feedback"] = previous_feedback
            return "retry"

        result = _plan_feedback_outcome(
            pi_judgment, user_input=user_input, hard=hard,
        )
        if result["outcome"] == "proceed":
            state["user_plan_feedback"] = None
            mark_gate_context(
                analysis_state, gate,
                presentation_resolved=True,
                pending_actor=actor,
                pending_action={"action": "modify", "outcome": "proceed"},
            )
            await self._approve_plan(
                state, plan, analysis_state,
                "approved_after_clarification",
                allow_legacy_approved=allow_legacy_approved,
                escalation=escalation,
                receipt_answer=current,
                receipt_result={"action": "modify", "outcome": "proceed"},
                **({"lineage_override": lineage_override} if lineage_override else {}),
            )
            return "terminal"

        await _commit_plan_modify_outcome(
            self, state, analysis_state, gate, result,
            receipt_answer=current,
            previous_feedback=previous_feedback,
            escalation=escalation,
        )

    outcome = str(result.get("outcome") or "")
    if outcome == "clarify":
        await self._send_message(
            "status",
            result.get("clarification_question")
            or "Could you clarify?",
            AgentType.PI,
        )
    if outcome in ("clarify", "skipped"):
        return "clarify"
    return "revise"


async def _ensure_plan_recovery_instance(
    self, state, analysis_state, plan, gate: str,
) -> bool:
    """Open (or reuse) the explicit plan-recovery gate instance (§6.5.6).

    Runs *before* the gate's terminal-record snapshots: a session whose legacy
    cold approval could not be proven must not read the old ``plan.status`` and
    return as though the user had already decided.  The new instance:

    * carries a new instance id, its own recovery decision id, ``recovery_of``
      pointing at the old instance and the quarantined dispatch intents;
    * ``requires_explicit_user`` and a forced hard trigger, so it never runs on
      a countdown, a legacy wait of 0, or an inherited approval;
    * is consumed (the ``cold_plan_review`` intent) in the same save that opens
      it, and a later restart reuses it instead of opening a second one.
    """
    from ...services.gate_decisions import begin_gate_context
    from ...services.restart_intent import (
        active_restart_intent, consume_restart_intent, quarantined_dispatch_ids,
    )

    existing = gate_context(analysis_state, gate)
    intent = active_restart_intent(analysis_state)
    if intent is None or intent.kind != "cold_plan_review":
        return bool(
            existing.get("restart_recovery_intent_id") and existing.get("requires_explicit_user")
            and existing.get("plan_id") == str(plan.id)
            and not existing.get("terminal_recorded")
        )
    if existing.get("restart_recovery_intent_id") == intent.id and existing.get("instance_id"):
        state["plan_approved"] = False
        return True

    transaction = StateTransaction([state, analysis_state])
    try:
        previous_instance = str(existing.get("instance_id") or "")
        begin_gate_context(
            analysis_state,
            gate,
            round_number=analysis_state.current_round,
            stage=str(state.get("planning_stage", "full") or "full"),
            plan_id=str(getattr(plan, "id", "") or ""),
        )
        context = gate_context(analysis_state, gate)
        context["recovery_of"] = previous_instance or None
        context["restart_recovery_intent_id"] = str(intent.id)
        context["recovery_quarantined_dispatch_ids"] = quarantined_dispatch_ids(
            analysis_state
        )
        # Explicit user decision only: no timer, no inherited approval, no co-PI.
        context["requires_explicit_user"] = True
        context["hard_wait"] = True
        context["hard_wait_reason"] = "recovered_cold_approval"
        context["co_pi_may_answer"] = False
        context["allow_legacy_approved"] = False
        context["forced_hard_trigger"] = {
            "code": "recovered_cold_approval",
            "detail": (
                "This plan was reopened because its cold approval could not be "
                "proven from the committed decision records; it needs an "
                "explicit user decision."
            ),
            "all_details": [],
        }
        bind_gate_mandate(analysis_state, gate)
        mark_gate_context(
            analysis_state, gate,
            decision_id=gate_decision_id(analysis_state, gate, "recovery"),
            slot="recovery",
        )
        state["plan_approved"] = False
        state["should_continue"] = True
        state["human_stop_requested"] = False
        state["failed_node"] = None
        self._set_status(analysis_state, TaskStatus.WAITING_PLAN_REVIEW)
        analysis_state.waiting_input_started_at = utcnow()
        consume_restart_intent(
            analysis_state,
            consumed_by=f"plan_recovery:{context.get('instance_id') or ''}",
            kinds={"cold_plan_review"},
            clear_paused=False,
        )
        await self._send_state_sync(
            analysis_state, "plan_recovery_opened", raise_on_save_error=True,
        )
    except BaseException as exc:
        transaction.rollback(exc)
        raise
    return True


async def _user_review_gate_once(
    self, state: WorkflowState, *, lineage_override: Optional[str] = None,
) -> WorkflowState:
    """Present the analysis plan to the user for review and approval.

    Blocks until the user responds (approve/skip/modify).
    For modification requests, loops back to planning_dialogue.
    """
    from ..gate_recovery import bind_cold_gate_state

    state = bind_cold_gate_state(self, state, "user_review_gate")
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

    if await _ensure_plan_recovery_instance(
        self, state, analysis_state, plan, gate,
    ):
        # §6.5.6: a recovery instance never inherits the old approval and is
        # never decided by anything but an explicit user action.
        allow_legacy_approved = False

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
            # A wedged 0.68.7 session can carry the old lineage refusal text.
            # The repair path re-plans, so leaving it would feed a Host bug back
            # to the planner as if it were plan feedback.
            feedback = str(state.get("user_plan_feedback") or "")
            if "revision predecessor is not an approved plan version" in feedback:
                state["user_plan_feedback"] = None
            pending = [row for row in analysis_state.escalations
                       if row.gate == gate and row.gate_instance_id == retained.get("instance_id")
                       and row.status in {"answered", "timed_out"} and row.resolution_phase != "consumed"]
            for row in pending:
                record_resolution(row, "consumed", row.result_summary or {})
            if pending:
                if state["plan_approved"]:
                    self._set_status(analysis_state, TaskStatus.RUNNING)
                await self._send_state_sync(analysis_state, "gate_decision_consumed", raise_on_save_error=True)
        except BaseException as exc:
            transaction.rollback(exc)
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
            lineage_override=lineage_override,
        )

    # A durable HTTP answer is the authority for this presentation.  Apply it
    # before publishing or waiting, so expiry and a later signal can never
    # decide in its place, and the user is not asked the same question twice.
    consumed = await _consume_pending_plan_answer(
        self, state, plan, analysis_state, gate,
        allow_legacy_approved=allow_legacy_approved,
        lineage_override=lineage_override,
    )
    if consumed in ("terminal", "revise"):
        return state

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
    from backend.state import get_receipt_lock

    receipt_lock_id = str(
        getattr(self, "session_id", "")
        or getattr(analysis_state, "id", "")
        or ""
    )
    while True:
        consumed = await _consume_pending_plan_answer(
            self, state, plan, analysis_state, gate,
            allow_legacy_approved=allow_legacy_approved,
            lineage_override=lineage_override,
        )
        if consumed in ("terminal", "revise"):
            return state
        if consumed == "paused":
            await wait_until_resumed(self, analysis_state)
            continue
        if consumed == "retry":
            # An answer is pending but cannot be applied yet.  No timer may
            # decide in its place; wait for a retry signal, Resume or Stop.
            await _wait_for_plan_receipt_retry(self, analysis_state, gate)
            continue
        if pause_in_progress(self, analysis_state):
            await wait_until_resumed(self, analysis_state)
            continue
        async with get_receipt_lock(receipt_lock_id):
            if pause_in_progress(self, analysis_state) or _plan_pending_answer(analysis_state, gate, plan) is not None:
                continue
            context_now = gate_context(analysis_state, gate)
            if context_now.get("stop_recorded"):
                _apply_summary_stop()
                return state
            hard_trigger = _legacy_plan_hard_wait(analysis_state, gate, plan)
            hard_wait = bool(hard_trigger) or _plan_context_hard_wait(context_now)
            hard_reason = str(hard_trigger.get("code") or context_now.get("hard_wait_reason") or "")
            wait_seconds = -1 if hard_wait else resolve_plan_review_wait(analysis_state)
            transaction = StateTransaction(analysis_state)
            try:
                plan.status = "user_reviewing"
                self._set_status(analysis_state, TaskStatus.WAITING_PLAN_REVIEW)
                presentation = await publish_native_presentation(
                    self, analysis_state, gate, wait_seconds=wait_seconds, plan_id=str(plan.id),
                    hard_wait=hard_wait, hard_wait_reason=hard_reason, trigger=hard_trigger or None,
                    change_type=gate,
                )
            except BaseException as exc:
                transaction.rollback(exc)
                raise
        await self._send_message("plan_review", {
            "plan": plan.model_dump(mode="json"),
            "dialogue_html": dialogue_html,
            "phase": analysis_state.analysis_phase.value,
            "round": analysis_state.current_round,
            "stage": state.get("planning_stage", "full"),
            **presentation,
            "hard_wait": hard_wait,
            "hard_wait_reason": hard_reason,
            "requires_explicit_user": hard_wait,
        }, AgentType.PI)

        # Wait for a signal, the persisted deadline, or Pause.  No receipt
        # lock is held here: it is only crossed to decide what the wake means,
        # so Pause, Resume, Stop, withdrawal and the model stay serviceable.
        prev_action = self._plan_review_action
        self._plan_review_event.clear()
        self._plan_review_action = None
        injected_by_timer = False
        if _plan_pending_answer(analysis_state, gate, plan) is not None:
            continue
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
                # The receipt lock below still decides whether a durable
                # answer or a hard gate owns this presentation instead.
                injected_by_timer = True
                action = {"action": "skip", "user_input": ""}
            else:
                action = self._plan_review_action or {}
        else:
            logger.info(f"[{self.session_id}] Plan review action already received, skipping wait")
            action = prev_action

        # Consume: clear the slot + event so the next loop iteration (clarify
        # path) or the next gate invocation starts from a clean state.
        self._plan_review_action = None
        self._plan_review_event.clear()
        result = await _process_plan_wake_action(
            self, state, plan, analysis_state, gate, action,
            injected_by_timer=injected_by_timer, presentation=presentation,
            hard_wait=hard_wait,
            allow_legacy_approved=allow_legacy_approved,
            lineage_override=lineage_override,
        )
        if result in ("terminal", "revise"):
            return state
        if result == "retry":
            await _wait_for_plan_receipt_retry(self, analysis_state, gate)
            continue
        # A durable receipt committed while waiting (the next iteration
        # applies it), a withdrawn/stale wake-up (discarded), an expired hard
        # clock (retired for a fresh hard wait) or a clarification all return
        # here to republish/wait from the top of the loop.
        continue

    return state


def _plan_lineage_replan_key(analysis_state) -> str:
    """Stable lineage/round/stage key for the bounded Host replan budget."""
    from ...services.plan_scope import plan_scope_correction_key

    plan = getattr(analysis_state, "current_plan", None)
    try:
        base = plan_scope_correction_key(analysis_state, plan)
    except Exception:  # pragma: no cover - diagnostic key only
        base = str(getattr(analysis_state, "restore_branch_id", None) or "main")
    return base + ":lineage"


async def _ask_plan_host_integrity(
    self, state, exc, *, replan_available: bool = True,
) -> Optional[str]:
    """Ask how to resolve Host lineage/identity damage, outside every lock.

    The failed approval already rolled back, so the receipt is still pending
    and the gate context is not terminal.  This dialog only decides what the
    next step is; the durable outcome is written by the caller in the node's
    own save.

    ``replan_available=False`` is used by the one-shot PI finalizer, which has
    no dialogue loop left to regenerate the plan: there, "retry" means "keep
    this revision for the review gate", so it is offered under its own label
    instead of claiming a re-plan that cannot happen.
    """
    import uuid as _uuid

    from ...constants import LlmFailureAction, StateSyncChangeType, WaitInputReason

    analysis_state = state["analysis_state"]
    key = _plan_lineage_replan_key(analysis_state)
    replans = int(analysis_state.plan_lineage_replans.get(key, 0) or 0)
    # Keep the projection/UI order stable: retry, skip, terminate.
    # "Approve as a brand-new plan" is safe only when no execution review is
    # waiting for a revision: a fresh approval does not clear that pending
    # review, so offering it there would strand the run after approval.
    allowed = [
        action for action, offered in (
            # A spent replan budget only hides "retry" when a replan is what
            # the option offers; without one it means "keep this revision".
            ("retry", (not replan_available) or replans < 1),
            (
                "skip",
                getattr(
                    analysis_state.round_loop, "pending_execution_review", None,
                ) is None,
            ),
            ("terminate", True),
        ) if offered
    ]
    info = {
        "failure_kind": "plan_lineage_unresolved",
        "question_token": _uuid.uuid4().hex,
        "code": str(getattr(exc, "code", "") or "plan_lineage_unresolved"),
        "detail": str(exc)[:2000],
        "error": str(exc)[:2000],
        "allowed_actions": allowed,
        "replan_count": replans,
        "replan_available": bool(replan_available),
        "plan_id": str(getattr(analysis_state.current_plan, "id", "") or ""),
    }
    resolution = await self._drive_hitl_gate(
        "user_review_gate",
        analysis_state,
        reason=WaitInputReason.LLM_FAILURE.value,
        info_attr="llm_failure_info",
        info_payload=info,
        enter_change=StateSyncChangeType.LLM_FAILURE.value,
        exit_change=StateSyncChangeType.LLM_RETRY.value,
        clear_cache_on_retry=False,
        auto_retry=False,
        require_explicit_resolution=True,
    )
    if resolution == LlmFailureAction.RETRY:
        return "retry"
    if resolution == LlmFailureAction.SKIP:
        return "skip"
    if resolution == LlmFailureAction.TERMINATE:
        return "terminate"
    return None


def _withdraw_plan_receipt(analysis_state, gate: str) -> None:
    """Drop the answer that could not be applied before choosing a new path."""
    from ...services.gate_receipts import pending_answer, withdraw_pending_answer

    pending = pending_answer(analysis_state, gate)
    if not isinstance(pending, dict):
        return
    try:
        withdraw_pending_answer(
            analysis_state,
            gate,
            instance_id=pending.get("instance_id"),
            presentation_revision=pending.get("presentation_revision"),
            reason="plan_lineage_unresolved",
            actor="user",
        )
    except ValueError:
        logger.warning(
            "[%s] Could not withdraw the plan receipt for %s after Host "
            "lineage failure; it stays pending",
            getattr(analysis_state, "id", ""), gate,
        )


def _record_plan_host_outcome(self, state, action: str, exc) -> None:
    """Audit the user's resolution of an unresolvable plan lineage."""
    analysis_state = state["analysis_state"]
    gate = _plan_gate_name(analysis_state, analysis_state.current_plan, state)
    _record_plan_gate_decision(
        analysis_state, applied=False, gate=gate,
        action={
            "action": action,
            "reason": "plan_lineage_unresolved",
            "detail": str(exc)[:500],
        },
    )


async def _ask_plan_declaration(self, state, detail: str, key: str) -> Optional[str]:
    """Ask whether to spend one more model correction or stop.

    The third consecutive declaration rejection is a Host question: the model
    already saw the same concrete error twice.  A user may grant one more
    correction per context, at most twice, before only stopping is offered.
    """
    import uuid as _uuid

    from ...constants import LlmFailureAction, StateSyncChangeType, WaitInputReason

    analysis_state = state["analysis_state"]
    grants = analysis_state.plan_declaration_grants
    used = int(grants.get(key, 0) or 0)
    allowed = ["terminate"]
    if used < 2:
        allowed.insert(0, "retry")
    info = {
        "failure_kind": "plan_declaration_unresolved",
        "question_token": _uuid.uuid4().hex,
        "code": "plan_declaration_unresolved",
        "detail": detail[:2000],
        "error": detail[:2000],
        "allowed_actions": allowed,
        "grant_count": used,
        "scope_key": key,
    }
    resolution = await self._drive_hitl_gate(
        "user_review_gate",
        analysis_state,
        reason=WaitInputReason.LLM_FAILURE.value,
        info_attr="llm_failure_info",
        info_payload=info,
        enter_change=StateSyncChangeType.LLM_FAILURE.value,
        exit_change=StateSyncChangeType.LLM_RETRY.value,
        clear_cache_on_retry=False,
        auto_retry=False,
        require_explicit_resolution=True,
    )
    if resolution == LlmFailureAction.RETRY:
        return "retry"
    if resolution == LlmFailureAction.TERMINATE:
        return "terminate"
    return None


async def _approve_fresh_plan_as_user(
    self, state: WorkflowState, *, lineage_override: str = "fresh",
) -> WorkflowState:
    """Apply the user's "approve as brand-new" choice with user identity.

    The plan gate is not re-entered: in tiered mode that would let a Co-PI or
    timer approval run without the lineage override, fail identically, and
    report the failure back to the user.  The approval is audited as a user
    decision carrying the override.

    A refused save keeps the accepted receipt pending, exactly like the normal
    durable-receipt path: the gate parks until the same answer is retried,
    withdrawn or stopped instead of failing the review node, which has no
    retry of its own.
    """
    from backend.state import get_receipt_lock
    from ...services.escalations import escalation_for_gate

    analysis_state = state["analysis_state"]
    plan = analysis_state.current_plan
    gate = _plan_gate_name(analysis_state, plan, state)
    lock_id = str(
        getattr(self, "session_id", "") or getattr(analysis_state, "id", "") or ""
    )
    previous_feedback = state.get("user_plan_feedback")
    # Once a save had to be retried, this call is only an application of that
    # accepted receipt: losing it means the user withdrew, not that the plan
    # may now be approved without one.
    requires_receipt = False
    parked_identity: tuple = ()
    while True:
        save_error = None
        async with get_receipt_lock(lock_id):
            # Same receipt validation as a gate application: a receipt for
            # another plan version or a stale presentation is not authority
            # for this approval.  Read it under the lock: another waiter may
            # apply or withdraw it while the question above was open.
            receipt = _plan_pending_answer(analysis_state, gate, plan)
            if requires_receipt and (
                receipt is None
                or _plan_receipt_identity(receipt) != parked_identity
            ):
                # The answer was withdrawn, or replaced by a new one (for
                # example a fresh "modify").  Either way this call must not
                # apply anything: the gate consumes the new answer with its
                # own interpretation.
                raise _PlanAnswerWithdrawn()
            receipt_action, receipt_data = (
                _pending_plan_action(receipt)
                if isinstance(receipt, dict)
                else ("", {})
            )
            # A "modify" receipt that the PI interpreted as "proceed" is the
            # only way to reach Host damage here; 0.68.12 consumed it, so
            # consume it too instead of leaving an answered receipt on a
            # closed gate.
            applies_receipt = receipt_action in {"approve", "skip", "modify"}
            if receipt_action in {"approve", "skip"}:
                receipt_result = {"action": receipt_action}
            elif applies_receipt:
                receipt_result = {
                    "action": "modify",
                    "outcome": str(receipt_data.get("outcome") or "proceed"),
                }
            else:
                receipt_result = None
            context = gate_context(analysis_state, gate)
            row = escalation_for_gate(
                analysis_state, gate,
                context.get("instance_id") if context else None,
            )
            mark_gate_context(
                analysis_state, gate,
                pending_actor="user", pending_action={"action": "approve"},
            )
            try:
                approved = await self._approve_plan(
                    state, plan, analysis_state, "approved",
                    allow_legacy_approved=bool(
                        plan is not None
                        and plan.status == "approved"
                        and plan.scope_contract_version is None
                    ),
                    escalation=row,
                    receipt_answer=receipt if applies_receipt else None,
                    receipt_result=receipt_result,
                    lineage_override=lineage_override,
                )
            except PlanHostIntegrityError as exc:
                _record_plan_host_outcome(self, state, "approve_fresh", exc)
                await self._send_message(
                    "error",
                    "The plan still cannot be approved as a new plan: "
                    + str(exc)[:1200],
                    AgentType.PI,
                )
                state["plan_approved"] = False
                return state
            except _PlanAnswerSaveError as exc:
                # The approval rolled back and the receipt is still pending.
                save_error = exc
                requires_receipt = True
                parked_identity = (
                    _plan_receipt_identity(receipt)
                    if isinstance(receipt, dict)
                    else ()
                )
        if save_error is None:
            break
        # Park outside the receipt lock so Pause, Resume, Stop and withdrawal
        # stay serviceable while the answer cannot be committed.  The session
        # waits at the plan gate, not as a running task: a RUNNING status
        # rejects Resume, which is the only recovery that re-applies the
        # pending receipt.
        self._set_status(analysis_state, TaskStatus.WAITING_PLAN_REVIEW)
        # The parked status must reach an open page without a reload: the
        # answer-received bar, withdraw and Resume all appear from this sync.
        # It is a projection only; the persisted status is the one the rollback
        # already kept.
        await self._send_state_sync(analysis_state, gate, persist=False)
        self._plan_review_event.clear()
        self._plan_review_action = None
        state["plan_approved"] = False
        state["user_plan_feedback"] = previous_feedback
        await _notify_plan_receipt_retry(self, gate, save_error)
        pending = _plan_pending_answer(analysis_state, gate, plan)
        if pending is None or _plan_receipt_identity(pending) != parked_identity:
            # Withdrawn or replaced before the wait started: back to the gate
            # so a new answer is interpreted instead of being consumed here.
            raise _PlanAnswerWithdrawn()
        await _wait_for_plan_receipt_retry(self, analysis_state, gate)
        context = gate_context(analysis_state, gate)
        if context.get("stop_recorded"):
            state.update(
                plan_approved=False, should_continue=False,
                human_stop_requested=True,
            )
            return state
        previous_feedback = state.get("user_plan_feedback")
    if approved:
        state.pop("plan_lineage_replan_requested", None)
        return state
    state["plan_approved"] = False
    return state


async def _user_review_gate(self, state: WorkflowState) -> WorkflowState:
    """Run the plan gate and surface Host lineage damage as a user question.

    Approval itself is atomic: ``_approve_plan`` rolls back and re-raises
    ``PlanHostIntegrityError`` before any terminal gate write, so the receipt
    stays pending.  This wrapper asks after the receipt lock has been released
    and then either re-plans once, re-approves the plan as brand-new (user
    only, no pending review), stops with a report, or leaves the receipt
    pending for a fixed build plus Resume.
    """
    from ..gate_recovery import bind_cold_gate_state

    # A cold reuse hands the wrapper a deserialized checkpoint copy; only the
    # inner gate rebound it.  Bind once here so questions, replan counters and
    # the fresh approval land on the live session owner.  Later calls are
    # no-ops because the binding is consumed.
    state = bind_cold_gate_state(self, state, "user_review_gate")
    while True:
        try:
            result = await _user_review_gate_once(self, state)
        except PlanHostIntegrityError as exc:
            action = await _ask_plan_host_integrity(self, state, exc)
            analysis_state = state["analysis_state"]
            if action == "skip":
                # Apply the user's fresh approval directly instead of
                # re-entering the whole gate.  In tiered mode a re-entry lets
                # a Co-PI or timer approval run again without the override,
                # fail identically, and hand the user an error.  Fall through
                # to the declaration check below: the fresh approval can still
                # end in a rejected cohort declaration.
                try:
                    result = await _approve_fresh_plan_as_user(self, state)
                except _PlanAnswerWithdrawn:
                    # The answer being applied was withdrawn while it could
                    # not be saved.  Re-enter the gate so it waits for the
                    # user's next decision instead of approving without a
                    # receipt or dropping into a new planning round.
                    continue
            elif action == "retry":
                _record_plan_host_outcome(self, state, "replan", exc)
                _withdraw_plan_receipt(analysis_state, _plan_gate_name(
                    analysis_state, analysis_state.current_plan, state,
                ))
                key = _plan_lineage_replan_key(analysis_state)
                analysis_state.plan_lineage_replans[key] = (
                    int(analysis_state.plan_lineage_replans.get(key, 0) or 0) + 1
                )
                state["plan_approved"] = False
                state["should_continue"] = True
                state["human_stop_requested"] = False
                state["user_plan_feedback"] = None
                self._set_status(analysis_state, TaskStatus.RUNNING)
                return state
            elif action == "terminate":
                from ...services.execution_cycles import record_user_summary_request

                _record_plan_host_outcome(self, state, "terminate", exc)
                record_user_summary_request(
                    analysis_state,
                    reason="User stopped after a Host plan-lineage failure.",
                )
                state["plan_approved"] = False
                state["should_continue"] = False
                state["human_stop_requested"] = True
                self._set_status(analysis_state, TaskStatus.RUNNING)
                return state
            else:
                # Dialog closed or cancelled: leave the receipt pending.  A
                # fixed build plus Resume re-enters this same path.
                state["plan_approved"] = False
                return state

        pending_question = state.pop("plan_declaration_exhausted", None)
        if isinstance(pending_question, dict):
            key = str(pending_question.get("key") or "")
            detail = str(pending_question.get("detail") or "")
            action = await _ask_plan_declaration(self, state, detail, key)
            analysis_state = state["analysis_state"]
            if action == "retry":
                grants = analysis_state.plan_declaration_grants
                grants[key] = int(grants.get(key, 0) or 0) + 1
                state["user_plan_feedback"] = (
                    "The plan's cohort declaration is still invalid after "
                    "repeated corrections: " + detail[:1000]
                    + " Please correct the declaration once more."
                )
                state["plan_approved"] = False
                state["should_continue"] = True
                state["human_stop_requested"] = False
                self._set_status(analysis_state, TaskStatus.RUNNING)
                return state
            if action == "terminate":
                from ...services.execution_cycles import record_user_summary_request

                record_user_summary_request(
                    analysis_state,
                    reason=(
                        "User stopped after repeated cohort declaration "
                        "failures."
                    ),
                )
                state["plan_approved"] = False
                state["should_continue"] = False
                state["human_stop_requested"] = True
                self._set_status(analysis_state, TaskStatus.RUNNING)
                return state
            state["plan_approved"] = False
            return state
        return result


async def _nonlegacy_plan_review_gate(
    self, state: WorkflowState, plan, analysis_state,
    *, allow_legacy_approved: bool,
    lineage_override: Optional[str] = None,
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
                    lineage_override=lineage_override,
                )
            except BaseException as exc:
                transaction.rollback(exc)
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
                except BaseException as exc:
                    processing.rollback(exc)
                    raise
                pi_judgment = await _interpret_plan_feedback(
                    self, analysis_state, plan, user_input,
                )
                context_now = gate_context(analysis_state, gate)
                if (
                    analysis_state.status == TaskStatus.PAUSED
                ):
                    await wait_until_resumed(self, analysis_state)
                if (
                    context_now.get("stop_recorded")
                    or context_now.get("terminal_recorded")
                ):
                    if context_now.get("stop_recorded"):
                        state["plan_approved"] = False
                        state["should_continue"] = False
                    return "terminal"
                transaction = StateTransaction(analysis_state)
                stored = _plan_feedback_outcome(
                    pi_judgment, user_input=user_input,
                    hard=_plan_context_hard_wait(context_now),
                )
                row.result_summary = dict(stored)
                row.resolution_phase = "applied"
                try:
                    await self._send_state_sync(
                        analysis_state, "plan_modify_result",
                        **({"raise_on_save_error": True} if durable else {}),
                    )
                except BaseException as exc:
                    transaction.rollback(exc)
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
                            **(
                                {"lineage_override": lineage_override}
                                if lineage_override else {}
                            ),
                        )
                    except BaseException as exc:
                        transaction.rollback(exc)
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
                except BaseException as exc:
                    transaction.rollback(exc)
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
                except BaseException as exc:
                    transaction.rollback(exc)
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
                except BaseException as exc:
                    transaction.rollback(exc)
                    raise
            return "revise"
        return "wait"

    async def consume(row) -> str:
        # A row answered through the escalation surface also carries the
        # generic plan receipt.  The native consumer applies both views in the
        # same durable result; rows persisted by an older build (received
        # before receipts existed) keep the row-only path.
        from ...services.gate_receipts import pending_answer_for_escalation

        if pending_answer_for_escalation(
            analysis_state, gate, getattr(row, "id", None),
        ) is not None:
            return await _consume_pending_plan_answer(
                self, state, plan, analysis_state, gate,
                allow_legacy_approved=allow_legacy_approved,
                escalation=row,
                lineage_override=lineage_override,
            )
        return await consume_answer(row)

    # Recovery before any new question.
    async def recover_timed_out(row) -> bool:
        context_now = gate_context(analysis_state, gate)
        if context_now.get("terminal_recorded"):
            record_resolution(row, "consumed", row.result_summary or {})
            return True
        action = timer_action_for_gate(gate, row.answer)
        try:
            from backend.services.escalations import validate_recovered_timer_action
            validated = validate_recovered_timer_action(
                analysis_state, gate, row, action,
            )
        except (GateActionError, TypeError):
            transaction = StateTransaction(analysis_state)
            from backend.services.escalations import reopen_invalid_timer_answer
            reopen_invalid_timer_answer(analysis_state, row)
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
        except BaseException as exc:
            transaction.rollback(exc)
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
        outcome = await consume(row)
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
        pending = _plan_pending_answer(analysis_state, gate, plan)
        _plan_gate_trace(
            "gate_loop", gate=gate, instance=context.get("instance_id"),
            session_status=str(getattr(analysis_state, "status", "")),
            row_status=getattr(row, "status", None),
            row_phase=getattr(row, "resolution_phase", None),
            pending=bool(pending),
            terminal_recorded=context.get("terminal_recorded"),
            plan_approved=state.get("plan_approved"),
            plan_status=getattr(plan, "status", None),
        )
        if pending is not None:
            # A durable answer owns this presentation.  Apply it before any
            # new question can be published over the display it answered.
            escalation_row = row
            if escalation_row is None:
                extra = pending.get("extra")
                extra = extra if isinstance(extra, dict) else {}
                linked_id = str(extra.get("escalation_id") or "")
                escalation_row = next(
                    (
                        item for item in reversed(analysis_state.escalations)
                        if linked_id and str(item.id) == linked_id
                    ),
                    None,
                )
            consumed = await _consume_pending_plan_answer(
                self, state, plan, analysis_state, gate,
                allow_legacy_approved=allow_legacy_approved,
                escalation=escalation_row,
                lineage_override=lineage_override,
            )
            if consumed in ("terminal", "revise"):
                return state
            if consumed == "paused":
                await wait_until_resumed(self, analysis_state)
            elif consumed == "retry":
                await _wait_for_plan_receipt_retry(
                    self, analysis_state, gate,
                )
            continue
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
                await wait_until_resumed(self, analysis_state)
                decision = await call_gate_model(
                    self, analysis_state, gate, gate_ctx,
                )
            await wait_until_resumed(self, analysis_state)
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
            # §6.5.6: a reopened cold approval is decided by the user only, so a
            # tiered co-PI may not answer it on their behalf.
            recovery_user_only = bool(
                current_context.get("recovery_of")
                and (
                    current_context.get("requires_explicit_user")
                    or current_context.get("co_pi_may_answer") is False
                )
            )
            if (
                mode == "tiered"
                and not recovery_user_only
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
                    except BaseException as exc:
                        transaction.rollback(exc)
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
                attach_trigger_context(analysis_state, row, trigger)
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
            except BaseException as exc:
                transaction.rollback(exc)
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
                **gate_presentation_identity(analysis_state, gate, wait_seconds=-1),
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
            except BaseException as exc:
                transaction.rollback(exc)
                raise
            await self._send_state_sync(
                analysis_state, "gate_protocol_ready", persist=False,
            )
        outcome = await wait_for_escalation_or_pause(
            self, self._plan_review_event, analysis_state, row,
        )
        if outcome == "paused":
            await wait_until_resumed(self, analysis_state)
            rearm_paused_timer(row, analysis_state)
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
            except BaseException as exc:
                transaction.rollback(exc)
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
            result = await consume(row)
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
