"""Bioinformatics-PI planning dialogue phases."""
from __future__ import annotations

import uuid
from copy import deepcopy
from datetime import datetime
from ..helpers import WorkflowSupersededError, WorkflowTerminatedError
from ...services.state_transaction import StateTransaction


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )


def _revision_base(analysis_state):
    """The committed plan an execution-requested revision must revise.

    The dialogue keeps a just-drafted revision in ``current_plan`` for the
    model to approve.  That draft is only a sibling of the next revision (both
    branch off the executed plan), so using it as the predecessor makes the
    Host reject the approval as "the current plan is not on the revision
    lineage".  The execution review names the executed plan; use that.
    """
    from ...services.plan_versions import committed_plan_version

    pending = getattr(
        getattr(analysis_state, "round_loop", None), "pending_execution_review",
        None,
    )
    if pending is not None:
        committed = committed_plan_version(
            analysis_state, str(getattr(pending, "plan_id", "") or ""),
        )
        if committed is not None:
            return committed
    return getattr(analysis_state, "current_plan", None)


async def _approve_text_revision_directly(
    self, state, analysis_state, plan, *, previous_plan, replan_available: bool = True,
) -> bool:
    """Approve an in-scope revision without the user gate when policy allows."""
    from ...models.plan_text import plan_body
    from ...services.plan_approval import (
        PlanCohortTriggerError,
        PlanDeclarationError,
        PlanHostIntegrityError,
        PlanPreparationError,
        PlanScopeApprovalError,
        complete_text_plan_approval,
        prepare_plan_approval,
    )
    from ...services.research_mandate import (
        evaluate_predecision_triggers,
        scan_citations,
    )

    pending = analysis_state.round_loop.pending_execution_review
    mandate = (
        pending.revision_mandate_snapshot
        if pending is not None else None
    )
    if mandate is None:
        # Historical pending state can predate the explicit revision
        # snapshot.  Capture once here; re-entry sees the stored value.
        mandate = analysis_state.research_mandate.model_copy(deep=True)
        if pending is not None:
            pending.revision_mandate_snapshot = mandate.model_copy(deep=True)

    async def _return_to_user_gate(
        detail: str, *, hard_trigger: dict | None = None,
    ) -> bool:
        from ...services.gate_decisions import (
            bind_gate_mandate, ensure_gate_context,
        )

        context = ensure_gate_context(
            analysis_state,
            "plan_revision",
            round_number=analysis_state.current_round,
            stage=str(getattr(plan, "stage", "") or ""),
            plan_id=str(getattr(plan, "id", "") or ""),
            fresh_on_terminal=True,
        )
        forced = (
            dict(hard_trigger) if isinstance(hard_trigger, dict) else None
        )
        if forced is not None:
            forced["detail"] = str(
                forced.get("detail") or detail or ""
            )[:1200]
            # Persist the native hard-wait reason with the gate presentation.
            # Without it the next review loop would only see timeout/reserved
            # policy and could auto-skip a revision that cites mandate
            # authority.
            context["forced_hard_trigger"] = forced
        else:
            context.pop("forced_hard_trigger", None)
        bind_gate_mandate(analysis_state, "plan_revision", mandate=mandate)
        plan.status = "user_reviewing"
        state["plan_approved"] = False
        state["plan_revision_needed"] = True
        state["plan_revision_gate"] = True
        state["plan_revision_gate_instance_id"] = context.get("instance_id")
        if detail:
            state["user_plan_feedback"] = detail[:1200]
        # Durably commit the hard-wait facts before the presentation is
        # republished.
        await self._send_state_sync(
            analysis_state, "plan_revision_gate", raise_on_save_error=True,
        )
        return False

    if mandate.autonomy == "manual":
        return await _return_to_user_gate(
            "Manual autonomy requires user review of this plan revision."
        )

    hard_trigger = evaluate_predecision_triggers(
        analysis_state, "plan_revision", mandate,
    )
    reserved_decisions = set(mandate.reserved_decisions or [])
    if hard_trigger is None and (
        "plan_revision" in reserved_decisions
        or "plan_review" in reserved_decisions
    ):
        hard_trigger = {
            "code": "reserved_decision",
            "detail": "reserved decision: plan_review",
        }
    review = dict(getattr(pending, "review", None) or {})
    revision_text = "\n".join(
        str(value or "")
        for value in (
            getattr(plan, "change_explanation", ""),
            getattr(plan, "revision_reason", ""),
            review.get("reasoning"),
            review.get("requested_change"),
            review.get("issues"),
            plan_body(plan),
        )
    )
    citations = scan_citations(mandate, revision_text)
    authority_request = bool(
        citations["cited_red_lines"]
        or citations["cited_objective_id"]
        or citations["unknown_authority_reference"]
    )
    if hard_trigger is not None or authority_request:
        detail = (
            str(hard_trigger.get("detail") or "")
            if hard_trigger is not None else ""
        )
        if authority_request:
            detail = "; ".join(
                item for item in (
                    detail,
                    "the revision cites mandate authority (red line/objective)",
                ) if item
            )
        return await _return_to_user_gate(
            detail,
            hard_trigger=(
                hard_trigger
                or {"code": "authority_reference", "detail": detail}
            ),
        )

    prior_current = analysis_state.current_plan
    transaction = StateTransaction(analysis_state)
    try:
        prepare_plan_approval(analysis_state, plan)
        declared = str(getattr(plan, "revision_of", "") or "")
        target = str(getattr(previous_plan, "id", "") or "")
        if previous_plan is not None and declared != target:
            # A revision drafted from a sibling draft may name that sibling.
            # Normalise only when the declared predecessor resolves to the
            # same committed plan; any other declaration is a real anomaly
            # and must reach the Host as an error instead of being rewritten
            # away here (which would also bypass its round/stage checks).
            from ...services.plan_versions import resolve_lineage

            resolved = resolve_lineage(analysis_state, declared) if declared else None
            if (
                resolved is not None
                and resolved.kind == "committed"
                and str(resolved.plan_id or "") == target
            ):
                plan.revision_of = previous_plan.id
        if prior_current is not previous_plan:
            # ``install_revision`` is the only revision installer.  The dialogue
            # has already made the draft (or its sibling) current for
            # presentation; restore the committed predecessor so the installer
            # can archive it and install the draft.
            analysis_state.current_plan = previous_plan
        complete_text_plan_approval(
            analysis_state,
            plan,
            actor="co_pi",
            decision_id=f"plan_revision:{plan.id}",
            mandate=mandate,
            planning_stage=str(
                getattr(plan, "stage", "") or "full"
            ),
            escalation_id=(
                getattr(pending, "escalation_id", None)
                if pending is not None else None
            ),
        )
        # Retire the revision gate context once the revision is approved:
        # leaving it open made the next initial-plan review look like another
        # revision gate and required a fresh presentation that never came.
        from ...services.gate_decisions import gate_context

        revision_context = gate_context(analysis_state, "plan_revision")
        if revision_context is not None:
            revision_context["terminal_recorded"] = True
            revision_context["presentation_resolved"] = True
            revision_context.pop("forced_hard_trigger", None)
            revision_context.pop("hard_wait", None)
            revision_context.pop("hard_wait_reason", None)
            revision_context.pop("requires_explicit_user", None)
        await self._send_state_sync(
            analysis_state, "plan_revision_approved", raise_on_save_error=True,
        )
        return True
    except PlanCohortTriggerError as exc:
        transaction.rollback()
        return await _return_to_user_gate(
            str(exc),
            hard_trigger=(
                getattr(exc, "trigger", None)
                or {"code": "cohort_declaration"}
            ),
        )
    except PlanScopeApprovalError as exc:
        transaction.rollback()
        return await _return_to_user_gate(
            str(exc),
            hard_trigger={
                "code": exc.code,
                "detail": exc.decision.detail,
            },
        )
    except PlanHostIntegrityError as exc:
        # Host lineage damage is not a plan-content error: do not write model
        # feedback.  The approval transaction rolled back, so the durable
        # answer (when one exists) is still pending.  Ask after the rollback.
        transaction.rollback()
        from ...models.schemas import TaskStatus
        from .review import _ask_plan_host_integrity, _record_plan_host_outcome

        action = await _ask_plan_host_integrity(
            self, state, exc, replan_available=replan_available,
        )
        plan.status = "user_reviewing"
        state["plan_approved"] = False
        state["user_plan_feedback"] = None
        if action == "retry":
            if not replan_available:
                # The one-shot PI finalizer has no dialogue loop left to
                # regenerate: keep this revision as the gate subject instead of
                # spending the dialogue's re-plan budget on an approval that
                # would fail again.
                _record_plan_host_outcome(self, state, "keep_revision", exc)
                analysis_state.current_plan = plan
                plan.status = "user_reviewing"
                state["plan_revision_needed"] = True
                state["should_continue"] = True
                self._set_status(analysis_state, TaskStatus.RUNNING)
                return False
            _record_plan_host_outcome(self, state, "replan", exc)
            from .review import _plan_lineage_replan_key

            replan_key = _plan_lineage_replan_key(analysis_state)
            analysis_state.plan_lineage_replans[replan_key] = (
                int(analysis_state.plan_lineage_replans.get(replan_key, 0) or 0)
                + 1
            )
            # Return to the committed predecessor instead of routing the same
            # broken revision back into the user gate: resubmitting it would
            # fail identically.  The next planning round regenerates from the
            # last approved plan.
            if previous_plan is not None:
                analysis_state.current_plan = previous_plan
            plan.status = "rejected"
            state["plan_revision_needed"] = True
            state["plan_lineage_replan_requested"] = True
            state["should_continue"] = True
            self._set_status(analysis_state, TaskStatus.RUNNING)
            return False
        if action == "terminate":
            from ...services.execution_cycles import record_user_summary_request

            _record_plan_host_outcome(self, state, "terminate", exc)
            record_user_summary_request(
                analysis_state,
                reason="User stopped after a Host plan-lineage failure.",
            )
            state["should_continue"] = False
            state["human_stop_requested"] = True
            self._set_status(analysis_state, TaskStatus.RUNNING)
            return False
        return False
    except PlanDeclarationError as exc:
        # Direct revision approval has no gate context to ask through later,
        # so it asks here after rolling the failed approval back.
        transaction.rollback()
        from ...models.schemas import TaskStatus
        from ...services.plan_scope import plan_scope_correction_key
        from .review import _ask_plan_declaration

        detail = str(exc)[:1200]
        key = (
            plan_scope_correction_key(analysis_state, plan)
            + ":declaration"
        )
        rejections = analysis_state.plan_declaration_rejections
        count = int(rejections.get(key, 0)) + 1
        rejections[key] = count
        plan.status = "user_reviewing"
        state["plan_approved"] = False
        if count < 3:
            state["user_plan_feedback"] = (
                "The plan's cohort declaration is invalid: " + detail
            )
            return False
        action = await _ask_plan_declaration(self, state, detail, key)
        if action == "retry":
            grants = analysis_state.plan_declaration_grants
            grants[key] = int(grants.get(key, 0) or 0) + 1
            state["user_plan_feedback"] = (
                "The plan's cohort declaration is still invalid after "
                "repeated corrections: " + detail
                + ". Please correct the declaration once more."
            )
            state["plan_revision_needed"] = True
            state["should_continue"] = True
            self._set_status(analysis_state, TaskStatus.RUNNING)
            return False
        if action == "terminate":
            from ...services.execution_cycles import record_user_summary_request

            record_user_summary_request(
                analysis_state,
                reason="User stopped after repeated cohort declaration failures.",
            )
            state["should_continue"] = False
            state["human_stop_requested"] = True
            self._set_status(analysis_state, TaskStatus.RUNNING)
        return False
    except PlanPreparationError as exc:
        transaction.rollback()
        plan.status = "user_reviewing"
        state["plan_approved"] = False
        state["user_plan_feedback"] = (
            "The revised plan could not be approved: " + str(exc)[:1200]
        )
        return False
    except BaseException as exc:
        transaction.rollback(exc)
        raise


def _foundation_decision_text(
    candidate: dict,
    *,
    capture_reason: str = "",
) -> str:
    later = int(candidate.get("later_execution_count") or 0)
    reason = str(
        candidate.get("last_capture_disclosure")
        or capture_reason
        or "the kernel did not expose a canonical AnnData object"
    )
    return (
        "Round 1 has no usable AnnData checkpoint.\n\n"
        f"Last capture failure: {reason}\n"
        f"Recorded executions after the last eligible Round 1 receipt: {later}.\n\n"
        "Choose how to continue:\n"
        "- Retry: recapture a checkpoint from the current live kernel object. "
        "It may already include changes from those later executions, and the "
        "inventory records that this is a recapture.\n"
        "- Skip: continue without a checkpoint. Later steps use the live kernel "
        "object; the Round 1 state cannot be restored from a checkpoint after "
        "a kernel restart, and this limitation is written into the report.\n"
        "- Terminate: stop now and generate the final report."
    )


def _is_commit_interruption(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (asyncio.CancelledError, WorkflowSupersededError, WorkflowTerminatedError),
    )


async def _mark_foundation_decision_failed(self, analysis_state, state, reason: str):
    from ...models.schemas import TaskStatus

    analysis_state.status = TaskStatus.FAILED
    state["failed_node"] = "planning_dialogue"
    state["plan_scope_save_failed"] = True
    state["should_continue"] = False
    sandbox = dict(getattr(analysis_state, "sandbox_state", None) or {})
    sandbox["failed_node"] = "planning_dialogue"
    analysis_state.sandbox_state = sandbox
    try:
        await self._send_state_sync(analysis_state, "planning_aborted")
    except Exception:
        pass
    return "failed"


async def _recapture_foundation(self, analysis_state, candidate, token):
    """Recapture from the live kernel, then commit inventory + disclosure once."""
    from ...models.schemas import TaskStatus
    from ...services.plan_scope import (
        FoundationInventoryError,
        _accepted_round1_foundation_plan,
        capture_accepted_foundation_inventory,
        current_lineage_id,
        foundation_decision_candidate,
    )
    from ...services.state_transaction import (
        StateTransaction, durable_state_commit_confirmed,
    )
    from ..adata_checkpoint_hooks import (
        capture_and_persist_boundary,
        finalize_boundary_after_state_commit,
    )

    plan_id = str(candidate.get("plan_id") or "")
    stage = str(candidate.get("stage") or "full")
    lineage_id = str(candidate.get("lineage_id") or current_lineage_id(analysis_state))
    plan = _accepted_round1_foundation_plan(analysis_state, lineage_id)
    if plan is None or str(getattr(plan, "id", "") or "") != plan_id:
        return ("capture_failed", "the accepted Round 1 plan is no longer available")
    receipt_ids = list(candidate.get("receipt_ids") or [])
    later = int(candidate.get("later_execution_count") or 0)
    refreshed = foundation_decision_candidate(analysis_state)
    if refreshed is not None and str(refreshed.get("plan_id") or "") == plan_id:
        later = int(refreshed.get("later_execution_count") or 0)
    transaction = StateTransaction(analysis_state)
    try:
        outcome = await capture_and_persist_boundary(
            self,
            analysis_state,
            boundary=(
                "stage1_complete" if stage == "stage1" else "round_complete"
            ),
            event_scope=f"foundation_recapture:{plan_id}",
            recapture_nonce=str(token),
            round_number=1,
            planning_stage=stage,
            source_plan_id=plan_id,
            execution_ids_at_capture=receipt_ids,
            attempt_execution_ids_at_capture=receipt_ids,
            research_label=(
                f"Recaptured at Round {analysis_state.current_round} "
                f"({stage}) planning start"
            ),
            summary_at_capture=(
                f"Recaptured at Round {analysis_state.current_round} ({stage}) "
                f"planning start; {later} recorded execution(s) after the last "
                "eligible Round 1 receipt"
            ),
            save_runtime=True,
            persist_state=False,
            preflight=False,
        )
    except (
        asyncio.CancelledError, WorkflowTerminatedError, WorkflowSupersededError,
    ) as exc:
        # Pass the exception so a cancellation that already reached disk is
        # never rolled back (StateTransaction honours the commit receipt).
        transaction.rollback(exc)
        raise
    except Exception as exc:
        transaction.rollback(exc)
        logger.warning("Round 1 foundation recapture failed", exc_info=True)
        return ("capture_failed", str(exc))
    if outcome.record is None or not outcome.available:
        transaction.rollback()
        return (
            "capture_failed",
            str(
                outcome.disclosure
                or outcome.error_summary
                or "capture failed"
            ),
        )
    try:
        inventory = capture_accepted_foundation_inventory(
            analysis_state,
            plan,
            outcome.record,
            provenance="recaptured",
            plan_level_execution_ids=receipt_ids,
        )
    except (FoundationInventoryError, ValueError) as exc:
        transaction.rollback(exc)
        return ("capture_failed", str(exc))
    try:
        inventory.foundation_mode = "recaptured"
        inventory.foundation_disclosure = {
            "decision_id": f"foundation_decision:{token}",
            "decided_by": "user",
            "decided_at": datetime.now().isoformat(),
            "decided_round": int(analysis_state.current_round or 0),
            "decided_stage": stage,
            "later_execution_count": later,
            "capture_disclosure": str(
                candidate.get("last_capture_disclosure") or ""
            ),
            "captured_at_round": int(analysis_state.current_round or 0),
            "captured_at_stage": stage,
            "checkpoint_id": str(outcome.record.checkpoint_id or ""),
            "note": (
                "Round 1 foundation checkpoint was recaptured from the live "
                f"kernel at Round {analysis_state.current_round} ({stage}); it "
                f"may include {later} recorded execution(s) after Round 1."
            ),
        }
        analysis_state.foundation_evidence_pending = None
        await self._send_state_sync(
            analysis_state, "foundation_recaptured",
            raise_on_save_error=True,
        )
    except BaseException as exc:
        if durable_state_commit_confirmed(exc):
            if _is_commit_interruption(exc):
                # The commit is durable; cancellation must stop this branch
                # without rolling back or running post-commit finalization.
                raise
        else:
            transaction.rollback(exc)
            logger.warning(
                "Round 1 foundation recapture could not be saved",
                exc_info=True,
            )
            # Capture registered an anchor and remembered host-managed names
            # before Host state was committed. There is no reverse registration
            # API; record the kernel's actual runtime snapshot so the rolled
            # back Host state does not claim an older kernel revision. The
            # extra anchor is harmless and stays tracked as host-managed.
            sandbox = getattr(self, "sandbox", None)
            sync = getattr(sandbox, "sync_runtime_persistence_state", None)
            if callable(sync):
                try:
                    sync(analysis_state)
                except Exception:
                    logger.warning(
                        "Could not resync runtime persistence after a failed "
                        "foundation recapture",
                        exc_info=True,
                    )
            return ("save_failed", str(exc))
    try:
        await finalize_boundary_after_state_commit(
            self, analysis_state, save_runtime=True,
        )
    except Exception:
        logger.warning(
            "Post-commit foundation runtime finalization failed",
            exc_info=True,
        )
    return ("captured", "")


async def _resolve_foundation_decision(self, state, analysis_state, candidate):
    """Ask the one explicit question; return proceed/report/failed/wait."""
    import uuid as _uuid

    from ...models.schemas import TaskStatus
    from ...services.execution_cycles import record_user_summary_request
    from ...services.plan_scope import (
        accept_receipts_only_foundation,
        foundation_decision_candidate,
        foundation_evidence_report,
    )
    from ...services.state_transaction import (
        StateTransaction, durable_state_commit_confirmed,
    )

    pending_candidate = dict(candidate)
    capture_reason = ""
    while True:
        token = _uuid.uuid4().hex
        prompt = _foundation_decision_text(
            pending_candidate, capture_reason=capture_reason,
        )
        info_payload = {
            "agent": "bioinformatics",
            "model": "",
            "llm_server": "",
            "error": prompt,
            "failure_kind": "foundation_checkpoint_unavailable",
            "question_token": token,
            "plan_id": str(pending_candidate.get("plan_id") or ""),
            "stage": str(pending_candidate.get("stage") or "full"),
            "lineage_id": str(pending_candidate.get("lineage_id") or "main"),
            "later_execution_count": int(
                pending_candidate.get("later_execution_count") or 0
            ),
        }
        await self._send_message("status", prompt, AgentType.PI)
        action = await self._drive_hitl_gate(
            "planning_dialogue",
            analysis_state,
            reason=WaitInputReason.LLM_FAILURE.value,
            info_attr="llm_failure_info",
            info_payload=info_payload,
            enter_change=StateSyncChangeType.LLM_FAILURE.value,
            exit_change=StateSyncChangeType.LLM_RETRY.value,
            clear_cache_on_retry=False,
            auto_retry=False,
            require_explicit_resolution=True,
        )
        if (
            analysis_state.round_loop.user_summary_requested
            or analysis_state.final_report_requested
        ):
            return "report"
        refreshed = foundation_decision_candidate(analysis_state)
        if (
            refreshed is None
            or str(refreshed.get("plan_id") or "")
            != str(pending_candidate.get("plan_id") or "")
            or str(refreshed.get("lineage_id") or "")
            != str(pending_candidate.get("lineage_id") or "")
            or str(refreshed.get("stage") or "")
            != str(pending_candidate.get("stage") or "")
        ):
            report = foundation_evidence_report(analysis_state)
            if report.get("available"):
                return "proceed"
            if report.get("decision") is None:
                return "wait"
            pending_candidate = dict(report["decision"])
            capture_reason = ""
            continue
        pending_candidate = refreshed

        action_value = str(getattr(action, "value", action))
        if action_value == LlmFailureAction.RETRY.value:
            status, reason = await _recapture_foundation(
                self, analysis_state, pending_candidate, token,
            )
            if status == "captured":
                return "proceed"
            if status == "save_failed":
                return await _mark_foundation_decision_failed(
                    self, analysis_state, state, reason,
                )
            capture_reason = reason
            pending_candidate = {
                **pending_candidate,
                "last_capture_disclosure": reason,
            }
            continue

        if action_value == LlmFailureAction.SKIP.value:
            transaction = StateTransaction(analysis_state)
            try:
                accept_receipts_only_foundation(
                    analysis_state,
                    pending_candidate,
                    decision_id=f"foundation_decision:{token}",
                    decided_round=int(analysis_state.current_round or 0),
                    decided_stage=str(pending_candidate.get("stage") or "full"),
                )
                analysis_state.foundation_evidence_pending = None
                await self._send_state_sync(
                    analysis_state,
                    "foundation_limitation_accepted",
                    raise_on_save_error=True,
                )
            except BaseException as exc:
                if durable_state_commit_confirmed(exc):
                    if _is_commit_interruption(exc):
                        raise
                    return "proceed"
                transaction.rollback(exc)
                logger.warning(
                    "Foundation receipts-only decision could not be saved",
                    exc_info=True,
                )
                return await _mark_foundation_decision_failed(
                    self, analysis_state, state, str(exc),
                )
            return "proceed"

        if action_value == LlmFailureAction.TERMINATE.value:
            transaction = StateTransaction(analysis_state)
            try:
                record_user_summary_request(
                    analysis_state,
                    reason="User stopped: Round 1 AnnData checkpoint unavailable",
                )
                await self._send_state_sync(
                    analysis_state,
                    "foundation_summary_requested",
                    raise_on_save_error=True,
                )
            except BaseException as exc:
                if durable_state_commit_confirmed(exc):
                    if _is_commit_interruption(exc):
                        raise
                    return "report"
                transaction.rollback(exc)
                return await _mark_foundation_decision_failed(
                    self, analysis_state, state, str(exc),
                )
            return "report"

        # Unknown action: keep asking rather than treating it as consent.
        continue


async def prepare_planning_dialogue(self, state):
    analysis_state = state["analysis_state"]

    # Planning calls use explicit, stateless prompts. Clear legacy BaseAgent
    # history here so in-memory sessions created before context isolation do
    # not retain multi-round planning/annotation transcripts indefinitely.
    reset_bioinfo_history = getattr(self.bioinformatics_agent, "reset_history", None)
    if callable(reset_bioinfo_history):
        reset_bioinfo_history()

    for agent_name, node in [("pi", "planning_dialogue"), ("bioinformatics", "planning_dialogue")]:
        skip = await self._require_core_agent(state, agent_name, node)
        if skip is not None:
            return skip

    # Innovation planning starts from Host evidence, not from a model guess.
    # Check the durable Round 1 record before assembling prompts or sending a
    # request. Recovery runs once inside foundation_evidence_report.
    stage = state.get("planning_stage") or "full"
    from ...services.plan_scope import is_innovation_scope

    _innovation_planning = is_innovation_scope(
        analysis_state, planning_stage=stage
    )
    if _innovation_planning:
        from ...services.plan_scope import (
            foundation_evidence_report,
            plan_scope_correction_key,
        )

        evidence = foundation_evidence_report(analysis_state)
        if not evidence.get("available"):
            decision = evidence.get("decision")
            if decision:
                resolution = await _resolve_foundation_decision(
                    self, state, analysis_state, decision,
                )
                if resolution == "proceed":
                    evidence = foundation_evidence_report(analysis_state)
                elif resolution in {"report", "failed"}:
                    state["should_continue"] = False
                    return state
                else:
                    evidence = foundation_evidence_report(analysis_state)
            if not evidence.get("available"):
                analysis_state.foundation_evidence_pending = evidence
                state["plan_scope_status"] = "evidence_missing"
                state["plan_scope_missing"] = list(evidence.get("missing") or [])
                state["plan_scope_available_sources"] = list(
                    evidence.get("available_sources") or []
                )
                state["plan_scope_next_action"] = "wait_for_input"
                state["plan_scope_waiting_for_input"] = True
                state["plan_approved"] = False
                state["plan_scope_failure"] = evidence
                state["plan_scope_correction_used"] = False
                analysis_state.plan_scope_approval_records = (
                    list(analysis_state.plan_scope_approval_records or [])
                    + [{
                        **evidence,
                        "budget_context_key": plan_scope_correction_key(
                            analysis_state,
                        ),
                        "recorded_at": datetime.now().isoformat(),
                    }]
                )[-16:]
                missing_text = "\n".join(
                    f"- {item}" for item in (
                        evidence.get("missing") or ["Round 1 evidence"]
                    )
                )
                sources_text = "\n".join(
                    f"- {item}" for item in (
                        evidence.get("available_sources") or []
                    )
                ) or "- (none recorded)"
                try:
                    # Budget, cause, sources, and next action are on AnalysisState
                    # before the disclosure leaves this process.
                    await self._send_state_sync(
                        analysis_state,
                        "plan_scope_evidence_missing",
                        raise_on_save_error=True,
                    )
                except Exception:
                    state["plan_scope_save_failed"] = True
                    state["should_continue"] = False
                    state["failed_node"] = "plan_scope_persistence"
                    return state
                await self._send_message(
                    "error",
                    "Innovation planning is waiting for real Round 1 evidence.\n"
                    f"Missing:\n{missing_text}\n"
                    f"Available Host sources:\n{sources_text}\n"
                    "No planner model request was sent.",
                    AgentType.PI,
                )
                return state
        # Evidence became available (for example after a real source upload or
        # a successful Host reconstruction). Clear the previous parking flag so
        # the conditional edge does not send this planning run back to the wait
        # node with stale state.
        state["plan_scope_waiting_for_input"] = False
        state["plan_scope_failure"] = None
        analysis_state.foundation_evidence_pending = None
    else:
        # A non-Innovation planning run must not inherit a stale evidence wait
        # left by an earlier phase or planning stage.
        state["plan_scope_waiting_for_input"] = False
        state["plan_scope_failure"] = None
        analysis_state.foundation_evidence_pending = None

    pi_instructions = state.get("pi_instructions", {})
    bioinf_tasks = pi_instructions.get("bioinformatics_tasks", [])
    overview = pi_instructions.get("overview", "")
    existing_plan = analysis_state.current_plan  # may have a partial plan from revision
    if existing_plan and existing_plan.stage and existing_plan.stage != stage and stage != "full":
        existing_plan = None

    phase = analysis_state.analysis_phase.value
    if stage == "stage2":
        state["resume_stage2_same_round"] = False
    combined_previous = self._build_planning_context(state)
    execution_revision_feedback = ""
    if state.get("plan_revision_needed"):
        revision_context = state.get("plan_revision_context") or {}
        revision_text = json.dumps(
            revision_context,
            ensure_ascii=False,
            default=str,
        )[:4000]
        results_text = json.dumps(
            combined_previous or {},
            ensure_ascii=False,
            default=str,
        )[:4000]
        execution_revision_feedback = (
            "Execution-triggered revision context:\n"
            f"{revision_text or '(no explicit trigger details)'}\n\n"
            "Bounded summary of results available at the pause:\n"
            f"{results_text or '(no result summary available)'}"
        )
    dialogue_history = []
    finalization_reason: Optional[str] = None

    round_num = 1
    return {
        "_continue": True, "analysis_state": analysis_state, "stage": stage,
        "phase": phase, "bioinf_tasks": bioinf_tasks, "overview": overview,
        "combined_previous": combined_previous,
        "execution_revision_feedback": execution_revision_feedback,
        "dialogue_history": dialogue_history, "existing_plan": existing_plan,
        "round_num": round_num, "finalization_reason": finalization_reason,
    }

async def run_planning_dialogue_rounds(self, ctx, state):
    from ...agents.bioinformatics.planning import PlanGenerationFailure

    analysis_state = ctx["analysis_state"]
    stage = ctx["stage"]
    phase = ctx["phase"]
    bioinf_tasks = ctx["bioinf_tasks"]
    overview = ctx["overview"]
    combined_previous = ctx["combined_previous"]
    execution_revision_feedback = ctx["execution_revision_feedback"]
    dialogue_history = ctx["dialogue_history"]
    existing_plan = ctx["existing_plan"]
    round_num = ctx["round_num"]
    finalization_reason = ctx["finalization_reason"]
    while round_num <= MAX_PLANNING_ROUNDS:
        await self._send_message(
            "status",
            f"Planning dialogue: round {round_num}/{MAX_PLANNING_ROUNDS}",
            AgentType.PI,
        )

        # Keep the exact input revision so convergence is based on the two
        # adjacent plans, not on volatile AnalysisState references.
        previous_plan = existing_plan.model_copy(deep=True) if existing_plan else None

        from backend.models.schema_parts.session import plan_checklist_edit

        edit = plan_checklist_edit(state.get("user_plan_feedback") or "")
        # --- Bioinformatics agent call (with LLM failure intervention) ---
        from ..helpers import reset_unattended_gate_budget

        reset_unattended_gate_budget(self, "planning_dialogue")
        while True:
            try:
                if round_num == 1 and not existing_plan:
                    plan = await self.bioinformatics_agent.generate_analysis_plan(
                        state=analysis_state,
                        pi_tasks=bioinf_tasks,
                        overview=overview,
                        phase=phase,
                        planning_stage=stage,
                        previous_results=combined_previous,
                    )
                elif existing_plan and existing_plan.status == "rejected":
                    plan = await self.bioinformatics_agent.generate_analysis_plan(
                        state=analysis_state,
                        pi_tasks=bioinf_tasks,
                        overview=overview,
                        phase=phase,
                        planning_stage=stage,
                        previous_results=combined_previous,
                        existing_plan=existing_plan,
                    )
                else:
                    # Collect PI feedback from all dialogue rounds, not just the last one
                    all_pi_feedback = truncate_for_llm("\n".join(
                        f"Round {d['round']}: {d['pi_feedback']}"
                        for d in dialogue_history
                        if d.get("pi_feedback")
                    ), max_chars=12_000)
                    # P2-6: read user_plan_feedback WITHOUT clearing it.
                    # If the revise call below fails, the feedback must
                    # survive so the user doesn't have to re-type it.
                    user_feedback = truncate_for_llm(
                        edit.feedback if edit is not None else (state.get("user_plan_feedback") or ""),
                        max_chars=4_000,
                    )
                    pi_feedback = all_pi_feedback or (dialogue_history[-1]["pi_feedback"] if dialogue_history else "")
                    feedback_parts = [part for part in (
                        execution_revision_feedback,
                        pi_feedback,
                        f"User feedback: {user_feedback}" if user_feedback else "",
                    ) if part]
                    combined_feedback = "\n\n".join(feedback_parts)
                    # Feedback accumulates every round; the plan is re-derived
                    # every round. Without the tasks and the step-level asks
                    # travelling alongside it, the caution compounds while the
                    # content it was written about decays out of the plan.
                    all_pi_modifications = [
                        {"round": d.get("round"), "modifications": d.get("pi_modifications") or []}
                        for d in dialogue_history
                        if d.get("pi_modifications")
                    ]
                    plan = await self.bioinformatics_agent.revise_plan_incrementally(
                        state=analysis_state,
                        current_plan=existing_plan,
                        pi_feedback=combined_feedback,
                        pi_tasks=bioinf_tasks,
                        overview=overview,
                        pi_modifications=all_pi_modifications,
                    )
                    # Clear only after a successful revise call.
                    if user_feedback:
                        state["user_plan_feedback"] = None
                if edit is not None and existing_plan is not None and edit.plan_id == existing_plan.id:
                    plan.deliverables = [item.model_copy(deep=True) for item in edit.deliverables]
                    state["user_plan_feedback"] = None
                populate_plan_scope(plan, analysis_state)
                break  # success, exit inner retry loop
            except (UpstreamExhaustedError, PlanGenerationFailure) as e:
                # A planning failure in an Innovation context is checked
                # against the Host's Round 1 record before it is treated as a
                # model/parse problem. Missing evidence waits for a real source;
                # no intervention/model retry is offered for invented input.
                if isinstance(e, PlanGenerationFailure):
                    from ...services.plan_scope import is_innovation_scope

                    _innovation = is_innovation_scope(
                        analysis_state, planning_stage=stage or "full"
                    )
                    if _innovation:
                        from ...services.plan_scope import (
                            foundation_evidence_report,
                            plan_scope_correction_key,
                        )

                        evidence = foundation_evidence_report(analysis_state)
                        if not evidence.get("available"):
                            evidence_snapshot = {
                                "foundation_evidence_pending": deepcopy(
                                    getattr(
                                        analysis_state,
                                        "foundation_evidence_pending",
                                        None,
                                    )
                                ),
                                "plan_scope_approval_records": deepcopy(
                                    getattr(
                                        analysis_state,
                                        "plan_scope_approval_records",
                                        None,
                                    )
                                    or []
                                ),
                                "state_version": int(
                                    getattr(
                                        analysis_state, "state_version", 0
                                    ) or 0
                                ),
                            }
                            analysis_state.foundation_evidence_pending = evidence
                            state["plan_scope_status"] = "evidence_missing"
                            state["plan_scope_missing"] = list(
                                evidence.get("missing") or []
                            )
                            state["plan_scope_available_sources"] = list(
                                evidence.get("available_sources") or []
                            )
                            state["plan_scope_next_action"] = "wait_for_input"
                            state["plan_scope_waiting_for_input"] = True
                            state["plan_scope_failure"] = evidence
                            state["plan_approved"] = False
                            state["planning_result"] = {
                                "error": str(e),
                                "findings": [],
                                "status": "waiting_foundation_evidence",
                            }
                            evidence_record = {
                                **evidence,
                                "budget_context_key": (
                                    plan_scope_correction_key(
                                        analysis_state
                                    )
                                ),
                                "recorded_at": datetime.now().isoformat(),
                            }
                            analysis_state.plan_scope_approval_records = (
                                list(
                                    analysis_state.plan_scope_approval_records
                                    or []
                                )
                                + [evidence_record]
                            )[-16:]
                            missing_text = "\n".join(
                                f"- {item}" for item in (
                                    evidence.get("missing")
                                    or ["Round 1 evidence"]
                                )
                            )
                            sources_text = "\n".join(
                                f"- {item}" for item in (
                                    evidence.get("available_sources") or []
                                )
                            ) or "- (none recorded)"
                            try:
                                await self._send_state_sync(
                                    analysis_state,
                                    "plan_scope_evidence_missing",
                                    raise_on_save_error=True,
                                )
                            except Exception as exc:
                                analysis_state.foundation_evidence_pending = (
                                    evidence_snapshot[
                                        "foundation_evidence_pending"
                                    ]
                                )
                                analysis_state.plan_scope_approval_records = (
                                    deepcopy(
                                        evidence_snapshot[
                                            "plan_scope_approval_records"
                                        ]
                                    )
                                )
                                analysis_state.state_version = evidence_snapshot[
                                    "state_version"
                                ]
                                state["plan_scope_save_failed"] = True
                                state["plan_scope_waiting_for_input"] = False
                                state["plan_approved"] = False
                                state["should_continue"] = False
                                state["failed_node"] = "plan_scope_persistence"
                                logger.exception(
                                    "[%s] Evidence-gap decision was not "
                                    "persisted; no notification or planner "
                                    "request was scheduled: %s",
                                    getattr(self, "session_id", "?"),
                                    exc,
                                )
                                return state
                            await self._send_message(
                                "error",
                                "Planning failed before a plan could be "
                                "validated, and the Host has no complete "
                                "Round 1 evidence to recover from.\n"
                                f"Missing:\n{missing_text}\n"
                                f"Available Host sources:\n{sources_text}\n"
                                "No planner retry was started.",
                                AgentType.PI,
                            )
                            return state
                error = e if isinstance(e, UpstreamExhaustedError) else UpstreamExhaustedError(
                    str(e), agent_name="bioinformatics", model=self.bioinformatics_agent.model,
                    failure_kind="parse_error",
                )
                action = await self._wait_for_llm_intervention(
                    error, "planning_dialogue", analysis_state
                )
                if action == LlmFailureAction.RETRY:
                    continue  # retry same bioinfo call
                if action == LlmFailureAction.TERMINATE:
                    raise WorkflowTerminatedError("User terminated planning after LLM failure") from e
                # SKIP
                await self._send_message(
                    "error",
                    "Planning dialogue: bioinformatics agent skipped due to LLM failure.",
                    AgentType.PI,
                )
                if existing_plan:
                    # Don't reinstate a PI-rejected plan as pi_reviewing
                    if existing_plan.status != "rejected":
                        existing_plan.status = "pi_reviewing"
                    analysis_state.current_plan = existing_plan
                    preserved_history = analysis_state.plan_dialogue_history or dialogue_history
                    analysis_state.plan_dialogue_history = preserved_history
                    state["planning_result"] = {
                        "plan": existing_plan.model_dump(mode="json"),
                        "dialogue": preserved_history,
                    }
                else:
                    state["should_continue"] = False
                    analysis_state.status = TaskStatus.FAILED
                    await self._send_state_sync(analysis_state, "planning_aborted")
                    await self._send_message(
                        "error",
                        "Planning aborted: bioinformatics LLM unavailable. Workflow terminating.",
                        AgentType.PI,
                    )
                    state["failed_node"] = "planning_dialogue"
                    state["planning_result"] = {
                        "error": str(e),
                        "findings": [],
                        "status": "failed",
                    }
                return state
            # Bioinfo plan generation: no retry on generic Exception.
            # Unlike PI review below (which retries), bioinfo failures
            # are typically deterministic — retrying won't help.
            except WorkflowTerminatedError:
                raise
            except Exception as e:
                logger.exception(
                    f"[{self.session_id}] Bioinformatics plan generation failed "
                    f"in planning dialogue round {round_num}"
                )
                await self._send_message(
                    "error",
                    f"Bioinformatics plan generation failed: {str(e)}",
                    AgentType.PI,
                )
                state["failed_node"] = "planning_dialogue"
                state["planning_result"] = {
                    "error": str(e),
                    "findings": [],
                    "status": "failed",
                }
                state["should_continue"] = False
                analysis_state.status = TaskStatus.FAILED
                await self._send_state_sync(analysis_state, "planning_aborted")
                return state

        # --- PI review call (with LLM failure intervention) ---
        from ..helpers import reset_unattended_gate_budget

        reset_unattended_gate_budget(self, "planning_dialogue")
        pi_review_attempt = 0
        while True:
            try:
                review = await self.pi_agent.review_bioinfo_plan(
                    state=analysis_state,
                    plan=plan,
                    dialogue_round=round_num,
                )
                break  # success, exit inner retry loop
            except UpstreamExhaustedError as e:
                action = await self._wait_for_llm_intervention(
                    e, "planning_dialogue", analysis_state
                )
                if action == LlmFailureAction.RETRY:
                    continue  # retry same PI review call
                if action == LlmFailureAction.TERMINATE:
                    raise WorkflowTerminatedError("User terminated PI plan review") from e
                # A plan cannot be accepted when the PI review did not complete.
                await self._send_message(
                    "error",
                    "Planning dialogue: PI review did not complete; the plan was not approved.",
                    AgentType.PI,
                )
                state["failed_node"] = "planning_dialogue"
                state["planning_result"] = {
                    "error": str(e),
                    "findings": [],
                    "status": "failed",
                }
                state["should_continue"] = False
                analysis_state.status = TaskStatus.FAILED
                await self._send_state_sync(analysis_state, "planning_aborted")
                return state
            except WorkflowTerminatedError:
                raise
            except Exception as e:
                pi_review_attempt += 1
                if pi_review_attempt <= MAX_NODE_RETRIES:
                    delay = _retry_backoff_delay(pi_review_attempt)
                    logger.warning(
                        f"[{self.session_id}] PI review failed in round {round_num} "
                        f"(attempt {pi_review_attempt}/{MAX_NODE_RETRIES + 1}), "
                        f"retrying in {delay:.1f}s: {e}"
                    )
                    await self._send_message(
                        "status",
                        f"PI review failed, retrying ({pi_review_attempt}/{MAX_NODE_RETRIES + 1})...",
                        AgentType.PI,
                    )
                    await asyncio.sleep(delay)
                    continue
                # All retries exhausted — return failed (matches @with_retry)
                logger.exception(
                    f"[{self.session_id}] PI review failed after "
                    f"{MAX_NODE_RETRIES + 1} attempts in round {round_num}"
                )
                await self._send_message(
                    "error",
                    f"PI review failed after {MAX_NODE_RETRIES + 1} attempts: {str(e)}",
                    AgentType.PI,
                )
                state["failed_node"] = "planning_dialogue"
                state["planning_result"] = {
                    "error": str(e),
                    "findings": [],
                    "status": "failed",
                }
                state["should_continue"] = False
                analysis_state.status = TaskStatus.FAILED
                await self._send_state_sync(analysis_state, "planning_aborted")
                return state

        # --- Process PI review decision ---
        _review_source = review.get("adata_source")
        if _review_source is not None:
            try:
                if (
                    _review_source.model_dump(mode="json")
                    != plan.adata_source.model_dump(mode="json")
                ):
                    # B1: a source switch owns a fresh application and a
                    # fresh transcript run scope.  The inherited settlement
                    # scope stays because earlier reached-kernel attempts must
                    # remain in boundary identity.
                    plan.adata_source = _review_source.model_copy(deep=True)
                    plan.adata_source_preparation_id = None
                    plan.bioinformatics_run_scope_id = (
                        f"run_scope_{uuid.uuid4().hex}"
                    )
            except AttributeError:
                pass
        dialogue_history.append({
            "round": round_num,
            "plan": plan.model_dump(mode="json"),
            "pi_decision": review["decision"],
            "pi_feedback": review["feedback"],
            "pi_modifications": review.get("modifications", []),
            "materially_unchanged": plans_materially_equivalent(previous_plan, plan),
        })

        if review["decision"] == "approved":
            previous_plan = _revision_base(analysis_state)
            plan.status = "pi_reviewing"
            analysis_state.current_plan = plan
            analysis_state.plan_dialogue_history = dialogue_history
            state["planning_result"] = {"plan": dialogue_history[-1]["plan"], "dialogue": dialogue_history}
            await self._send_message("status", "Plan approved by PI", AgentType.PI)
            if (
                str(getattr(analysis_state, "plan_format", "structured")) == "text"
                and bool(state.get("plan_revision_needed"))
            ):
                direct = await _approve_text_revision_directly(
                    self, state, analysis_state, plan,
                    previous_plan=previous_plan,
                )
                if direct:
                    state["plan_approved"] = True
                    state["plan_revision_resume"] = True
                    state["plan_revision_needed"] = False
                    state.pop("plan_lineage_replan_requested", None)
                    planning_result = state.get("planning_result") or {}
                    state["planning_result"] = {
                        **planning_result,
                        "plan": plan.model_dump(mode="json"),
                        "direct_revision_dispatch": True,
                    }
                    break
                if state.pop("plan_lineage_replan_requested", False):
                    # The Host could not approve this revision and the user
                    # asked to replan from the committed predecessor.  Stay
                    # inside the dialogue: breaking here would route the
                    # already-approved predecessor (A) back to the user gate,
                    # where approving A hits the pending execution review with
                    # no revision predecessor and the user has no way out.
                    committed = _revision_base(analysis_state)
                    if committed is not None:
                        existing_plan = committed
                        round_num += 1
                        if round_num <= MAX_PLANNING_ROUNDS:
                            continue
                        finalization_reason = "max_rounds"
            break
        elif review["decision"] == "reject":
            plan.status = "rejected"
            existing_plan = plan
            await self._send_message(
                "status",
                f"Plan rejected by PI, redesigning... ({review['feedback'][:200]})",
                AgentType.PI,
            )
        else:  # revise
            existing_plan = plan
            existing_plan.status = "draft"
            await self._send_message(
                "status",
                f"Plan needs revision (round {round_num}): {review['feedback'][:200]}",
                AgentType.PI,
            )

        if (
            review["decision"] != "approved"
            and dialogue_history[-1]["materially_unchanged"]
        ):
            finalization_reason = "no_material_plan_change"
            logger.warning(
                "[%s] Planning dialogue converged without approval at round %s; "
                "routing to unilateral PI finalization",
                self.session_id,
                round_num,
            )
            break

        round_num += 1

    ctx.update(
        dialogue_history=dialogue_history, existing_plan=existing_plan,
        round_num=round_num, finalization_reason=finalization_reason,
    )
    return ctx

async def _finalize_text_plan_from_dialogue(
    self, analysis_state, state, dialogue_history, round_num, finalization_reason,
    *, existing_plan=None, planning_stage=None,
) -> None:
    """Commit or withdraw a text plan after the dialogue stopped."""
    from ...services.plan_format import plan_format

    if plan_format(analysis_state) != "text":
        return
    from ...models.schemas import AgentType, TaskStatus
    from ...services.plan_versions import plan_version_by_id
    from ..agent_nodes.text_plan_batch import (
        apply_text_plan_withdrawal,
        persist_review_state,
    )

    seed = existing_plan or analysis_state.current_plan
    pending = analysis_state.round_loop.pending_execution_review
    previous_plan = plan_version_by_id(analysis_state, pending.plan_id) if pending else None
    reason = finalization_reason or "max_rounds"
    await self._send_message(
        "status",
        "Planning dialogue converged without approval; PI is finalizing the "
        "text plan unilaterally...",
        AgentType.PI,
    )
    try:
        from ...agents.bioinformatics.planning import PlanGenerationFailure
        while True:
            try:
                result = await self.pi_agent.generate_final_plan_from_dialogue(
                    analysis_state, dialogue_history, current_plan=seed,
                    planning_stage=planning_stage or state.get("planning_stage"),
                )
                break
            except (UpstreamExhaustedError, PlanGenerationFailure) as exc:
                failure = exc if isinstance(exc, UpstreamExhaustedError) else UpstreamExhaustedError(
                    str(exc), agent_name="pi", model=self.pi_agent.model, failure_kind="parse_error",
                )
                resolution = await self._wait_for_llm_intervention(
                    failure, "planning_dialogue", analysis_state,
                )
                if resolution == LlmFailureAction.RETRY:
                    continue
                if resolution == LlmFailureAction.TERMINATE:
                    raise WorkflowTerminatedError("User terminated final plan generation") from exc
                raise RuntimeError("Final plan generation was skipped after a model failure") from exc
        if not isinstance(result, dict):
            raise ValueError(
                "the text finalizer did not return a commit/withdraw decision"
            )
        if result.get("decision") == "withdraw":
            transaction = StateTransaction(analysis_state)
            try:
                apply_text_plan_withdrawal(
                    analysis_state,
                    reason=str(result.get("withdraw_reason") or ""),
                    continuation=str(result.get("withdraw_continuation") or ""),
                )
                if not await persist_review_state(self, analysis_state):
                    raise RuntimeError("The PI withdrawal could not be force-saved")
            except BaseException as exc:
                transaction.rollback(exc)
                raise
            state["plan_approved"] = False
            state["plan_revision_needed"] = False
            state["plan_revision_resume"] = False
            state["planning_result"] = {
                "withdrawal": dict(result),
                "finalization_reason": reason,
            }
            await self._send_message(
                "status",
                "PI withdrew the requested revision with disclosed limitations; "
                "no additional execution batch or charge was created.",
                AgentType.PI,
            )
            return
        if result.get("decision") != "commit":
            raise ValueError("the text finalizer returned no commit decision")
        final_plan = result["plan"]
        if pending and (
            previous_plan is None or previous_plan.status != "approved"
            or final_plan.revision_of != previous_plan.id
        ):
            raise ValueError("the revision does not match its approved execution plan")
        analysis_state.current_plan = final_plan
        analysis_state.plan_dialogue_history = dialogue_history
        direct = False
        if (
            final_plan.revision_of
            and analysis_state.round_loop.pending_execution_review is not None
        ):
            direct = await _approve_text_revision_directly(
                self, state, analysis_state, final_plan,
                previous_plan=previous_plan, replan_available=False,
            )
        if direct:
            state["plan_approved"] = True
            state["plan_revision_resume"] = True
            state["plan_revision_needed"] = False
            state["planning_result"] = {
                "plan": final_plan.model_dump(mode="json"),
                "direct_revision_dispatch": True,
                "finalization_reason": reason,
            }
            await self._send_message(
                "status", "PI finalized and approved the in-scope revision.",
                AgentType.PI,
            )
        else:
            # Initial planning and manual/cohort revisions still go through
            # the user plan gate.  A failed finalizer never approves a draft.
            if state.pop("plan_lineage_replan_requested", False):
                # Defensive: a replan request must never leave the executed
                # predecessor as the gate subject here (its approval would hit
                # the pending execution review with no revision predecessor).
                final_plan.status = "user_reviewing"
                analysis_state.current_plan = final_plan
            state["plan_approved"] = False
            state["planning_result"] = {
                "plan": final_plan.model_dump(mode="json"),
                "dialogue": dialogue_history,
                "finalization_reason": reason,
            }
            await self._send_message(
                "status",
                "PI finalized the text plan; it still requires the plan gate.",
                AgentType.PI,
            )
    except WorkflowTerminatedError:
        raise
    except Exception as exc:
        import logging

        logging.getLogger(__name__).exception(
            "[%s] PI failed to finalize text plan from dialogue: %s",
            self.session_id, exc,
        )
        await self._send_message(
            "error",
            "PI failed to finalize the text plan after dialogue convergence: "
            + str(exc),
            AgentType.PI,
        )
        state["failed_node"] = "planning_dialogue"
        state["planning_result"] = {
            "error": str(exc),
            "findings": [],
            "status": "failed",
        }
        state["should_continue"] = False
        state["plan_approved"] = False
        state["plan_revision_needed"] = False
        analysis_state.status = TaskStatus.FAILED
        await self._send_state_sync(analysis_state, "planning_aborted")


async def finalize_planning_dialogue(self, ctx, state):
    analysis_state = ctx["analysis_state"]
    stage = ctx["stage"]
    dialogue_history = ctx["dialogue_history"]
    existing_plan = ctx["existing_plan"]
    round_num = ctx["round_num"]
    finalization_reason = ctx["finalization_reason"]
    # No agreement at the hard limit, or an unchanged revision proves the
    # dialogue has converged without approval. In both cases PI must actually
    # revise and commit the final plan; never relabel a draft as approved.
    if finalization_reason or round_num > MAX_PLANNING_ROUNDS:
        if finalization_reason is None:
            finalization_reason = "max_rounds"
            logger.warning(
                f"[{self.session_id}] Planning dialogue reached max rounds "
                f"({MAX_PLANNING_ROUNDS})"
            )

        from ...services.plan_format import ensure_plan_writable

        # Structured sessions are read-only history.  The textual finalizer owns
        # the only executable planning path.
        ensure_plan_writable(analysis_state)
        await _finalize_text_plan_from_dialogue(
            self, analysis_state, state, dialogue_history,
            round_num, finalization_reason, existing_plan=existing_plan, planning_stage=stage,
        )
        await self._report_direction_coverage_gaps(analysis_state)
        return state

    await self._report_direction_coverage_gaps(analysis_state)
    return state


async def run_planning_dialogue(self, state):
    ctx = await prepare_planning_dialogue(self, state)
    if "_continue" not in ctx:
        return ctx
    ctx = await run_planning_dialogue_rounds(self, ctx, state)
    if "_continue" not in ctx:
        return ctx
    return await finalize_planning_dialogue(self, ctx, state)
