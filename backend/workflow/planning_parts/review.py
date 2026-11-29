"""Plan approval, review gate, and dialogue presentation helpers."""
from __future__ import annotations

import uuid
from copy import deepcopy
from ..helpers import WorkflowTerminatedError


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )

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

def _scope_approval_snapshot(analysis_state, plan) -> dict:
    """Snapshot every field a scope decision may mutate before persistence."""
    return {
        "plan": (
            plan.model_copy(deep=True)
            if hasattr(plan, "model_copy")
            else deepcopy(plan)
        ),
        "execution_revision_attempts": deepcopy(
            getattr(analysis_state, "execution_revision_attempts", None) or {}
        ),
        "execution_attempt_active": deepcopy(
            getattr(analysis_state, "execution_attempt_active", None) or {}
        ),
        "execution_attempt_ledger": deepcopy(
            getattr(analysis_state, "execution_attempt_ledger", None) or {}
        ),
        "execution_attempt_last": deepcopy(
            getattr(analysis_state, "execution_attempt_last", None) or {}
        ),
        "execution_revision_notes": deepcopy(
            getattr(analysis_state, "execution_revision_notes", None) or []
        ),
        "plan_scope_correction_attempts": deepcopy(
            getattr(analysis_state, "plan_scope_correction_attempts", None) or {}
        ),
        "foundation_evidence_pending": deepcopy(
            getattr(analysis_state, "foundation_evidence_pending", None)
        ),
        "accepted_foundation_inventories": deepcopy(
            getattr(analysis_state, "accepted_foundation_inventories", None) or []
        ),
        "plan_scope_approval_records": deepcopy(
            getattr(analysis_state, "plan_scope_approval_records", None) or []
        ),
        "publication_figures": deepcopy(
            getattr(analysis_state, "publication_figures", None) or []
        ),
        "bioinformatics_settlement_attempt_ids": deepcopy(
            getattr(
                analysis_state, "bioinformatics_settlement_attempt_ids", None
            ) or {}
        ),
        "current_plan": getattr(analysis_state, "current_plan", None),
        "status": getattr(analysis_state, "status", None),
        "state_version": int(
            getattr(analysis_state, "state_version", 0) or 0
        ),
        "last_sync_timestamp": getattr(
            analysis_state, "last_sync_timestamp", None
        ),
    }


def _restore_scope_approval_snapshot(analysis_state, plan, snapshot: dict) -> None:
    """Roll back in-process state when the save boundary did not commit."""
    original = snapshot.get("plan")
    if original is not None:
        fields = getattr(type(plan), "model_fields", None)
        if fields:
            for name in fields:
                setattr(plan, name, deepcopy(getattr(original, name)))
        elif hasattr(plan, "__dict__") and hasattr(original, "__dict__"):
            plan.__dict__.update(deepcopy(original.__dict__))
    for name in (
        "execution_revision_attempts", "execution_attempt_active",
        "execution_attempt_ledger", "execution_attempt_last",
        "execution_revision_notes",
        "plan_scope_correction_attempts", "foundation_evidence_pending",
        "accepted_foundation_inventories", "plan_scope_approval_records",
        "publication_figures", "bioinformatics_settlement_attempt_ids",
    ):
        if name in snapshot:
            setattr(analysis_state, name, deepcopy(snapshot[name]))
    if snapshot.get("current_plan") is not None:
        analysis_state.current_plan = snapshot["current_plan"]
    elif getattr(analysis_state, "current_plan", None) is plan:
        analysis_state.current_plan = None
    if snapshot.get("status") is not None:
        analysis_state.status = snapshot["status"]
    if "state_version" in snapshot:
        analysis_state.state_version = snapshot["state_version"]
    if snapshot.get("last_sync_timestamp") is not None:
        analysis_state.last_sync_timestamp = snapshot["last_sync_timestamp"]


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


async def _persist_scope_approval(
    self,
    state,
    analysis_state,
    plan,
    snapshot,
    *,
    change_type: str,
) -> bool:
    """Save the decision before notifying; a failure stops scheduling."""
    try:
        await self._send_state_sync(
            analysis_state,
            change_type,
            raise_on_save_error=True,
        )
        return True
    except Exception as exc:
        _restore_scope_approval_snapshot(analysis_state, plan, snapshot)
        state["plan_scope_save_failed"] = True
        state["plan_scope_next_action"] = "stop"
        state["plan_approved"] = False
        state["should_continue"] = False
        state["failed_node"] = "plan_scope_persistence"
        logger.exception(
            "[%s] Plan-scope decision was not persisted; no model request will "
            "be scheduled: %s",
            getattr(self, "session_id", "?"),
            exc,
        )
        try:
            await self._send_message(
                "error",
                "The plan decision could not be saved, so analysis was stopped "
                "before any further model request. The previous durable scope "
                "state was restored.",
                AgentType.PI,
            )
        except Exception:
            pass
        return False


async def _approve_plan(
    self,
    state: WorkflowState,
    plan,
    analysis_state,
    action: str,
    *,
    allow_legacy_approved: bool = False,
) -> bool:
    """Mark plan as approved and notify frontend.

    Manual approval and timeout auto-approval both arrive here. One typed
    decision distinguishes a repairable Host identity mismatch, missing Round 1
    evidence, and an executable plan. The auto-correction and recovery paths are
    each bounded independently of the executor revision budget.
    """
    from ...services.plan_scope import (
        PlanScopeStatus,
        PlanScopeValidationResult,
        plan_scope_correction_key,
        validate_plan_scope_for_approval,
    )

    state["plan_scope_save_failed"] = False
    snapshot = _scope_approval_snapshot(analysis_state, plan)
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
    state["plan_scope_correction_used"] = bool(decision.corrected)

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
        if not await _persist_scope_approval(
            self,
            state,
            analysis_state,
            plan,
            snapshot,
            change_type=change_type,
        ):
            return False
        await self._send_message(
            "error", notification, AgentType.PI
        )
        return False

    analysis_state.foundation_evidence_pending = None
    populate_plan_scope(plan, analysis_state)
    if not getattr(plan, "bioinformatics_run_scope_id", None):
        plan.bioinformatics_run_scope_id = f"run_scope_{uuid.uuid4().hex}"
    if not getattr(plan, "bioinformatics_settlement_scope_id", None):
        plan.bioinformatics_settlement_scope_id = (
            f"settle_scope_{uuid.uuid4().hex}"
        )
    analysis_state.bioinformatics_settlement_attempt_ids.setdefault(
        plan.bioinformatics_settlement_scope_id, []
    )
    plan.status = "approved"
    plan.approved_at = datetime.now()
    # Preserve reviewed figures for completed steps carried unchanged into a
    # revision. The lineage lives beside runtime state; artifact.plan_id keeps
    # naming the plan that actually rendered and reviewed the bytes.
    record_plan_figure_inheritance(analysis_state, plan)
    analysis_state.current_plan = plan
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
    state["plan_scope_waiting_for_input"] = False
    state["plan_scope_failure"] = None
    self._set_status(analysis_state, TaskStatus.RUNNING)
    if not await _persist_scope_approval(
        self,
        state,
        analysis_state,
        plan,
        snapshot,
        change_type="plan_approved",
    ):
        return False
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

    if not plan or not plan.steps:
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

    async def approve_reviewed_plan(action: str) -> bool:
        kwargs = (
            {"allow_legacy_approved": True}
            if allow_legacy_approved
            else {}
        )
        return await self._approve_plan(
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
    while True:
        # Set plan status and notify frontend
        plan.status = "user_reviewing"

        # Send plan to frontend
        wait_seconds = resolve_plan_review_wait(analysis_state)
        await self._send_message("plan_review", {
            "plan": plan.model_dump(mode="json"),
            "dialogue_html": dialogue_html,
            "phase": analysis_state.analysis_phase.value,
            "round": analysis_state.current_round,
            "stage": state.get("planning_stage", "full"),
            "wait_seconds": wait_seconds,
        }, AgentType.PI)

        # Set waiting status and sync
        self._set_status(analysis_state, TaskStatus.WAITING_PLAN_REVIEW)
        await self._send_state_sync(analysis_state, "plan_review")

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
        if not prev_action:
            wait_seconds = resolve_plan_review_wait(analysis_state)
            signaled = await wait_with_skip_time(
                self._plan_review_event,
                wait_seconds,
                self.session_id,
                "plan_review",
            )
            if not signaled:
                # Auto-skip on timeout regardless of auto_approve_plans,
                # since the user chose a finite wait via round_wait_seconds
                # or plan_review_wait_seconds — same semantics as round-wait.
                self._plan_review_action = {"action": "skip", "user_input": ""}
            action = self._plan_review_action or {}
        else:
            logger.info(f"[{self.session_id}] Plan review action already received, skipping wait")
            action = prev_action

        # Consume: clear the slot + event so the next loop iteration (clarify
        # path) or the next gate invocation starts from a clean state.
        self._plan_review_action = None
        self._plan_review_event.clear()

        action_type = action.get("action", "skip")
        user_input = action.get("user_input", "")

        if action_type == "approve":
            approved = await approve_reviewed_plan("approved")
            if approved:
                break
            if (
                state.get("plan_scope_waiting_for_input")
                or state.get("plan_scope_save_failed")
            ):
                return state
            break

        elif action_type == "skip":
            approved = await approve_reviewed_plan("skipped")
            if approved:
                break
            if (
                state.get("plan_scope_waiting_for_input")
                or state.get("plan_scope_save_failed")
            ):
                return state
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
                await approve_reviewed_plan(
                    "approved_after_clarification"
                )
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
