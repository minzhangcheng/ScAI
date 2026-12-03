"""Bioinformatics workflow-node phases behind AgentNodesMixin."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone

from ...models.plan_text import is_approved_text_plan, plan_text
from ...services.plan_format import plan_format
from ...services.review_serialization import serialize_review_record
from ...services.state_transaction import (
    StateTransaction,
    durable_state_commit_confirmed,
)
from .bioinformatics_dispatch import (
    _bind_bioinformatics_dispatch_boundary,
    _blocked_dispatch_disclosure,
    _execution_cache_key as _dispatch_cache_key,
    _merge_unique_figure_records,
)
from .text_plan_batch import (
    apply_text_continuation,
    persist_review_state,
    _run_text_plan_batch_review,
)
from ..helpers import (
    MAX_EXECUTION_REVISION_ATTEMPTS,
    WorkflowTerminatedError,
    acknowledge_execution_request,
    attempt_for_dispatch,
    begin_execution_request,
    consume_execution_revision_attempt,
    ensure_execution_attempt_id,
    execution_revision_budget,
    last_execution_attempt_id,
    mark_execution_attempt_outcome,
    pending_execution_request,
    reconcile_pending_execution_request,
)


def _execution_cache_key(analysis_state, planning_stage, dispatch_id=None):
    return _dispatch_cache_key(analysis_state, planning_stage, dispatch_id)


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )

async def start_bioinformatics_analysis(self, state):
    self._current_graph_state = state
    analysis_state = state["analysis_state"]

    from ...services.plan_format import ensure_plan_writable

    # The structured batch executor is retired.  A read-only structured
    # session, or a forged text marker over structured artifacts, cannot reach
    # any executor setup through this node.
    ensure_plan_writable(analysis_state)

    skip = await self._require_core_agent(state, "bioinformatics", "bioinformatics_analysis")
    if skip is not None:
        return skip

    cached = (
        None
        if plan_format(analysis_state) == "text"
        else cache_hit(analysis_state, AgentType.BIOINFORMATICS)
    )
    if cached is not None:
        logger.info(f"[{self.session_id}] bioinformatics cache hit, skipping re-execution")
        await self._send_message("result", cached, AgentType.BIOINFORMATICS)
        # If the cached result was from stage2, the normal path would have
        # transitioned planning_stage to "full". Carry that forward here so
        # downstream routing (_after_bioinformatics) sees the correct stage.
        result_state = {
            **state,
            "analysis_state": analysis_state,
            "bioinformatics_result": cached,
            "failed_node": None,
        }
        planning_stage = state.get("planning_stage", "full")
        if planning_stage == "stage2":
            result_state["planning_stage"] = "full"
            result_state["planning_context"] = None
        return result_state

    logger.info(f"[{self.session_id}] Starting bioinformatics analysis")
    seq_files = analysis_state.get_files_by_section("sequencing")
    logger.info(f"[{self.session_id}] Sequencing files: {len(seq_files)}")

    await self._send_message("status", "Starting bioinformatics analysis...", AgentType.BIOINFORMATICS)

    # Check if data is available
    if not analysis_state.has_sequencing_data():
        waiting_result = {"findings": [], "status": "waiting_data"}
        await self._send_message(
            "result",
            {"message": "Please upload sequencing data first", "findings": []},
            AgentType.BIOINFORMATICS
        )
        cache_store(analysis_state, AgentType.BIOINFORMATICS, waiting_result)
        return {
            **state,
            "analysis_state": analysis_state,
            "bioinformatics_result": waiting_result
        }

    return {"_continue": analysis_state}

async def prepare_bioinformatics_instruction(self, state, analysis_state):
    # Planning stage support: filter tasks and adjust instructions based on stage
    planning_stage = state.get("planning_stage", "full")
    self._current_analysis_state = analysis_state
    self._current_graph_state = state
    from ...services.plan_format import ensure_plan_writable

    ensure_plan_writable(analysis_state)
    return await _prepare_text_bioinformatics_instruction(
        self, state, analysis_state, planning_stage,
    )

async def _commit_execution_ledger(
    self,
    state,
    analysis_state,
    change_type: str,
    *,
    transaction: StateTransaction,
) -> bool:
    """Persist one execution-ledger decision and honour its commit receipt.

    A write that reached disk but lost only its notifier is not rolled back and
    is treated as successful (cancellation still propagates). A write that was
    not confirmed rolls the caller's transaction back before routing stops.
    """
    try:
        await _persist_execution_decision(self, analysis_state, change_type)
    except BaseException as exc:
        if durable_state_commit_confirmed(exc):
            if isinstance(exc, asyncio.CancelledError):
                # The ledger is durable; cancellation must still propagate.
                raise
            logger.warning(
                "[%s] Execution decision was committed but its notification "
                "failed; continuing with the durable state: %s",
                getattr(self, "session_id", "?"),
                exc,
            )
            return True
        transaction.rollback(exc)
        if isinstance(exc, asyncio.CancelledError):
            raise
        _stop_after_execution_persistence_failure(
            self, state, analysis_state, exc
        )
        return False
    return True


def _bind_recovered_attempt(ctx, analysis_state, dispatch_id, cached) -> None:
    """Bind a recovered result to the attempt identity it belongs to.

    Only an identity carried by the result itself or one bound to the exact
    dispatch is accepted. A dispatch-less legacy record is never guessed here;
    request reconciliation owns that ambiguity.
    """
    if str(ctx.get("execution_attempt_id") or "").strip():
        return
    candidate = ""
    if isinstance(cached, dict):
        candidate = str(cached.get("execution_attempt_id") or "").strip()
    if not candidate:
        candidate = str(
            attempt_for_dispatch(analysis_state, dispatch_id) or ""
        ).strip()
    if candidate:
        ctx["execution_attempt_id"] = candidate


async def _persist_execution_decision(self, analysis_state, change_type: str) -> None:
    """Persist the budget/failure/source/next-action decision durably."""
    sync = getattr(self, "_send_state_sync", None)
    if callable(sync):
        await sync(analysis_state, change_type, raise_on_save_error=True)
        return
    callback = getattr(self, "state_callback", None)
    if callable(callback):
        outcome = callback(analysis_state, force=True)
        if asyncio.iscoroutine(outcome) or hasattr(outcome, "__await__"):
            outcome = await outcome
        if outcome is not True:
            raise RuntimeError("State callback did not acknowledge persistence")
        return
    from ...services.session_store import async_save_session

    saved = await async_save_session(
        str(analysis_state.id), analysis_state, force=True
    )
    if saved is False:
        raise RuntimeError("Session save did not acknowledge persistence")


def _stop_after_execution_persistence_failure(self, state, analysis_state, exc) -> None:
    state["execution_revision_save_failed"] = True
    state["plan_revision_needed"] = False
    state["plan_approved"] = False
    state["should_continue"] = False
    state["failed_node"] = "bioinformatics_attempt_persistence"
    logger.exception(
        "[%s] Execution decision could not be persisted; no model request was "
        "scheduled: %s",
        getattr(self, "session_id", "?"),
        exc,
    )


async def _prepare_execution_attempt(
    self, state, analysis_state, planning_stage: str, *, dispatch=None
) -> str:
    """Allocate and durably persist the attempt identity before any request."""
    dispatch_id = str(getattr(dispatch, "dispatch_id", "") or "")
    transaction = StateTransaction(analysis_state)
    attempt_id, _allocated = ensure_execution_attempt_id(
        analysis_state, planning_stage
    )
    record = dict(
        (getattr(analysis_state, "execution_attempt_ledger", None) or {}).get(
            attempt_id
        ) or {}
    )
    bound_dispatch = str(record.get("dispatch_id") or "").strip()
    if bound_dispatch and bound_dispatch != dispatch_id:
        # The surviving identity belongs to another dispatch. Settle it as
        # superseded before minting the identity this dispatch may request.
        mark_execution_attempt_outcome(
            analysis_state,
            attempt_id,
            status="reconciled",
            failure_category="superseded_dispatch",
            next_action="settle",
            budget=execution_revision_budget(analysis_state, planning_stage),
        )
        attempt_id, _allocated = ensure_execution_attempt_id(
            analysis_state, planning_stage
        )
    begin_execution_request(
        analysis_state, attempt_id, dispatch_id=dispatch_id or None
    )
    if dispatch is not None:
        # The request marker and the executing marker share this one forced
        # save; either both are durable before the executor call or neither is.
        dispatch.state = "executing"
        dispatch.started_at = datetime.now(timezone.utc).isoformat()
    if not await _commit_execution_ledger(
        self,
        state,
        analysis_state,
        "execution_attempt_in_flight",
        transaction=transaction,
    ):
        return ""
    return attempt_id


async def _resolve_pending_execution_request(
    self,
    state,
    analysis_state,
    planning_stage: str,
    *,
    dispatch_id: str = "",
) -> str:
    """Never resend a request whose receipt is unknown without a person.

    Returns ``proceed`` only after an explicit retry decision (or when there is
    no ambiguous request). Missing the intervention surface is a stop, not an
    implicit retry.
    """
    pending_before = pending_execution_request(analysis_state, planning_stage)
    if pending_before is None:
        return "proceed"
    # Only snapshot when there is something to reconcile: this runs on every
    # batch entry and the whole-state transaction is expensive.
    reconcile_transaction = StateTransaction(analysis_state)
    pending = reconcile_pending_execution_request(
        analysis_state, planning_stage
    )
    if pending is None:
        if not await _commit_execution_ledger(
            self,
            state,
            analysis_state,
            "execution_request_reconciled",
            transaction=reconcile_transaction,
        ):
            return "stop"
        return "proceed"

    from ...constants import LlmFailureAction
    from ...utils.llm_client import UpstreamExhaustedError

    error = UpstreamExhaustedError(
        "A prior execution request may have been sent but no response receipt "
        "was recorded. It will not be resent automatically. Choose Retry only "
        "if you intend to start that request again, or Skip to stop.",
        agent_name="bioinformatics",
        failure_kind="execution_request_unacknowledged",
    )
    wait = getattr(self, "_wait_for_llm_intervention", None)
    if not callable(wait):
        _stop_after_execution_persistence_failure(
            self,
            state,
            analysis_state,
            RuntimeError(
                "no explicit intervention surface for an unacknowledged "
                "execution request"
            ),
        )
        return "stop"
    action = await wait(
        error,
        "bioinformatics_analysis",
        analysis_state,
        auto_retry=False,
        require_explicit_resolution=True,
    )
    attempt_id = str(pending.get("attempt_id") or "").strip()

    if action == LlmFailureAction.RETRY:
        transaction = StateTransaction(analysis_state)
        acknowledge_execution_request(
            analysis_state, attempt_id, next_action="explicit_retry"
        )
        if not await _commit_execution_ledger(
            self,
            state,
            analysis_state,
            "execution_request_retry_approved",
            transaction=transaction,
        ):
            return "stop"
        if dispatch_id:
            from ...services.execution_cycles import find_dispatch

            record = find_dispatch(analysis_state, dispatch_id)
            if record is None or str(record.state or "") in {
                "completed", "failed", "cancelled",
            }:
                return "dispatch_blocked"
        return "proceed"

    if action == LlmFailureAction.TERMINATE:
        raise WorkflowTerminatedError(
            "User terminated after an unacknowledged execution request"
        )

    from ...models.schemas import TaskStatus

    budget = execution_revision_budget(analysis_state, planning_stage)
    transaction = StateTransaction(analysis_state)
    mark_execution_attempt_outcome(
        analysis_state,
        attempt_id or None,
        status="abandoned",
        failure_category="request_unacknowledged",
        sources=list(pending.get("sources") or []),
        next_action="manual_restart",
        budget=budget,
    )
    active = dict(
        getattr(analysis_state, "execution_attempt_active", None) or {}
    )
    active.pop(budget.key, None)
    analysis_state.execution_attempt_active = active
    # The abandoned batch is a stop, not a running round. Persisting this with
    # the decision keeps END from reconnecting it as a completed round.
    analysis_state.status = TaskStatus.STOPPED
    analysis_state.wait_input_reason = None
    if not await _commit_execution_ledger(
        self,
        state,
        analysis_state,
        "execution_request_abandoned",
        transaction=transaction,
    ):
        return "stop"
    state["execution_revision_save_failed"] = False
    state["plan_revision_needed"] = False
    state["plan_approved"] = False
    state["should_continue"] = False
    state["failed_node"] = "bioinformatics_request_unacknowledged"
    return "stop"



async def execute_bioinformatics_analysis(self, ctx):
    analysis_state = ctx["analysis_state"]
    from ...services.plan_format import ensure_plan_writable

    ensure_plan_writable(analysis_state)
    # Pending-request resolution and attempt allocation moved inside
    # ``_execute_text_bioinformatics``: every early exit there (blocked
    # dispatch, cached result, recovered batch review) must precede the
    # "request may have been sent" marker.
    ctx.setdefault("state", {"analysis_state": analysis_state})
    return await _execute_text_bioinformatics(self, ctx)

async def collect_bioinformatics_results(self, ctx, result):
    analysis_state = ctx["analysis_state"]
    planning_stage = ctx["planning_stage"]
    from ...services.plan_format import ensure_plan_writable

    ensure_plan_writable(analysis_state)
    return await _collect_text_bioinformatics_results(self, ctx, result)

async def finalize_bioinformatics_analysis(self, ctx, result):
    state = ctx["state"]
    analysis_state = ctx["analysis_state"]
    from ...services.plan_format import ensure_plan_writable

    ensure_plan_writable(analysis_state)
    return await _finalize_text_bioinformatics(self, ctx, result)

async def run_bioinformatics_analysis(self, state):
    # A cold owner captured before entry replaces the checkpoint copy with the
    # canonical state exactly once, so a durable annotation answer and its
    # round/lineage/status are not overwritten by deserialization.
    from ...workflow.gate_recovery import bind_cold_gate_state

    state = bind_cold_gate_state(self, state, "bioinformatics_analysis")
    # A retry re-enters the node; the previous attempt's persistence failure
    # and early-return reason must not pin this run's routing decision.
    state["execution_revision_save_failed"] = False
    state["bioinformatics_early_return"] = None
    started = await start_bioinformatics_analysis(self, state)
    if "_continue" not in started:
        return started
    ctx = await prepare_bioinformatics_instruction(
        self, state, started["_continue"]
    )
    # Budget and mid-batch exits use the same state as the prepared execution.
    analysis_state = ctx["analysis_state"]
    result = await execute_bioinformatics_analysis(self, ctx)
    if (
        ctx.get("execution_request_blocked")
        or ctx.get("execution_attempt_persistence_failed")
    ):
        # No executor result exists to summarize. An ambiguous request is not
        # retried, and a persistence failure never reaches result collection,
        # batch review, or synthesis.
        from ...models.schemas import TaskStatus

        blocked = bool(ctx.get("execution_request_blocked"))
        save_failed = bool(
            ctx.get("execution_attempt_persistence_failed")
            or state.get("execution_revision_save_failed")
        )
        if save_failed:
            # Best effort: the failed save may already be unrecoverable, but a
            # reconnect must not turn this into a completed round.
            analysis_state.status = TaskStatus.FAILED
        return {
            **state,
            "analysis_state": analysis_state,
            "bioinformatics_result": {
                **dict(result),
                "status": "failed",
                "next_action": "wait_for_input",
            },
            "plan_revision_needed": False,
            "should_continue": False,
            "failed_node": (
                "bioinformatics_request_unacknowledged"
                if blocked
                else "bioinformatics_attempt_persistence"
            ),
            "bioinformatics_early_return": (
                "execution_request_blocked"
                if blocked
                else "execution_attempt_persistence_failed"
            ),
            "execution_revision_save_failed": save_failed,
        }
    if ctx.get("run_budget_gate"):
        return {
            **state,
            "analysis_state": analysis_state,
            "bioinformatics_result": result,
            "_resume_loop_target": "run_budget_gate",
            "should_continue": True,
            "human_stop_requested": False,
        }
    tail_lock = getattr(self, "_pause_bioinformatics_tail_lock", None)
    if tail_lock is None:
        if ctx.get("dispatch_blocked"):
            return await finalize_bioinformatics_analysis(self, ctx, result)
        if result.get("status") == "mid_batch_park":
            from .mid_batch import persist_mid_batch_park

            await persist_mid_batch_park(self, analysis_state, result, ctx)
            return {
                **state,
                "analysis_state": analysis_state,
                "bioinformatics_result": result,
                "mid_batch_park": True,
                "should_continue": True,
            }
        await collect_bioinformatics_results(self, ctx, result)
        return await finalize_bioinformatics_analysis(self, ctx, result)

    from ...workflow.tail_lock import (
        acquire_tail_respecting_pause, tail_lock_owner,
    )

    owner = tail_lock_owner(self)
    try:
        # First acquisition follows the same rule as every reacquisition: if
        # the Pause owns the gate once the lock is ours, release it *outside*
        # the pause wait and retry after Resume.  Waiting while holding the
        # tail lock would deadlock the Pause that needs that same lock.
        await acquire_tail_respecting_pause(self, analysis_state, owner=owner)
        if self.bioinformatics_agent is not None:
            self.bioinformatics_agent._pause_gate_deferred = True
        if ctx.get("dispatch_blocked"):
            return await finalize_bioinformatics_analysis(self, ctx, result)
        if result.get("status") == "mid_batch_park":
            from .mid_batch import persist_mid_batch_park

            await persist_mid_batch_park(self, analysis_state, result, ctx)
            return {
                **state,
                "analysis_state": analysis_state,
                "bioinformatics_result": result,
                "mid_batch_park": True,
                "should_continue": True,
            }
        await collect_bioinformatics_results(self, ctx, result)
        return await finalize_bioinformatics_analysis(self, ctx, result)
    finally:
        if self.bioinformatics_agent is not None:
            self.bioinformatics_agent._pause_gate_deferred = False
        if owner.held:
            owner.release()
        # The node no longer owns the tail lock; do not leave a stale owner
        # claiming otherwise for the next node entry or Pause.
        if getattr(self, "_tail_lock_owner", None) is owner and not owner.held:
            self._tail_lock_owner = None


async def _prepare_text_bioinformatics_instruction(
    self, state, analysis_state, planning_stage,
):
    from ...services.plan_versions import cohort_declaration_for_plan
    from ...services.execution_cycles import active_dispatch_for_plan

    loop = analysis_state.round_loop
    plan = getattr(analysis_state, "current_plan", None)
    if not is_approved_text_plan(plan):
        state["unified_dispatch_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "No approved text plan is available for this batch."
        )
        return {
            "state": state, "analysis_state": analysis_state,
            "planning_stage": planning_stage, "instruction": "",
            "max_steps": 0, "dispatch_blocked": True,
        }
    # The admitted plan's stage is canonical.  A graph restart may seed the
    # legacy default "full"; accepting that channel here would mint a fresh
    # budget scope after the Stage 1 → Stage 2 transition.
    durable_stage = str(getattr(plan, "stage", "") or "").strip()
    if durable_stage in {"stage1", "stage2", "full"}:
        planning_stage = durable_stage
    if loop.user_summary_requested:
        from ...models.schema_parts.round_loop import ReviewContinuation

        loop.execution_review_continuation = ReviewContinuation(
            action="end_analysis",
            origin="user",
            reason="User stopped before a new dispatch.",
            review_available=False,
        )
        loop.pending_execution_review = None
        state["unified_dispatch_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "User requested a stop and summary; no automatic dispatch was started."
        )
        return {
            "state": state, "analysis_state": analysis_state,
            "planning_stage": planning_stage, "instruction": "",
            "max_steps": 0, "dispatch_blocked": True,
        }

    pending = loop.pending_execution_review
    if (
        pending is not None
        and str(pending.plan_id) == str(plan.id)
        and str(pending.dispatch_id or "")
    ):
        dispatch = active_dispatch_for_plan(
            analysis_state, plan.id, budget_scope=pending.budget_scope,
        )
        dispatch_id = str(
            pending.dispatch_id or (dispatch.dispatch_id if dispatch else "")
        )
        key = _execution_cache_key(analysis_state, planning_stage, dispatch_id)
        cached = cache_hit(analysis_state, key)
        return {
            "state": state, "analysis_state": analysis_state,
            "planning_stage": planning_stage, "instruction": "",
            "max_steps": 0, "dispatch_id": dispatch_id,
            "resume_batch_review": True,
            "cached_result": _cached_dispatch_result(cached),
        }

    declaration = cohort_declaration_for_plan(analysis_state, plan)
    if declaration is None:
        state["unified_dispatch_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "The approved plan has no bound cohort declaration; execution is refused."
        )
        return {
            "state": state, "analysis_state": analysis_state,
            "planning_stage": planning_stage, "instruction": "",
            "max_steps": 0, "dispatch_blocked": True,
        }

    async def _persist_boundary() -> bool:
        return await persist_review_state(self, analysis_state)

    blocked = await _bind_bioinformatics_dispatch_boundary(
        self, state, analysis_state, planning_stage, _persist_boundary,
    )
    if blocked is not None:
        if blocked.get("resume_batch_review"):
            # A terminal started dispatch already owns this scope's charge.
            # The executor must not run; the review owner recovers its cache.
            return blocked
        blocked["dispatch_blocked"] = True
        return blocked
    dispatch_id = str(state.get("bound_dispatch_id") or "")
    key = _execution_cache_key(analysis_state, planning_stage, dispatch_id)
    cached = cache_hit(analysis_state, key)
    if cached is not None:
        return {
            "state": state, "analysis_state": analysis_state,
            "planning_stage": planning_stage, "instruction": "",
            "max_steps": 0, "dispatch_id": dispatch_id,
            "cached_result": _cached_dispatch_result(cached),
        }

    from ...services.execution_cycles import find_dispatch, update_dispatch

    record = find_dispatch(analysis_state, dispatch_id)
    if record is not None and str(record.state or "") in {
        "completed", "failed", "cancelled", "executing",
    }:
        if str(record.state or "") == "executing":
            # The mark is durable but no receipt/cache proves the next tool
            # call was unexecuted.  Re-running an in-flight side effect is not
            # allowed; terminalize the attempted batch honestly and review it.
            update_dispatch(
                analysis_state,
                dispatch_id,
                state="completed",
                result_status="partial",
                outcome_uncertain=True,
                continuation_note=(
                    "The dispatch was marked executing but no committed result "
                    "was recovered. It was not replayed; review the retained "
                    "receipts and the unknown-outcome disclosure."
                ),
            )
        recovered = _recovered_dispatch_result(analysis_state, record)
        return {
            "state": state, "analysis_state": analysis_state,
            "planning_stage": planning_stage, "instruction": "",
            "max_steps": 0, "dispatch_id": dispatch_id,
            "cached_result": recovered,
            "resume_batch_review": True,
        }

    instruction = _text_batch_instruction(
        self, state, analysis_state, plan, planning_stage,
    )
    await self._send_message(
        "prompt", instruction, AgentType.PI,
    )
    await self._send_message(
        "status",
        "Bioinformatics agent is executing the approved text plan...",
        AgentType.BIOINFORMATICS,
    )
    self.ensure_agent_ready("supervisor")
    if self.supervisor_agent:
        self.supervisor_agent.reset_for_round(planning_stage=planning_stage)
    record_round_start(analysis_state)
    return {
        "state": state, "analysis_state": analysis_state,
        "planning_stage": planning_stage, "instruction": instruction,
        "max_steps": self.config.bioinfo_max_steps,
        "dispatch_id": dispatch_id,
        "dispatch_blocked": False,
    }


def _text_batch_instruction(self, state, analysis_state, plan, planning_stage):
    phase_instruction = build_phase_instruction(
        planning_stage=planning_stage,
        analysis_phase=analysis_state.analysis_phase.value,
        has_bulk=analysis_state.has_bulk_rnaseq(),
        has_scrna=analysis_state.has_scrnaseq(),
        direction=analysis_state.current_round_direction or "",
    )
    design_facts = sequencing_design_instruction(analysis_state)
    human_guidance = (
        f"\n\nHuman researcher guidance: {state['human_guidance']}"
        if state.get("human_guidance") else ""
    )
    pathology = state.get("pathology_result") or {}
    biochem = state.get("biochemistry_result") or {}
    modality = ""
    if pathology.get("findings"):
        modality += "\n\nCurrent round pathology findings:\n" + "\n".join(
            f"- {item}" for item in pathology["findings"][:5]
        )
    if biochem.get("findings"):
        modality += "\n\nCurrent round biochemistry findings:\n" + "\n".join(
            f"- {item}" for item in biochem["findings"][:5]
        )
    return f"""Execute the approved analysis plan as one Bioinformatics batch.

Project: {analysis_state.name}
Research context: {analysis_state.initial_instruction}
{phase_instruction}

Measured sequencing-design facts:
{design_facts or "No additional measured sequencing-design facts."}

## Approved plan document
{plan_text(plan, max_chars=24_000)}

## Batch rules
- The approved plan document above is the complete instruction. There is no
  separate task list and no legacy step pipeline to recover.
- Execute the plan against the current shared kernel and registered inputs.
- Reuse already completed QC, clustering and annotation unless the plan asks to
  revise them. Data changes alone do not require repeating work.
- Call report_findings after completing the plan, or after stopping with
  explained deviations and limitations.
- Do not invent a hidden supplementary pass. If the plan needs a material
  correction, report the issue so the co-PI can request a revised plan and a
  charged additional batch.
{human_guidance}{modality}

This is Round {analysis_state.current_round}. The kernel retains earlier objects."""


def _recovered_dispatch_result(analysis_state, record):
    """Hydrate an existing dispatch without invoking the executor again."""
    dispatch_id = str(getattr(record, "dispatch_id", "") or "")
    receipts = [
        item for item in (analysis_state.code_history or [])
        if str(getattr(item, "dispatch_id", "") or "") == dispatch_id
    ]
    steps = [
        item for item in (analysis_state.analysis_log or [])
        if str(getattr(item, "dispatch_id", "") or "") == dispatch_id
    ]
    findings = []
    finding_records = []
    for step in steps:
        for finding in getattr(step, "findings", None) or []:
            if finding not in findings:
                findings.append(finding)
        for finding_record in getattr(step, "finding_records", None) or []:
            if isinstance(finding_record, dict):
                finding_records.append(dict(finding_record))
    status = str(getattr(record, "result_status", None) or "")
    if not status:
        status = (
            "partial"
            if str(getattr(record, "state", "") or "") == "executing"
            else str(getattr(record, "state", "") or "partial")
        )
    uncertain = bool(
        getattr(record, "outcome_uncertain", False)
        or str(getattr(record, "state", "") or "") == "executing"
    )
    summary = getattr(record, "continuation_note", None) or (
        "Recovered an already-started dispatch from durable records; the "
        "executor was not invoked again."
    )
    if uncertain:
        summary = (
            str(summary)
            + " Outcome is uncertain: an in-flight tool may have run without a "
            "conclusive receipt. No work was replayed or refunded."
        )
    return {
        "status": status,
        "findings": findings,
        "finding_records": finding_records,
        "figures": [],
        "summary": summary[:6000],
        "steps_executed": len(steps),
        "code_history": receipts,
        "analysis_log": steps,
        "attempt_execution_ids": [
            str(item.id) for item in receipts
        ],
        "settlement_attempt_execution_ids": [
            str(item.id) for item in receipts
        ],
        "outcome_uncertain": uncertain,
        "dispatch_id": dispatch_id,
        "plan_id": str(getattr(record, "plan_id", "") or ""),
        "executor_run_kind": "ordinary",
    }


def _cached_dispatch_result(cached):
    if not cached:
        return None
    from ...models.schemas import CodeExecution, DataDrivenMechanismProgram

    result = deepcopy(cached)
    result["code_history"] = [
        CodeExecution(**item) if isinstance(item, dict) else item
        for item in result.get("code_history", [])
    ]
    result["analysis_log"] = [
        AnalysisStep(**item) if isinstance(item, dict) else item
        for item in result.get("analysis_log", [])
    ]
    result["mechanism_programs"] = [
        DataDrivenMechanismProgram(**item) if isinstance(item, dict) else item
        for item in result.get("mechanism_programs", [])
    ]
    return result


async def _execute_text_bioinformatics(self, ctx):
    analysis_state = ctx["analysis_state"]
    planning_stage = ctx["planning_stage"]
    dispatch_id = str(ctx.get("dispatch_id") or "")
    if ctx.get("dispatch_blocked"):
        return {
            "status": "error",
            "error": str(
                (ctx.get("state") or {}).get("dispatch_refusal_reason")
                or "Automatic dispatch refused."
            ),
            "findings": [],
            "figures": [],
            "steps_executed": 0,
            "code_history": [],
            "analysis_log": [],
            "plan_revision_needed": False,
            "dispatch_blocked": True,
        }
    cached = ctx.get("cached_result")
    if cached is None:
        cached = _cached_dispatch_result(
            cache_hit(
                analysis_state,
                _execution_cache_key(analysis_state, planning_stage, dispatch_id),
            )
        )
    if cached is not None:
        # A delivered result already carries (or is bound to) the attempt that
        # produced it; no request marker may be written on this path.
        _bind_recovered_attempt(ctx, analysis_state, dispatch_id, cached)
        return cached
    if ctx.get("resume_batch_review"):
        from ...services.execution_cycles import find_dispatch

        record = find_dispatch(analysis_state, dispatch_id)
        if record is not None:
            recovered = _recovered_dispatch_result(analysis_state, record)
            _bind_recovered_attempt(
                ctx, analysis_state, dispatch_id, recovered
            )
            return recovered
        pending = getattr(analysis_state.round_loop, "pending_execution_review", None)
        if pending is not None:
            recovered = {
                "status": str((pending.batch or {}).get("status") or "unknown"),
                "findings": list((pending.batch or {}).get("findings") or []),
                "finding_records": list(
                    (pending.batch or {}).get("finding_records") or []
                ),
                "figures": list((pending.batch or {}).get("figures") or []),
                "summary": str((pending.batch or {}).get("summary") or ""),
                "steps_executed": 0,
                "code_history": [],
                "analysis_log": [],
                "dispatch_id": dispatch_id,
            }
            _bind_recovered_attempt(
                ctx, analysis_state, dispatch_id, recovered
            )
            return recovered
        _bind_recovered_attempt(ctx, analysis_state, dispatch_id, None)
        return {
            "status": "error",
            "error": "The pending batch review has no recoverable dispatch or dossier.",
            "findings": [], "figures": [], "steps_executed": 0,
            "code_history": [], "analysis_log": [],
        }
    if not dispatch_id:
        reason = (
            "No dispatch record owns this batch; no executor work was started."
        )
        refusal_state = ctx.get("state")
        if isinstance(refusal_state, dict):
            refusal_state["dispatch_refusal_reason"] = reason
        ctx["dispatch_blocked"] = True
        return {
            "status": "error",
            "error": reason,
            "findings": [], "figures": [], "steps_executed": 0,
            "code_history": [], "analysis_log": [],
            "plan_revision_needed": False,
            "dispatch_blocked": True,
        }
    dispatch = None
    if dispatch_id:
        from ...services.execution_cycles import find_dispatch

        dispatch = find_dispatch(analysis_state, dispatch_id)
        if dispatch is None:
            reason = "The dispatch record disappeared before execution."
            refusal_state = ctx.get("state")
            if isinstance(refusal_state, dict):
                refusal_state["dispatch_refusal_reason"] = reason
            ctx["dispatch_blocked"] = True
            return {
                "status": "error",
                "error": reason,
                "findings": [], "figures": [], "steps_executed": 0,
                "code_history": [], "analysis_log": [],
                "plan_revision_needed": False,
                "dispatch_blocked": True,
            }
    # An open park must be resolved before any request marker is written; the
    # executor cannot run until its exact PI answer is applied.
    mid_batch_resume = None
    if dispatch_id:
        from .mid_batch import (
            answer_guidance, canonical_mid_batch_answer, park_for_dispatch,
        )

        park = park_for_dispatch(analysis_state, dispatch_id)
        if park is not None and park.status in {"answered", "consumed"}:
            mid_batch_resume = {
                "park_id": park.id,
                "checkpoint_name": park.checkpoint_name,
                "question_digest": park.question_digest,
                "dispatch_id": park.dispatch_id,
                "tool_call_id": park.tool_call_id,
                "answer_digest": str(park.answer_digest or ""),
                "answer_guidance": answer_guidance(park),
                "answer_action": canonical_mid_batch_answer(park),
            }
        elif park is not None:
            raise RuntimeError(
                "The dispatch has an open mid-batch park; the executor cannot "
                "run before its exact PI answer is applied."
            )
    state = ctx.get("state") or {"analysis_state": analysis_state}
    decision = await _resolve_pending_execution_request(
        self,
        state,
        analysis_state,
        planning_stage,
        dispatch_id=dispatch_id,
    )
    if decision == "dispatch_blocked":
        # The existing dispatch-blocked owner must expose this technical
        # refusal; continuing into collection or review would retry a dispatch
        # that no longer exists.
        ctx["dispatch_blocked"] = True
        return {
            "status": "error",
            "error": "The dispatch record disappeared before execution.",
            "findings": [], "figures": [], "steps_executed": 0,
            "code_history": [], "analysis_log": [],
            "dispatch_blocked": True,
        }
    if decision != "proceed":
        ctx["execution_request_blocked"] = True
        return {
            "status": "request_unacknowledged",
            "findings": [],
            "figures": [],
            "mechanism_programs": [],
            "code_history": [],
            "analysis_log": [],
            "steps_executed": 0,
            "evidence_execution_ids": [],
        }
    attempt_id = await _prepare_execution_attempt(
        self, state, analysis_state, planning_stage, dispatch=dispatch
    )
    if not attempt_id:
        ctx["execution_attempt_persistence_failed"] = True
        return {
            "status": "attempt_persistence_failed",
            "error": "The execution attempt identity could not be persisted",
            "findings": [],
            "figures": [],
            "mechanism_programs": [],
            "code_history": [],
            "analysis_log": [],
            "steps_executed": 0,
            "evidence_execution_ids": [],
        }
    ctx["execution_attempt_id"] = attempt_id
    result = await self.bioinformatics_agent.run_autonomous_analysis(
        analysis_state,
        ctx["instruction"],
        max_steps=ctx["max_steps"],
        figure_review_callback=self._figure_review_callback,
        supervisor_callback=self._supervisor_callback,
        planning_stage=planning_stage,
        supervisor_handoff_callback=getattr(
            self, "_supervisor_handoff_callback", None,
        ),
        dispatch_id=dispatch_id,
        mid_batch_resume=mid_batch_resume,
        captured_mandate=getattr(dispatch, "mandate_snapshot", None),
    )
    result["dispatch_id"] = dispatch_id
    return result


_MAX_AGENT_SUGGESTIONS = 20
_MAX_AGENT_SUGGESTION_LEN = 600


def _collect_agent_suggestions(result) -> list[str]:
    """The executing agent's own follow-up suggestions.

    ``report_findings`` carries a ``findings_suggestions`` array in every real
    executor call, and the fixed-key result dict drops it. Read it back off the
    analysis log -- the same contract the pre-refactor implementation used.
    A dict payload and an ``AnalysisStep`` object are both accepted, and the
    recovered/cached dispatch paths preserve one of those two shapes.
    """
    if not isinstance(result, dict):
        return []
    suggestions: list[str] = []
    seen: set[str] = set()
    for step in result.get("analysis_log") or []:
        if isinstance(step, dict):
            if step.get("step_type") != "report_findings":
                continue
            items = step.get("findings_suggestions") or []
        else:
            if getattr(step, "step_type", "") != "report_findings":
                continue
            items = getattr(step, "findings_suggestions", None) or []
        for item in items:
            text = str(item or "").strip()
            if not text or text in seen:
                continue
            text = text[:_MAX_AGENT_SUGGESTION_LEN]
            seen.add(text)
            suggestions.append(text)
            if len(suggestions) >= _MAX_AGENT_SUGGESTIONS:
                return suggestions
    return suggestions

async def _collect_text_bioinformatics_results(self, ctx, result):
    from ...services.finding_evidence import bind_result_finding_evidence
    from ...services.working_memory.handoff import maybe_record_handoff

    state = ctx["state"]
    analysis_state = ctx["analysis_state"]
    planning_stage = ctx["planning_stage"]
    dispatch_id = str(ctx.get("dispatch_id") or "")
    if self.supervisor_agent:
        try:
            stats = self.supervisor_agent.get_summary_stats()
            await self._send_message(
                "supervisor_summary", json.dumps(stats), AgentType.SUPERVISOR,
            )
        except Exception:
            pass
    result_status = str(result.get("status") or "unknown")
    if result_status == "adata_source_error":
        # No model request reached the sandbox source step, so the attempt can
        # be settled here instead of leaving an in-flight identity that a
        # restart would ask the user to adjudicate.
        attempt_id = str(
            result.get("execution_attempt_id")
            or ctx.get("execution_attempt_id")
            or ""
        ).strip()
        transaction = StateTransaction(analysis_state)
        if attempt_id:
            mark_execution_attempt_outcome(
                analysis_state,
                attempt_id,
                status="failed",
                failure_category="adata_source_error",
                next_action="manual_source_fix",
                budget=execution_revision_budget(
                    analysis_state, planning_stage
                ),
            )
        from ...services.execution_cycles import update_dispatch

        update_dispatch(
            analysis_state,
            dispatch_id,
            state="failed",
            result_status=result_status,
            outcome_uncertain=False,
            finished_at=datetime.now(timezone.utc).isoformat(),
            continuation_note=(
                "AnnData source preparation failed before a scientific batch "
                "started; the attempt is terminal and must not be replayed."
            ),
        )
        try:
            if not await persist_review_state(self, analysis_state):
                from ...utils.llm_client import UpstreamExhaustedError

                raise UpstreamExhaustedError(
                    "The failed dispatch attempt could not be persisted; no "
                    "scientific review or continuation was created.",
                    agent_name="bioinformatics",
                    model=str(getattr(self.bioinformatics_agent, "model", "") or ""),
                    failure_kind="technical_dispatch",
                )
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        await self._send_message(
            "error",
            "AnnData source preparation failed; the batch was not dispatched: "
            + str(result.get("error") or "unknown source error"),
            AgentType.BIOINFORMATICS,
        )
        return
    if result_status == "error":
        await self._send_message(
            "error",
            "Bioinformatics analysis encountered an error: "
            + str(result.get("error") or "Unknown error"),
            AgentType.BIOINFORMATICS,
        )
    all_findings = list(result.get("findings") or [])
    all_figures = list(result.get("figures") or [])
    existing_code_ids = {item.id for item in analysis_state.code_history}
    for code_exec in result.get("code_history") or []:
        if isinstance(code_exec, dict):
            from ...models.schemas import CodeExecution

            code_exec = CodeExecution(**code_exec)
        if code_exec.id not in existing_code_ids:
            analysis_state.code_history.append(code_exec)
            existing_code_ids.add(code_exec.id)
    existing_step_ids = {step.id for step in analysis_state.analysis_log}
    for step in result.get("analysis_log") or []:
        if isinstance(step, dict):
            step = AnalysisStep(**step)
        if step.id not in existing_step_ids:
            step.round_number = max(analysis_state.current_round, 1)
            analysis_state.analysis_log.append(step)
            existing_step_ids.add(step.id)
    if len(analysis_state.analysis_log) > 2000:
        analysis_state.analysis_log = analysis_state.analysis_log[-2000:]
    # Merge prior successful work from this round by stable identity.
    prior = dict(state.get("bioinformatics_result") or {})
    for finding in prior.get("findings") or []:
        if finding not in all_findings:
            all_findings.append(finding)
    new_records = result.get("finding_records")
    prior_records = prior.get("finding_records")
    if new_records is not None or prior_records is not None:
        records = [
            item for item in (new_records or [])
            if isinstance(item, dict)
        ]
        seen = {
            str(item.get("id") or "") for item in records if item.get("id")
        }
        for item in prior_records or []:
            if not isinstance(item, dict):
                continue
            item_id = str(item.get("id") or "")
            if item_id and item_id in seen:
                continue
            records.append(item)
            if item_id:
                seen.add(item_id)
        result["finding_records"] = records
    all_figures = _merge_unique_figure_records(
        all_figures, prior.get("figures") or [],
    )
    result["figures"] = all_figures
    result["findings"] = all_findings
    bind_result_finding_evidence(analysis_state, result)

    if (
        planning_stage in ("stage1", "stage2", "full")
        and int(analysis_state.current_round or 0) <= 1
    ):
        try:
            await ensure_exploration_diagnostic_figure(
                self.bioinformatics_agent, analysis_state
            )
        except Exception:
            logger.warning("QC diagnostic rendering skipped", exc_info=True)
        try:
            await ensure_stage1_baseline_figures(
                self.bioinformatics_agent, analysis_state
            )
        except Exception:
            logger.warning("Stage 1 baseline rendering skipped", exc_info=True)
    elif should_render_innovation_baselines(analysis_state.current_round):
        try:
            await ensure_innovation_baseline_figures(
                self.bioinformatics_agent, analysis_state
            )
        except Exception:
            logger.warning("Innovation baseline rendering skipped", exc_info=True)

    # A later additional batch must retain earlier findings/figures, and the
    # cache is keyed by this dispatch identity.
    key = _execution_cache_key(analysis_state, planning_stage, dispatch_id)
    cache_store(
        analysis_state,
        key,
        serialize_review_record({
            **result,
            "findings": all_findings,
            "figures": all_figures,
        }),
    )
    from ...services.execution_cycles import update_dispatch

    dispatch_state = (
        "completed"
        if result_status.lower() in {
            "completed", "partial", "success", "succeeded",
            "paused_for_revision", "completed_with_fallback",
        }
        else "failed"
    )
    update_dispatch(
        analysis_state,
        dispatch_id,
        state=dispatch_state,
        result_status=result_status,
        execution_ids=sorted(set(
            [str(item) for item in
             (result.get("attempt_execution_ids") or []) +
             (result.get("settlement_attempt_execution_ids") or []) if str(item)]
        )),
        finished_at=__import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        outcome_uncertain=bool(result.get("outcome_uncertain")),
    )
    # The handoff is produced after receipt merge, once for this exact attempt.
    await _record_dispatch_handoff(self, analysis_state, result, ctx)
    if not await persist_review_state(self, analysis_state):
        from ...utils.llm_client import UpstreamExhaustedError

        raise UpstreamExhaustedError(
            "The collected batch result and dispatch identity could not be "
            "persisted; no review or continuation was routed.",
            agent_name="bioinformatics",
            model=str(getattr(self.bioinformatics_agent, "model", "") or ""),
            failure_kind="technical_dispatch",
        )

    final_result = {
        "findings": all_findings,
        "finding_records": list(result.get("finding_records") or []),
        "figures": all_figures,
        "summary": str(result.get("summary") or ""),
        "steps_executed": int(result.get("steps_executed", 0) or 0),
        "status": result_status,
        "mechanism_programs": list(result.get("mechanism_programs") or []),
        "evidence_verified": result.get("evidence_verified"),
        "evidence_linked_count": result.get("evidence_linked_count"),
        "evidence_total_count": result.get("evidence_total_count"),
        "evidence_execution_ids": list(result.get("evidence_execution_ids") or []),
        "evidence_gate_degraded": bool(
            result.get("evidence_gate_degraded")
            or any(
                item.get("forced_release")
                for item in result.get("evidence_gate_findings") or []
                if isinstance(item, dict)
            )
        ),
        "evidence_gate_findings": list(result.get("evidence_gate_findings") or []),
        "execution_attempt_id": result.get("execution_attempt_id")
        or ctx.get("execution_attempt_id"),
        "agent_suggestions": _collect_agent_suggestions(result),
        "executor_run_kind": result.get("executor_run_kind"),
        "executor_run_scope_id": result.get("executor_run_scope_id"),
        "executor_settlement_scope_id": result.get("executor_settlement_scope_id"),
        "attempt_execution_ids": list(result.get("attempt_execution_ids") or []),
        "settlement_attempt_execution_ids": list(
            result.get("settlement_attempt_execution_ids") or []
        ),
        "resolved_adata_source_context": dict(
            result.get("resolved_adata_source_context") or {}
        ),
        "executor_checkpoint_name": result.get("executor_checkpoint_name"),
        "executor_checkpoint_names": list(
            result.get("executor_checkpoint_names") or []
        ),
        "dispatch_id": dispatch_id,
        "plan_id": str(getattr(analysis_state.current_plan, "id", "") or ""),
        "plan_revision_needed": bool(
            result.get("plan_revision_needed") is True
        ),
        "plan_revision_context": dict(
            result.get("plan_revision_context") or {}
        ),
    }
    if "finding_records" not in result:
        # An old/restored result without the key means linkage was never
        # measured; do not persist an explicit empty list as a measured zero.
        final_result.pop("finding_records", None)
    ctx["final_result"] = final_result
    ctx["all_findings"] = all_findings
    ctx["all_figures"] = all_figures
    if ctx.get("dispatch_blocked"):
        ctx["batch_review"] = {}
        ctx["review_meta"] = {}
    else:
        batch_review = await _run_text_plan_batch_review(
            self,
            analysis_state,
            final_result,
            planning_stage,
            direction=str(analysis_state.current_round_direction or ""),
            summary=str(final_result.get("summary") or ""),
            graph_state=state,
        )
        ctx["batch_review"] = batch_review
        ctx["review_meta"] = {
            "unified_review": True,
            "enabled": True,
            "control_action": batch_review.get("control_action"),
            "reasoning": str((batch_review.get("review") or {}).get("reasoning") or ""),
            "review_status": (
                "technical_failure"
                if batch_review.get("control_action") == "review_failed"
                else "completed"
            ),
        }
    ctx.update(state=state, analysis_state=analysis_state)


async def _record_dispatch_handoff(self, analysis_state, result, ctx):
    from dataclasses import dataclass
    from ...services.working_memory.handoff import (
        mark_handoff_attempt, maybe_record_handoff,
    )

    if not result.get("handoff_deferred"):
        return
    attempt_id = str(result.get("handoff_attempt_id") or "")
    if not attempt_id:
        return
    callback = getattr(self, "_supervisor_handoff_callback", None)
    if callback is None:
        return
    if not mark_handoff_attempt(analysis_state, attempt_id):
        return
    # The attempt marker must be durable before the callback can have any side
    # effect.  A failed callback is final for this exact run key.
    if not await persist_review_state(self, analysis_state):
        logger.warning(
            "Dispatch handoff skipped because its attempt marker could not be persisted"
        )
        return

    @dataclass
    class _HandoffContext:
        analysis_state: Any
        agent: Any
        attempt_execution_ids: list
        analysis_log: list
        accepted_finding_records: list
        executor_run_kind: str
        executor_run_scope_id: Any
        executor_settlement_scope_id: Any
        planning_stage: str
        supervisor_handoff_callback: Any
        handoff_attempt_id: str
        handoff_attempted: bool = False
        dispatch_id: Any = None

    context = _HandoffContext(
        analysis_state=analysis_state,
        agent=self.bioinformatics_agent,
        attempt_execution_ids=list(result.get("attempt_execution_ids") or []),
        analysis_log=list(result.get("analysis_log") or []),
        accepted_finding_records=list(result.get("finding_records") or []),
        executor_run_kind=str(result.get("executor_run_kind") or "ordinary"),
        executor_run_scope_id=result.get("executor_run_scope_id"),
        executor_settlement_scope_id=result.get("executor_settlement_scope_id"),
        planning_stage=str(ctx.get("planning_stage") or "full"),
        supervisor_handoff_callback=callback,
        handoff_attempt_id=attempt_id,
        dispatch_id=result.get("dispatch_id"),
    )
    try:
        await maybe_record_handoff(context, attempt_marked=True)
    except Exception:
        logger.warning("Dispatch handoff could not be recorded", exc_info=True)


async def _finalize_text_bioinformatics(self, ctx, result):
    from ...models.schema_parts.round_loop import ReviewContinuation

    state = ctx["state"]
    analysis_state = ctx["analysis_state"]
    loop = analysis_state.round_loop
    if result.get("status") == "adata_source_error":
        from ...utils.llm_client import UpstreamExhaustedError

        # No scientific batch was attempted.  Never manufacture an
        # end-analysis decision; the existing technical intervention owner
        # must expose the durable source failure to the user.
        state["dispatch_refusal_reason"] = (
            "The batch could not load its approved AnnData source; no "
            "scientific review or additional dispatch was performed."
        )
        raise UpstreamExhaustedError(
            state["dispatch_refusal_reason"],
            agent_name="bioinformatics",
            model=str(getattr(self.bioinformatics_agent, "model", "") or ""),
            failure_kind="technical_dispatch",
        )
    if ctx.get("dispatch_blocked") or not ctx.get("batch_review"):
        disclosure = _blocked_dispatch_disclosure(state)
        if not bool(getattr(analysis_state.round_loop, "user_summary_requested", False)):
            from ...utils.llm_client import UpstreamExhaustedError

            raise UpstreamExhaustedError(
                str(disclosure.get("reasoning") or "The dispatch was blocked."),
                agent_name="bioinformatics",
                model=str(getattr(self.bioinformatics_agent, "model", "") or ""),
                failure_kind="technical_dispatch",
            )
        loop.execution_review_continuation = ReviewContinuation(
            action="end_analysis",
            origin=str(disclosure.get("origin") or "technical"),
            review_available=False,
            reason=str(disclosure.get("reasoning") or ""),
        )
        loop.pending_execution_review = None
        if not await persist_review_state(self, analysis_state):
            from ...utils.llm_client import UpstreamExhaustedError

            raise UpstreamExhaustedError(
                "The user's stop request could not be persisted; no report or "
                "continuation was routed.",
                agent_name="bioinformatics",
                model=str(getattr(self.bioinformatics_agent, "model", "") or ""),
                failure_kind="technical_dispatch",
            )
        return {
            **state,
            "analysis_state": analysis_state,
            "bioinformatics_result": ctx.get("final_result") or result,
            "plan_revision_needed": False,
        }
    final_result = ctx.get("final_result") or {
        "findings": list(result.get("findings") or []),
        "finding_records": list(result.get("finding_records") or []),
        "figures": list(result.get("figures") or []),
        "status": str(result.get("status") or "unknown"),
        "attempt_execution_ids": list(result.get("attempt_execution_ids") or []),
        "settlement_attempt_execution_ids": list(
            result.get("settlement_attempt_execution_ids") or []
        ),
        "executor_checkpoint_name": result.get("executor_checkpoint_name"),
        "executor_checkpoint_names": list(
            result.get("executor_checkpoint_names") or []
        ),
        "dispatch_id": result.get("dispatch_id"),
    }
    batch_review = dict(ctx.get("batch_review") or {})
    action = str(batch_review.get("control_action") or "")
    review = dict(batch_review.get("review") or {})
    if not final_result.get("summary") and review.get("reasoning"):
        final_result["summary"] = str(review.get("reasoning") or "")[:6000]
    final_result["pi_execution_review"] = review
    graph_state = {
        **state,
        "analysis_state": analysis_state,
        "bioinformatics_result": final_result,
        "plan_revision_needed": bool(
            final_result.get("plan_revision_needed")
            or final_result.get("status") == "paused_for_revision"
        ),
        "plan_revision_context": dict(
            final_result.get("plan_revision_context") or {}
        ),
    }
    attempt_id = str(
        final_result.get("execution_attempt_id")
        or ctx.get("execution_attempt_id")
        or ""
    ).strip()
    before_commit = None
    if attempt_id:
        planning_stage = str(ctx.get("planning_stage") or "full")

        def _settle_attempt(settled_graph_state):
            # The continuation decision and this settlement share one save, so
            # a replay never observes a continued batch with an open attempt.
            # Read the budget at settle time: a request_changes decision has
            # already spent this attempt's credit earlier in the same save.
            budget = execution_revision_budget(analysis_state, planning_stage)
            if settled_graph_state.get("plan_revision_needed"):
                mark_execution_attempt_outcome(
                    analysis_state,
                    attempt_id,
                    status="incomplete",
                    failure_category=str(final_result.get("status") or ""),
                    next_action="plan_revision",
                    budget=budget,
                )
                return
            if settled_graph_state.get("execution_revision_budget_exhausted"):
                mark_execution_attempt_outcome(
                    analysis_state,
                    attempt_id,
                    status="budget_exhausted",
                    failure_category=str(final_result.get("status") or ""),
                    next_action="settle_degraded",
                    budget=budget,
                )
                return
            clean = str(final_result.get("status") or "").lower() in {
                "completed", "partial", "success", "succeeded",
                "completed_with_fallback", "paused_for_revision",
            }
            mark_execution_attempt_outcome(
                analysis_state,
                attempt_id,
                status="completed" if clean else "failed",
                failure_category=(
                    None if clean else str(final_result.get("status") or "")
                ),
                next_action="settle",
                budget=budget,
            )

        before_commit = _settle_attempt
    graph_state = await apply_text_continuation(
        self,
        analysis_state,
        final_result,
        batch_review,
        graph_state=graph_state,
        before_commit=before_commit,
    )
    # Finalize the one dispatch-owned handoff and cache invalidation only after
    # the continuation is durably stored.  Cache retention is useful for review
    # retry; the next plan version has its own dispatch key.
    if graph_state.get("plan_revision_needed"):
        cache_invalidate(
            analysis_state,
            _execution_cache_key(
                analysis_state,
                str(ctx.get("planning_stage") or "full"),
                str(result.get("dispatch_id") or ""),
            ),
        )
    return graph_state
