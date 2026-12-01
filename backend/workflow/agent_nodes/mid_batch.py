"""Durable mid-batch park persistence and parked graph owner."""
from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from backend.services.restart_intent import settle_host_answer
from backend.models.schemas import TaskStatus
from backend.models.schema_parts.escalations import EscalationRequest
from backend.models.schema_parts.gate_decisions import EscalationQuestion
from backend.models.schema_parts.mandate import ResearchMandate
from backend.models.schema_parts.round_loop import MidBatchPark
from backend.services.escalations import (
    answer_digest, enqueue_escalation, open_escalation, rearm_paused_timer,
    record_resolution, human_only_reason,
    timer_remaining_seconds,
)
from backend.services.execution_cycles import update_dispatch
from backend.services.unattended_policy import due_choice, reopen_unverified_receipt
from backend.services.research_mandate import classify_escalation
from backend.services.state_transaction import StateTransaction
from backend.workflow.gate_protocol import pause_in_progress, wait_until_resumed
from backend.workflow.helpers import (
    acknowledge_execution_request,
    attempt_for_dispatch,
    execution_revision_budget,
    mark_execution_attempt_outcome,
)

MID_BATCH_CONTINUE = "continue"
MID_BATCH_STOP = "stop"
MID_BATCH_PLAN_REVISION = "request_plan_revision"
MID_BATCH_ACTIONS = {
    MID_BATCH_CONTINUE, MID_BATCH_STOP, MID_BATCH_PLAN_REVISION,
}


def normalize_mid_batch_action(action: Any) -> Dict[str, Any]:
    """Validate one bounded typed action for the narrow mid-batch path.

    Free-form dictionaries are not forwarded to the executor.  The only host
    actions are bounded guidance, an explicit Stop, and a request to enter the
    existing plan-revision owner.
    """
    if not isinstance(action, dict) or not action:
        raise ValueError("a bounded mid-batch action object is required")
    kind = str(action.get("action") or MID_BATCH_CONTINUE)
    if kind in {"guidance", "continue_work"}:
        kind = MID_BATCH_CONTINUE
    elif kind in {"stop_analysis", "end_analysis"}:
        kind = MID_BATCH_STOP
    elif kind in {"plan_revision", "request_changes"}:
        kind = MID_BATCH_PLAN_REVISION
    if kind not in MID_BATCH_ACTIONS:
        raise ValueError("unsupported mid-batch host action")
    if kind == MID_BATCH_CONTINUE:
        guidance = ""
        for key in ("guidance", "response", "text", "answer"):
            guidance = str(action.get(key) or "").strip()
            if guidance:
                break
        if not guidance:
            raise ValueError("a continue action requires bounded guidance")
        return {
            "action": MID_BATCH_CONTINUE,
            "guidance": guidance[:8000],
        }
    if kind == MID_BATCH_STOP:
        return {"action": MID_BATCH_STOP}
    requested = str(
        action.get("requested_change")
        or action.get("guidance")
        or action.get("reason")
        or ""
    ).strip()
    if not requested:
        raise ValueError("a plan revision requires a requested change")
    return {
        "action": MID_BATCH_PLAN_REVISION,
        "requested_change": requested[:4000],
    }


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        .encode("utf-8")
    ).hexdigest()


def pending_mid_batch_park(state: Any) -> Optional[MidBatchPark]:
    loop = getattr(state, "round_loop", None)
    pointer = getattr(loop, "pending_mid_batch_park_id", None)
    if pointer:
        for park in getattr(loop, "mid_batch_parks", None) or []:
            if str(park.id) == str(pointer):
                return park
    return None


def park_for_dispatch(state: Any, dispatch_id: str) -> Optional[MidBatchPark]:
    for park in reversed(
        getattr(getattr(state, "round_loop", None), "mid_batch_parks", None) or []
    ):
        if (
            str(park.dispatch_id) == str(dispatch_id)
            and park.status in {"pending", "answering", "answered"}
        ):
            return park
    return None


def canonical_mid_batch_answer(park: MidBatchPark) -> Dict[str, Any]:
    action = dict(park.answer_action or {})
    if not action and str(park.answer_text or "").strip():
        return {
            "action": MID_BATCH_CONTINUE,
            "guidance": str(park.answer_text).strip()[:8000],
        }
    return normalize_mid_batch_action(action)


def answer_guidance(park: MidBatchPark) -> str:
    """Canonical interpreted guidance takes precedence over raw free text."""
    action = dict(park.answer_action or {})
    if action:
        try:
            bounded = normalize_mid_batch_action(action)
        except ValueError:
            bounded = {}
        if bounded.get("action") == MID_BATCH_CONTINUE:
            return str(bounded["guidance"])
        if bounded.get("action") == MID_BATCH_PLAN_REVISION:
            return str(bounded["requested_change"])
    text = str(park.answer_text or "").strip()
    if text:
        return text
    return json.dumps(action, ensure_ascii=False, sort_keys=True)[:8000]


def republish_mid_batch_readiness(state: Any) -> bool:
    """Cold-load acknowledgement for one durable, currently open park."""
    park = pending_mid_batch_park(state)
    if park is None or park.status != "pending":
        return False
    row = next(
        (
            item for item in (getattr(state, "escalations", None) or [])
            if str(item.id) == str(park.escalation_id or "")
        ),
        None,
    )
    if row is None or row.status != "open":
        return False
    summary = dict(row.result_summary or {})
    if summary.get("phase") == "ready":
        return False
    summary["phase"] = "ready"
    row.result_summary = summary
    return True


def _settle_cancelled_park(analysis_state: Any, park: Any, next_action: str) -> None:
    """Settle the parked dispatch's attempt without spending its credit.

    The three ways a park ends other than "continue" all abandon this exact
    dispatch; leaving its attempt live would let a replacement plan reuse the
    identity or make recovery ask about a request that is already settled.
    """
    dispatch_id = str(getattr(park, "dispatch_id", "") or "")
    attempt_id = attempt_for_dispatch(analysis_state, dispatch_id)
    if not attempt_id:
        return
    mark_execution_attempt_outcome(
        analysis_state,
        attempt_id,
        status="cancelled",
        next_action=next_action,
        budget=execution_revision_budget(
            analysis_state, getattr(park, "stage", None) or None
        ),
    )


async def persist_mid_batch_park(
    self: Any,
    analysis_state: Any,
    result: Dict[str, Any],
    ctx: Dict[str, Any],
) -> Dict[str, Any]:
    """Turn one verified executor park into durable park + question ownership."""
    from .text_plan_batch import persist_review_state

    from backend.state import sessions

    cached = sessions.get(str(analysis_state.id))
    if cached is not None and cached is not analysis_state:
        raise RuntimeError(
            "The mid-batch park owner changed; the stale graph copy was not "
            "published."
        )
    if (
        getattr(analysis_state, "status", None) in {
            TaskStatus.PAUSED, TaskStatus.STOPPED,
            TaskStatus.COMPLETED, TaskStatus.FAILED,
        }
        or bool(
            getattr(
                getattr(analysis_state, "round_loop", None),
                "user_summary_requested", False,
            )
        )
    ):
        raise RuntimeError(
            "The mid-batch park cannot be published while paused/stopped"
        )
    data = dict(result.get("mid_batch_park") or {})
    from backend.services.lineage_visibility import current_lineage_id

    if str(data.get("lineage_id") or "main") != current_lineage_id(analysis_state):
        raise RuntimeError(
            "The verified park belongs to a replaced lineage; no question was "
            "published."
        )
    current_plan = getattr(analysis_state, "current_plan", None)
    if (
        str(data.get("plan_id") or "")
        and str(data.get("plan_id") or "")
        != str(getattr(current_plan, "id", "") or "")
    ) or (
        data.get("round_number") is not None
        and int(data.get("round_number") or 0)
        != int(analysis_state.current_round or 0)
    ):
        raise RuntimeError(
            "The verified park's plan/round owner changed; no question was "
            "published."
        )
    question = data.get("question")
    if not isinstance(question, EscalationQuestion):
        raise RuntimeError("The verified park has no valid escalation question")
    loop = analysis_state.round_loop
    existing = next(
        (
            park for park in (loop.mid_batch_parks or [])
            if str(park.id) == str(data.get("park_id") or "")
        ),
        None,
    )
    if existing is not None:
        return {"status": "mid_batch_park", "park": existing}

    transaction = StateTransaction(analysis_state)
    dispatch_id = str(
        data.get("dispatch_id")
        or result.get("dispatch_id")
        or ctx.get("dispatch_id")
        or ""
    )
    partial_receipts = list(result.get("code_history") or [])
    known_receipts = {str(item.id) for item in analysis_state.code_history}
    for receipt in partial_receipts:
        if str(getattr(receipt, "id", "") or "") not in known_receipts:
            analysis_state.code_history.append(receipt)
            known_receipts.add(str(getattr(receipt, "id", "") or ""))
    partial_steps = list(result.get("analysis_log") or [])
    known_steps = {str(item.id) for item in analysis_state.analysis_log}
    for step in partial_steps:
        if str(getattr(step, "id", "") or "") not in known_steps:
            analysis_state.analysis_log.append(step)
            known_steps.add(str(getattr(step, "id", "") or ""))

    captured = data.get("mandate_snapshot")
    mandate = (
        ResearchMandate.model_validate(captured)
        if isinstance(captured, dict) and captured
        else getattr(analysis_state, "research_mandate", None)
    )
    citations = classify_escalation(
        mandate,
        question,
        proposed_category=str(
            data.get("proposed_category") or "judgement"
        ),
    )
    category = (
        "authority" if citations["category"] == "authority" else "judgement"
    )
    row = EscalationRequest(
        id=uuid.uuid4().hex,
        context="mid_batch",
        gate=None,
        gate_instance_id=None,
        dispatch_id=dispatch_id,
        review_id=None,
        round_number=int(data.get("round_number", analysis_state.current_round) or 0),
        stage=str(data.get("stage") or ""),
        question=question,
        hard_trigger=None,
        category=category,
        unknown_authority_ids=citations["unknown_authority_ids"],
        cited_red_lines=list(citations["cited_red_lines"]),
        cited_objective_id=citations["cited_objective_id"],
        mode=str(getattr(mandate, "autonomy", "manual") or "manual"),
        mandate_version=int(getattr(mandate, "version", 1) or 1),
        mandate_snapshot=(
            mandate.model_copy(deep=True) if mandate is not None else None
        ),
        status="open",
        question_revision=1,
        result_summary={
            "subcontext": "mid_batch",
            "park_id": str(data.get("park_id") or ""),
            "park_key": str(data.get("park_key") or ""),
            "question_digest": str(data.get("question_digest") or ""),
            "checkpoint_name": str(data.get("checkpoint_name") or ""),
            "dispatch_id": dispatch_id,
            "plan_id": str(data.get("plan_id") or ""),
            "plan_version": str(data.get("plan_version") or ""),
            "round_number": int(data.get("round_number") or 0),
            "lineage_id": str(data.get("lineage_id") or "main"),
            "stage": str(data.get("stage") or ""),
            "tool_call_id": str(data.get("tool_call_id") or ""),
            "executed_tool_ids": list(data.get("executed_tool_ids") or []),
            "runtime_identity": dict(data.get("runtime_identity") or {}),
            "partial_step_count": int(result.get("steps_executed") or 0),
            "partial_disclosure": (
                "The executor is parked after completed tool effects. No "
                "sibling tool call was executed and no model turn runs until "
                "the exact PI answer is applied to the paired checkpoint."
            ),
        },
    )
    recommendation = (
        question.recommended
        if isinstance(question.recommended, int)
        and not isinstance(question.recommended, bool)
        and 0 <= question.recommended < len(question.options)
        else None
    )
    if recommendation is not None:
        try:
            timer_action = normalize_mid_batch_action(
                question.options[recommendation].action
            )
        except ValueError:
            timer_action = {}
        if timer_action.get("action") != MID_BATCH_CONTINUE:
            recommendation = None
    timeout_value = getattr(mandate, "soft_escalation_timeout_seconds", None)
    timeout = int(timeout_value) if timeout_value is not None else -1
    if (
        category == "judgement"
        and recommendation is not None
        and not human_only_reason(analysis_state, row)
        and str(getattr(mandate, "autonomy", "") or "") == "tiered"
        and timeout >= 0
    ):
        row.soft_timeout_seconds = timeout
        row.deadline_at = _utcnow() + timedelta(seconds=timeout)
    park = MidBatchPark(
        id=str(data.get("park_id") or ("mbpark_" + uuid.uuid4().hex[:24])),
        park_key=str(data.get("park_key") or ""),
        dispatch_id=dispatch_id,
        round_number=int(data.get("round_number", analysis_state.current_round) or 0),
        stage=str(data.get("stage") or ""),
        lineage_id=str(data.get("lineage_id") or "main"),
        question=question,
        question_revision=1,
        question_digest=str(
            data.get("question_digest")
            or hashlib.sha256(
                question.model_dump_json().encode("utf-8")
            ).hexdigest()
        ),
        escalation_id=row.id,
        checkpoint_name=str(data.get("checkpoint_name") or ""),
        plan_id=str(data.get("plan_id") or ""),
        plan_version=str(data.get("plan_version") or ""),
        runtime_identity=dict(data.get("runtime_identity") or {}),
        step_count=int(data.get("runtime_identity", {}).get("step_count") or 0),
        tool_call_id=str(data.get("tool_call_id") or ""),
        executed_tool_ids=list(data.get("executed_tool_ids") or []),
        status="pending",
        result_summary={
            "park_key": str(data.get("park_key") or ""),
            "partial_step_count": int(result.get("steps_executed") or 0),
        },
    )
    loop.mid_batch_parks = [*(loop.mid_batch_parks or []), park]
    loop.pending_mid_batch_park_id = park.id
    # The park is the row's exact owner.  Create it before enqueue so the
    # question opens (and starts its captured clock) only with a live park.
    enqueue_escalation(analysis_state, row)
    from backend.services.run_budget import park as park_clock

    park_clock(analysis_state, "mid_batch", park.id)
    if dispatch_id:
        update_dispatch(analysis_state, dispatch_id, state="parked")
        # The park is the request's receipt. Acknowledge it in the same save so
        # recovery resumes this attempt instead of asking whether it was sent.
        attempt_id = str(
            result.get("execution_attempt_id")
            or ctx.get("execution_attempt_id")
            or attempt_for_dispatch(analysis_state, dispatch_id)
            or ""
        ).strip()
        acknowledge_execution_request(
            analysis_state, attempt_id, next_action="mid_batch_resume"
        )
    analysis_state.status = TaskStatus.WAITING_INPUT
    try:
        with row.publishing():
            republish_mid_batch_readiness(analysis_state)
            if not await persist_review_state(self, analysis_state):
                raise RuntimeError("The mid-batch park could not be saved")
    except BaseException as exc:
        transaction.rollback(exc)
        raise
    current_owner = sessions.get(str(analysis_state.id))
    if current_owner is not None and current_owner is not analysis_state:
        raise RuntimeError(
            "The mid-batch park owner was replaced during publication; no "
            "ready question was exposed."
        )
    if (
        bool(analysis_state.round_loop.user_summary_requested)
        or analysis_state.status in {
            TaskStatus.STOPPED, TaskStatus.COMPLETED, TaskStatus.FAILED,
        }
    ):
        # Stop won the publication race. Withdraw the durable question before
        # any ready projection is exposed.
        row.status = "withdrawn"
        park.status = "cancelled"
        analysis_state.round_loop.pending_mid_batch_park_id = None
        if not await persist_review_state(self, analysis_state):
            raise RuntimeError(
                "The stopped mid-batch question could not be withdrawn durably"
            )
        return {"status": "mid_batch_park_cancelled", "park": park}
    send_sync = getattr(self, "_send_state_sync", None)
    if row.status == "open" and callable(send_sync):
        await send_sync(analysis_state, "mid_batch_park", persist=False)
    return {"status": "mid_batch_park", "park": park}


async def _persist_mid_batch_mutation(
    self: Any,
    state: Any,
    change,
    *,
    park_id: Optional[str] = None,
    expected_question_revision: Optional[int] = None,
    require_open: bool = True,
    require_promotable: bool = False,
    require_expired: bool = False,
    apply_timer_answer: bool = False,
) -> bool:
    """Apply one mid-batch UI/timer mutation atomically with its durable save.

    The receipt lock is the same lock every answer route and the Pause route
    hold.  Inside it the current owner, park and row are re-located and the
    exact question revision and answer identity are re-checked before a
    transaction is even created.  A stale timer therefore returns ``False``
    without mutating, saving or rolling anything back; only the winner writes.

    ``require_open=False`` is used only by promotion, where the row is still
    queued; ``require_promotable`` additionally proves that this owner is the
    one that may promote it.
    """
    from .text_plan_batch import persist_review_state

    from backend.state import get_receipt_lock, sessions

    session_id = str(state.id)
    async with get_receipt_lock(session_id):
        current = sessions.get(session_id)
        if current is not None and current is not state:
            raise RuntimeError("The mid-batch owner changed before mutation")
        if pause_in_progress(self, state):
            # Pause owns the park and its frozen clock.  Leave the lock without
            # touching the state; the caller waits for the durable Resume.
            return False
        if (
            bool(getattr(getattr(state, "round_loop", None), "user_summary_requested", False))
            or getattr(state, "status", None) in {
                TaskStatus.STOPPED, TaskStatus.COMPLETED, TaskStatus.FAILED,
            }
        ):
            return False
        park = pending_mid_batch_park(state)
        if park is None or park.status != "pending":
            return False
        if park_id is not None and str(park.id) != str(park_id):
            return False
        row = _exact_parked_row(state, park)
        if row is None:
            return False
        if require_promotable:
            from backend.services.escalations import (
                next_promotable_escalation,
            )

            if (
                row.status != "queued"
                or open_escalation(state) is not None
                or next_promotable_escalation(state) is not row
            ):
                # Another owner already promoted or is now the queue head.
                return False
        elif require_open and row.status != "open":
            return False
        try:
            row_revision = int(row.question_revision or 0)
            park_revision = int(park.question_revision or 0)
        except (TypeError, ValueError):
            return False
        if row_revision != park_revision:
            return False
        if (
            expected_question_revision is not None
            and row_revision != int(expected_question_revision)
        ):
            return False
        if require_expired:
            remaining = timer_remaining_seconds(row)
            if remaining is None or remaining > 0:
                return False
        if apply_timer_answer and (
            human_only_reason(state, row) or ((row.result_summary or {}).get("unattended_policy")
                                               and due_choice(state, row) is None)
        ):
            return False
        if park.answer_digest or row.answer_digest:
            # A user answer (or an earlier timer) already owns this question.
            return False
        transaction = StateTransaction(state)
        try:
            change()
            if not await persist_review_state(self, state):
                raise RuntimeError("The mid-batch state could not be saved")
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        return True


async def _save_owner_state(state: Any, error_message: str) -> None:
    from backend.services.session_store import (
        async_save_session, update_session_cache,
    )
    from backend.services.state_transaction import durable_state_commit_confirmed

    try:
        await state.increment_version()
        await update_session_cache(str(state.id), state)
        saved = await async_save_session(str(state.id), state, force=True)
        if saved is not True:
            raise RuntimeError("session save refused")
    except BaseException as exc:
        await update_session_cache(str(state.id), state)
        if not isinstance(exc, Exception) or durable_state_commit_confirmed(exc):
            # A write that only lost its caller keeps its own class and its
            # commit marker: the durable copy and the cache already agree, so
            # this is not a save failure and must not become a RuntimeError.
            raise
        raise RuntimeError(error_message) from exc


def _exact_parked_row(state: Any, park: MidBatchPark):
    return next(
        (
            item for item in (getattr(state, "escalations", None) or [])
            if str(item.id) == str(park.escalation_id or "")
        ),
        None,
    )


async def persist_mid_batch_applied(
    workflow: Any,
    state: Any,
    *,
    park_id: str,
    answer_digest: str,
    answer_checkpoint_name: str,
) -> None:
    """Persist the exact answer-applied cursor on the current owner."""
    from backend.models.schemas import TaskStatus
    from backend.services.state_transaction import StateTransaction

    from backend.state import get_session_lock, sessions

    current = state
    async with get_session_lock(str(state.id)):
        cached = sessions.get(str(state.id))
        if cached is not None and cached is not state:
            raise RuntimeError(
                "The mid-batch park owner was replaced; the stale executor "
                "state was not saved."
            )
        current = cached or state
        park = pending_mid_batch_park(current)
        if park is None or str(park.id) != str(park_id):
            raise RuntimeError("The exact mid-batch park is no longer current")
        if str(park.answer_digest or "") != str(answer_digest):
            raise RuntimeError("The mid-batch answer identity changed")
        if (
            getattr(current, "status", None) in {
                TaskStatus.PAUSED, TaskStatus.STOPPED,
                TaskStatus.COMPLETED, TaskStatus.FAILED,
            }
            or bool(
                getattr(
                    getattr(current, "round_loop", None),
                    "user_summary_requested", False,
                )
            )
        ):
            raise RuntimeError(
                "The mid-batch answer cannot be applied while paused/stopped"
            )
        if park.resolution_phase in {"applied", "consumed"}:
            if str(park.checkpoint_answer_digest or "") == str(answer_digest):
                return
            raise RuntimeError("A different mid-batch answer was already applied")
        transaction = StateTransaction(current)
        try:
            park.answer_checkpoint_name = str(answer_checkpoint_name)
            park.checkpoint_answer_digest = str(answer_digest)
            park.resolution_phase = "applied"
            await _save_owner_state(
                current,
                "The mid-batch answer-applied cursor could not be saved; no "
                "next executor turn was started.",
            )
        except BaseException as exc:
            transaction.rollback(exc)
            raise


async def persist_mid_batch_consumed(
    workflow: Any,
    state: Any,
    *,
    park_id: str,
    answer_digest: str,
) -> None:
    """Consume the exact escalation row and hand the same dispatch back."""
    from backend.models.schemas import TaskStatus
    from backend.services.state_transaction import StateTransaction

    from backend.state import get_session_lock, sessions

    current = state
    async with get_session_lock(str(state.id)):
        cached = sessions.get(str(state.id))
        if cached is not None and cached is not state:
            raise RuntimeError(
                "The mid-batch park owner was replaced; the stale executor "
                "state was not saved."
            )
        current = cached or state
        park = pending_mid_batch_park(current)
        if park is None or str(park.id) != str(park_id):
            raise RuntimeError("The exact mid-batch park is no longer current")
        if str(park.answer_digest or "") != str(answer_digest):
            raise RuntimeError("The mid-batch answer identity changed")
        if park.resolution_phase == "consumed":
            return
        if park.resolution_phase != "applied":
            raise RuntimeError(
                "The mid-batch answer-applied cursor is not durable"
            )
        if (
            getattr(current, "status", None) in {
                TaskStatus.PAUSED, TaskStatus.STOPPED,
                TaskStatus.COMPLETED, TaskStatus.FAILED,
            }
            or bool(
                getattr(
                    getattr(current, "round_loop", None),
                    "user_summary_requested", False,
                )
            )
        ):
            raise RuntimeError(
                "The mid-batch handoff cannot be consumed while paused/stopped"
            )
        row = _exact_parked_row(current, park)
        if row is None:
            raise RuntimeError("The mid-batch escalation row is missing")
        transaction = StateTransaction(current)
        try:
            park.status = "consumed"
            park.resolution_phase = "consumed"
            park.consumed_at = _utcnow()
            current.round_loop.pending_mid_batch_park_id = None
            if str(park.dispatch_id or ""):
                update_dispatch(current, str(park.dispatch_id), state="executing")
            record_resolution(
                row, "consumed",
                {**(row.result_summary or {}), "applied": True},
            )
            settle_host_answer(current, row)
            from backend.services.run_budget import resume as resume_budget_clock

            resume_budget_clock(current, "mid_batch", str(park.id))
            await _save_owner_state(
                current,
                "The mid-batch consumed handoff could not be saved; no next "
                "executor turn was started.",
            )
        except BaseException as exc:
            transaction.rollback(exc)
            raise


async def mid_batch_park_node(self: Any, state: Dict[str, Any]) -> Dict[str, Any]:
    analysis_state = state["analysis_state"]
    park = pending_mid_batch_park(analysis_state)
    if park is None:
        return {
            **state,
            "analysis_state": analysis_state,
            "_resume_loop_target": "bioinformatics_analysis",
            "should_continue": True,
        }
    row = next(
        (
            item for item in analysis_state.escalations
            if str(item.id) == str(park.escalation_id or "")
        ),
        None,
    )
    from backend.services.run_budget import park as budget_park
    from backend.services.run_budget import resume as budget_resume

    from backend.state import sessions

    cached_owner = sessions.get(str(analysis_state.id))
    if cached_owner is not None and cached_owner is not analysis_state:
        raise RuntimeError(
            "The mid-batch park owner changed before publication; the stale "
            "graph copy was not published."
        )
    await reopen_unverified_receipt(self, analysis_state, row, park=park)
    if (
        row is not None
        and row.status == "open"
        and not analysis_state.round_loop.user_summary_requested
        and analysis_state.status not in {
            TaskStatus.STOPPED, TaskStatus.COMPLETED, TaskStatus.FAILED,
        }
        and str((row.result_summary or {}).get("phase") or "") != "ready"
    ):
        # Cold-load acknowledgement: persist the ready projection before
        # exposing an answerable question at the same state version.
        committed = await _persist_mid_batch_mutation(
            self, analysis_state,
            lambda: republish_mid_batch_readiness(analysis_state),
        )
        if committed:
            send_sync = getattr(self, "_send_state_sync", None)
            if callable(send_sync):
                await send_sync(
                    analysis_state, "gate_protocol_ready", persist=False,
                )
    if row is not None:
        budget_park(analysis_state, "escalation", str(row.id))
        budget_park(
            analysis_state, "native_gate",
            f"mid_batch:{park.id}",
        )
    try:
        while (
            row is not None
            and row.status in {"queued", "open"}
            and not analysis_state.round_loop.user_summary_requested
        ):
            from backend.state import sessions

            current_owner = sessions.get(str(analysis_state.id))
            if current_owner is not None and current_owner is not analysis_state:
                raise RuntimeError(
                    "The mid-batch graph owner changed while parked; the stale "
                    "question/timer was not mutated."
                )
            if analysis_state.status in {
                TaskStatus.STOPPED, TaskStatus.COMPLETED, TaskStatus.FAILED,
            }:
                break
            if row.status == "queued":
                from backend.services.escalations import (
                    next_promotable_escalation,
                    promote_next_queued_escalation,
                )

                # A pure pre-check keeps an idle queue from snapshotting the
                # session on every poll.  Only an actual promotion mutates and
                # snapshots.
                promotable = next_promotable_escalation(analysis_state)
                if promotable is None:
                    event = getattr(self, "_batch_review_event", None)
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
                if promotable is not row:
                    # The shared queue promoted a question owned by another gate
                    # node or park; publish it durably before waiting on it.
                    from .text_plan_batch import promote_next_queued_question

                    await promote_next_queued_question(self, analysis_state)
                    continue
                observed_revision = int(row.question_revision or 0)

                def _publish_promoted():
                    promoted = promote_next_queued_escalation(analysis_state)
                    if promoted is not row:
                        raise RuntimeError(
                            "The mid-batch promotion owner changed"
                        )
                    republish_mid_batch_readiness(analysis_state)
                    analysis_state.status = TaskStatus.WAITING_INPUT

                with row.publishing():
                    committed = await _persist_mid_batch_mutation(
                        self, analysis_state, _publish_promoted,
                        park_id=park.id,
                        expected_question_revision=observed_revision,
                        require_open=False,
                        require_promotable=True,
                    )
                if not committed:
                    # Another owner promoted first; re-read the queue/row.
                    continue
                send_sync = getattr(self, "_send_state_sync", None)
                if callable(send_sync):
                    await send_sync(
                        analysis_state, "gate_protocol_ready",
                        persist=False,
                    )
                continue
            if pause_in_progress(self, analysis_state):
                await wait_until_resumed(self, analysis_state)
                if row.paused_remaining_seconds is not None:
                    rearm_paused_timer(row, analysis_state)
                continue
            remaining = timer_remaining_seconds(row)
            if remaining is not None and remaining <= 0:
                observed_revision = int(row.question_revision or 0)

                if (
                    str(getattr(row, "category", "") or "") != "judgement"
                    or human_only_reason(analysis_state, row)
                    or (getattr(row.mandate_snapshot, "unattended_hard_wait_seconds", None) is not None
                        and due_choice(analysis_state, row) is None)
                ):
                    def _disable_timer():
                        # Human-only rows too: the timer is dismissed, the
                        # exact question stays open for the PI.
                        row.deadline_at = None
                        row.paused_remaining_seconds = None
                        row.question.recommended = None
                        row.question_revision = int(
                            row.question_revision or 1
                        ) + 1
                        park.question_revision = int(
                            park.question_revision or 1
                        ) + 1

                    committed = await _persist_mid_batch_mutation(
                        self, analysis_state, _disable_timer,
                        park_id=park.id,
                        expected_question_revision=observed_revision, require_expired=True,
                    )
                    if not committed:
                        continue
                    send_sync = getattr(self, "_send_state_sync", None)
                    if callable(send_sync):
                        await send_sync(
                            analysis_state, "mid_batch_timer_disabled",
                            persist=False,
                        )
                    continue
                index = row.question.recommended
                if (
                    not isinstance(index, int)
                    or isinstance(index, bool)
                    or not 0 <= index < len(row.question.options)
                ):
                    def _disable_invalid_timer():
                        row.deadline_at = None
                        row.paused_remaining_seconds = None

                    committed = await _persist_mid_batch_mutation(
                        self, analysis_state, _disable_invalid_timer,
                        park_id=park.id,
                        expected_question_revision=observed_revision, require_expired=True,
                    )
                    if not committed:
                        continue
                    send_sync = getattr(self, "_send_state_sync", None)
                    if callable(send_sync):
                        await send_sync(
                            analysis_state, "mid_batch_timer_disabled",
                            persist=False,
                        )
                    continue
                timer_action = dict(row.question.options[index].action)
                try:
                    bounded_timer_action = normalize_mid_batch_action(
                        timer_action
                    )
                except ValueError:
                    bounded_timer_action = {}
                if bounded_timer_action.get("action") != MID_BATCH_CONTINUE:
                    # Authority/stop/revision actions are never taken by a
                    # timer. Disable it explicitly and require the user.
                    def _disable_authority_timer():
                        row.deadline_at = None
                        row.paused_remaining_seconds = None
                        row.question.recommended = None
                        row.question_revision = int(
                            row.question_revision or 1
                        ) + 1
                        park.question_revision = int(
                            park.question_revision or 1
                        ) + 1

                    committed = await _persist_mid_batch_mutation(
                        self, analysis_state, _disable_authority_timer,
                        park_id=park.id,
                        expected_question_revision=observed_revision, require_expired=True,
                    )
                    if not committed:
                        continue
                    send_sync = getattr(self, "_send_state_sync", None)
                    if callable(send_sync):
                        await send_sync(
                            analysis_state, "mid_batch_timer_disabled",
                            persist=False,
                        )
                    continue
                # Keep the published option action as the durable answer; the
                # bounded canonical projection is used at execution/resume.
                digest = answer_digest({
                    "action": timer_action, "answered_by": "timer",
                })

                def _apply_timer_answer():
                    binding = (row.result_summary or {}).get("unattended_policy") or {}
                    if binding:
                        row.result_summary = {**row.result_summary, "actor": "timer", "policy_code": binding["policy_code"]}
                        park.policy_code = binding["policy_code"]
                    park.status = "answered"
                    park.answered_by = "timer"
                    park.answered_at = _utcnow()
                    park.answer_option_index = index
                    park.answer_action = timer_action
                    park.answer_text = ""
                    park.answer_digest = digest
                    park.resolution_phase = "received"
                    row.status = "timed_out"
                    row.answered_by = "timer"
                    row.answered_at = park.answered_at
                    row.answer = timer_action
                    row.answer_digest = digest
                    row.resolution_phase = "received"
                    row.result_summary = {
                        **(row.result_summary or {}),
                        "status": "answered",
                        "answered_by": "timer",
                        "park_id": park.id,
                        "action": timer_action,
                        "answer_digest": digest,
                        "applied": False,
                    }

                committed = await _persist_mid_batch_mutation(
                    self, analysis_state, _apply_timer_answer, apply_timer_answer=True,
                    park_id=park.id,
                    expected_question_revision=observed_revision, require_expired=True,
                )
                if not committed:
                    # A user answer or another timer won while this timer
                    # waited for the receipt lock.  Do not overwrite it.
                    continue
                send_sync = getattr(self, "_send_state_sync", None)
                if callable(send_sync):
                    await send_sync(
                        analysis_state, "mid_batch_timer_answered",
                        persist=False,
                    )
                break
            event = getattr(self, "_batch_review_event", None)
            if event is None:
                break
            try:
                await asyncio.wait_for(event.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            event.clear()
            answer = getattr(self, "_batch_review_answer", None)
            if isinstance(answer, dict) and str(
                answer.get("escalation_id") or ""
            ) == str(row.id):
                self._batch_review_answer = None
    finally:
        if row is not None:
            budget_resume(analysis_state, "escalation", str(row.id))
            budget_resume(
                analysis_state, "native_gate",
                f"mid_batch:{park.id}",
            )
    if analysis_state.round_loop.user_summary_requested:
        if row is not None and row.status not in {"answered", "timed_out"}:
            row.status = "withdrawn"
        park.status = "cancelled"
        analysis_state.round_loop.pending_mid_batch_park_id = None
        _settle_cancelled_park(analysis_state, park, "cancelled")
        self._set_status(analysis_state, TaskStatus.RUNNING)
        await self._send_state_sync(
            analysis_state, "mid_batch_park_cancelled",
            raise_on_save_error=True,
        )
        return {
            **state,
            "analysis_state": analysis_state,
            "_resume_loop_target": "generate_final_report",
            "should_continue": True,
        }
    if row is None or row.status not in {"answered", "timed_out"}:
        raise RuntimeError(
            "The mid-batch park has no durable answer; no executor work was "
            "resumed."
        )
    try:
        canonical_action = canonical_mid_batch_answer(park)
    except ValueError as exc:
        raise RuntimeError(
            "The mid-batch answer has no bounded host action; no executor "
            "work was resumed."
        ) from exc
    if canonical_action["action"] == MID_BATCH_STOP:
        from backend.services.execution_cycles import record_user_summary_request

        record_user_summary_request(
            analysis_state,
            reason=(
                "User stopped at the mid-batch park: "
                + str(park.answer_text or canonical_action.get("guidance") or "")
            )[:2000],
        )
        record_resolution(
            row, "consumed",
            {**(row.result_summary or {}), "action": canonical_action,
             "applied": True},
        )
        settle_host_answer(analysis_state, row)
        self._set_status(analysis_state, TaskStatus.RUNNING)
        _settle_cancelled_park(analysis_state, park, "stop")
        await self._send_state_sync(
            analysis_state, "mid_batch_park_stopped", raise_on_save_error=True,
        )
        return {
            **state,
            "analysis_state": analysis_state,
            "_resume_loop_target": "generate_final_report",
            "should_continue": True,
        }
    analysis_state.status = TaskStatus.RUNNING
    await self._send_state_sync(
        analysis_state, "mid_batch_park_answered", raise_on_save_error=True,
    )
    if canonical_action["action"] == MID_BATCH_PLAN_REVISION:
        transaction = StateTransaction(analysis_state)
        try:
            park.status = "consumed"
            park.resolution_phase = "consumed"
            park.consumed_at = _utcnow()
            analysis_state.round_loop.pending_mid_batch_park_id = None
            if str(park.dispatch_id or ""):
                update_dispatch(
                    analysis_state, str(park.dispatch_id), state="cancelled",
                    result_status="plan_revision_requested",
                    continuation_note=(
                        "The PI requested a material plan revision while the "
                        "executor was parked; this dispatch was not replayed."
                    ),
                )
            record_resolution(
                row, "consumed",
                {**(row.result_summary or {}), "action": canonical_action,
                 "applied": True},
            )
            settle_host_answer(analysis_state, row)
            from backend.services.run_budget import (
                resume as resume_budget_clock,
            )

            resume_budget_clock(analysis_state, "mid_batch", str(park.id))
            self._set_status(analysis_state, TaskStatus.RUNNING)
            _settle_cancelled_park(analysis_state, park, "plan_revision")
            await self._send_state_sync(
                analysis_state, "mid_batch_plan_revision_requested",
                raise_on_save_error=True,
            )
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        return {
            **state,
            "analysis_state": analysis_state,
            "plan_revision_needed": True,
            "plan_revision_context": {
                "origin": "mid_batch_pi_answer",
                "park_id": park.id,
                "dispatch_id": park.dispatch_id,
                "tool_call_id": park.tool_call_id,
                "requested_change": canonical_action["requested_change"],
            },
            "_resume_loop_target": "planning_dialogue",
            "should_continue": True,
        }
    # The executor resume owner applies the answer to the exact checkpoint and
    # marks consumed. This node only routes the answered park back to it.
    return {
        **state,
        "analysis_state": analysis_state,
        "_resume_loop_target": "bioinformatics_analysis",
        "should_continue": True,
    }
