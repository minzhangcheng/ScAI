"""Dispatch identity, admission, cache identity and boundary helpers."""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, Dict, Optional

from backend.models.schema_parts.round_loop import PendingDispatchIntent
from backend.models.plan_text import is_approved_text_plan
from backend.models.schemas import AnalysisPhase, TaskStatus
from backend.services.execution_cycles import (
    DispatchAdmissionError,
    additional_cycles_remaining,
    active_dispatch_for_plan,
    budget_scope,
    dispatch_records,
    find_dispatch,
    record_dispatch,
    update_dispatch,
)
from backend.services.restart_intent import (
    active_restart_intent,
    consume_restart_intent,
    dispatch_is_quarantined,
    intent_is_suspended,
    restart_authorization,
    restart_intent_of,
    revert_restart_intent_consumption,
)

logger = logging.getLogger(__name__)

_EXECUTION_CACHE_PREFIX = "bioinformatics_execution:"


def _execution_cache_key(
    analysis_state: Any,
    planning_stage: str,
    dispatch_id: Optional[str] = None,
) -> str:
    plan_id = getattr(getattr(analysis_state, "current_plan", None), "id", None)
    if not dispatch_id:
        active = active_dispatch_for_plan(
            analysis_state, plan_id,
            budget_scope=budget_scope(analysis_state, planning_stage),
        ) if plan_id else None
        dispatch_id = str(active.dispatch_id) if active is not None else None
    return _EXECUTION_CACHE_PREFIX + json.dumps([
        str(getattr(analysis_state, "restore_branch_id", None) or "main"),
        int(getattr(analysis_state, "current_round", 0) or 0),
        plan_id,
        planning_stage,
        dispatch_id,
    ])


def _merge_unique_figure_records(current: Any, prior: Any) -> list:
    def key(item: Any) -> str:
        if isinstance(item, dict):
            return str(
                item.get("id")
                or item.get("name")
                or item.get("figure_name")
                or json.dumps(item, sort_keys=True, default=str)
            )
        return str(item)

    merged = []
    seen = set()
    for item in [*(current or []), *(prior or [])]:
        item_key = key(item)
        if item_key in seen:
            continue
        seen.add(item_key)
        merged.append(item)
    return merged


def _blocked_dispatch_disclosure(workflow_state: Any) -> dict:
    state = workflow_state if isinstance(workflow_state, dict) else {}
    reason = str(state.get("dispatch_refusal_reason") or "").strip()
    if state.get("unified_budget_blocked"):
        origin = "budget_exhausted"
        review_status = "unavailable_budget"
        fallback = (
            "Automatic dispatch was refused because all additional execution "
            "cycles in this scope were spent; no execution started and PI review "
            "was not run."
        )
    elif state.get("unified_runtime_blocked"):
        origin = "runtime_unavailable"
        review_status = "unavailable_runtime"
        fallback = (
            "Results-only import cannot resume the dispatch without its runtime; "
            "PI review was not run."
        )
    elif state.get("unified_persistence_blocked"):
        origin = "dispatch_persistence_failed"
        review_status = "unavailable_dispatch_persistence"
        fallback = (
            "Automatic dispatch was refused because its charge could not be "
            "persisted; no execution was started."
        )
    elif state.get("unified_review_blocked"):
        origin = "review_required"
        review_status = "pending_review"
        fallback = "This dispatch already completed and awaits PI review."
    else:
        origin = "user"
        review_status = "unavailable_user_stop"
        fallback = "User requested a stop and summary; PI review was not run."
    return {
        "origin": origin,
        "review_status": review_status,
        "reasoning": reason or fallback,
        "batch_status": "cancelled" if origin == "user" else "blocked",
    }


def _intent_for_plan(
    analysis_state: Any,
    plan: Any,
    planning_stage: str,
    *,
    mandate: Any = None,
    dispatch_id: Optional[str] = None,
) -> PendingDispatchIntent:
    loop = analysis_state.round_loop
    intent = loop.pending_text_revision_dispatch
    scope = budget_scope(analysis_state, planning_stage)
    if str(getattr(plan, "stage", "")) != str(planning_stage):
        raise DispatchAdmissionError("plan stage does not match the dispatch stage")
    if intent is not None and str(intent.plan_id) == str(plan.id) and (
        str(intent.stage) != str(planning_stage)
        or str(intent.budget_scope) != scope
        or str(intent.plan_version) != str(plan.id)
    ):
        raise DispatchAdmissionError("approved dispatch intent identity changed")
    if intent is not None and (
        str(intent.plan_id) == str(plan.id)
        and str(intent.budget_scope) == scope
    ):
        return intent
    from backend.services.lineage_visibility import record_visible_for_state

    records = [
        record for record in dispatch_records(analysis_state, budget_scope=scope)
        if record_visible_for_state(record, analysis_state)
    ]
    kind = "additional" if records else "initial"
    if mandate is None:
        mandate = analysis_state.research_mandate
    mandate = mandate.model_copy(deep=True)
    pending_review = getattr(loop, "pending_execution_review", None)
    review_id = ""
    if (
        pending_review is not None
        and str(pending_review.plan_id) == str(plan.id)
    ):
        review_id = str(pending_review.review_id or "")
    elif getattr(plan, "revision_of", None):
        review_id = f"plan_revision:{plan.id}"
    intent = PendingDispatchIntent(
        dispatch_id=dispatch_id or f"dispatch_{uuid.uuid4().hex}",
        plan_id=str(plan.id),
        plan_version=str(plan.id),
        stage=str(getattr(plan, "stage", "") or planning_stage or "full"),
        budget_scope=scope,
        kind=kind,
        origin=(
            "co_pi"
            if str(getattr(plan, "approved_by", "") or "") == "co_pi"
            else "user"
        ),
        reason=str(
            getattr(plan, "change_explanation", None)
            or getattr(plan, "revision_reason", None)
            or ""
        )[:4000],
        review_id=review_id,
        cohort_declaration_id=str(
            getattr(plan, "cohort_declaration_id", "") or ""
        ),
        mandate_snapshot=mandate,
    )
    loop.pending_text_revision_dispatch = intent
    return intent


def _started_terminal_dispatch_awaiting_review(
    analysis_state: Any,
    plan: Any,
    scope: str,
) -> Any:
    """The latest dispatched attempt whose mandatory review never persisted.

    A terminal dispatch is only recoverable when it actually started.  An
    unstarted refused/failed intent must remain a budget/refusal fact and is
    never turned into a phantom review.
    """
    records = [
        record for record in dispatch_records(
            analysis_state, budget_scope=scope,
        )
        if str(getattr(record, "plan_id", "") or "") == str(
            getattr(plan, "id", "") or ""
        )
    ]
    if not records:
        return None
    record = records[-1]
    if str(getattr(record, "state", "") or "") not in {
        "completed", "failed", "cancelled",
    }:
        return None
    if str(getattr(record, "review_id", "") or ""):
        return None
    dispatch_id = str(getattr(record, "dispatch_id", "") or "")
    if any(
        str(getattr(review, "dispatch_id", "") or "") == dispatch_id
        and str(getattr(review, "origin", "") or "") != "proposal_rewrite"
        for review in (getattr(analysis_state, "batch_reviews", None) or [])
    ):
        return None
    started = bool(
        getattr(record, "started_at", None)
        or getattr(record, "execution_ids", None)
        or getattr(record, "outcome_uncertain", False)
    )
    return record if started else None


async def _wait_for_restart_authority(workflow: Any, analysis_state: Any) -> None:
    """Stop at the commit point while the cold dispatch intent is suspended.

    §6.5.3: a user Pause after the graph was seeded suspends the intent.  The
    node must not dispatch on the strength of the old intent; it waits for the
    durable Resume that lifts the suspension, then re-reads the authorization.
    An intent replaced by another lifecycle generation or branch is *not*
    waited on -- it can never become authority again, so the caller parks.
    """
    while intent_is_suspended(analysis_state) and restart_authorization(
        analysis_state, kind="cold_plan_decision",
    ) == "hold":
        event = getattr(workflow, "_pause_event", None)
        if event is not None and not event.is_set():
            try:
                await asyncio.wait_for(event.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
            continue
        await asyncio.sleep(0.1)


def _dispatch_authorized(
    analysis_state: Any, expected_dispatch_id: Optional[str] = None,
) -> bool:
    """Whether this node may still bind its exact dispatch (§6.5.3).

    A target PAUSED session is authorized only by an active, unsuspended
    ``cold_plan_decision`` intent that names the dispatch we are about to
    create.  A wrong or stale intent, a user pause with no intent, and a
    suspended intent all authorize nothing.
    """
    binding = active_restart_intent(analysis_state)
    status = getattr(analysis_state, "status", None)
    if status == TaskStatus.PAUSED:
        if binding is None or binding.kind != "cold_plan_decision":
            return False
        if expected_dispatch_id and str(
            binding.dispatch_intent_id or ""
        ) != str(expected_dispatch_id):
            return False
        return restart_authorization(
            analysis_state, kind="cold_plan_decision",
        ) == "granted"
    if binding is not None and binding.kind == "cold_plan_decision":
        if expected_dispatch_id and str(
            binding.dispatch_intent_id or ""
        ) != str(expected_dispatch_id):
            return False
        return restart_authorization(
            analysis_state, kind="cold_plan_decision",
        ) == "granted"
    return True


async def _await_dispatch_authority(
    workflow: Any, analysis_state: Any, expected_dispatch_id: Optional[str],
) -> bool:
    """Wait *outside* every lock for a durable Resume, or report a replacement.

    Only a suspension can be lifted by Resume.  A user hold (no intent) or an
    intent replaced by another lifecycle/branch can never become authority, so
    the caller refuses instead of spinning.
    """
    while not _dispatch_authorized(analysis_state, expected_dispatch_id):
        if not intent_is_suspended(analysis_state):
            return False
        await _wait_for_restart_authority(workflow, analysis_state)
        if (
            not _dispatch_authorized(analysis_state, expected_dispatch_id)
            and not intent_is_suspended(analysis_state)
        ):
            return False
    return True


def _blocked_dispatch_result(
    state: Dict[str, Any], analysis_state: Any, planning_stage: str,
    reason: str, **extra: Any,
) -> Dict[str, Any]:
    state["unified_dispatch_blocked"] = True
    state["dispatch_refusal_reason"] = reason
    return {
        "state": state,
        "analysis_state": analysis_state,
        "planning_stage": planning_stage,
        "instruction": "",
        "max_steps": 0,
        **extra,
    }


def _budget_row_matches_intent(row: Any, dispatch_id: Optional[str]) -> bool:
    if row is None:
        return False
    summary = dict(getattr(row, "result_summary", None) or {})
    recorded = str(summary.get("intent_dispatch_id") or "")
    return bool(dispatch_id) and recorded == str(dispatch_id)


async def _bind_bioinformatics_dispatch_boundary(
    self: Any,
    state: Dict[str, Any],
    analysis_state: Any,
    planning_stage: str,
    persist_boundary_state,
) -> Optional[Dict[str, Any]]:
    """Bind/reuse one durable dispatch before any executor work."""
    state["auto_revision_dispatch"] = False
    loop = analysis_state.round_loop

    # A PAUSED session without a cold dispatch intent is a user hold, and a
    # PAUSED session whose only intent names another consumer is not this
    # node's authority.  Neither may start execution (§3.5/§6.5.3).
    if getattr(analysis_state, "status", None) == TaskStatus.PAUSED:
        binding = active_restart_intent(analysis_state)
        raw_intent = restart_intent_of(analysis_state)
        if binding is None and not (
            raw_intent is not None
            and raw_intent.kind == "cold_plan_decision"
            and raw_intent.suspended
        ):
            return _blocked_dispatch_result(
                state, analysis_state, planning_stage,
                "The session is paused and no cold dispatch intent authorizes "
                "execution; no execution was started.",
            )
        if (
            binding is not None
            and binding.kind != "cold_plan_decision"
        ):
            return _blocked_dispatch_result(
                state, analysis_state, planning_stage,
                "The paused session is owned by a different cold consumer; no "
                "execution was started.",
            )

    # T3 §6.5.3: this is the commit point of a cold plan decision.  The intent
    # written by the cold route is the only authority to start execution; a
    # Pause that landed after the graph was seeded suspends it and this node
    # parks until a durable Resume, instead of dispatching on stale authority.
    if restart_authorization(
        analysis_state, kind="cold_plan_decision",
    ) == "hold":
        await _wait_for_restart_authority(self, analysis_state)
        if restart_authorization(
            analysis_state, kind="cold_plan_decision",
        ) == "hold":
            state["cold_restart_intent_blocked"] = True
            state["unified_dispatch_blocked"] = True
            state["dispatch_refusal_reason"] = (
                "The cold restart authorization was suspended before dispatch; "
                "no execution was started."
            )
            return {
                "state": state,
                "analysis_state": analysis_state,
                "planning_stage": planning_stage,
                "instruction": "",
                "max_steps": 0,
            }

    if loop.user_summary_requested:
        state["unified_dispatch_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "User requested a stop and summary; no automatic dispatch started."
        )
        state["pending_batch_review_continuation"] = True
        return {
            "state": state,
            "analysis_state": analysis_state,
            "planning_stage": planning_stage,
            "instruction": "",
            "max_steps": 0,
        }

    plan = getattr(analysis_state, "current_plan", None)
    if not is_approved_text_plan(plan):
        state["unified_dispatch_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "No approved text plan is available for execution."
        )
        return {
            "state": state,
            "analysis_state": analysis_state,
            "planning_stage": planning_stage,
            "instruction": "",
            "max_steps": 0,
        }

    if str(plan.stage) != str(planning_stage):
        raise DispatchAdmissionError("plan stage does not match the dispatch stage")
    scope = budget_scope(analysis_state, planning_stage)
    existing = active_dispatch_for_plan(
        analysis_state, plan.id, budget_scope=scope,
    )
    if existing is not None:
        if str(existing.stage) != str(plan.stage) or str(existing.plan_version) != str(plan.id):
            raise DispatchAdmissionError("existing dispatch identity does not match its plan")
        if existing.runtime_resume_available is False:
            started = bool(
                getattr(existing, "started_at", None)
                or getattr(existing, "execution_ids", None)
                or getattr(existing, "outcome_uncertain", False)
            )
            if started:
                # The attempt may have run but cannot be replayed.  Recover
                # its retained receipts/unknown outcome for mandatory review;
                # never auto-manufacture a continuation.
                state["bound_dispatch_id"] = str(existing.dispatch_id)
                state["bound_dispatch_state"] = str(existing.state or "")
                loop.pending_text_revision_dispatch = None
                consume_restart_intent(
                    analysis_state, consumed_by=str(existing.dispatch_id),
                    kinds={"cold_plan_decision"},
                )
                return {
                    "state": state,
                    "analysis_state": analysis_state,
                    "planning_stage": planning_stage,
                    "instruction": "",
                    "max_steps": 0,
                    "dispatch_id": str(existing.dispatch_id),
                    "resume_batch_review": True,
                }
            state["unified_dispatch_blocked"] = True
            state["unified_runtime_blocked"] = True
            state["dispatch_refusal_reason"] = (
                "The approved dispatch has no resumable runtime; it cannot be "
                "replayed on this import. Its stored results must be reviewed."
            )
            return {
                "state": state,
                "analysis_state": analysis_state,
                "planning_stage": planning_stage,
                "instruction": "",
                "max_steps": 0,
            }
        state["bound_dispatch_id"] = str(existing.dispatch_id)
        state["bound_dispatch_state"] = str(existing.state or "")
        loop.pending_text_revision_dispatch = None
        # §6.5.2: binding the dispatch the cold decision named *is* the handoff,
        # so the intent is consumed in this same save.
        consume_restart_intent(
            analysis_state, consumed_by=str(existing.dispatch_id),
            kinds={"cold_plan_decision"},
        )
        return None

    pending_review = loop.pending_execution_review
    if (
        pending_review is not None
        and str(pending_review.plan_id) == str(plan.id)
    ):
        state["unified_dispatch_blocked"] = True
        state["unified_review_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "This approved plan already has a completed batch awaiting PI review."
        )
        return {
            "state": state,
            "analysis_state": analysis_state,
            "planning_stage": planning_stage,
            "instruction": "",
            "max_steps": 0,
        }

    terminal_review = _started_terminal_dispatch_awaiting_review(
        analysis_state, plan, scope,
    )
    if terminal_review is not None:
        dispatch_id = str(terminal_review.dispatch_id or "")
        state["bound_dispatch_id"] = dispatch_id
        state["bound_dispatch_state"] = str(terminal_review.state or "")
        loop.pending_text_revision_dispatch = None
        consume_restart_intent(
            analysis_state, consumed_by=dispatch_id,
            kinds={"cold_plan_decision"},
        )
        if str(terminal_review.result_status or "") == "adata_source_error":
            # The AnnData source failed before a scientific batch started.
            # Do not replay it or fabricate a review, and never manufacture a
            # scientific close; the finalizer raises the existing technical
            # intervention error for this exact refused attempt.
            state["unified_dispatch_blocked"] = True
            state["unified_runtime_blocked"] = True
            state["dispatch_refusal_reason"] = (
                "The recorded dispatch failed while preparing its AnnData "
                "source; no scientific batch was started and no replay is "
                "permitted."
            )
            return {
                "state": state,
                "analysis_state": analysis_state,
                "planning_stage": planning_stage,
                "instruction": "",
                "max_steps": 0,
                "dispatch_id": dispatch_id,
                "resume_batch_review": False,
            }
        # The dispatch became terminal after real work but the pending review
        # save was lost.  Recover the same charged attempt for review; never
        # admit a replacement dispatch.
        return {
            "state": state,
            "analysis_state": analysis_state,
            "planning_stage": planning_stage,
            "instruction": "",
            "max_steps": 0,
            "dispatch_id": dispatch_id,
            "resume_batch_review": True,
        }

    # §6.5.2: the dispatch a cold plan decision binds must be the *exact*
    # dispatch intent the decision named, never a newly minted one.
    binding = active_restart_intent(analysis_state)
    cold_dispatch_id = (
        str(binding.dispatch_intent_id)
        if binding is not None
        and binding.kind == "cold_plan_decision"
        and binding.dispatch_intent_id
        else None
    )
    pending_id = str(
        getattr(loop.pending_text_revision_dispatch, "dispatch_id", "") or ""
    )
    if dispatch_is_quarantined(
        analysis_state, cold_dispatch_id or pending_id,
    ):
        # §6.5.5 case 3: an old approval that could not be proven is never
        # dispatched, on this run or any later one.
        loop.pending_text_revision_dispatch = None
        state["unified_dispatch_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "This dispatch intent was quarantined because its legacy cold "
            "approval could not be proven; it can never be dispatched and the "
            "plan gate must decide again."
        )
        return {
            "state": state,
            "analysis_state": analysis_state,
            "planning_stage": planning_stage,
            "instruction": "",
            "max_steps": 0,
        }
    intent = _intent_for_plan(
        analysis_state, plan, planning_stage, dispatch_id=cold_dispatch_id,
    )
    if cold_dispatch_id and str(intent.dispatch_id) != cold_dispatch_id:
        loop.pending_text_revision_dispatch = None
        state["unified_dispatch_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "The cold restart dispatch intent no longer matches the pending "
            "dispatch; no execution was started."
        )
        return {
            "state": state,
            "analysis_state": analysis_state,
            "planning_stage": planning_stage,
            "instruction": "",
            "max_steps": 0,
        }
    if find_dispatch(analysis_state, intent.dispatch_id) is None:
        from backend.services.execution_cycles import (
            validate_budget_scope_identity,
        )

        try:
            validate_budget_scope_identity(analysis_state, intent)
        except DispatchAdmissionError as exc:
            loop.pending_text_revision_dispatch = None
            state["unified_dispatch_blocked"] = True
            state["dispatch_refusal_reason"] = str(exc)
            return {
                "state": state,
                "analysis_state": analysis_state,
                "planning_stage": planning_stage,
                "instruction": "",
                "max_steps": 0,
            }
    if intent.runtime_resume_available is False:
        state["unified_dispatch_blocked"] = True
        state["unified_runtime_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "Results-only import cannot start this never-run approved dispatch."
        )
        return {
            "state": state,
            "analysis_state": analysis_state,
            "planning_stage": planning_stage,
            "instruction": "",
            "max_steps": 0,
        }
    # The intent is durable before work.  If this save fails, no record or
    # execution may exist.
    if not await persist_boundary_state():
        loop.pending_text_revision_dispatch = None
        state["unified_dispatch_blocked"] = True
        state["unified_persistence_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "The pending dispatch intent could not be persisted; no execution "
            "was started."
        )
        return {
            "state": state,
            "analysis_state": analysis_state,
            "planning_stage": planning_stage,
            "instruction": "",
            "max_steps": 0,
        }

    # A durable admitted retry resolves the same id before any budget decision.
    existing = find_dispatch(analysis_state, intent.dispatch_id)
    if existing is not None:
        terminal = str(existing.state or "") in {
            "completed", "failed", "cancelled",
        }
        if not terminal and existing.runtime_resume_available is False:
            state["unified_dispatch_blocked"] = True
            state["unified_runtime_blocked"] = True
            state["dispatch_refusal_reason"] = (
                "This dispatch cannot be resumed without its runtime."
            )
            return {
                "state": state,
                "analysis_state": analysis_state,
                "planning_stage": planning_stage,
                "instruction": "",
                "max_steps": 0,
            }
        state["bound_dispatch_id"] = str(existing.dispatch_id)
        state["bound_dispatch_state"] = str(existing.state or "")
        loop.pending_text_revision_dispatch = None
        # §6.5.2: binding the dispatch the cold decision named *is* the handoff,
        # so the intent is consumed in this same save.
        consume_restart_intent(
            analysis_state, consumed_by=str(existing.dispatch_id),
            kinds={"cold_plan_decision"},
        )
        return None

    if intent.kind == "additional" and additional_cycles_remaining(
        analysis_state,
        budget_scope=intent.budget_scope,
        mandate=intent.mandate_snapshot,
    ) <= 0:
        state["unified_dispatch_blocked"] = True
        state["unified_budget_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "No additional execution cycle remains in this scope. The requested "
            "change must be withdrawn, accepted with limitations, or explicitly "
            "granted a durable budget extension."
        )
        return {
            "state": state,
            "analysis_state": analysis_state,
            "planning_stage": planning_stage,
            "instruction": "",
            "max_steps": 0,
        }

    from backend.services.run_budget import (
        check_run_budget, direction_identity_admitted, heartbeat,
        start_active_clock,
    )

    lineage = str(getattr(analysis_state, "restore_branch_id", None) or "main")
    run_budget_issues = check_run_budget(
        analysis_state,
        mandate=intent.mandate_snapshot,
        admission_identity=(lineage, int(analysis_state.current_round or 0)),
        new_direction=False,
    )
    budget_config = getattr(intent.mandate_snapshot, "budget", None)
    # Direction admission is recorded by the round initializer only for an
    # innovation round, and applies only to an innovation plan. Exploration
    # (round 1 stage 1) and same-round stage 2 dispatches are not direction
    # rounds and must not be refused by max_direction_rounds.
    direction_round_dispatch = (
        getattr(analysis_state, "analysis_phase", None)
        == AnalysisPhase.INNOVATION
        and str(getattr(plan, "phase", "") or "")
        == AnalysisPhase.INNOVATION.value
        and str(getattr(intent, "plan_id", "") or "")
        == str(getattr(plan, "id", "") or "")
    )
    if (
        direction_round_dispatch
        and budget_config is not None
        and getattr(budget_config, "max_direction_rounds", None) is not None
        and not direction_identity_admitted(
            analysis_state, lineage, int(analysis_state.current_round or 0),
        )
    ):
        run_budget_issues.append({
            "limit_kind": "direction_rounds",
            "code": "direction_round_not_admitted",
            "used": None,
            "limit": int(budget_config.max_direction_rounds),
            "base_limit": int(budget_config.max_direction_rounds),
            "policy_digest": "",
        })
    if run_budget_issues:
        from backend.services.escalations import enqueue_escalation
        from backend.services.run_budget_gate import (
            build_run_budget_row, run_budget_row,
        )
        from backend.state import get_receipt_lock

        session_id = str(
            getattr(analysis_state, "id", "")
            or getattr(self, "session_id", "")
            or ""
        )
        existing_budget = run_budget_row(analysis_state)
        if existing_budget is not None and not _budget_row_matches_intent(
            existing_budget, intent.dispatch_id,
        ):
            return _blocked_dispatch_result(
                state, analysis_state, planning_stage,
                "A restored run-budget question names a different dispatch "
                "intent; this dispatch cannot be admitted.",
                unified_budget_blocked=True,
            )
        while True:
            if not await _await_dispatch_authority(
                self, analysis_state, intent.dispatch_id,
            ):
                return _blocked_dispatch_result(
                    state, analysis_state, planning_stage,
                    "The cold restart authorization was replaced before the "
                    "run-budget question could be committed; no dispatch was "
                    "started.",
                    cold_restart_intent_blocked=True,
                )
            # §6.5.3: the first commit is serialized with Pause by the real
            # receipt lock.  Pause cannot land between this re-read and the
            # forced save; the user wait just above happens outside the lock.
            async with get_receipt_lock(session_id):
                if not _dispatch_authorized(
                    analysis_state, intent.dispatch_id,
                ):
                    hold = True
                else:
                    hold = False
                    budget_row = run_budget_row(analysis_state)
                    if budget_row is not None and not _budget_row_matches_intent(
                        budget_row, intent.dispatch_id,
                    ):
                        return _blocked_dispatch_result(
                            state, analysis_state, planning_stage,
                            "The restored run-budget question belongs to a "
                            "different dispatch intent; no dispatch was started.",
                            unified_budget_blocked=True,
                        )
                    if budget_row is None:
                        budget_row = build_run_budget_row(
                            analysis_state,
                            issues=run_budget_issues,
                            admission_identity=(
                                lineage, int(analysis_state.current_round or 0),
                            ),
                            resume_target="bioinformatics_analysis",
                            plan_id=str(getattr(plan, "id", "") or ""),
                            intent_dispatch_id=str(intent.dispatch_id or ""),
                            budget_scope=str(intent.budget_scope or ""),
                            stage=str(getattr(plan, "stage", "") or ""),
                        )
                        enqueue_escalation(analysis_state, budget_row)
                    state["unified_dispatch_blocked"] = True
                    state["unified_budget_blocked"] = True
                    state["dispatch_refusal_reason"] = (
                        "The run budget is exhausted before dispatch admission: "
                        + "; ".join(
                            f"{issue.get('limit_kind')} used={issue.get('used', issue.get('used_seconds'))} "
                            f"limit={issue.get('limit', issue.get('limit_seconds'))}"
                            for issue in run_budget_issues
                        )
                    )
                    # §6.5.2: persisting the budget question that names this
                    # exact dispatch intent is a completed handoff, so it is
                    # consumed in the same save.
                    previous_status = analysis_state.status
                    consumed = consume_restart_intent(
                        analysis_state,
                        consumed_by=(
                            f"run_budget:{getattr(budget_row, 'id', '')}"
                            if budget_row is not None
                            else f"run_budget:{intent.dispatch_id}"
                        ),
                        kinds={"cold_plan_decision"},
                    )
                    if not await persist_boundary_state():
                        revert_restart_intent_consumption(consumed)
                        if consumed is not None:
                            analysis_state.status = previous_status
                        if budget_row is not None:
                            analysis_state.escalations = [
                                item for item in analysis_state.escalations
                                if item is not budget_row
                            ]
                        state["unified_persistence_blocked"] = True
                        state["dispatch_refusal_reason"] = (
                            "The run-budget question could not be saved; no "
                            "dispatch or cycle was created."
                        )
                        return _blocked_dispatch_result(
                            state, analysis_state, planning_stage,
                            state["dispatch_refusal_reason"],
                            run_budget_issues=run_budget_issues,
                        )
                    return _blocked_dispatch_result(
                        state, analysis_state, planning_stage,
                        state["dispatch_refusal_reason"],
                        run_budget_issues=run_budget_issues,
                        run_budget_gate=True,
                    )
            if hold:
                continue
        return _blocked_dispatch_result(
            state, analysis_state, planning_stage,
            "The run-budget gate could not be committed.",
            run_budget_issues=run_budget_issues,
        )

    from backend.state import get_receipt_lock

    session_id = str(
        getattr(analysis_state, "id", "")
        or getattr(self, "session_id", "")
        or ""
    )
    while True:
        if not await _await_dispatch_authority(
            self, analysis_state, intent.dispatch_id,
        ):
            return _blocked_dispatch_result(
                state, analysis_state, planning_stage,
                "The cold restart authorization was replaced before dispatch; "
                "no execution was started.",
                cold_restart_intent_blocked=True,
            )
        # §6.5.3: re-read the authorization inside the commit mutex.  The real
        # per-session receipt lock is what Pause takes for its whole landing and
        # final commit, so a Pause either lands before this check (we wait
        # outside the lock and retry) or after this commit is durable.
        async with get_receipt_lock(session_id):
            if not _dispatch_authorized(
                analysis_state, intent.dispatch_id,
            ):
                hold = True
            else:
                hold = False
                start_active_clock(analysis_state)
                heartbeat(analysis_state)
                try:
                    record = record_dispatch(analysis_state, intent=intent)
                except DispatchAdmissionError as exc:
                    loop.pending_text_revision_dispatch = None
                    return _blocked_dispatch_result(
                        state, analysis_state, planning_stage, str(exc),
                    )
                record.run_scope_id = getattr(
                    plan, "bioinformatics_run_scope_id", None,
                )
                record.handoff_run_key = f"handoff_dispatch_{record.dispatch_id}"
                # §6.5.2: creating the DispatchRecord with the intent's own id
                # is the handoff.  Consume in this save; a refused save restores
                # the intent.
                previous_status = analysis_state.status
                consumed = consume_restart_intent(
                    analysis_state, consumed_by=record.dispatch_id,
                    kinds={"cold_plan_decision"},
                )
                if not await persist_boundary_state():
                    revert_restart_intent_consumption(consumed)
                    if consumed is not None:
                        analysis_state.status = previous_status
                    loop.additional_execution_dispatches = [
                        item for item in loop.additional_execution_dispatches
                        if item.dispatch_id != record.dispatch_id
                    ]
                    state["unified_dispatch_blocked"] = True
                    state["unified_persistence_blocked"] = True
                    state["dispatch_refusal_reason"] = (
                        "The dispatch record and its charge could not be "
                        "persisted; no execution was started and no cycle is "
                        "reported spent."
                    )
                    return _blocked_dispatch_result(
                        state, analysis_state, planning_stage,
                        state["dispatch_refusal_reason"],
                    )
                break
        if hold:
            continue

    # The record is durable: consume the intent and stamp exact identities.
    loop.pending_text_revision_dispatch = None
    lineage = str(getattr(analysis_state, "restore_branch_id", None) or "main")
    for task in getattr(analysis_state, "figure_revision_tasks", None) or []:
        if str(getattr(task, "status", "") or "") not in {
            "pending", "in_progress", "blocked",
        }:
            continue
        if getattr(task, "dispatch_id", None):
            continue
        if int(getattr(task, "round_number", 0) or 0) not in {
            0, int(analysis_state.current_round or 0),
        }:
            continue
        if str(getattr(task, "lineage_id", None) or "main") != lineage:
            continue
        task.dispatch_id = record.dispatch_id
    state["bound_dispatch_id"] = record.dispatch_id
    return None
