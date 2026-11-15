"""Dispatch identity, admission, cache identity and boundary helpers."""
from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Dict, Optional

from backend.models.schema_parts.round_loop import PendingDispatchIntent
from backend.models.plan_text import is_approved_text_plan
from backend.models.schemas import AnalysisPhase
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
        dispatch_id=f"dispatch_{uuid.uuid4().hex}",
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
        for review in (getattr(analysis_state, "batch_reviews", None) or [])
    ):
        return None
    started = bool(
        getattr(record, "started_at", None)
        or getattr(record, "execution_ids", None)
        or getattr(record, "outcome_uncertain", False)
    )
    return record if started else None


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

    intent = _intent_for_plan(analysis_state, plan, planning_stage)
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

        if run_budget_row(analysis_state) is None:
            gate_row = build_run_budget_row(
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
            enqueue_escalation(analysis_state, gate_row)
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
        if not await persist_boundary_state():
            if run_budget_row(analysis_state) is not None:
                analysis_state.escalations = [
                    item for item in analysis_state.escalations
                    if (item.result_summary or {}).get("subcontext") != "run_budget"
                ]
            state["unified_persistence_blocked"] = True
            state["dispatch_refusal_reason"] = (
                "The run-budget question could not be saved; no dispatch or "
                "cycle was created."
            )
            return {
                "state": state,
                "analysis_state": analysis_state,
                "planning_stage": planning_stage,
                "instruction": "",
                "max_steps": 0,
                "run_budget_issues": run_budget_issues,
            }
        return {
            "state": state,
            "analysis_state": analysis_state,
            "planning_stage": planning_stage,
            "instruction": "",
            "max_steps": 0,
            "run_budget_issues": run_budget_issues,
            "run_budget_gate": True,
        }

    start_active_clock(analysis_state)
    heartbeat(analysis_state)
    try:
        record = record_dispatch(analysis_state, intent=intent)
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
    record.run_scope_id = getattr(plan, "bioinformatics_run_scope_id", None)
    record.handoff_run_key = f"handoff_dispatch_{record.dispatch_id}"
    if not await persist_boundary_state():
        loop.additional_execution_dispatches = [
            item for item in loop.additional_execution_dispatches
            if item.dispatch_id != record.dispatch_id
        ]
        state["unified_dispatch_blocked"] = True
        state["unified_persistence_blocked"] = True
        state["dispatch_refusal_reason"] = (
            "The dispatch record and its charge could not be persisted; no "
            "execution was started and no cycle is reported spent."
        )
        return {
            "state": state,
            "analysis_state": analysis_state,
            "planning_stage": planning_stage,
            "instruction": "",
            "max_steps": 0,
        }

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
