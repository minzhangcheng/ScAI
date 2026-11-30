"""Durable per-stage execution-cycle accounting for the batch loop.

Counters are derived from ``DispatchRecord`` entries and durable user budget
extensions; there is no independently writable counter.  A dispatch is admitted
before execution and a retry of the same dispatch id returns the existing record.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.models.schema_parts.round_loop import (
    BudgetExtension,
    DispatchRecord,
    PendingDispatchIntent,
    ReviewContinuation,
)

MAX_ADDITIONAL_EXECUTION_CYCLES = 3
KIND_INITIAL = "initial"
KIND_ADDITIONAL = "additional"
ACTIVE_DISPATCH_STATES = {"dispatched", "executing", "parked"}
TERMINAL_DISPATCH_STATES = {"completed", "failed", "cancelled"}


class DispatchAdmissionError(RuntimeError):
    """A dispatch cannot be admitted without violating durable identity/budget."""


def _round_number(analysis_state: Any, round_number: Optional[int] = None) -> int:
    if round_number is not None:
        return int(round_number)
    return int(getattr(analysis_state, "current_round", 0) or 0)


def _stage(analysis_state: Any, planning_stage: Optional[str] = None) -> str:
    stage = planning_stage
    if not stage:
        plan = getattr(analysis_state, "current_plan", None)
        stage = str(getattr(plan, "stage", "") or "") if plan is not None else ""
    stage = str(stage or "full")
    return stage if stage in {"stage1", "stage2", "full"} else "full"


def budget_scope(
    analysis_state: Any,
    planning_stage: Optional[str] = None,
    *,
    round_number: Optional[int] = None,
) -> str:
    return f"r{_round_number(analysis_state, round_number)}:{_stage(analysis_state, planning_stage)}"


def current_budget_scope(analysis_state: Any) -> str:
    return budget_scope(analysis_state, None)


def _loop(analysis_state: Any):
    return analysis_state.round_loop


def dispatch_records(
    analysis_state: Any,
    *,
    round_number: Optional[int] = None,
    budget_scope: Optional[str] = None,
) -> List[DispatchRecord]:
    """Return durable dispatch records in chronological order."""
    records = list(
        getattr(_loop(analysis_state), "additional_execution_dispatches", None) or []
    )
    if round_number is not None:
        target = int(round_number)
        records = [r for r in records if int(r.round_number or 0) == target]
    if budget_scope is not None:
        records = [r for r in records if str(r.budget_scope or "") == str(budget_scope)]
    return records


def additional_cycles_used(
    analysis_state: Any,
    *,
    budget_scope: str,
) -> int:
    """Unified cycle count: ordinary additional dispatches plus charges.

    Admitted automatic supplementary requests share the same budget as batch
    re-executions; a direct user-requested supplement is recorded but exempt
    from the cycle count.
    """
    from backend.services.lineage_visibility import record_visible_for_state

    used = sum(
        1
        for record in dispatch_records(
            analysis_state, budget_scope=budget_scope,
        )
        if str(record.kind or "") == KIND_ADDITIONAL
        and record_visible_for_state(record, analysis_state)
    )
    charges = list(
        getattr(
            getattr(analysis_state, "round_loop", None),
            "supplementary_charges", None,
        ) or []
    )
    used += sum(
        1
        for charge in charges
        if bool(getattr(charge, "counts_toward_budget", False))
        and str(getattr(charge, "budget_scope", "") or "") == str(budget_scope)
        and record_visible_for_state(charge, analysis_state)
    )
    return used


def budget_extension_total(
    analysis_state: Any,
    budget_scope: str,
) -> int:
    from backend.services.lineage_visibility import record_visible_for_state

    return sum(
        int(extension.extra_cycles or 0)
        for extension in (
            getattr(_loop(analysis_state), "budget_extensions", None) or []
        )
        if str(extension.budget_scope or "") == str(budget_scope)
        and record_visible_for_state(extension, analysis_state)
    )


def additional_cycles_limit(
    analysis_state: Any,
    *,
    budget_scope: str,
    mandate: Any = None,
) -> int:
    configured = MAX_ADDITIONAL_EXECUTION_CYCLES
    if mandate is not None:
        budget = getattr(mandate, "budget", None)
        configured = int(
            getattr(budget, "max_additional_cycles", MAX_ADDITIONAL_EXECUTION_CYCLES)
            if budget is not None else MAX_ADDITIONAL_EXECUTION_CYCLES
        )
    return max(0, configured) + budget_extension_total(
        analysis_state, budget_scope,
    )


def additional_cycles_remaining(
    analysis_state: Any,
    *,
    budget_scope: str,
    mandate: Any = None,
) -> int:
    return max(
        0,
        additional_cycles_limit(
            analysis_state, budget_scope=budget_scope, mandate=mandate,
        )
        - additional_cycles_used(analysis_state, budget_scope=budget_scope),
    )


def find_dispatch(
    analysis_state: Any,
    dispatch_id: Optional[str],
) -> Optional[DispatchRecord]:
    target = str(dispatch_id or "").strip()
    if not target:
        return None
    for record in _loop(analysis_state).additional_execution_dispatches:
        if str(record.dispatch_id or "") == target:
            return record
    return None


def active_dispatch_for_plan(
    analysis_state: Any,
    plan_id: Optional[str],
    *,
    budget_scope: Optional[str] = None,
) -> Optional[DispatchRecord]:
    target = str(plan_id or "").strip()
    if not target:
        return None
    from backend.services.lineage_visibility import record_visible_for_state
    candidates = [
        record for record in _loop(analysis_state).additional_execution_dispatches
        if str(record.plan_id or "") == target
        and record_visible_for_state(record, analysis_state)
        and str(record.state or "") not in TERMINAL_DISPATCH_STATES
        and (
            budget_scope is None
            or str(record.budget_scope or "") == str(budget_scope)
        )
    ]
    return candidates[-1] if candidates else None


def _validate_existing_identity(
    existing: DispatchRecord,
    intent: PendingDispatchIntent,
    analysis_state: Any,
) -> None:
    from backend.services.lineage_visibility import record_visible_for_state

    expected = {
        "plan_id": str(intent.plan_id),
        "plan_version": str(intent.plan_version),
        "stage": str(intent.stage),
        "budget_scope": str(intent.budget_scope),
        "kind": str(intent.kind),
    }
    actual = {
        "plan_id": str(existing.plan_id or ""),
        "plan_version": str(existing.plan_version or ""),
        "stage": str(existing.stage or ""),
        "budget_scope": str(existing.budget_scope or ""),
        "kind": str(existing.kind or ""),
    }
    if actual != expected or not record_visible_for_state(existing, analysis_state):
        raise DispatchAdmissionError(
            "dispatch id "
            f"{intent.dispatch_id!r} already exists with a different "
            "plan/stage/scope/lineage identity"
        )


def validate_budget_scope_identity(
    analysis_state: Any,
    intent: PendingDispatchIntent,
) -> None:
    """Reject a fresh ``full`` scope after stage-scoped work (and vice versa)."""
    from backend.services.lineage_visibility import record_visible_for_state

    try:
        round_number, scope_stage = str(intent.budget_scope).split(":", 1)
        target_round = int(round_number.lstrip("r"))
    except (TypeError, ValueError):
        raise DispatchAdmissionError(
            f"invalid budget scope {intent.budget_scope!r}"
        )
    if scope_stage != str(intent.stage):
        raise DispatchAdmissionError(
            "dispatch stage does not match its budget scope"
        )
    if scope_stage not in {"full", "stage1", "stage2"}:
        raise DispatchAdmissionError(
            f"invalid budget stage {scope_stage!r}"
        )
    if str(intent.budget_scope) != f"r{target_round}:{scope_stage}" or target_round != _round_number(analysis_state):
        raise DispatchAdmissionError("a new dispatch must belong to the current round")
    if scope_stage == "full":
        conflicting_stages = {"stage1", "stage2"}
    else:
        conflicting_stages = {"full"}
    for record in dispatch_records(analysis_state, round_number=target_round):
        if not record_visible_for_state(record, analysis_state):
            continue
        if str(record.stage or "") not in conflicting_stages:
            continue
        raise DispatchAdmissionError(
            "the round already uses an independent "
            f"{record.stage} budget; a fresh {scope_stage} budget would "
            "silently reset execution cycles"
        )


def record_dispatch(
    analysis_state: Any,
    *,
    intent: PendingDispatchIntent,
) -> DispatchRecord:
    """Create or return the one durable record named by ``intent``."""
    existing = find_dispatch(analysis_state, intent.dispatch_id)
    if existing is not None:
        _validate_existing_identity(existing, intent, analysis_state)
        return existing
    validate_budget_scope_identity(analysis_state, intent)
    records = _loop(analysis_state).additional_execution_dispatches
    from backend.services.lineage_visibility import record_visible_for_state

    same_scope = [
        record for record in records
        if str(record.budget_scope or "") == str(intent.budget_scope)
        and record_visible_for_state(record, analysis_state)
    ]
    if intent.kind == KIND_INITIAL and any(
        str(record.kind or "") == KIND_INITIAL for record in same_scope
    ):
        raise DispatchAdmissionError(
            "an initial dispatch already exists for this budget scope"
        )
    record = DispatchRecord(
        dispatch_id=intent.dispatch_id,
        round_number=(
            int(analysis_state.current_round or 0)
            if not intent.budget_scope.startswith("r")
            else int(intent.budget_scope[1:].split(":", 1)[0])
        ),
        budget_scope=intent.budget_scope,
        stage=intent.stage,
        plan_id=intent.plan_id,
        plan_version=intent.plan_version,
        kind=intent.kind,
        origin=intent.origin,
        reason=intent.reason,
        counts_toward_budget=intent.kind == KIND_ADDITIONAL,
        state="dispatched",
        runtime_resume_available=intent.runtime_resume_available,
        escalation_id=intent.escalation_id,
        mandate_snapshot=intent.mandate_snapshot.model_copy(deep=True),
        lineage_id=str(
            getattr(analysis_state, "restore_branch_id", None) or "main"
        ),
    )
    records.append(record)
    return record


def update_dispatch(
    analysis_state: Any,
    dispatch_id: str,
    **changes: Any,
) -> Optional[DispatchRecord]:
    record = find_dispatch(analysis_state, dispatch_id)
    if record is None:
        return None
    for key, value in changes.items():
        if hasattr(record, key):
            setattr(record, key, value)
    return record


def record_budget_extension(
    analysis_state: Any,
    *,
    budget_scope: str,
    extra_cycles: int = 0,
    extra_direction_rounds: int = 0,
    extra_wall_clock_minutes: int = 0,
    limit_kind: Optional[str] = None,
    mandate_version: int = 1,
    budget_policy_digest_value: str = "",
    captured_base_limit: Optional[int] = None,
    escalation_id: Optional[str] = None,
    review_id: Optional[str] = None,
    reason: str = "",
) -> BudgetExtension:
    """Record one user budget decision exactly once.

    Exactly one limit kind may be positive.  The decision identity
    (escalation, else review) is durable, so a retried answer returns the same
    grant.  A decision id cannot be reused for a different kind or amount.
    """
    def _amount(value: Any, name: str, maximum: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise DispatchAdmissionError(f"{name} must be a positive integer")
        if value < 0 or value > maximum:
            raise DispatchAdmissionError(
                f"{name} must be between zero and {maximum}"
            )
        return value

    cycles = _amount(extra_cycles, "extra_cycles", 3)
    direction_rounds = _amount(
        extra_direction_rounds, "extra_direction_rounds", 10,
    )
    wall_minutes = _amount(
        extra_wall_clock_minutes, "extra_wall_clock_minutes", 1440,
    )
    positive = {
        "cycles": cycles,
        "direction_rounds": direction_rounds,
        "wall_clock": wall_minutes,
    }
    if limit_kind is not None and limit_kind not in positive:
        raise DispatchAdmissionError("unknown budget extension kind")
    if sum(1 for value in positive.values() if value > 0) != 1:
        raise DispatchAdmissionError(
            "a budget extension must grant exactly one positive limit kind"
        )
    kind = limit_kind or next(
        name for name, value in positive.items() if value > 0
    )
    amount = positive[kind]
    if amount <= 0:
        raise DispatchAdmissionError(
            "the declared budget extension kind has no positive grant"
        )
    if kind == "cycles" and not 1 <= amount <= 3:
        raise DispatchAdmissionError(
            "a cycle extension must grant between one and three cycles"
        )
    decision = str(escalation_id or review_id or "").strip()
    if decision:
        extension_id = (
            f"budget_ext_{str(budget_scope).replace(':', '_')}_{decision}"
        )
    else:
        extension_id = f"budget_ext_{uuid.uuid4().hex}"
    for existing in (
        getattr(_loop(analysis_state), "budget_extensions", None) or []
    ):
        existing_decision = str(existing.escalation_id or existing.review_id or "").strip()
        if str(existing.id or "") != extension_id and (not decision or existing_decision != decision):
            continue
        from backend.services.lineage_visibility import record_visible_for_state

        existing_kind = str(getattr(existing, "limit_kind", "cycles") or "cycles")
        existing_amount = (
            int(existing.extra_cycles or 0) if existing_kind == "cycles"
            else int(existing.extra_direction_rounds or 0)
            if existing_kind == "direction_rounds"
            else int(existing.extra_wall_clock_minutes or 0)
        )
        if (
            existing.budget_scope != budget_scope
            or existing_kind != kind
            or existing_amount != amount
            or not record_visible_for_state(existing, analysis_state)
        ):
            raise DispatchAdmissionError(
                "the same budget decision was already granted a different "
                "limit kind or amount"
            )
        return existing
    extension = BudgetExtension(
        id=extension_id,
        budget_scope=budget_scope,
        round_number=int(str(budget_scope).split(":", 1)[0].removeprefix("r")),
        lineage_id=str(getattr(analysis_state, "restore_branch_id", None) or "main"),
        extra_cycles=cycles if kind == "cycles" else 0,
        extra_direction_rounds=direction_rounds if kind == "direction_rounds" else 0,
        extra_wall_clock_minutes=wall_minutes if kind == "wall_clock" else 0,
        limit_kind=kind,
        mandate_version=int(mandate_version or 1),
        budget_policy_digest=str(budget_policy_digest_value or ""),
        captured_base_limit=captured_base_limit,
        escalation_id=escalation_id,
        review_id=review_id,
        reason=reason[:2000],
    )
    _loop(analysis_state).budget_extensions.append(extension)
    return extension


def _cancel_runnable_work(analysis_state: Any, *, reason: str = "") -> None:
    """Close dispatches, parks, batch reviews and supplementary continuations.

    Shared by Stop and Stop & Summarize: both withdraw every still-executable
    continuation in the same durable save, while their own audit records keep
    the history and cancellation reason.
    """
    loop = _loop(analysis_state)
    current_round = int(analysis_state.current_round or 0)
    now = datetime.now(timezone.utc).isoformat()
    for record in loop.additional_execution_dispatches:
        if int(record.round_number or 0) != current_round:
            continue
        if str(record.state or "") not in ACTIVE_DISPATCH_STATES:
            continue
        record.state = "cancelled"
        record.result_status = "cancelled_by_user"
        record.finished_at = now
    for park in loop.mid_batch_parks or []:
        if park.status in {"pending", "answering", "answered"}:
            park.status = "cancelled"
    for row in analysis_state.escalations:
        if (
            row.context == "mid_batch"
            and row.status in {"queued", "open"}
        ):
            row.status = "withdrawn"
    usage = getattr(analysis_state, "budget_usage", None)
    if usage is not None:
        for key in [
            item for item in (usage.parked_reasons or {})
            if str(item).startswith("mid_batch")
        ]:
            usage.parked_reasons.pop(key, None)
        if not usage.parked_reasons:
            from backend.services.run_budget import park as park_clock

            park_clock(analysis_state, "stopped", "user_summary")
    loop.pending_mid_batch_park_id = None
    loop.pending_text_revision_dispatch = None
    loop.pending_execution_review = None


def record_user_summary_request(
    analysis_state: Any,
    *,
    reason: str = "",
    actor: str = "user",
    policy_code: str = "",
) -> None:
    """Persist a user stop before cancelling runtime work and routing to report.

    ``actor`` is ``"user"`` for every existing caller.  A decision an
    unattended policy reached on the user's published question passes
    ``actor="timer"`` plus its ``policy_code``; it never records user authority.
    """
    actor = str(actor or "user")
    loop = _loop(analysis_state)
    loop.user_summary_requested = True
    loop.summary_request_origin = actor
    _cancel_runnable_work(analysis_state, reason=reason)
    loop.phase = "stopped"
    loop.execution_review_continuation = ReviewContinuation(
        action="end_analysis",
        origin=actor,
        policy_code=policy_code or None,
        reason=str(reason or "User requested a stop and summary.")[:6000],
        review_available=False,
    )
    analysis_state.final_report_requested = True


def record_user_stop(analysis_state: Any, *, reason: str = "user_stop") -> None:
    """Persist an immediate Stop: close runnable work, authorize no report.

    This is the durable half of Stop.  It never sets ``user_summary_requested``
    or ``final_report_requested``; a Stop & Summarize uses
    :func:`record_user_summary_request` instead.
    """
    loop = _loop(analysis_state)
    _cancel_runnable_work(analysis_state, reason=reason)
    loop.user_summary_requested = False
    loop.summary_request_origin = None
    continuation = loop.execution_review_continuation
    if continuation is not None and str(continuation.action or "") == "end_analysis":
        loop.execution_review_continuation = None
    stop = loop.round_stop_recommendation
    if stop is not None and str(stop.action or "") == "end_analysis":
        loop.round_stop_recommendation = None
    analysis_state.final_report_requested = False


def record_stop_audit(analysis_state: Any, entry: Dict[str, Any], *, limit: int = 40) -> Dict[str, Any]:
    """Append one explicit Stop decision to the durable session audit."""
    payload = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        **dict(entry or {}),
    }
    analysis_state.stop_decisions = [
        *(getattr(analysis_state, "stop_decisions", None) or []),
        payload,
    ][-max(1, int(limit)):]
    return payload


def clear_user_summary_stop(analysis_state: Any) -> bool:
    """An explicit later Start clears any durable summary stop.

    Cancelled dispatches, charges, reviews, plans and durable history remain.
    Returns whether this was a summary restart, so the caller can start a new
    round instead of treating it as an idle-restore continuation.
    """
    loop = _loop(analysis_state)
    if not loop.summary_requested:
        return False
    loop.user_summary_requested = False
    loop.summary_request_origin = None
    continuation = loop.execution_review_continuation
    if (
        continuation is not None
        and str(continuation.action or "") == "end_analysis"
    ):
        loop.execution_review_continuation = None
    if (
        loop.round_stop_recommendation is not None
        and str(loop.round_stop_recommendation.action or "") == "end_analysis"
    ):
        loop.round_stop_recommendation = None
    analysis_state.final_report_requested = False
    return True


def budget_blocked_disclosure(analysis_state: Any, *, budget_scope: str) -> Dict[str, Any]:
    return {
        "origin": "budget_exhausted",
        "review_status": "unavailable_budget",
        "reasoning": (
            "Automatic dispatch was refused because all additional execution "
            f"cycles in scope {budget_scope} are spent; no execution was "
            "started and PI review was not run."
        ),
    }
