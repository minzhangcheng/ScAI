"""Concrete pre-admission run-budget escalation and exact answer owner."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.models.schema_parts.escalations import EscalationRequest
from backend.models.schema_parts.gate_decisions import (
    EscalationOption,
    EscalationQuestion,
)
from backend.models.schema_parts.mandate import ResearchMandate
from backend.services.run_budget import (
    KIND_DIRECTION_ROUNDS,
    KIND_WALL_CLOCK,
    budget_policy_digest,
)

SUBCONTEXT = "run_budget"
ACTIONS = {
    "extend_run_budget",
    "accept_run_budget_limitations",
    "stop_run_budget",
}


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        .encode()
    ).hexdigest()[:24]


def run_budget_row(state: Any) -> Optional[EscalationRequest]:
    for row in reversed(getattr(state, "escalations", None) or []):
        if (
            (row.result_summary or {}).get("subcontext") == SUBCONTEXT
            and row.status in {"queued", "open", "answered", "timed_out"}
            and row.resolution_phase != "consumed"
        ):
            return row
    return None


def run_budget_policy_matches(row: EscalationRequest, mandate: ResearchMandate) -> bool:
    """Check each limit displayed at issuance, including pre-scoped-digest rows."""
    summary = row.result_summary or {}
    issues = summary.get("issues")
    if not isinstance(issues, list) or not issues:
        return False
    for issue in issues:
        if not isinstance(issue, dict):
            return False
        kind = issue.get("limit_kind")
        if kind not in (KIND_WALL_CLOCK, KIND_DIRECTION_ROUNDS):
            return False
        current_digest = budget_policy_digest(mandate, kind)
        if issue.get("policy_digest"):
            if issue["policy_digest"] != current_digest:
                return False
            continue
        base_key, limit_key = (
            ("base_limit_minutes", "max_wall_clock_minutes") if kind == KIND_WALL_CLOCK
            else ("base_limit", "max_direction_rounds")
        )
        if base_key in issue:
            if type(issue[base_key]) is not int or issue[base_key] != getattr(mandate.budget, limit_key, None):
                return False
            continue
        # Older questions may only have the whole-budget receipt. A verified
        # frozen mandate can recover the specific displayed limit from it.
        legacy_digest = summary.get("policy_digest")
        frozen = row.mandate_snapshot
        if frozen is not None:
            if legacy_digest != budget_policy_digest(frozen):
                return False
            if current_digest != budget_policy_digest(frozen, kind):
                return False
        elif legacy_digest != budget_policy_digest(mandate):
            return False
    return True


def _extension_option(issue: Dict[str, Any]) -> EscalationOption:
    kind = str(issue.get("limit_kind") or "")
    if kind == KIND_DIRECTION_ROUNDS:
        return EscalationOption(
            label="Extend direction rounds by one",
            description=(
                "Admits one additional direction round only. It does not grant "
                "execution cycles or wall-clock time."
            ),
            action={
                "action": "extend_run_budget",
                "limit_kind": KIND_DIRECTION_ROUNDS,
                "extra_direction_rounds": 1,
            },
        )
    return EscalationOption(
        label="Extend wall-clock time by 30 minutes",
        description=(
            "Adds 30 active minutes only. It does not grant direction rounds "
            "or execution cycles."
        ),
        action={
            "action": "extend_run_budget",
            "limit_kind": KIND_WALL_CLOCK,
            "extra_wall_clock_minutes": 30,
        },
    )


def build_run_budget_row(
    state: Any,
    *,
    issues: List[Dict[str, Any]],
    admission_identity: tuple[str, int],
    resume_target: str,
    plan_id: str = "",
    intent_dispatch_id: str = "",
    queue: Optional[List[Dict[str, Any]]] = None,
    current_direction: str = "",
    budget_scope: str = "",
    stage: str = "",
) -> EscalationRequest:
    mandate = getattr(state, "research_mandate", None) or ResearchMandate()
    extendable = [
        issue for issue in issues
        if str(issue.get("code") or "") in {
            "direction_round_budget_exhausted",
            "wall_clock_budget_exhausted",
        }
    ]
    options: List[EscalationOption] = [
        _extension_option(issue) for issue in extendable[:2]
    ]
    options.extend([
        EscalationOption(
            label="Accept the budget limit and report stored work",
            description=(
                "Records the unfinished scope as a limitation and follows the "
                "stored-results reporting path. No new work starts."
            ),
            action={"action": "accept_run_budget_limitations"},
        ),
        EscalationOption(
            label="Stop and report stored results",
            description="Stops without starting new work or granting budget.",
            action={"action": "stop_run_budget"},
        ),
    ])
    options = options[:4]
    identity = {
        "origin_lineage_id": str(admission_identity[0]),
        "round_number": int(admission_identity[1]),
        "issues": issues,
        "resume_target": str(resume_target),
    }
    instance_id = "runbudget_" + _digest(identity)
    detail = "; ".join(
        f"{issue.get('limit_kind')} exhausted "
        f"(used={issue.get('used', issue.get('used_seconds'))}, "
        f"limit={issue.get('limit', issue.get('limit_seconds'))})"
        for issue in issues
    )
    return EscalationRequest(
        context="gate",
        gate="round_acceptance",
        gate_instance_id=instance_id,
        round_number=int(admission_identity[1]),
        stage=str(
            stage or getattr(state.current_plan, "stage", "") or ""
        ),
        question=EscalationQuestion(
            text=(
                "The run budget prevents admitting this next direction round. "
                "Choose how to proceed."
            ),
            options=options,
            recommended=None,
            why_asking=detail[:2000],
            impact_if_wrong=(
                "An extension grants one exact kind of budget; accepting or "
                "stopping reports stored work without starting a new round."
            ),
        ),
        hard_trigger="run_budget_exhausted",
        category="hard",
        mode=str(getattr(mandate, "autonomy", "legacy") or "legacy"),
        mandate_version=int(getattr(mandate, "version", 1) or 1),
        mandate_snapshot=mandate.model_copy(deep=True),
        result_summary={
            "subcontext": SUBCONTEXT,
            "phase": "published",
            "instance_id": instance_id,
            "admission_identity": {
                "origin_lineage_id": str(admission_identity[0]),
                "round_number": int(admission_identity[1]),
            },
            "issues": issues,
            "resume_target": str(resume_target),
            "budget_scope": str(budget_scope),
            "stage": str(stage),
            "plan_id": str(plan_id),
            "intent_dispatch_id": str(intent_dispatch_id),
            "queue": list(queue or []),
            "current_direction": str(current_direction or ""),
            "fingerprint": _digest(identity),
        },
    )


def validate_run_budget_action(
    state: Any, row: EscalationRequest, action: Any,
) -> Dict[str, Any]:
    if not isinstance(action, dict):
        raise ValueError("a run-budget action is required")
    kind = str(action.get("action") or "")
    if kind not in ACTIONS:
        raise ValueError("unsupported run-budget action")
    summary = dict(row.result_summary or {})
    issues = list(summary.get("issues") or [])
    if kind == "extend_run_budget":
        limit_kind = str(action.get("limit_kind") or "")
        matching = [
            issue for issue in issues
            if str(issue.get("limit_kind") or "") == limit_kind
        ]
        if not matching:
            raise ValueError("this limit kind is not exhausted")
        if limit_kind == KIND_DIRECTION_ROUNDS:
            value = action.get("extra_direction_rounds")
            if value != 1:
                raise ValueError("direction extension grants exactly one round")
            return {
                "action": kind,
                "limit_kind": limit_kind,
                "extra_direction_rounds": 1,
            }
        if limit_kind == KIND_WALL_CLOCK:
            value = action.get("extra_wall_clock_minutes")
            if value != 30:
                raise ValueError("wall-clock extension grants exactly 30 minutes")
            return {
                "action": kind,
                "limit_kind": limit_kind,
                "extra_wall_clock_minutes": 30,
            }
        raise ValueError("unsupported extension kind")
    if kind == "accept_run_budget_limitations":
        return {
            "action": kind,
            "remaining_limitations": [
                str(issue.get("code") or issue.get("limit_kind") or "run_budget")
                for issue in issues
            ][:20],
        }
    return {"action": kind}


def apply_run_budget_grant(
    state: Any,
    row: EscalationRequest,
    action: Dict[str, Any],
) -> Optional[Any]:
    """Record one extension idempotently; returns the exact grant or None."""
    if str(action.get("action") or "") != "extend_run_budget":
        return None
    from backend.services.execution_cycles import record_budget_extension

    summary = dict(row.result_summary or {})
    issues = list(summary.get("issues") or [])
    kind = str(action.get("limit_kind") or "")
    matching_issue = next(
        (
            issue for issue in issues
            if str(issue.get("limit_kind") or "") == kind
        ),
        None,
    )
    base_limit = (
        matching_issue.get("base_limit")
        if kind == KIND_DIRECTION_ROUNDS and matching_issue is not None
        else matching_issue.get("base_limit_minutes")
        if matching_issue is not None else None
    )
    if base_limit is None:
        # The consume guard just verified this exact limit against the row.
        key = "max_direction_rounds" if kind == KIND_DIRECTION_ROUNDS else "max_wall_clock_minutes"
        base_limit = getattr(state.research_mandate.budget, key, None)
    return record_budget_extension(
        state,
        budget_scope=str(
            summary.get("budget_scope")
            or f"r{int(getattr(state, 'current_round', 0) or 0)}:stage1"
        ),
        extra_cycles=0,
        extra_direction_rounds=int(action.get("extra_direction_rounds") or 0),
        extra_wall_clock_minutes=int(
            action.get("extra_wall_clock_minutes") or 0
        ),
        limit_kind=kind,
        mandate_version=int(row.mandate_version or 1),
        budget_policy_digest_value=str(
            (matching_issue or {}).get("policy_digest")
            or budget_policy_digest(state.research_mandate, kind)
        ),
        captured_base_limit=(
            int(base_limit) if isinstance(base_limit, int) else None
        ),
        escalation_id=str(row.id),
        reason="User granted a run-budget extension.",
    )


def accepted_limitations(
    state: Any,
    row: EscalationRequest,
    *,
    actor: str = "user",
    policy_code: str = "",
) -> List[str]:
    existing = list(
        (getattr(state, "sandbox_state", None) or {}).get(
            "run_budget_limitations", []
        ) or []
    )
    for item in list((row.result_summary or {}).get("remaining_limitations") or []):
        if item not in existing:
            existing.append(str(item))
    sandbox = dict(getattr(state, "sandbox_state", None) or {})
    sandbox["run_budget_limitations"] = existing[:40]
    records = list(sandbox.get("run_budget_limitation_records") or [])
    record = {
        "id": str(row.id),
        "lineage_id": str(
            ((row.result_summary or {}).get("admission_identity") or {}).get("origin_lineage_id")
            or getattr(state, "restore_branch_id", None) or "main"
        ),
        "round_number": int(row.round_number or 0),
        "limitations": list((row.result_summary or {}).get("remaining_limitations") or []),
        "accepted_by": str(actor or "user"),
    }
    if policy_code:
        record["policy_code"] = str(policy_code)
    if record not in records:
        records.append(record)
    sandbox["run_budget_limitation_records"] = records
    state.sandbox_state = sandbox
    return existing[:40]


def mark_answered(row: EscalationRequest, action: Dict[str, Any]) -> None:
    row.status = "answered"
    row.answered_by = "user"
    row.answered_at = datetime.now(timezone.utc)
    row.answer = dict(action)
    row.resolution_phase = "received"
    summary = dict(row.result_summary or {})
    summary.update({"status": "answered", "action": dict(action)})
    row.result_summary = summary
