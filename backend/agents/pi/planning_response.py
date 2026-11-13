"""Typed normalization helpers for PI planning response boundaries."""

from typing import Any, Dict, Iterable, Optional
import uuid

from ...constants import PI_REVIEW_FALLBACK_DECISION
from ...models.schemas import AdataSourceSelection, AnalysisPlan, PlanStep
from ...utils.formatting import as_list, coerce_json_text


def normalize_adata_source_selection(
    value: Any,
) -> Optional[AdataSourceSelection]:
    """Normalize one PI-supplied source selector, or return None on omission.

    An explicit malformed selector is an operation-local schema error, not a
    silent fallback to ``current``.
    """
    if value is None:
        return None
    if isinstance(value, AdataSourceSelection):
        return value
    if isinstance(value, str):
        value = {"mode": value}
    if not isinstance(value, dict):
        raise ValueError("adata_source must be an object or null")
    return AdataSourceSelection.model_validate(value)


_PLAN_REVIEW_DECISIONS = frozenset({"approved", "revise", "reject"})
_USER_PLAN_INTENTS = frozenset({"confirm", "modify", "unclear"})
_USER_PLAN_ACTIONS = frozenset({
    "proceed_to_execution",
    "revise_with_bioinfo",
    "clarify_with_user",
})


def normalize_plan_review_result(value: Any) -> Dict[str, Any]:
    """Normalize one PI review before workflow code consumes it."""
    data = dict(value) if isinstance(value, dict) else {}
    decision = coerce_json_text(data.get("decision")).casefold()
    if decision not in _PLAN_REVIEW_DECISIONS:
        decision = PI_REVIEW_FALLBACK_DECISION
    feedback = coerce_json_text(data.get("feedback"))
    if not feedback and not data:
        feedback = "Plan needs review (fallback — PI response could not be parsed)"
    result = {
        **data,
        "decision": decision,
        "feedback": feedback,
        "modifications": as_list(data.get("modifications")),
        "modification_dispositions": as_list(
            data.get("modification_dispositions")
        ),
    }
    if "adata_source" in data:
        result["adata_source"] = normalize_adata_source_selection(
            data.get("adata_source")
        )
    return result


def select_valid_plan_seed(
    current_plan: Optional[AnalysisPlan],
    state_plan: Optional[AnalysisPlan],
    dialogue_history: Iterable[Dict[str, Any]],
    *,
    expected_stage: Optional[str] = None,
) -> Optional[AnalysisPlan]:
    """Select a non-rejected, non-empty plan seed in newest-first order."""

    def eligible(candidate: Optional[AnalysisPlan]) -> bool:
        return bool(
            candidate is not None
            and candidate.steps
            and candidate.status != "rejected"
            and (expected_stage is None or candidate.stage == expected_stage)
        )

    for candidate in (current_plan, state_plan):
        if eligible(candidate):
            return candidate

    for entry in reversed(list(dialogue_history or [])):
        if not isinstance(entry, dict) or entry.get("pi_decision") == "reject":
            continue
        payload = entry.get("plan")
        if not isinstance(payload, dict) or not payload.get("steps"):
            continue
        try:
            candidate = AnalysisPlan.model_validate(payload)
        except Exception:
            continue
        if eligible(candidate):
            return candidate
    return None


def normalize_user_plan_feedback_result(
    value: Any,
    *,
    user_input: str,
) -> Dict[str, Any]:
    """Preserve an explicit user change when the PI emits null fields."""
    data = dict(value) if isinstance(value, dict) else {}
    intent = coerce_json_text(data.get("intent")).casefold()
    action = coerce_json_text(data.get("action")).casefold()
    if action not in _USER_PLAN_ACTIONS:
        action = {
            "confirm": "proceed_to_execution",
            "unclear": "clarify_with_user",
        }.get(intent, "revise_with_bioinfo")
    if intent not in _USER_PLAN_INTENTS:
        intent = {
            "proceed_to_execution": "confirm",
            "clarify_with_user": "unclear",
        }.get(action, "modify")
    guidance = coerce_json_text(data.get("guidance_for_bioinfo"))
    clarification = coerce_json_text(data.get("clarification_question"))
    if action == "revise_with_bioinfo" and not guidance:
        guidance = coerce_json_text(user_input)
    if action == "clarify_with_user" and not clarification:
        clarification = (
            "Could you clarify whether you approve the plan or want specific changes?"
        )
    return {
        **data,
        "intent": intent,
        "action": action,
        "guidance_for_bioinfo": guidance,
        "clarification_question": clarification,
    }


def normalize_plan_deviation_result(value: Any) -> Dict[str, Any]:
    """Normalize deviation verdicts without trusting truthy string flags."""
    data = dict(value) if isinstance(value, dict) else {}
    severity = coerce_json_text(data.get("severity")).casefold()
    if severity not in {"minor", "major"}:
        severity = "minor"
    return {
        **data,
        "severity": severity,
        "reasoning": coerce_json_text(data.get("reasoning"))
        or "Unable to classify (fallback)",
        "suggested_action": coerce_json_text(data.get("suggested_action"))
        or "Proceed with best judgment",
        "needs_user_popup": data.get("needs_user_popup") is True,
    }


def normalize_supplementary_plan(value: Any, *, user_request: str) -> Dict[str, Any]:
    """Normalize supplementary task collections and structured summary text."""
    data = dict(value) if isinstance(value, dict) else {}
    return {
        **data,
        "bioinformatics_tasks": [
            text for text in (
                coerce_json_text(item)
                for item in as_list(data.get("bioinformatics_tasks"))
            ) if text
        ],
        "literature_topics": [
            text for text in (
                coerce_json_text(item)
                for item in as_list(data.get("literature_topics"))
            ) if text
        ],
        "summary": coerce_json_text(data.get("summary")) or user_request,
        **(
            {
                "adata_source": normalize_adata_source_selection(
                    data.get("adata_source")
                )
            }
            if "adata_source" in data
            else {}
        ),
    }


def normalize_data_needs(value: Any) -> Dict[str, list[str]]:
    """Normalize optional data-request collections."""
    data = dict(value) if isinstance(value, dict) else {}
    return {
        field: [
            text for text in (
                coerce_json_text(item) for item in as_list(data.get(field))
            ) if text
        ]
        for field in ("pathology", "biochemistry", "other")
    }
