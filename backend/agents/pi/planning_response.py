"""Typed normalization helpers for PI planning response boundaries."""

from typing import Any, Dict, Optional

from ...models.schemas import AdataSourceSelection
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
