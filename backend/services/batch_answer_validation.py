"""Validate one published or submitted execution-batch decision."""
from typing import Any

from backend.services.escalations import answer_digest

EXTENSION_RANGES = {
    "extension_cycles": (3, {"execution_cycle_budget_exhausted", "execution_readiness"}),
    "extension_direction_rounds": (10, {"run_budget_exhausted", "execution_cycle_budget_exhausted"}),
    "extension_wall_clock_minutes": (1440, {"run_budget_exhausted", "execution_cycle_budget_exhausted"}),
}
AUTHORIZATION_FIELDS = {*EXTENSION_RANGES, "accept_design"}


class BatchAnswerError(ValueError):
    pass


def canonical_control(action):
    raw = action.get("control_action") or action.get("action")
    return "close_review" if raw in ("continue", "close_with_limitations", "stop", "end_analysis") else raw


def _canonical(action: dict, stage: str) -> dict:
    if not isinstance(action, dict) or not all(isinstance(key, str) for key in action):
        raise BatchAnswerError("batch-review answer must be an object")
    result = dict(action)
    raw = result.pop("action", None)
    control = canonical_control(action)
    result["control_action"] = control
    if control == "request_changes":
        text = result.get("requested_change") or result.pop("requested_changes", "")
        if not isinstance(text, str) or not text.strip():
            raise BatchAnswerError("request_changes requires a requested change")
        result.pop("requested_changes", None)
        result["requested_change"] = text
    elif control == "close_review":
        target = result.get("continuation")
        if (action.get("control_action") or raw) in ("stop", "end_analysis"):
            if target not in (None, "", "end_analysis"):
                raise BatchAnswerError("terminal action has conflicting continuation")
            target = "end_analysis"
        next_stage = "stage2_planning" if stage == "stage1" else "continue_workflow"
        if stage == "stage1" and target == "continue_workflow":
            target = next_stage
        if target not in (next_stage, "end_analysis"):
            raise BatchAnswerError("batch-review close has no legal continuation")
        result["continuation"] = target
    else:
        raise BatchAnswerError("unsupported batch-review control action")
    return result


def validate_batch_answer(action: Any, *, plan_stage: str, published_options=None,
                          trigger: str = "", custom: bool = True, actor: str = "user") -> dict:
    """With no published options, validate a candidate before publishing it."""
    result = _canonical(action, plan_stage)
    # A newly generated stage-1 option must name the actual next stage.
    # Preserve canonicalization of earlier published actions when replayed.
    if (actor == "model" and plan_stage == "stage1" and result["control_action"] == "close_review"
            and action.get("continuation") == "continue_workflow"):
        raise BatchAnswerError("stage-1 options must use stage2_planning")
    grants = AUTHORIZATION_FIELDS.intersection(result)
    if any(key.startswith("extension_") and key not in EXTENSION_RANGES for key in result):
        raise BatchAnswerError("unknown budget extension kind")
    if len(grants) > 1:
        raise BatchAnswerError("only one authorization field is allowed")
    for name in grants:
        if actor != "user":
            raise BatchAnswerError("this decision requires an explicit user option")
        if name == "accept_design":
            if result[name] is not True or trigger not in ("design_change_observed", "cohort_change_declared"):
                raise BatchAnswerError("design consent requires the published design decision")
        else:
            maximum, causes = EXTENSION_RANGES[name]
            number = result[name]
            if type(number) is not int or not 1 <= number <= maximum or trigger not in causes:
                raise BatchAnswerError(f"{name} requires a published grant of 1 to {maximum}")
    if published_options is None:
        return result
    # Compare typed JSON. Python equality alone equates true and 1.
    submitted = answer_digest(result)
    for option in published_options:
        try:
            candidate = _canonical(option.action, plan_stage)
        except BatchAnswerError:
            continue
        if submitted == answer_digest(candidate):
            return result
    if custom and set(result) == {"control_action", "requested_change"} and result["control_action"] == "request_changes":
        return result
    raise BatchAnswerError("answer must match a published option")
