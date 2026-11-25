"""Executor checkpoint-message restore support."""
from __future__ import annotations

from dataclasses import dataclass
import json


@dataclass
class RestoredExecutorState:
    messages: list
    findings: list
    figures: list
    step_count: int
    max_steps: int
    analysis_log: list
    messages_rebuilt: bool = False
    #: A partially executed assistant reply whose annotation call was waiting
    #: for the user when the checkpoint was written.  The loop finishes the
    #: annotation, then dispatches the remaining calls in their original order.
    pending_reply: dict | None = None


_ANNOTATION_PLACEHOLDER_PREFIX = "[ANNOTATION AWAITING USER REVIEW]"


def _assistant_call_parts(call) -> tuple[str, str, dict] | None:
    """Normalize one assistant tool_call from any provider's message shape."""
    if not isinstance(call, dict):
        return None
    call_id = str(call.get("id") or "")
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = str(function.get("name") or call.get("name") or "")
    raw_arguments = function.get("arguments", call.get("arguments"))
    if isinstance(raw_arguments, str):
        try:
            arguments = json.loads(raw_arguments)
        except (TypeError, ValueError):
            return None
    elif raw_arguments is None:
        arguments = {}
    elif isinstance(raw_arguments, dict):
        arguments = dict(raw_arguments)
    else:
        return None
    if not call_id or not name or not isinstance(arguments, dict):
        return None
    return call_id, name, arguments


def _pending_reply_from_checkpoint(checkpoint: dict, messages: list) -> dict | None:
    """Recognize and validate a checkpoint taken mid-reply.

    The annotation callback checkpoints while its own tool call is open.  The
    checkpoint pairs that call with the waiting note, but the assistant message
    still names the later calls of the same reply.  Keeping the transcript is
    safe only when the executed prefix is complete and the outstanding suffix
    matches the recorded calls exactly; anything else falls back to the
    existing rebuild rule.
    """
    raw_pending = checkpoint.get("pending_tool_calls")
    if not isinstance(raw_pending, list) or not raw_pending:
        return None
    pending = []
    seen_ids = set()
    for raw in raw_pending:
        if not isinstance(raw, dict):
            return None
        call_id = str(raw.get("id") or "")
        name = str(raw.get("name") or "")
        index = raw.get("index")
        arguments = raw.get("arguments")
        if (
            not call_id
            or not name
            or call_id in seen_ids
            or type(index) is not int
            or index < 0
        ):
            return None
        seen_ids.add(call_id)
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return None
        pending.append({
            "id": call_id, "name": name,
            "arguments": dict(arguments), "index": index,
        })
    assistant_index = None
    for position in range(len(messages) - 1, -1, -1):
        message = messages[position]
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and message.get("tool_calls")
        ):
            assistant_index = position
            break
    if assistant_index is None:
        return None
    calls = messages[assistant_index].get("tool_calls")
    if not isinstance(calls, list) or not calls:
        return None
    start = pending[0]["index"]
    if start + len(pending) != len(calls):
        return None
    normalized_calls = []
    normalized_ids = set()
    for call in calls:
        parts = _assistant_call_parts(call)
        if parts is None:
            return None
        if parts[0] in normalized_ids:
            return None
        normalized_ids.add(parts[0])
        normalized_calls.append(parts)
    for offset, entry in enumerate(pending):
        if entry["index"] != start + offset:
            return None
        call_id, name, arguments = normalized_calls[entry["index"]]
        if (
            call_id != entry["id"]
            or name != entry["name"]
            or arguments != entry["arguments"]
        ):
            return None
    raw_executed = checkpoint.get("executed_tool_calls")
    if isinstance(raw_executed, list):
        recorded = [
            (str(item.get("id") or ""), item.get("index"))
            for item in raw_executed if isinstance(item, dict)
        ]
        expected = [
            (normalized_calls[position][0], position)
            for position in range(start)
        ]
        if recorded != expected:
            return None
    answered = {}
    for message in messages[assistant_index + 1:]:
        if not isinstance(message, dict) or message.get("role") != "tool":
            return None
        tool_call_id = str(message.get("tool_call_id") or "")
        if tool_call_id:
            if tool_call_id in answered:
                # A duplicate result would let the same call appear executed
                # twice; the reply cannot be replayed safely.
                return None
            answered[tool_call_id] = str(message.get("content") or "")
    known_ids = {call_id for call_id, _, _ in normalized_calls}
    if set(answered) - known_ids:
        return None
    for position in range(start):
        if normalized_calls[position][0] not in answered:
            return None
    raw_annotation = checkpoint.get("pending_annotation")
    annotation = None
    if isinstance(raw_annotation, dict) and raw_annotation.get("tool_call_id"):
        if str(raw_annotation["tool_call_id"]) != pending[0]["id"]:
            return None
        if pending[0]["name"] != "annotate_clusters":
            return None
        annotation = dict(raw_annotation)
        annotation_index = annotation.get("tool_index", start)
        if type(annotation_index) is not int or annotation_index != start:
            return None
        annotation["tool_index"] = start
    elif pending[0]["name"] == "annotate_clusters":
        annotation = {"tool_call_id": pending[0]["id"], "tool_index": start}
    from .executor_checkpoint import SPECIES_VALIDATION_RESUME_NOTE
    species = checkpoint.get("pending_species_validation")
    if species is not None:
        if not isinstance(species, dict) or not (
            pending[0]["name"] == "validate_species" and species.get("tool_call_id") == pending[0]["id"]
            and species.get("tool_index") == start and species.get("prompt_id")
            and species.get("assessment_digest") and isinstance(species.get("assessment"), dict)
        ):
            return None
    for offset, entry in enumerate(pending):
        content = answered.get(entry["id"])
        if content is None or (offset == 0 and species and content == SPECIES_VALIDATION_RESUME_NOTE):
            continue
        if (
            offset == 0
            and annotation is not None
            and content.startswith(_ANNOTATION_PLACEHOLDER_PREFIX)
        ):
            continue
        return None
    return {
        "calls": pending,
        "start_index": start,
        "assistant_index": assistant_index,
        "annotation": annotation,
        "species_validation": species,
        "executed_calls": [
            {"id": normalized_calls[position][0], "index": position}
            for position in range(start)
        ],
    }


def _unexecuted_diagnostic(checkpoint: dict) -> str:
    names = []
    for item in checkpoint.get("pending_tool_calls") or []:
        if isinstance(item, dict):
            call_id = str(item.get("id") or "")
            name = str(item.get("name") or "")
            if call_id:
                names.append(f"{name or 'tool'}({call_id})")
    if not names:
        return ""
    return (
        "[System] These tool calls from an interrupted reply could not be "
        "validated against the saved transcript and were not replayed: "
        + ", ".join(names)
        + ". They were not executed."
    )


def fresh_messages(static_system_prompt: str, dynamic_context_message: dict, instruction: str):
    return [
        {"role": "system", "content": static_system_prompt},
        dynamic_context_message,
        {"role": "user", "content": f"Analysis instruction: {instruction}"},
    ]


def restore_executor_state(
    agent,
    state,
    *,
    checkpoint: dict | None,
    checkpoint_valid: bool,
    static_system_prompt: str,
    dynamic_context_message: dict,
    initial_instruction: str,
    max_steps: int,
    bindings,
    include_approved_plan: bool = True,
) -> RestoredExecutorState:
    logger = getattr(bindings, "logger")
    tool_calls_are_paired = getattr(bindings, "tool_calls_are_paired")
    AnalysisStep = getattr(bindings, "AnalysisStep")
    CodeExecution = getattr(bindings, "CodeExecution")
    build_approved_plan_context = getattr(bindings, "build_approved_plan_context")
    rebuilt = False
    pending_reply = None
    if checkpoint and checkpoint_valid:
        messages = checkpoint.get("messages", [])
        if not isinstance(messages, list):
            messages = []
        if messages:
            # A malformed partial-reply checkpoint must fall back to the
            # existing rebuild rule, never raise out of restore.
            try:
                pending_reply = _pending_reply_from_checkpoint(
                    checkpoint, messages,
                )
            except Exception:
                logger.warning(
                    "[Bioinformatics] Pending-reply checkpoint could not be "
                    "validated; falling back to a rebuilt transcript",
                    exc_info=True,
                )
                pending_reply = None
        valid_messages = (
            all(
                isinstance(message, dict)
                and "role" in message
                and ("content" in message or "tool_calls" in message)
                for message in messages
            )
            and (
                tool_calls_are_paired(messages)
                or pending_reply is not None
            )
        ) if messages else False
        if len(messages) < 2 or not valid_messages:
            logger.warning(
                "[Bioinformatics] Checkpoint messages invalid (len=%d, valid=%s), "
                "using fresh messages",
                len(messages),
                valid_messages,
            )
            diagnostic = _unexecuted_diagnostic(checkpoint)
            messages = fresh_messages(
                static_system_prompt,
                dynamic_context_message,
                initial_instruction,
            )
            rebuilt = True
            pending_reply = None
            if diagnostic:
                logger.warning(
                    "[Bioinformatics] Partial reply discarded after restore; "
                    "unexecuted tools were not replayed: %s",
                    diagnostic,
                )
                messages.append({"role": "user", "content": diagnostic})
        elif (
            len(messages) >= 2
            and messages[0].get("role") == "system"
            and messages[1].get("role") == "user"
            and isinstance(messages[1].get("content"), str)
            and messages[1]["content"].startswith("Analysis instruction:")
        ):
            logger.info(
                "[Bioinformatics] Migrating checkpoint to split prompt format for "
                "better caching"
            )
            messages[0] = {"role": "system", "content": static_system_prompt}
            messages.insert(1, dynamic_context_message)
        findings = checkpoint.get("findings", [])
        figures = checkpoint.get("figures", [])
        step_count = checkpoint.get("step_number", 0)
        max_steps = max(max_steps, checkpoint.get("total_steps", max_steps))
        agent.analysis_context = checkpoint.get("analysis_context", {})
        analysis_log = [
            AnalysisStep(**item) for item in checkpoint.get("analysis_log", [])
        ]
        restored_code_history = checkpoint.get("code_history", [])
        agent.code_history = [
            CodeExecution(**item) for item in restored_code_history
        ]
        logger.info(
            "[Bioinformatics] Restored %s code_history entries from checkpoint",
            len(agent.code_history),
        )
        logger.info(
            "[Bioinformatics] Restored state: step=%s, findings=%s, figures=%s, "
            "new max_steps=%s",
            step_count,
            len(findings),
            len(figures),
            max_steps,
        )
    else:
        messages = fresh_messages(
            static_system_prompt,
            dynamic_context_message,
            initial_instruction,
        )
        if include_approved_plan and state.current_plan and state.current_plan.status == "approved":
            _source_context = dict(
                (getattr(state, "sandbox_state", None) or {}).get(
                    "resolved_adata_source_context_v1"
                )
                or {}
            )
            messages.append({
                "role": "user",
                "content": build_approved_plan_context(
                    state.current_plan,
                    source_context=_source_context or None,
                ),
            })
        findings = []
        figures = []
        step_count = 0
        analysis_log = []
        agent.code_history = []
        agent.analysis_context = {}
        agent.last_result = None
    return RestoredExecutorState(
        messages=messages,
        findings=findings,
        figures=figures,
        step_count=step_count,
        max_steps=max_steps,
        analysis_log=analysis_log,
        messages_rebuilt=rebuilt,
        pending_reply=pending_reply,
    )
