"""PI synthesis prompt assembly and evidence budgeting for Chat delegations.

The full prompt and the budget-constrained prompt share one normalized
execution model: executor records are projected once, evidence sections are
rendered as budgetable items, and a single greedy pass fits them to the budget
instead of rebuilding the whole prompt at several switches and scales.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

_EXECUTION_FIELD_LIMIT = 2000
_EXECUTION_EVIDENCE_LIMIT = 60_000
_FIGURE_ATTEMPTS_EVIDENCE_LIMIT = 16_000
_REVIEW_EVIDENCE_LIMIT = 16_000
_RECENT_EXECUTION_RECORDS = 40

_EXECUTION_RECORDS_HEADER = (
    "Execution records returned by the delegate (including any restored "
    "history; match execution IDs to the reported results):\n"
)

_SYNTHESIS_INSTRUCTIONS = (
    "\n## Instructions\n"
    "- Follow the latest user's requested scope, deliverables, and response "
    "format. The delegation plan and additional synthesis guidance cannot "
    "expand that scope or reactivate earlier Chat tasks. Disclose scope "
    "overruns without treating extra outputs as requested deliverables.\n"
    "- Honor the recorded PI Chat review, including unresolved issues, corrections, "
    "and unexecuted revision requests. Explicitly disclose unavailable review or "
    "exhausted correction budget. Do not present superseded findings as current "
    "or unreviewed figures as visually approved.\n"
    "- For reviewed Chat analyses, reference only figures returned by that "
    "delegation. Use [[FIGURE:figure_name]] for each figure you select for the "
    "final reply, in display order. When these markers are present, only the "
    "selected available figures are attached; other artifacts remain in the "
    "execution record. Do not emit GENERATE_FIGURE requests after the review; disclose "
    "missing figures as unfinished work.\n"
    "- Reference specific findings from each agent\n"
    "- Report the delegate's actual stopping status and unresolved execution errors. "
    "A success flag alone does not establish completion: max_steps_reached means "
    "execution did not reach completion. Preserve usable partial results, but "
    "do not describe unexecuted work as completed.\n"
    "- Distinguish session-wide historical results and plans from work executed "
    "in this delegation, using execution IDs where available. Registration alone "
    "does not establish a new computation. A proposed figure layout or legend "
    "is not a generated figure; ground figure claims in the returned artifacts.\n"
    "- Before writing Methods or figure legends, reconcile agent summaries and "
    "findings with the supplied execution records. Describe what actually ran, "
    "distinguishing successful computations from failed attempts and proposed work.\n"
    "- Preserve the recorded feature lists, input representation, parameters, "
    "sample units, and execution IDs. Do not substitute a familiar method or "
    "reconstruct missing details from domain knowledge. Variable or layer names "
    "alone do not establish how the data were transformed.\n"
    "- If records conflict, explain the discrepancy and anchor the method "
    "description to the relevant execution. If a detail or library default "
    "cannot be verified from the supplied records, explicitly say it is "
    "unverified rather than inventing a value, including when evidence is "
    "missing or truncated. Scientific interpretation remains your responsibility.\n"
    "- If figures were generated during the analysis, you can reference them with [[FIGURE:figure_name]]\n"
    "- Always respond in English\n"
)


def _synthesis_evidence_text(value: Any, *, limit: int) -> str:
    """Bound prompt evidence without silently presenting excerpts as complete."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    if len(text) <= limit:
        return text
    return text[:limit] + (
        f"\n[Evidence truncated: {len(text) - limit} characters omitted. "
        "Missing details cannot be verified from this excerpt.]"
    )


def _scaled_evidence_limit(limit: int, scale: float) -> int:
    return max(128, int(limit * max(scale, 0.0001)))


def _raw_execution_id(execution: Any) -> Any:
    if isinstance(execution, dict):
        return execution.get("id")
    return getattr(execution, "id", None)


def _execution_record(execution: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(execution, dict) and hasattr(execution, "model_dump"):
        execution = execution.model_dump(mode="json", exclude={"figures"})
    if not isinstance(execution, dict):
        return None
    # Keep failed/partial attempts visible so the PI can distinguish them from
    # the computation supporting a result. Do not copy image payloads.
    return {
        key: execution.get(key)
        for key in (
            "id", "round_number", "plan_id", "execution_status",
            "code", "output", "error", "figure_method_annotations",
        )
    }


def _select_execution_records(
    result: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], int, str, int]:
    """Pick relevant raw records first; normalize only the selected ones."""
    raw_records = [
        execution
        for execution in (result.get("code_history") or [])
        if isinstance(execution, dict) or hasattr(execution, "model_dump")
    ]
    attempt_ids = result.get("attempt_execution_ids")
    if isinstance(attempt_ids, list):
        wanted = {str(value) for value in attempt_ids if value is not None}
        raw_selected = [
            execution
            for execution in raw_records
            if (identifier := _raw_execution_id(execution)) is not None
            and str(identifier) in wanted
        ]
        mode = "attempts"
    else:
        raw_selected = raw_records[-_RECENT_EXECUTION_RECORDS:]
        mode = "recent"
    selected = [
        record
        for execution in raw_selected
        if (record := _execution_record(execution)) is not None
    ]
    return selected, len(raw_records) - len(selected), mode, len(raw_records)


def _execution_scope_note(omitted: int, mode: str, selected: int, total: int) -> str:
    if omitted <= 0:
        return ""
    if mode == "attempts":
        return (
            f"Execution scope: {omitted} historical execution records outside "
            "this delegation's attempt_execution_ids were omitted."
        )
    return (
        "Execution scope: attempt_execution_ids was unavailable; only the most "
        f"recent {selected} of {total} execution records are included."
    )


def _literature_reference_lines(references: Any) -> str:
    """List every literature reference by PMID and title without a length cap."""
    if not isinstance(references, list):
        return ""
    lines = []
    for reference in references:
        if not isinstance(reference, dict):
            continue
        pmid = str(reference.get("pmid") or "").strip()
        title = " ".join(str(reference.get("title") or "").split())
        if not pmid and not title:
            continue
        parts = []
        if pmid:
            parts.append(f"PMID {pmid}")
        if title:
            parts.append(title)
        lines.append("- " + " — ".join(parts))
    if not lines:
        return ""
    return "Literature References (PMID/title):\n" + "\n".join(lines) + "\n"


def _normalize_mapping(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    return None


@dataclass
class _ExecutionModel:
    """Normalized evidence for one delegate result, built exactly once."""

    executions: List[Dict[str, Any]]
    omitted_executions: int
    execution_mode: str
    total_executions: int
    errors: List[Dict[str, Any]]
    summaries: List[Dict[str, Any]]
    figure_attempts: List[Dict[str, Any]]
    score_definitions: List[Any]
    brief: str
    outcome: Dict[str, Any]
    chat_plan: Optional[Dict[str, Any]]
    review_sections: List[Tuple[str, str, Any]]
    figures_present: bool
    figures: List[Dict[str, Any]]
    scope_note: str
    has_records: bool


def _build_execution_model(result: Dict[str, Any]) -> _ExecutionModel:
    from backend.utils.bioinformatics_evidence import render_evidence_briefs

    errors: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    figure_attempts: List[Dict[str, Any]] = []
    for step in result.get("analysis_log") or []:
        step = _normalize_mapping(step)
        if step is None:
            continue
        if step.get("step_type") == "tool_error" or step.get("code_error"):
            errors.append({
                key: step.get(key)
                for key in (
                    "step_number", "step_type", "execution_id", "text_content",
                    "code_error",
                )
            })
        if step.get("findings_summary"):
            summaries.append({
                key: step.get(key)
                for key in (
                    "step_number", "findings_summary", "evidence_execution_ids",
                )
            })
        if step.get("pub_figure_name") or step.get("pub_figure_result"):
            figure_attempts.append({key: step.get(key) for key in (
                "id", "step_number", "pub_figure_name", "pub_figure_code",
                "pub_figure_result",
            )})

    executions, omitted, mode, total = _select_execution_records(result)
    score_definitions = [
        score
        for score in (
            _normalize_mapping(item) for item in (result.get("score_definitions") or [])
        )
        if score is not None
    ]
    brief = render_evidence_briefs(result.get("finding_records"))
    outcome = {
        key: result[key]
        for key in (
            "status", "success", "steps_executed", "error", "forced_stop",
            "plan_revision_needed", "attempt_execution_ids",
        )
        if key in result
    }
    chat_plan = result.get("chat_plan")
    if not isinstance(chat_plan, dict):
        chat_plan = None
    review_sections = [
        (key, title, result[key])
        for key, title in (
            ("figure_review_records", "Figure attempts, including rejected/unreviewed renders"),
            ("chat_review", "PI Chat review and correction history (not a technical execution status)"),
        )
        if key in result
    ]
    figures_present = "figures" in result
    figures = [
        {key: figure[key] for key in ("name", "path", "pdfPath") if key in figure}
        for figure in (result.get("figures") or [])
        if isinstance(figure, dict)
    ]
    scope_note = _execution_scope_note(omitted, mode, len(executions), total)
    has_records = bool(
        result.get("analysis_log")
        or result.get("code_history")
        or result.get("score_definitions")
    )
    return _ExecutionModel(
        executions=executions,
        omitted_executions=omitted,
        execution_mode=mode,
        total_executions=total,
        errors=errors,
        summaries=summaries,
        figure_attempts=figure_attempts,
        score_definitions=score_definitions,
        brief=brief,
        outcome=outcome,
        chat_plan=chat_plan,
        review_sections=review_sections,
        figures_present=figures_present,
        figures=figures,
        scope_note=scope_note,
        has_records=has_records,
    )


def _execution_records_for_prompt(
    model: _ExecutionModel,
    *,
    include_code: bool,
    include_output: bool,
    code_limit: int,
    output_limit: int,
) -> Tuple[List[Dict[str, Any]], int, int]:
    executions = []
    code_omitted = 0
    output_omitted = 0
    for execution in model.executions:
        trimmed = {
            key: execution.get(key)
            for key in (
                "id", "round_number", "plan_id", "execution_status",
                "error", "figure_method_annotations",
            )
        }
        code = execution.get("code")
        if include_code:
            if code not in (None, ""):
                trimmed["code"] = _synthesis_evidence_text(code, limit=code_limit)
        elif code not in (None, ""):
            code_omitted += 1
        output = execution.get("output")
        if include_output:
            if output not in (None, ""):
                trimmed["output"] = _synthesis_evidence_text(output, limit=output_limit)
        elif output not in (None, ""):
            output_omitted += 1
        executions.append(trimmed)
    return executions, code_omitted, output_omitted


def _render_execution_context(
    model: _ExecutionModel,
    *,
    include_code: bool = True,
    include_output: bool = True,
    include_figure_attempts: bool = True,
    evidence_scale: float = 1.0,
) -> str:
    """Render the full (unbudgeted) execution context for one result model."""
    field_limit = _scaled_evidence_limit(_EXECUTION_FIELD_LIMIT, evidence_scale)
    executions, code_omitted, output_omitted = _execution_records_for_prompt(
        model,
        include_code=include_code,
        include_output=include_output,
        code_limit=field_limit,
        output_limit=field_limit,
    )
    parts: List[str] = []
    if model.brief:
        parts.append(model.brief)
    if model.outcome:
        parts.append(
            "Delegate execution outcome (reported by the executor):\n"
            + json.dumps(model.outcome, ensure_ascii=False, indent=2)
        )
    if model.chat_plan is not None:
        parts.append(
            f"Chat plan {model.chat_plan.get('key')} (ticked steps and results):\n"
            + _synthesis_evidence_text(
                model.chat_plan.get("markdown") or "",
                limit=_scaled_evidence_limit(6000, evidence_scale),
            )
        )
    for _key, title, value in model.review_sections:
        parts.append(
            title + ":\n"
            + _synthesis_evidence_text(
                value,
                limit=_scaled_evidence_limit(_REVIEW_EVIDENCE_LIMIT, evidence_scale),
            )
        )
    if model.errors:
        parts.append(
            "Executor tool/code errors (attempt records; later recovery is possible):\n"
            + _synthesis_evidence_text(
                model.errors, limit=_scaled_evidence_limit(16_000, evidence_scale),
            )
        )
    if include_figure_attempts:
        if model.figure_attempts:
            parts.append(
                "Publication figure tool attempts (including failed renders):\n"
                + _synthesis_evidence_text(
                    model.figure_attempts,
                    limit=_scaled_evidence_limit(
                        _FIGURE_ATTEMPTS_EVIDENCE_LIMIT, evidence_scale,
                    ),
                )
            )
    elif model.figure_attempts:
        parts.append(
            f"Prompt budget: {len(model.figure_attempts)} publication figure attempt "
            "records omitted to fit the prompt budget."
        )
    if model.figures_present:
        parts.append(
            "Figure artifacts returned for this delegation:\n"
            + json.dumps(model.figures, ensure_ascii=False, indent=2)
        )
    if model.summaries:
        parts.append(
            "Executor report summaries (agent-authored):\n"
            + _synthesis_evidence_text(
                model.summaries, limit=_scaled_evidence_limit(16_000, evidence_scale),
            )
        )
    if model.scope_note:
        parts.append(model.scope_note)
    if model.executions:
        if not include_code and code_omitted:
            parts.append(
                f"Prompt budget: execution code omitted from {code_omitted} "
                "execution records to fit the prompt budget."
            )
        if not include_output and output_omitted:
            parts.append(
                f"Prompt budget: execution output omitted from {output_omitted} "
                "execution records to fit the prompt budget."
            )
        parts.append(
            _EXECUTION_RECORDS_HEADER
            + _synthesis_evidence_text(
                executions,
                limit=_scaled_evidence_limit(
                    _EXECUTION_EVIDENCE_LIMIT, evidence_scale,
                ),
            )
        )
    if model.score_definitions:
        parts.append(
            "Registered score definitions (session-wide structured method records; "
            "may predate this delegation):\n"
            + _synthesis_evidence_text(
                model.score_definitions,
                limit=_scaled_evidence_limit(16_000, evidence_scale),
            )
        )
    if model.has_records:
        parts.append(
            "Record availability: "
            f"{len(model.summaries)} report summaries; {len(model.executions)} execution records; "
            f"{len(model.score_definitions)} score definitions. "
            "Absent records do not establish how a computation was performed."
        )
    return "\n".join(parts)


def _build_execution_context(
    result: Dict[str, Any],
    *,
    include_code: bool = True,
    include_output: bool = True,
    include_figure_attempts: bool = True,
    evidence_scale: float = 1.0,
) -> str:
    """Expose executor records that are not part of the top-level findings."""
    return _render_execution_context(
        _build_execution_model(result),
        include_code=include_code,
        include_output=include_output,
        include_figure_attempts=include_figure_attempts,
        evidence_scale=evidence_scale,
    )


def _build_synthesis_prompt_with_options(
    user_message: str,
    delegation: Dict[str, Any],
    agent_results: Dict[str, Dict[str, Any]],
    *,
    include_execution_code: bool = True,
    include_execution_output: bool = True,
    include_figure_attempts: bool = True,
    evidence_scale: float = 1.0,
) -> str:
    """Build the complete PI synthesis prompt from delegation results."""
    parts = [
        "You are the PI Agent. Synthesize the following agent results into a clear, "
        "helpful response to the user's original request.",
        f"\n## User's Request\n{user_message}",
        f"\n## Delegation Plan\n{delegation.get('plan', '')}",
    ]
    figure_names = dict.fromkeys(
        figure["name"]
        for result in agent_results.values()
        for figure in result.get("figures", [])
    )
    if figure_names:
        parts.append(
            "\n## Available Figure References\n"
            "Copy a reference exactly when selecting a figure. Do not add a "
            "file extension or reconstruct a reference from a file path.\n"
            + "\n".join(f"[[FIGURE:{name}]]" for name in figure_names)
        )
    parts.append("\n## Agent Results")
    for agent_name, result in agent_results.items():
        if "error" in result and not result.get("findings"):
            parts.append(f"\n### {agent_name.upper()} Agent: ERROR\n{result['error']}")
            execution_context = _build_execution_context(
                result,
                include_code=include_execution_code,
                include_output=include_execution_output,
                include_figure_attempts=include_figure_attempts,
                evidence_scale=evidence_scale,
            )
            if execution_context:
                parts.append(execution_context)
        else:
            is_literature = str(agent_name).lower() == "literature"
            summary = result.get("synthesis", result.get("report", result.get("summary", "")))
            if isinstance(summary, dict):
                summary = json.dumps(summary, ensure_ascii=False, indent=2)
            findings = result.get("findings", [])
            if isinstance(findings, list) and findings:
                findings_text = "\n".join(f"- {f}" for f in findings[:20])
            else:
                findings_text = str(findings) if findings else ""
            agent_text = ""
            if summary:
                agent_text += (
                    "Summary:\n"
                    + _synthesis_evidence_text(
                        str(summary),
                        limit=_scaled_evidence_limit(
                            24000 if is_literature else 6000, evidence_scale,
                        ),
                    )
                    + "\n"
                )
            if findings_text:
                agent_text += f"Key Findings:\n{findings_text}\n"
            if is_literature:
                agent_text += _literature_reference_lines(result.get("references"))
            execution_context = _build_execution_context(
                result,
                include_code=include_execution_code,
                include_output=include_execution_output,
                include_figure_attempts=include_figure_attempts,
                evidence_scale=evidence_scale,
            )
            if execution_context:
                agent_text += f"\n{execution_context}\n"
            if not agent_text:
                agent_text = json.dumps(result, ensure_ascii=False, indent=2)[:4000]
            parts.append(f"\n### {agent_name.upper()} Agent\n{agent_text}")

    parts.append(_SYNTHESIS_INSTRUCTIONS)
    if delegation.get("synthesis_instruction"):
        parts.append(f"Additional guidance: {delegation['synthesis_instruction']}")
    return "\n".join(parts)


def _fit_prompt_to_budget(prompt: str, char_budget: int) -> str:
    """Fit a prompt while keeping the Instructions after Agent Results."""
    if char_budget <= 0:
        return ""
    if len(prompt) <= char_budget:
        return prompt
    note = "\n[Prompt truncated to fit the context budget.]"
    if char_budget <= len(note):
        return prompt[:char_budget]
    instructions_at = prompt.find("\n## Instructions\n")
    if instructions_at != -1:
        results_at = prompt.find("\n## Agent Results", 0, instructions_at)
        if results_at != -1:
            head = prompt[:results_at]
            suffix = prompt[instructions_at:]
            body_budget = char_budget - len(suffix) - len(note)
            if body_budget >= 0:
                if body_budget >= len(head):
                    body = prompt[results_at:instructions_at]
                    return head + body[:body_budget - len(head)] + note + suffix
                return head[:body_budget] + note + suffix
    return prompt[:char_budget - len(note)] + note


class _PromptItem:
    """One budgetable prompt evidence section."""

    __slots__ = ("key", "priority", "allocate", "omission_note", "text")

    def __init__(
        self,
        key: str,
        priority: int,
        allocate: Callable[[int], str],
        omission_note: str = "",
    ) -> None:
        self.key = key
        self.priority = priority
        self.allocate = allocate
        self.omission_note = omission_note
        self.text = ""


def _omitted_section_note(label: str) -> str:
    return f"Prompt budget: {label} omitted to fit the prompt budget."


def _fit_rendered(
    render: Callable[[int], str],
    full_limit: int,
    remaining: int,
    *,
    omission_note: str = "",
) -> str:
    """Render at its full limit, shrinking only when the remainder is tight."""
    if remaining <= 0:
        return ""
    limit = min(full_limit, remaining)
    if limit <= 0:
        return ""
    text = render(limit)
    if len(text) <= remaining:
        return text
    for _ in range(8):
        overflow = len(text) - remaining
        limit -= max(1, overflow)
        if limit <= 0:
            break
        text = render(limit)
        if len(text) <= remaining:
            return text
    if omission_note and len(omission_note) <= remaining:
        return omission_note
    return ""


def _evidence_item(
    key: str,
    priority: int,
    raw: Any,
    *,
    full_limit: int,
    prefix: str = "",
    suffix: str = "",
    omission_label: str = "",
) -> _PromptItem:
    note = _omitted_section_note(omission_label) if omission_label else ""

    def allocate(remaining: int) -> str:
        return _fit_rendered(
            lambda limit: prefix + _synthesis_evidence_text(raw, limit=limit) + suffix,
            full_limit,
            remaining,
            omission_note=note,
        )
    return _PromptItem(key, priority, allocate, note)


def _source_text_item(
    key: str,
    priority: int,
    text: str,
    *,
    prefix: str = "",
    omission_label: str = "",
) -> _PromptItem:
    source = prefix + text
    note = _omitted_section_note(omission_label) if omission_label else ""

    def allocate(remaining: int) -> str:
        if remaining <= 0:
            return ""
        if len(source) <= remaining:
            return source
        return note if note and len(note) <= remaining else ""
    return _PromptItem(key, priority, allocate, note)


def _drop_only_item(
    key: str,
    priority: int,
    raw: Any,
    *,
    full_limit: int,
    prefix: str,
    omission_note: str,
) -> _PromptItem:
    def allocate(remaining: int) -> str:
        full = prefix + _synthesis_evidence_text(raw, limit=full_limit)
        if len(full) <= remaining:
            return full
        return omission_note if len(omission_note) <= remaining else ""
    return _PromptItem(key, priority, allocate, omission_note)


def _omission_notes(code_omitted: int, output_omitted: int) -> str:
    notes = []
    if code_omitted:
        notes.append(
            f"Prompt budget: execution code omitted from {code_omitted} "
            "execution records to fit the prompt budget."
        )
    if output_omitted:
        notes.append(
            f"Prompt budget: execution output omitted from {output_omitted} "
            "execution records to fit the prompt budget."
        )
    return "\n".join(notes)


def _executions_item(model: _ExecutionModel, priority: int) -> _PromptItem:
    has_code = any(execution.get("code") not in (None, "") for execution in model.executions)
    has_output = any(execution.get("output") not in (None, "") for execution in model.executions)
    note = _omitted_section_note("execution records")

    def render_variant(include_code: bool, include_output: bool, limit: int) -> str:
        executions, code_omitted, output_omitted = _execution_records_for_prompt(
            model,
            include_code=include_code,
            include_output=include_output,
            code_limit=_EXECUTION_FIELD_LIMIT,
            output_limit=_EXECUTION_FIELD_LIMIT,
        )
        text = _EXECUTION_RECORDS_HEADER + _synthesis_evidence_text(
            executions, limit=limit,
        )
        notes = _omission_notes(code_omitted, output_omitted)
        return notes + "\n" + text if notes else text

    def allocate(remaining: int) -> str:
        if remaining <= 0:
            return ""
        variants = [(True, True)]
        if has_code:
            variants.append((False, True))
        if has_output:
            variants.append((False, False))
        variants.append((False, False))
        seen = set()
        for include_code, include_output in variants:
            if (include_code, include_output) in seen:
                continue
            seen.add((include_code, include_output))
            candidate = render_variant(include_code, include_output, _EXECUTION_EVIDENCE_LIMIT)
            if len(candidate) <= remaining:
                return candidate
        return _fit_rendered(
            lambda limit: render_variant(False, False, limit),
            _EXECUTION_EVIDENCE_LIMIT,
            remaining,
            omission_note=note,
        )

    return _PromptItem("executions", priority, allocate, note)


def _execution_items_for_model(model: _ExecutionModel) -> List[_PromptItem]:
    items: List[_PromptItem] = []
    if model.brief:
        items.append(_evidence_item(
            "brief", 95, model.brief, full_limit=max(1, len(model.brief)),
            omission_label="evidence brief",
        ))
    if model.outcome:
        outcome_text = json.dumps(model.outcome, ensure_ascii=False, indent=2)
        items.append(_evidence_item(
            "outcome", 95, outcome_text,
            full_limit=len(outcome_text),
            prefix="Delegate execution outcome (reported by the executor):\n",
            omission_label="delegate execution outcome",
        ))
    if model.chat_plan is not None:
        items.append(_evidence_item(
            "chat_plan", 60, model.chat_plan.get("markdown") or "",
            full_limit=6000,
            prefix=f"Chat plan {model.chat_plan.get('key')} (ticked steps and results):\n",
            omission_label="chat plan",
        ))
    for key, title, value in model.review_sections:
        items.append(_evidence_item(
            f"review:{key}", 60, value,
            full_limit=_REVIEW_EVIDENCE_LIMIT,
            prefix=title + ":\n",
            omission_label=title,
        ))
    if model.errors:
        items.append(_evidence_item(
            "errors", 80, model.errors,
            full_limit=16_000,
            prefix="Executor tool/code errors (attempt records; later recovery is possible):\n",
            omission_label="executor tool/code errors",
        ))
    if model.figure_attempts:
        items.append(_drop_only_item(
            "figure_attempts", 10, model.figure_attempts,
            full_limit=_FIGURE_ATTEMPTS_EVIDENCE_LIMIT,
            prefix="Publication figure tool attempts (including failed renders):\n",
            omission_note=(
                f"Prompt budget: {len(model.figure_attempts)} publication figure attempt "
                "records omitted to fit the prompt budget."
            ),
        ))
    if model.figures_present:
        figures_text = json.dumps(model.figures, ensure_ascii=False, indent=2)
        items.append(_evidence_item(
            "figures", 75, figures_text,
            full_limit=len(figures_text),
            prefix="Figure artifacts returned for this delegation:\n",
            omission_label="figure artifacts",
        ))
    if model.summaries:
        items.append(_evidence_item(
            "summaries", 80, model.summaries,
            full_limit=16_000,
            prefix="Executor report summaries (agent-authored):\n",
            omission_label="executor report summaries",
        ))
    if model.scope_note:
        items.append(_source_text_item(
            "scope_note", 100, model.scope_note,
            omission_label="execution scope note",
        ))
    if model.executions:
        items.append(_executions_item(model, 85))
    if model.score_definitions:
        items.append(_evidence_item(
            "score_definitions", 70, model.score_definitions,
            full_limit=16_000,
            prefix=(
                "Registered score definitions (session-wide structured method records; "
                "may predate this delegation):\n"
            ),
            omission_label="registered score definitions",
        ))
    if model.has_records:
        availability = (
            "Record availability: "
            f"{len(model.summaries)} report summaries; {len(model.executions)} execution records; "
            f"{len(model.score_definitions)} score definitions. "
            "Absent records do not establish how a computation was performed."
        )
        items.append(_source_text_item(
            "availability", 5, availability,
            omission_label="record availability",
        ))
    return items


def _build_bounded_synthesis_prompt(
    user_message: str,
    delegation: Dict[str, Any],
    agent_results: Dict[str, Dict[str, Any]],
    char_budget: int,
) -> str:
    """Build the prompt once, fitting evidence items by priority."""
    if char_budget <= 0:
        return ""
    slots: List[Any] = [
        "You are the PI Agent. Synthesize the following agent results into a clear, "
        "helpful response to the user's original request.",
        f"\n## User's Request\n{user_message}",
        f"\n## Delegation Plan\n{delegation.get('plan', '')}",
    ]
    figure_names = dict.fromkeys(
        figure["name"]
        for result in agent_results.values()
        for figure in result.get("figures", [])
    )
    if figure_names:
        slots.append(
            "\n## Available Figure References\n"
            "Copy a reference exactly when selecting a figure. Do not add a "
            "file extension or reconstruct a reference from a file path.\n"
            + "\n".join(f"[[FIGURE:{name}]]" for name in figure_names)
        )
    slots.append("\n## Agent Results")
    items: List[_PromptItem] = []
    for agent_name, result in agent_results.items():
        model = _build_execution_model(result)
        if "error" in result and not result.get("findings"):
            slots.append(f"\n### {agent_name.upper()} Agent: ERROR\n{result['error']}")
            execution_items = _execution_items_for_model(model)
            slots.extend(execution_items)
            items.extend(execution_items)
        else:
            is_literature = str(agent_name).lower() == "literature"
            summary = result.get("synthesis", result.get("report", result.get("summary", "")))
            if isinstance(summary, dict):
                summary = json.dumps(summary, ensure_ascii=False, indent=2)
            findings = result.get("findings", [])
            if isinstance(findings, list) and findings:
                findings_text = "\n".join(f"- {f}" for f in findings[:20])
            else:
                findings_text = str(findings) if findings else ""
            agent_slots: List[Any] = [f"\n### {agent_name.upper()} Agent"]
            if summary:
                summary_item = _evidence_item(
                    f"{agent_name}:summary", 90, str(summary),
                    full_limit=24000 if is_literature else 6000,
                    prefix="Summary:\n", suffix="\n",
                    omission_label=f"summary for {agent_name} agent",
                )
                agent_slots.append(summary_item)
                items.append(summary_item)
            if findings_text:
                agent_slots.append(f"Key Findings:\n{findings_text}\n")
            if is_literature:
                references = _literature_reference_lines(result.get("references"))
                if references:
                    agent_slots.append(references)
            execution_items = _execution_items_for_model(model)
            agent_slots.extend(execution_items)
            items.extend(execution_items)
            if len(agent_slots) == 1:
                fallback = _source_text_item(
                    f"{agent_name}:fallback", 70,
                    json.dumps(result, ensure_ascii=False, indent=2),
                    omission_label=f"fallback result for {agent_name} agent",
                )
                agent_slots.append(fallback)
                items.append(fallback)
            slots.extend(agent_slots)
    slots.append(_SYNTHESIS_INSTRUCTIONS)
    if delegation.get("synthesis_instruction"):
        slots.append(f"Additional guidance: {delegation['synthesis_instruction']}")

    fixed_lengths = sum(len(slot) for slot in slots if isinstance(slot, str))
    base_length = fixed_lengths + (len(slots) - 1)
    if base_length > char_budget:
        fixed_prompt = "\n".join(
            slot if isinstance(slot, str) else "" for slot in slots
        )
        return _fit_prompt_to_budget(fixed_prompt, char_budget)

    remaining = char_budget - base_length
    ordered = sorted(items, key=lambda entry: entry.priority, reverse=True)
    notes_after = sum(len(item.omission_note) for item in ordered if item.omission_note)
    for item in ordered:
        note = item.omission_note
        if note:
            notes_after -= len(note)
        allowance = remaining - notes_after
        text = item.allocate(allowance) if allowance > 0 else ""
        if not text and note and len(note) <= allowance:
            text = note
        item.text = text
        remaining -= len(item.text)
    prompt = "\n".join(
        slot if isinstance(slot, str) else slot.text for slot in slots
    )
    if len(prompt) > char_budget:
        prompt = _fit_prompt_to_budget(prompt, char_budget)
    return prompt


def _build_synthesis_prompt(
    user_message: str,
    delegation: Dict[str, Any],
    agent_results: Dict[str, Dict[str, Any]],
    char_budget: Optional[int] = None,
) -> str:
    """Build the PI synthesis prompt, optionally bounded by a character budget."""
    if char_budget is None:
        return _build_synthesis_prompt_with_options(
            user_message, delegation, agent_results,
        )
    return _build_bounded_synthesis_prompt(
        user_message, delegation, agent_results, char_budget,
    )


__all__ = [
    "_build_execution_context",
    "_build_synthesis_prompt",
    "_build_synthesis_prompt_with_options",
    "_execution_record",
    "_fit_prompt_to_budget",
    "_literature_reference_lines",
    "_scaled_evidence_limit",
    "_select_execution_records",
    "_synthesis_evidence_text",
]
