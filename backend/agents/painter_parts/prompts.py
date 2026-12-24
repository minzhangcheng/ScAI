"""Painter generation/revision prompt construction with one shared budget.

Both operations previously assembled a prompt and then tried to rescue an
over-budget request by cutting characters off the tail.  That could remove the
scientific evidence boundary or a must-fix item while keeping optional prose.
This module counts the required parts first (system constraint, evidence
boundary, must-fix items and output constraints), then fills optional parts in
whole paragraphs, and finally verifies the exact text that will be sent.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

from backend.utils.context_budget import PROMPT_CHARS_PER_TOKEN

from .evidence_context import build_graphic_evidence_context

logger = logging.getLogger(__name__)

DEFAULT_MAX_INPUT_TOKENS = 30_000
CHARS_PER_TOKEN = PROMPT_CHARS_PER_TOKEN
REVISION_IMAGE_TOKEN_ALLOWANCE = 300


class PainterPromptBudgetError(ValueError):
    """Raised before any model call when required prompt text cannot fit.

    ``over_budget_sections`` names the required sections that could not fit so
    the caller can report which input must be shortened rather than silently
    sending a truncated request.
    """

    def __init__(
        self,
        message: str,
        *,
        max_tokens: int,
        max_chars: int,
        over_budget_sections: Sequence[str] = (),
        required_chars: int = 0,
    ) -> None:
        super().__init__(message)
        self.max_tokens = max_tokens
        self.max_chars = max_chars
        self.over_budget_sections = tuple(over_budget_sections)
        self.required_chars = required_chars


@dataclass(frozen=True)
class PainterPromptPlan:
    """One validated prompt plus what was kept or trimmed."""

    text: str
    system_text: str
    max_tokens: int
    max_chars: int
    included_optional: Tuple[str, ...] = ()
    trimmed_optional: Tuple[str, ...] = ()

    @property
    def prompt(self) -> str:
        return self.text

    @property
    def full_text(self) -> str:
        return (
            f"{self.system_text}\n\n{self.text}"
            if self.system_text and self.text
            else self.system_text or self.text
        )

    @property
    def estimated_tokens(self) -> int:
        return _estimate_tokens(self.full_text)


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: len/3 for mixed CJK+English (conservative)."""
    return max(1, len(text or "") // CHARS_PER_TOKEN)


def _prompt_token_limit(facade: Any) -> int:
    """Read the PainterAgent facade's limit when bound, else the default."""
    value = globals().get("_SAFE_INPUT_TOKEN_LIMIT")
    if isinstance(value, int) and value > 0:
        return value
    return DEFAULT_MAX_INPUT_TOKENS


def _split_paragraphs(text: str) -> List[str]:
    return [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", str(text or "").strip())
        if paragraph.strip()
    ]


def _fit_paragraphs(text: str, max_chars: int) -> Tuple[str, bool]:
    """Fit whole paragraphs only; never cut a paragraph mid-sentence."""
    text = str(text or "").strip()
    if len(text) <= max_chars:
        return text, False
    if max_chars <= 0:
        return "", True
    fitted: List[str] = []
    used = 0
    for paragraph in _split_paragraphs(text):
        cost = len(paragraph) + (2 if fitted else 0)
        if used + cost > max_chars:
            break
        fitted.append(paragraph)
        used += cost
    return "\n\n".join(fitted), True


def _assemble_sections(
    *,
    system_text: str,
    sections: Sequence[Tuple[str, str, bool]],
    max_tokens: int,
    reserve_tokens: int = 0,
    optional_budget_order: Sequence[str] | None = None,
) -> PainterPromptPlan:
    """Assemble required sections fully and optional sections by paragraph."""
    max_tokens = max(1, int(max_tokens))
    reserve_tokens = max(0, int(reserve_tokens or 0))
    max_chars = max(1, max_tokens - reserve_tokens) * CHARS_PER_TOKEN
    system_text = str(system_text or "").strip()

    normalized = [
        (str(name), str(text or "").strip(), bool(required))
        for name, text, required in sections
    ]
    required_sections = [
        (name, text) for name, text, required in normalized if required and text
    ]
    required_user_text = "\n\n".join(text for _name, text in required_sections)
    required_total = (
        len(system_text)
        + (2 if system_text and required_user_text else 0)
        + len(required_user_text)
    )

    if required_total > max_chars:
        individually_over = [
            name
            for name, text in [("system", system_text)] + required_sections
            if text and len(text) > max_chars
        ]
        over = individually_over or [
            name
            for name, text in [("system", system_text)] + required_sections
            if text
        ]
        detail = ", ".join(
            f"{name}={len(text)}"
            for name, text in [("system", system_text)] + required_sections
            if text
        )
        raise PainterPromptBudgetError(
            "Painter prompt exceeds the "
            f"{max_tokens}-token input limit before any model call "
            f"(required text {required_total} chars > limit {max_chars} chars; "
            f"required: {detail}). Over budget: {', '.join(over)}",
            max_tokens=max_tokens,
            max_chars=max_chars,
            over_budget_sections=over,
            required_chars=required_total,
        )

    # Reserve the complete required text first.  Optional sections may only
    # consume the remainder, and they are added in whole paragraphs.
    projected = required_total
    optional_text: dict[str, str] = {}
    included_optional: List[str] = []
    trimmed_optional: List[str] = []
    optional_specs = {
        name: text for name, text, required in normalized
        if not required and text
    }
    priority = [
        name for name in (optional_budget_order or [])
        if name in optional_specs
    ]
    priority += [name for name in optional_specs if name not in priority]
    for name in priority:
        text = optional_specs[name]
        remaining = max_chars - projected - 2
        fitted, was_trimmed = (
            _fit_paragraphs(text, remaining) if remaining > 0 else ("", True)
        )
        if not fitted:
            trimmed_optional.append(name)
            continue
        optional_text[name] = fitted
        included_optional.append(name)
        projected += len(fitted) + 2
        if was_trimmed:
            trimmed_optional.append(name)

    assembled: List[str] = []
    for name, text, required in normalized:
        if required and text:
            assembled.append(text)
        elif not required and name in optional_text:
            assembled.append(optional_text[name])
    text = "\n\n".join(assembled)
    full_text = (
        f"{system_text}\n\n{text}" if system_text and text
        else system_text or text
    )
    if len(full_text) > max_chars or _estimate_tokens(full_text) > max_tokens:
        raise PainterPromptBudgetError(
            "Painter prompt exceeds the "
            f"{max_tokens}-token input limit after assembly "
            f"({_estimate_tokens(full_text)} estimated tokens > {max_tokens})",
            max_tokens=max_tokens,
            max_chars=max_chars,
            over_budget_sections=("final_prompt",),
            required_chars=len(full_text),
        )

    return PainterPromptPlan(
        text=text,
        system_text=system_text,
        max_tokens=max_tokens,
        max_chars=max_chars,
        included_optional=tuple(included_optional),
        trimmed_optional=tuple(trimmed_optional),
    )


_GRAPHIC_OUTPUT_CONSTRAINTS = """Style Requirements:
- Professional scientific illustration style suitable for journal publication
- Clean, modern design with clear visual hierarchy
- Use appropriate scientific symbols and cell/tissue representations
- Depict ONLY what the findings above actually establish. Draw from the following where
  the study supports them, and OMIT any the study did not measure — an image model will
  render whatever this prompt names, so naming an absent element fabricates a result:
  * Key cell types, tissues, or sample groups involved
  * Molecular pathways or mechanisms, where the results identify one
  * The comparison the experimental design actually made (only if it made one; do not
    draw a treatment-vs-control contrast for a study without treatment arms)
  * Key genes or markers named in the findings
- If the study is descriptive, or its main result is negative, illustrate that honestly
  rather than composing a mechanism to fill the panel
- Do not depict anything from a modality the Evidence Context does not list as analysed,
  and do not present a qualified or caveated finding, or one lacking current execution
  linkage, as though it were settled
- Include simple labels for key elements
- Avoid excessive text - focus on visual communication

The graphic abstract should tell the story of the research at a glance, highlighting the main findings and conclusions."""

_GRAPHIC_OPTIONAL_STYLE = """Optional style:
- Color scheme: Use professional, publication-appropriate colors
- Layout: Clear flow from left to right or top to bottom showing the research narrative
- Resolution and quality suitable for journal publication"""

_REVISION_OUTPUT_CONSTRAINTS = """**Instructions:**
- Look at the attached current graphic abstract image carefully
- Address ALL the feedback and critical issues listed above
- Maintain the overall scientific narrative and research story
- Keep the professional, publication-quality style
- Improve the visual communication based on the feedback
- Generate an improved version of the graphic abstract"""


def build_graphic_prompt_plan(
    facade: Any,
    state: AnalysisState,
    summary: str,
    *,
    max_tokens: int | None = None,
    system_text: str | None = None,
) -> PainterPromptPlan:
    """Build the generation prompt plan with required evidence/constraints first."""
    findings: List[str] = []
    for round_result in getattr(state, "round_results", None) or []:
        findings.extend(
            (getattr(round_result, "bioinformatics_findings", None) or [])[:3]
        )
        findings.extend(
            (getattr(round_result, "pathology_findings", None) or [])[:2]
        )

    findings_text = (
        "\n".join(f"- {finding}" for finding in findings[:8])
        if findings else "No specific findings available"
    )
    # The evidence boundary is required text: never let the bounded-context
    # helper tail-cut it.  If it cannot fit, _assemble_sections reports the
    # over-budget section before any model call.
    evidence_context = build_graphic_evidence_context(state, max_chars=None)
    initial_instruction = getattr(state, "initial_instruction", None)
    objective = (
        str(initial_instruction)
        if initial_instruction else "Biomedical research analysis"
    )
    task_core = f"""Create a professional scientific graphic abstract for a biomedical research paper.

Research Topic: {getattr(state, "name", "Biomedical research")}
Research Objective: {objective}"""

    sections = [
        ("task_core", task_core, True),
        ("task_description", f"Key Findings Summary:\n{summary}", False),
        ("required_labels", f"Main Discoveries:\n{findings_text}", False),
        (
            "evidence_boundary",
            "Evidence Context (what was measured, how firmly, and what is qualified):\n"
            f"{evidence_context}",
            True,
        ),
        ("output_constraints", _GRAPHIC_OUTPUT_CONSTRAINTS, True),
        ("optional_style", _GRAPHIC_OPTIONAL_STYLE, False),
        ("old_history", "", False),
    ]
    return _assemble_sections(
        system_text=(
            getattr(facade, "system_prompt", "") if system_text is None
            else system_text
        ) or "",
        sections=sections,
        max_tokens=max_tokens or _prompt_token_limit(facade),
        optional_budget_order=(
            "task_description", "required_labels", "optional_style",
            "old_history",
        ),
    )


def build_revision_prompt_plan(
    facade: Any,
    *,
    state: AnalysisState | None = None,
    original_prompt: str = "",
    feedback: str = "",
    suggestions: Sequence[str] | None = None,
    must_fix: Sequence[str] | None = None,
    revision_history: Sequence[dict[str, Any]] | None = None,
    max_tokens: int | None = None,
    system_text: str | None = None,
) -> PainterPromptPlan:
    """Build the revision prompt plan without reordering feedback or must-fix."""
    history_text = ""
    history = list(revision_history or [])
    if len(history) > 1:
        for entry in history[:-1]:
            if not isinstance(entry, dict):
                continue
            round_num = entry.get("round", "?")
            hist_feedback = entry.get("feedback", "")
            hist_suggestions = entry.get("suggestions", [])
            if isinstance(hist_suggestions, str):
                hist_suggestions = [hist_suggestions]
            history_text += f"\n--- Previous Round {round_num} feedback ---\n"
            history_text += f"Feedback: {hist_feedback}\n"
            if hist_suggestions:
                history_text += (
                    f"Suggestions: {'; '.join(map(str, hist_suggestions))}\n"
                )
        history_text += "\nIMPORTANT: Ensure that issues from previous rounds remain fixed.\n"

    if isinstance(suggestions, str):
        suggestions = [suggestions]
    if isinstance(must_fix, str):
        must_fix = [must_fix]
    suggestions_text = (
        "\n".join(f"- {item}" for item in suggestions) if suggestions else "None"
    )
    must_fix_text = (
        "\n".join(f"- {item}" for item in must_fix) if must_fix else "None"
    )
    evidence_context = (
        build_graphic_evidence_context(state, max_chars=None)
        if state is not None
        else "No structured evidence context is available for this figure."
    )

    sections = [
        (
            "task_description",
            f"**Original Design Intent:**\n{original_prompt}",
            False,
        ),
        ("old_history", history_text, False),
        (
            "evidence_boundary",
            "**Evidence Boundary (Evidence Context: what the findings establish "
            "and what is qualified):**\n"
            f"{evidence_context}",
            True,
        ),
        (
            "task_core",
            "Revise this graphic abstract based on the following feedback.\n\n"
            f"**Current Round Feedback:**\n{feedback}",
            True,
        ),
        (
            "required_labels",
            f"**Suggestions to address:**\n{suggestions_text}",
            False,
        ),
        (
            "optional_style",
            "**Style:** Keep the existing publication-quality visual language "
            "and palette where it still communicates the evidence accurately.",
            False,
        ),
        (
            "must_fix",
            f"**Critical issues that MUST be fixed:**\n{must_fix_text}",
            True,
        ),
        ("output_constraints", _REVISION_OUTPUT_CONSTRAINTS, True),
    ]
    return _assemble_sections(
        system_text=(
            getattr(facade, "system_prompt", "") if system_text is None
            else system_text
        ) or "",
        sections=sections,
        max_tokens=max_tokens or _prompt_token_limit(facade),
        reserve_tokens=REVISION_IMAGE_TOKEN_ALLOWANCE,
        optional_budget_order=(
            "task_description", "required_labels", "optional_style",
            "old_history",
        ),
    )


def ensure_painter_prompt_budget(
    system_text: str,
    prompt: str,
    *,
    max_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    reserve_tokens: int = 0,
) -> PainterPromptPlan:
    """Verify the exact text handed to every Painter protocol.

    Raises before a model call when the already-assembled text no longer fits
    (for example after a caller appended something).  No tail truncation is
    performed here either.
    """
    max_tokens = max(1, int(max_tokens))
    reserve_tokens = max(0, int(reserve_tokens or 0))
    max_chars = max(1, max_tokens - reserve_tokens) * CHARS_PER_TOKEN
    system_text = str(system_text or "").strip()
    prompt = str(prompt or "")
    full_text = (
        f"{system_text}\n\n{prompt}" if system_text and prompt
        else system_text or prompt
    )
    if len(full_text) > max_chars or _estimate_tokens(full_text) > max_tokens:
        raise PainterPromptBudgetError(
            "Painter prompt exceeds the "
            f"{max_tokens}-token input limit before any model call "
            f"({_estimate_tokens(full_text)} estimated tokens > {max_tokens}). "
            "Over budget: final_prompt",
            max_tokens=max_tokens,
            max_chars=max_chars,
            over_budget_sections=("final_prompt",),
            required_chars=len(full_text),
        )
    return PainterPromptPlan(
        text=prompt,
        system_text=system_text,
        max_tokens=max_tokens,
        max_chars=max_chars,
    )


def _build_graphic_prompt(
    self,
    state: AnalysisState,
    summary: str,
    *,
    max_tokens: int | None = None,
    system_text: str | None = None,
) -> str:
    """Compatibility entry point used by PainterAgent's facade."""
    plan = build_graphic_prompt_plan(
        self, state, summary, max_tokens=max_tokens, system_text=system_text
    )
    if plan.trimmed_optional:
        logger.warning(
            "[%s][Painter] Prompt optional sections trimmed to fit budget: %s",
            getattr(self, "session_id", "?"),
            ", ".join(plan.trimmed_optional),
        )
    return plan.text


def _build_revision_prompt(
    self,
    *,
    state: AnalysisState | None = None,
    original_prompt: str = "",
    feedback: str = "",
    suggestions: Sequence[str] | None = None,
    must_fix: Sequence[str] | None = None,
    revision_history: Sequence[dict[str, Any]] | None = None,
    max_tokens: int | None = None,
    system_text: str | None = None,
) -> str:
    plan = build_revision_prompt_plan(
        self,
        state=state,
        original_prompt=original_prompt,
        feedback=feedback,
        suggestions=suggestions,
        must_fix=must_fix,
        revision_history=revision_history,
        max_tokens=max_tokens,
        system_text=system_text,
    )
    if plan.trimmed_optional:
        logger.warning(
            "[%s][Painter] Revision prompt optional sections trimmed to fit "
            "budget: %s",
            getattr(self, "session_id", "?"),
            ", ".join(plan.trimmed_optional),
        )
    return plan.text


# Public aliases for callers/tests that import the constructors directly.
build_graphic_prompt = _build_graphic_prompt
build_revision_prompt = _build_revision_prompt


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )
