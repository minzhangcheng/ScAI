"""Markdown plan drafting for the bioinformatics planner.

The text-plan workflow keeps the plan itself as a Markdown checklist owned by
``backend.services.plan_book``. This mixin only asks the model for that
Markdown; normalization and splicing stay in the host. Two request shapes
exist: a full draft (including user-feedback rewrites of a draft), and an
in-flight revision that must return only the new unexecuted steps while the
already-ticked steps stay frozen.

The loaded-objects note is gated more strictly than the JSON planner's gate: it
also requires an empty current draft, because a user-feedback rewrite of an
existing draft is a revision and must not be told to re-verify a loaded object.
"""
from typing import Any, Dict, List, Optional

from ...models.schemas import AnalysisState
from ...services import plan_book
from ...services.sample_design import sequencing_design_instruction
from ...utils.formatting import truncate_for_llm
from ...utils.llm_client import UpstreamExhaustedError
from .shared import (
    _stage_guidance_text,
    build_bulk_profile_block,
    build_loaded_objects_block,
)

#: Reply appended to the same request when the first answer carried no steps.
_STEPS_REMINDER = """

Your previous response did not contain a checklist plan. Output the plan as
Markdown: a `# <title>` line, a `Goal: ...` line, a `## Steps` section, and
numbered steps such as `1. <action>` with optional `- Method:`, `- Input:`,
and `- Figures:` sub-items. Respond in English only."""

#: Shared negative instructions: the host, not the model, owns these concepts.
_FORMAT_RULES = """Format rules:
- Number the steps 1, 2, 3, ... in execution order; each step is one distinct
  analytical action.
- Name concrete methods and parameters chosen from the observed data, not from
  a fixed template.
- Carry every entity, hypothesis, and named mechanism from the research context
  into the step that tests it.
- Do NOT output JSON. Do NOT use figure_requirements or host scope fields. Do
  NOT write a "## Revisions" section; the host owns revision records.
- This session has no route to an external dataset: only the loaded data and
  the pinned reference collections are available.
- Respond in English only."""


def _history_note(history_text: str) -> str:
    text = truncate_for_llm(str(history_text or ""), max_chars=8_000).strip()
    if not text:
        return ""
    return f"\n\n## Plan History\n{text}"


def _previous_results_note(previous_results: Optional[Dict[str, Any]]) -> str:
    if not previous_results:
        return ""
    import json

    text = truncate_for_llm(
        json.dumps(previous_results, indent=2, default=str), max_chars=4_000
    )
    return f"\n\n## Previous Stage Results\n{text}"


class TextPlanningMixin:
    """Draft Markdown analysis plans for the text-plan workflow."""

    async def draft_text_plan(
        self,
        state: AnalysisState,
        *,
        stage: str,
        phase: str,
        pi_tasks: List[Any],
        overview: str,
        previous_results: Optional[Dict[str, Any]] = None,
        history_text: str = "",
        feedback: str = "",
        current_markdown: str = "",
        frozen_markdown: str = "",
    ) -> str:
        """Return raw model text for a Markdown plan (the caller normalizes it).

        With ``frozen_markdown`` empty the model writes a complete plan. With
        ``frozen_markdown`` set the model sees the executed steps verbatim and
        returns only the new unexecuted steps, so the host can splice them after
        the frozen block. A response with no parseable steps is retried once
        with a reminder before the call fails as a parse error.
        """
        tasks_text = truncate_for_llm(
            "\n".join(f"- {task}" for task in pi_tasks), max_chars=8_000
        )
        bounded_overview = truncate_for_llm(str(overview or ""), max_chars=4_000)
        data_desc = truncate_for_llm(
            state.build_experimental_design_summary(), max_chars=8_000
        )
        design_facts = sequencing_design_instruction(state)
        if design_facts:
            design_facts = "\n\n## Measured Sequencing-Design Facts\n" + design_facts
        research_context = self._research_context_block(state)
        stage_guidance = _stage_guidance_text(stage)

        # The loaded-objects note only helps the very first plan of round 1:
        # later plans may run after data was intentionally reloaded, and a
        # user-feedback rewrite of an existing draft is a revision.
        first_plan_of_round_one = (
            not frozen_markdown
            and not current_markdown.strip()
            and int(getattr(state, "current_round", 0) or 0) == 1
        )
        context_block = (
            f"\n\n## Data Context\n{data_desc}{design_facts}"
            f"{build_bulk_profile_block(state)}"
            f"{build_loaded_objects_block(state, first_plan=first_plan_of_round_one)}"
            f"{research_context}"
        )
        goals_block = (
            f"\n\n## PI's Analysis Goals\nOverview: {bounded_overview}\n\n"
            f"Tasks:\n{tasks_text}"
        )
        goal_stage_block = ""
        if stage_guidance:
            goal_stage_block = f"\n\n{stage_guidance.strip()}"
        extra_context = (
            _previous_results_note(previous_results)
            + _history_note(history_text)
        )

        if frozen_markdown:
            prompt = self._revision_prompt(
                frozen_markdown=frozen_markdown,
                current_markdown=current_markdown,
                feedback=feedback,
                start=self._next_step_number(frozen_markdown),
                context_block=context_block,
                goals_block=goals_block,
                goal_stage_block=goal_stage_block,
                extra_context=extra_context,
                phase=phase,
            )
        else:
            prompt = self._draft_prompt(
                current_markdown=current_markdown,
                feedback=feedback,
                context_block=context_block,
                goals_block=goals_block,
                goal_stage_block=goal_stage_block,
                extra_context=extra_context,
                phase=phase,
            )
            prompt += _FORMAT_RULES

        response = await self._call_planning_llm(prompt, temperature=0.3)
        if self._text_plan_has_steps(response):
            return response
        corrected = await self._call_planning_llm(
            prompt + _STEPS_REMINDER, temperature=0.3
        )
        if self._text_plan_has_steps(corrected):
            return corrected
        raise UpstreamExhaustedError(
            "Bioinformatics did not return a checklist plan.",
            agent_name="bioinformatics",
            model=self.model,
            failure_kind="parse_error",
        )

    def _draft_prompt(
        self,
        *,
        current_markdown: str,
        feedback: str,
        context_block: str,
        goals_block: str,
        goal_stage_block: str,
        extra_context: str,
        phase: str,
    ) -> str:
        heading = (
            "Revise the Markdown analysis plan below and output the complete "
            "revised plan in the same format."
            if current_markdown
            else "Write this round's analysis plan as a Markdown checklist."
        )
        feedback_block = ""
        if feedback.strip():
            feedback_block = f"\n\n## Required Changes\n{feedback.strip()}"
        current_block = ""
        if current_markdown and current_markdown.strip():
            current_block = (
                "\n\n## Current Draft Plan\n"
                + truncate_for_llm(current_markdown, max_chars=12_000)
            )
        return f"""You are the bioinformatics planner for a biomedical data-analysis platform. {heading}
Analysis phase: {phase}

## Plan Format
# <short plan title>
Goal: <what this round must deliver and why>

## Steps
1. <one analytical action>
   - Method: <library.function and the parameters that matter>
   - Input: <data or result this step consumes>
   - Figures: <the concrete figures this step must produce, or "none">\
{context_block}{goals_block}{goal_stage_block}{extra_context}{current_block}{feedback_block}
"""

    def _revision_prompt(
        self,
        *,
        frozen_markdown: str,
        current_markdown: str,
        feedback: str,
        start: int,
        context_block: str,
        goals_block: str,
        goal_stage_block: str,
        extra_context: str,
        phase: str,
    ) -> str:
        pending_block = ""
        if current_markdown and current_markdown.strip():
            pending_block = (
                "\n\n## Current Pending Steps (being replaced)\n"
                + truncate_for_llm(current_markdown, max_chars=12_000)
            )
        reason_block = ""
        if feedback.strip():
            reason_block = f"\n\n## Reason for the Revision\n{feedback.strip()}"
        return f"""You are the bioinformatics planner for a biomedical data-analysis platform.
The approved Markdown plan below is already executing. Its ticked steps are frozen: they were already run and must not be changed, renumbered, repeated, or explained again. Revise only the unexecuted part. Analysis phase: {phase}

## Frozen Steps (already executed)
{truncate_for_llm(frozen_markdown, max_chars=16_000)}\
{pending_block}{reason_block}{context_block}{goals_block}{goal_stage_block}{extra_context}

## Instructions
Write ONLY the new unexecuted steps as a numbered Markdown checklist list. Number
them so they start at {start} (`{start}. ...`). Each item is one analytical action with optional
`- Method:`, `- Input:`, and `- Figures:` sub-items. Do not repeat frozen steps.
Do not output JSON. Do not use figure_requirements or host scope fields. Do not
write a "## Revisions" section; the host owns revision records.
Respond in English only."""

    @staticmethod
    def _next_step_number(frozen_markdown: str) -> int:
        """First number available after the highest frozen step."""
        try:
            steps = plan_book.parse_steps(frozen_markdown)
        except Exception:  # defensive: malformed context must not block drafting
            return 1
        return max((step.number for step in steps), default=0) + 1

    @staticmethod
    def _text_plan_has_steps(text: str) -> bool:
        """Whether ``text`` normalizes to at least one checklist step."""
        try:
            normalized = plan_book.normalize_plan_markdown(str(text or ""))
            return bool(plan_book.parse_steps(normalized))
        except Exception:  # defensive: a malformed answer is simply retried
            return False
