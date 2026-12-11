"""PI decisions on Markdown analysis plans.

The PI never owns plan text: Bioinformatics drafts it, the host owns the
checklist, and this mixin only returns a structured decision for each
boundary (review, in-flight change, end-of-run check, user feedback). Every
prompt is standalone so it can reuse the fixed prefix cache; all dynamic
content follows the prefix.
"""
import json
from typing import Any, Dict, List

from ...models.schemas import AnalysisState
from ...utils.formatting import safe_parse_json, truncate_for_llm
from ...utils.llm_client import UpstreamExhaustedError
from .planning_response import normalize_user_plan_feedback_result
from .text_plan_response import (
    normalize_end_check,
    normalize_plan_change_decision,
    normalize_text_plan_review,
)

#: Fixed instructions shared by every standalone PI text-plan call. Dynamic
#: content is appended after it, so the prefix stays cacheable.
_CACHE_PREFIX = """You are the Principal Investigator (PI) of a biomedical data-analysis platform.
You review and steer the bioinformatics Markdown analysis plan. The host owns the
checklist format: ticked steps are executed and frozen, unticked steps may change.
Judge the plan scientifically. Answer with one JSON object only: no prose before or
after it, no code fences, and no Markdown around the JSON.
Respond in English only."""


class TextPlanMixin:
    """PI decisions for the Markdown plan workflow."""

    async def review_text_plan(
        self,
        state: AnalysisState,
        *,
        plan_markdown: str,
        stage: str,
        allow_return: bool,
        history_text: str = "",
        revision_reason: str = "",
    ) -> Dict[str, Any]:
        """Review a drafted Markdown plan and return the normalized decision.

        ``approve`` accepts the plan, ``edit`` carries the full corrected plan
        in ``markdown``, and ``return`` sends comments back for a redraft. When
        ``allow_return`` is false a return is rewritten to an approval by the
        normalizer, so the drafting loop always terminates.
        """
        history_block = ""
        if history_text.strip():
            history_block = (
                "\n\n## Earlier Plans in This Session\n"
                + truncate_for_llm(history_text, max_chars=8_000)
            )
        reason_block = ""
        if revision_reason.strip():
            reason_block = (
                "\n\n## Why the Pending Steps Are Being Revised\n"
                + truncate_for_llm(revision_reason, max_chars=4_000)
            )
        return_rule = (
            "- \"return\": send it back for a redraft with your comments.\n"
            if allow_return
            else "- \"return\" is NOT allowed now; choose \"approve\" or \"edit\".\n"
        )
        dynamic = f"""## Task
Review this Markdown analysis plan before it is shown to the user.
Plan stage: {stage or "unknown"}

## Plan
{truncate_for_llm(plan_markdown, max_chars=16_000)}{history_block}{reason_block}

## Decision Rules
- "approve": the plan is scientifically sound and executable as written.
- "edit": the plan is close; put the full corrected plan in "markdown".
{return_rule}
## Output JSON
{{"decision": "approve|edit|return", "markdown": "<full plan when editing>", "comments": "<why>"}}
Include "adata_source" only when the plan needs a different AnnData source:
{{"mode": "current|checkpoint_copy|checkpoint_branch|live_binding|promote_live"}}."""
        data = await self._text_plan_decision(dynamic, temperature=0.1)
        return normalize_text_plan_review(data, allow_return=allow_return)

    async def decide_plan_change(
        self,
        state: AnalysisState,
        *,
        plan_markdown: str,
        reason: str,
        proposal: str,
        allow_change: bool,
    ) -> Dict[str, Any]:
        """Decide whether a proposed change to the pending steps is allowed.

        Small method/parameter changes, skipping a step, or adding/removing
        pending steps are accepted or edited. A change that alters the research
        question or the plan's core goal is escalated to the user. Disagreement
        is rejected with guidance for the executor.
        """
        limit_rule = (
            ""
            if allow_change
            else "The plan revision limit is already reached: accept and edit are "
            "not available. Choose reject or escalate.\n"
        )
        dynamic = f"""## Task
Bioinformatics proposes a change while executing the approved Markdown plan.

## Current Plan
{truncate_for_llm(plan_markdown, max_chars=16_000)}

## Proposed Change
Reason: {truncate_for_llm(str(reason or ""), max_chars=2_000)}
Proposed new pending steps:
{truncate_for_llm(str(proposal or ""), max_chars=8_000)}

## Decision Rules
- "accept": the proposal is a small change to method, parameters, skipping a step,
  or adding/removing pending steps, and the plan's research question is unchanged.
  Use the proposal as the new pending steps.
- "edit": same category, but you want to adjust the proposal; put the full
  replacement pending steps in "pending_markdown".
- "reject": the proposal is not justified; the plan stays unchanged. Put your
  guidance for the executor in "guidance".
- "escalate": the change affects the research question or the plan's core goal and
  needs user approval. Explain why in "guidance".
{limit_rule}
## Output JSON
{{"decision": "accept|edit|reject|escalate", "pending_markdown": "<full replacement pending steps when accepting/editing>", "guidance": "<why or what to do next>"}}"""
        data = await self._text_plan_decision(dynamic, temperature=0.1)
        return normalize_plan_change_decision(data, allow_change=allow_change)

    async def end_of_run_check(
        self,
        state: AnalysisState,
        *,
        plan_markdown: str,
        findings: List[str],
        observations: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Decide whether the finished executor run must continue once more.

        ``continue`` is reserved for a missing critical step or figure that
        makes this round's conclusion untenable; it may append at most 5 new
        steps (or request the remaining pending steps again). Everything else
        accepts the run as complete.
        """
        findings_text = truncate_for_llm(
            "\n".join(f"- {item}" for item in list(findings or [])),
            max_chars=6_000,
        ) or "(none recorded)"
        observations_text = truncate_for_llm(
            json.dumps(list(observations or []), indent=2, default=str),
            max_chars=4_000,
        ) or "(none recorded)"
        dynamic = f"""## Task
The executor has finished this run of the approved Markdown plan. Decide whether
the plan's round can end or must run one bounded continuation.

## Plan (with recorded step results)
{truncate_for_llm(plan_markdown, max_chars=16_000)}

## Findings Reported
{findings_text}

## Non-blocking Observations Recorded at Report Time
{observations_text}

## Decision Rules
- "accept": the executed steps support this round's conclusion; end the plan.
- "continue": a missing critical step or figure makes this round's conclusion
  untenable, and one more bounded run can fix that. Put the additional steps in
  "new_steps" as a numbered Markdown list of at most 5 steps, and a one-line
  reason in "note". Put "new_steps" empty only when the remaining unticked steps
  themselves are the missing work.
- Prefer "accept" whenever the conclusion is supported; do not continue merely to
  polish results or add nice-to-have figures.
## Output JSON
{{"decision": "accept|continue", "new_steps": "<numbered Markdown list, at most 5 steps>", "note": "<one-line reason>"}}"""
        data = await self._text_plan_decision(dynamic, temperature=0.1)
        return normalize_end_check(data)

    async def interpret_user_plan_feedback(
        self,
        *,
        user_input: str,
        plan_markdown: str,
    ) -> Dict[str, Any]:
        """Interpret feedback a user left on the Markdown plan under review.

        Same shape and rules as the legacy structured-plan feedback parser:
        ``intent`` is confirm/modify/unclear and ``action`` is
        proceed_to_execution/revise_with_bioinfo/clarify_with_user, with the
        Markdown plan standing in for the plan summary.
        """
        dynamic = f"""## Task
A user has reviewed a bioinformatics analysis plan and provided feedback.

## Plan
{truncate_for_llm(plan_markdown, max_chars=16_000)}

## User's Feedback
{truncate_for_llm(str(user_input or ""), max_chars=4_000)}

## Your Task
First determine the user's INTENT:
- "confirm": explicitly approves the plan or says to proceed/start.
- "modify": wants specific changes to the plan.
- "unclear": cannot confidently tell approval from a change request.

Then decide the ACTION:
- confirm -> "proceed_to_execution", no bioinformatics dialogue needed.
- modify -> "revise_with_bioinfo", put a summary of the requested changes in
  "guidance_for_bioinfo".
- unclear -> "clarify_with_user", put one question in "clarification_question".

Rules:
- Any "yes/go ahead/proceed/start/execute" means confirm.
- Only classify as modify when the user gives specific change requests.
- Only classify as unclear when genuinely ambiguous.
## Output JSON
{{"intent": "confirm|modify|unclear", "action": "proceed_to_execution|revise_with_bioinfo|clarify_with_user", "guidance_for_bioinfo": "<changes, only for revise_with_bioinfo>", "clarification_question": "<question, only for clarify_with_user>"}}"""
        data = await self._text_plan_decision(dynamic, temperature=0.1)
        return normalize_user_plan_feedback_result(
            data, user_input=user_input
        )

    async def _text_plan_decision(
        self, dynamic: str, *, temperature: float
    ) -> Dict[str, Any]:
        """Send one standalone PI prompt and return its JSON object.

        Parse failures are a typed operation-local error: the caller's workflow
        decides whether to retry, skip, or terminate.
        """
        prompt = f"{_CACHE_PREFIX}\n\n{dynamic.strip()}\n\nRespond in English only."
        response = await self.chat_without_history(
            prompt,
            temperature=temperature,
            cache_prefix=_CACHE_PREFIX,
        )
        data = safe_parse_json(response)
        if not isinstance(data, dict):
            raise UpstreamExhaustedError(
                "PI text-plan decision did not return readable JSON.",
                agent_name="pi",
                model=self.model,
                failure_kind="parse_error",
            )
        return data
