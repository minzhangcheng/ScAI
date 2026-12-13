"""Markdown-plan drafting dialogue with PI review (text plans, 0.69.x).

Bioinformatics drafts a Markdown checklist, the PI reviews or edits it, and the
host owns the living plan through :mod:`backend.services.plan_book`. This module
replaces the legacy JSON-plan dialogue with living PlanDoc records.

``planning_mode`` decides whether the dialogue drafts a brand-new plan, rewrites
the current draft from user feedback, or proposes new pending steps for an
already approved/executing plan. LLM failures are routed through the shared HITL
intervention gate (retry / skip / terminate).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Literal, Optional

from ...constants import LlmFailureAction
from ...models.schemas import AnalysisState, PlanDoc, TaskStatus
from ...services import plan_book, plan_runtime
from ...utils.llm_client import UpstreamExhaustedError
from ..helpers import WorkflowTerminatedError

logger = logging.getLogger(__name__)

PLANNING_NODE = "planning_dialogue"
MAX_PLAN_REVIEW_ATTEMPTS = 3
HISTORY_BUDGET_CHARS = plan_book.PROMPT_HISTORY_BUDGET_CHARS
NOTE_TEXT_CHARS = 2_000


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )


def has_pending_revision(doc: Optional[PlanDoc]) -> bool:
    """Return True when an approved/executing plan carries a staged revision."""
    if doc is None:
        return False
    return (
        bool(str(doc.pending_proposal or "").strip())
        and doc.status in ("approved", "executing")
    )


def planning_mode(
    state: Dict[str, Any], analysis_state: AnalysisState
) -> Literal["new", "user_feedback", "revision"]:
    """Return which text-planning draft the dialogue should produce."""
    doc = plan_book.active_plan_doc(analysis_state)
    if (
        doc is not None
        and doc.status in ("approved", "executing")
        and (bool(state.get("plan_revision_needed")) or has_pending_revision(doc))
    ):
        return "revision"
    feedback = str(state.get("user_plan_feedback") or "").strip()
    if (
        feedback
        and doc is not None
        and doc.status == "draft"
        and int(doc.round_number or 0)
        == int(getattr(analysis_state, "current_round", 0) or 0)
        and doc.stage == state.get("planning_stage", "full")
    ):
        return "user_feedback"
    return "new"


async def prepare_text_planning_dialogue(self, state):
    """Reset legacy history and guard the core agents.

    Returns ``None`` when the dialogue may proceed, or a partial workflow state
    the caller should return unchanged (disabled agent skipped by the user).
    """
    analysis_state = state["analysis_state"]
    reset_bioinfo_history = getattr(self.bioinformatics_agent, "reset_history", None)
    if callable(reset_bioinfo_history):
        reset_bioinfo_history()
    for agent_name in ("pi", "bioinformatics"):
        skip = await self._require_core_agent(state, agent_name, PLANNING_NODE)
        if skip is not None:
            return skip
    return None


async def run_text_planning_dialogue(self, state):
    """Draft (or redraft) the Markdown plan, then have the PI review it."""
    skipped = await prepare_text_planning_dialogue(self, state)
    if skipped is not None:
        return skipped

    analysis_state = state["analysis_state"]
    mode = planning_mode(state, analysis_state)
    doc = plan_book.active_plan_doc(analysis_state)
    revision_reason = ""
    if mode == "new":
        doc = await _draft_new_plan(self, state, analysis_state)
    elif mode == "user_feedback":
        doc = await _redraft_with_user_feedback(self, state, analysis_state, doc)
    else:
        doc, revision_reason = await _draft_revision_proposal(
            self, state, analysis_state, doc
        )

    if doc is None:
        return state
    await _review_until_accepted(
        self,
        state,
        analysis_state,
        doc,
        revision=(mode == "revision"),
        revision_reason=revision_reason,
    )
    if state.get("failed_node") == PLANNING_NODE:
        return state
    self._set_status(analysis_state, TaskStatus.RUNNING)
    return state


async def _draft_new_plan(self, state, analysis_state):
    stage = state.get("planning_stage", "full")
    plan_runtime.retire_active_plan(analysis_state)
    markdown = await _draft_markdown(self, state, analysis_state, stage=stage)
    if markdown is None:
        return None
    doc = plan_book.create_plan_doc(
        analysis_state,
        round_number=int(getattr(analysis_state, "current_round", 0) or 0) or 1,
        stage=stage,
        markdown=markdown,
        direction=str(getattr(analysis_state, "current_round_direction", "") or ""),
    )
    _append_note(doc, analysis_state, "bioinformatics", "draft", markdown)
    await self._publish_plan_update(analysis_state, doc, "created")
    return doc


async def _redraft_with_user_feedback(self, state, analysis_state, doc):
    if doc is None:
        return None
    feedback = str(state.get("user_plan_feedback") or "").strip()
    stage = state.get("planning_stage", "full")
    markdown = await _draft_markdown(
        self,
        state,
        analysis_state,
        stage=stage,
        feedback=feedback,
        current_markdown=doc.markdown,
        exclude_key=doc.key,
    )
    if markdown is None:
        return None
    plan_book.revise_draft(doc, markdown)
    _append_note(doc, analysis_state, "bioinformatics", "redraft", markdown)
    await self._publish_plan_update(analysis_state, doc, "draft_revised")
    # Only a successful redraft consumes the user's feedback.
    state["user_plan_feedback"] = None
    return doc


async def _draft_revision_proposal(self, state, analysis_state, doc):
    """Rewrite the pending revision; user review feedback takes precedence.

    Returns ``(doc, feedback)`` so the caller can pass the exact feedback that
    shaped the proposal to the PI review as ``revision_reason``.
    """
    if doc is None:
        return None, ""
    stage = state.get("planning_stage", "full")
    reason = str(doc.pending_proposal_reason or "").strip()
    if not reason:
        revision_context = state.get("plan_revision_context") or {}
        reason = str(revision_context.get("reason") or "").strip()
    if not reason:
        reason = "Execution requires a plan revision."
    user_feedback = str(state.get("user_plan_feedback") or "").strip()
    feedback = reason
    if user_feedback:
        feedback = (
            f"{reason}\n\nUser review feedback (takes precedence):\n"
            f"{user_feedback}"
        )
    current = doc.pending_proposal or plan_book.pending_markdown(doc)
    markdown = await _draft_markdown(
        self,
        state,
        analysis_state,
        stage=stage,
        feedback=feedback,
        current_markdown=current,
        frozen_markdown=_frozen_steps_markdown(doc),
        exclude_key=doc.key,
    )
    if markdown is None:
        return None, ""
    # A failed redraft keeps the feedback for the next attempt: recording the
    # note only on success keeps a recovered run from listing it twice.
    if user_feedback:
        _append_note(doc, analysis_state, "user", "feedback", user_feedback)
    doc.pending_proposal = markdown
    _append_note(doc, analysis_state, "bioinformatics", "revision", markdown)
    # Only a successful redraft consumes the user's feedback.
    state["user_plan_feedback"] = None
    return doc, feedback


async def _draft_markdown(
    self,
    state,
    analysis_state,
    *,
    stage: str,
    feedback: str = "",
    current_markdown: str = "",
    frozen_markdown: str = "",
    exclude_key: Optional[str] = None,
):
    """Call the bioinformatics planner, honoring the LLM-failure HITL gate."""
    pi_instructions = state.get("pi_instructions") or {}
    kwargs = dict(
        stage=stage,
        phase=analysis_state.analysis_phase.value,
        pi_tasks=list(pi_instructions.get("bioinformatics_tasks") or []),
        overview=str(pi_instructions.get("overview") or ""),
        previous_results=self._build_planning_context(state),
        history_text=plan_book.history_for_prompt(
            analysis_state,
            budget_chars=HISTORY_BUDGET_CHARS,
            exclude_key=exclude_key,
        ),
        feedback=feedback,
        current_markdown=current_markdown,
        frozen_markdown=frozen_markdown,
    )
    while True:
        try:
            return await self.bioinformatics_agent.draft_text_plan(
                analysis_state, **kwargs
            )
        except UpstreamExhaustedError as exc:
            action = await self._wait_for_llm_intervention(
                exc, PLANNING_NODE, analysis_state
            )
            if action == LlmFailureAction.RETRY:
                continue
            if action == LlmFailureAction.TERMINATE:
                raise WorkflowTerminatedError(
                    "User terminated text plan drafting"
                ) from exc
            await _abort_planning(self, state, analysis_state, exc)
            return None


async def _review_until_accepted(
    self, state, analysis_state, doc, *, revision: bool, revision_reason: str = ""
):
    """PI review loop: approve/edit finish it, return sends comments back."""
    stage = state.get("planning_stage", "full")
    if not revision_reason:
        revision_reason = doc.pending_proposal_reason or ""
    for attempt in range(1, MAX_PLAN_REVIEW_ATTEMPTS + 1):
        decision = await _review_once(
            self,
            state,
            analysis_state,
            doc,
            stage=stage,
            plan_markdown=doc.pending_proposal if revision else doc.markdown,
            allow_return=attempt < MAX_PLAN_REVIEW_ATTEMPTS,
            revision_reason=revision_reason,
        )
        if decision is None:
            return False
        _append_note(
            doc,
            analysis_state,
            "pi",
            decision.get("decision", ""),
            decision.get("comments", ""),
        )
        adata_source = decision.get("adata_source")
        if adata_source is not None:
            doc.adata_source = adata_source
        kind = decision.get("decision")
        if kind == "edit" and str(decision.get("markdown") or "").strip():
            if not plan_book.markdown_has_steps(decision["markdown"]):
                logger.warning(
                    "PI edit contained no checklist steps; kept the drafted plan."
                )
                _append_note(
                    doc,
                    analysis_state,
                    "pi",
                    "edit_ignored",
                    "PI edit contained no checklist steps; kept the drafted plan.",
                )
                return True
            if revision:
                doc.pending_proposal = plan_book.normalize_plan_markdown(
                    decision["markdown"]
                )
            else:
                plan_book.revise_draft(doc, decision["markdown"])
            await self._publish_plan_update(analysis_state, doc, "draft_revised")
            return True
        if kind == "approve":
            return True
        # "return": send the PI comments back as feedback and draft again.
        feedback = str(decision.get("comments") or "").strip()
        markdown = await _draft_markdown(
            self,
            state,
            analysis_state,
            stage=stage,
            feedback=feedback,
            current_markdown=doc.pending_proposal if revision else doc.markdown,
            frozen_markdown=_frozen_steps_markdown(doc) if revision else "",
            exclude_key=doc.key,
        )
        if markdown is None:
            return False
        if revision:
            doc.pending_proposal = markdown
        else:
            plan_book.revise_draft(doc, markdown)
        _append_note(doc, analysis_state, "bioinformatics", "redraft", markdown)
    return True


async def _review_once(
    self,
    state,
    analysis_state,
    doc,
    *,
    stage: str,
    plan_markdown: str,
    allow_return: bool,
    revision_reason: str,
):
    history_text = plan_book.history_for_prompt(
        analysis_state,
        budget_chars=HISTORY_BUDGET_CHARS,
        exclude_key=doc.key,
    )
    while True:
        try:
            return await self.pi_agent.review_text_plan(
                analysis_state,
                plan_markdown=plan_markdown,
                stage=stage,
                allow_return=allow_return,
                history_text=history_text,
                revision_reason=revision_reason,
            )
        except UpstreamExhaustedError as exc:
            action = await self._wait_for_llm_intervention(
                exc, PLANNING_NODE, analysis_state
            )
            if action == LlmFailureAction.RETRY:
                continue
            if action == LlmFailureAction.TERMINATE:
                raise WorkflowTerminatedError(
                    "User terminated text plan review"
                ) from exc
            await _abort_planning(self, state, analysis_state, exc)
            return None


async def _abort_planning(self, state, analysis_state, error) -> None:
    """Mark the node failed so routing sends the run to the failure branch."""
    logger.error(
        "[%s] text planning aborted after LLM failure: %s",
        getattr(self, "session_id", "?"),
        error,
    )
    state["failed_node"] = PLANNING_NODE
    state["planning_result"] = {
        "error": str(error),
        "findings": [],
        "status": "failed",
    }
    state["should_continue"] = False
    analysis_state.status = TaskStatus.FAILED
    await self._send_state_sync(analysis_state, "planning_aborted")


def _frozen_steps_markdown(doc) -> str:
    """Return only the ticked steps as a standalone steps section."""
    checked = [view for view in plan_book.parse_steps(doc.markdown) if view.checked]
    if not checked:
        return ""
    blocks = ["\n".join(view.lines) for view in checked]
    return "## Steps\n\n" + "\n\n".join(blocks)


def _append_note(
    doc, analysis_state: AnalysisState, actor: str, decision: str, text: Any
) -> None:
    doc.planning_notes.append(
        {
            "round": int(
                getattr(analysis_state, "current_round", 0) or doc.round_number
            ),
            "actor": actor,
            "decision": str(decision or ""),
            "text": str(text or "")[:NOTE_TEXT_CHARS],
        }
    )
