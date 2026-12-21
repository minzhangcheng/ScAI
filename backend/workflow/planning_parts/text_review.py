"""Markdown-plan user review gate (text plans, 0.69.x).

The gate shows the active ``PlanDoc`` (or the preview of its pending revision),
waits for the user's approve/skip/modify action, and applies it through
:mod:`backend.services.plan_book`. It replaces the legacy JSON-plan review gate;
the wait/timeout/cleanup sequence is preserved from that gate on purpose.
"""
from __future__ import annotations

import html
import logging
from typing import Any, Dict, List

from ...constants import LlmFailureAction
from ...models.schemas import AgentType, TaskStatus
from ...services import plan_book, plan_runtime
from ...utils.llm_client import UpstreamExhaustedError
from ..helpers import WorkflowTerminatedError, set_gate_deadline, wait_with_skip_time
from .shared import resolve_plan_review_wait
from .text_dialogue import has_pending_revision

logger = logging.getLogger(__name__)

PLANNING_NODE = "planning_dialogue"
_REVIEW_GATE_NODE = "user_review_gate"
_ACTOR_LABELS = {
    "bioinformatics": "Bioinformatics",
    "pi": "PI",
    "user": "User",
}


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )


def build_text_dialogue_html(notes: List[Dict[str, Any]]) -> str:
    """Render planning notes as escaped HTML; Markdown is never interpreted."""
    parts = ['<div class="plan-dialogue">']
    for note in notes or []:
        actor = _ACTOR_LABELS.get(str(note.get("actor") or ""), "Note")
        decision = html.escape(str(note.get("decision") or ""))
        text = html.escape(str(note.get("text") or ""))
        round_no = html.escape(str(note.get("round") or ""))
        parts.append(
            '<section class="plan-dialogue-note"'
            f' data-round="{round_no}" data-actor="{html.escape(str(note.get("actor") or ""))}">'
            f"<h4>Round {round_no} &middot; {html.escape(actor)} &middot; {decision}</h4>"
            f"<p>{text}</p></section>"
        )
    parts.append("</div>")
    return "".join(parts)


async def run_text_review_gate(self, state):
    """Show the text plan, wait for the user, and apply the chosen action."""
    analysis_state = state["analysis_state"]
    doc = plan_book.active_plan_doc(analysis_state)

    if doc is None or (
        not plan_book.parse_steps(doc.markdown) and not has_pending_revision(doc)
    ):
        await _abort_review_gate(self, state, analysis_state)
        return state

    if doc.pending_proposal.strip() and not plan_book.markdown_has_steps(
        doc.pending_proposal
    ):
        # A proposal without steps cannot be shown or applied: drop it and ask
        # for a redraft instead of failing the run in replace_pending.
        logger.warning(
            "Dropped pending plan revision without checklist steps."
        )
        doc.pending_proposal = ""
        await self._send_message(
            "error",
            "The pending plan revision had no checklist steps; asking "
            "Bioinformatics to redraft it.",
            AgentType.PI,
        )
        state["plan_revision_needed"] = True
        state["plan_approved"] = False
        return state

    if doc.status in ("approved", "executing") and not has_pending_revision(doc):
        # The review action was already applied (offline approval, restore, or an
        # applied revision): bind the execution plan and re-enter execution.
        plan_runtime.bind_execution_plan(analysis_state, doc)
        state["plan_approved"] = True
        if analysis_state.status == TaskStatus.WAITING_PLAN_REVIEW:
            self._set_status(analysis_state, TaskStatus.RUNNING)
        return state

    action = await _wait_for_review_action(self, state, analysis_state, doc)
    if action == "revise":
        return state
    return state


async def _wait_for_review_action(self, state, analysis_state, doc) -> str:
    """Loop the review display until the user approves/skips or sends feedback.

    Returns ``"revise"`` when the plan must go back to the planning dialogue;
    every other path ends with an approved plan.
    """
    # A stale action from a previous gate invocation must never be consumed.
    self._plan_review_action = None
    self._plan_review_event.clear()
    dialogue_html = build_text_dialogue_html(doc.planning_notes)

    while True:
        wait_seconds = resolve_plan_review_wait(analysis_state)
        await self._send_message(
            "plan_review",
            {
                "plan": {
                    "key": doc.key,
                    "markdown": (
                        plan_book.preview_with_pending(doc, doc.pending_proposal)
                        if doc.pending_proposal
                        else doc.markdown
                    ),
                    "stage": doc.stage,
                    "round_number": doc.round_number,
                    "status": doc.status,
                    "is_revision": bool(doc.pending_proposal),
                },
                "dialogue_html": dialogue_html,
                "phase": analysis_state.analysis_phase.value,
                "round": analysis_state.current_round,
                "stage": state.get("planning_stage", "full"),
                "wait_seconds": wait_seconds,
            },
            AgentType.PI,
        )

        self._set_status(analysis_state, TaskStatus.WAITING_PLAN_REVIEW)
        set_gate_deadline(analysis_state, wait_seconds)
        await self._send_state_sync(analysis_state, "plan_review")

        # Save and reset the action before clearing the event to close the race
        # window where signal_plan_review arrives between display and wait.
        prev_action = self._plan_review_action
        self._plan_review_event.clear()
        self._plan_review_action = None
        if not prev_action:
            wait_seconds = resolve_plan_review_wait(analysis_state)
            signaled = await wait_with_skip_time(
                self._plan_review_event,
                wait_seconds,
                self.session_id,
                "plan_review",
                deadline_at=analysis_state.gate_deadline_at,
            )
            if not signaled:
                self._plan_review_action = {"action": "skip", "user_input": ""}
            action = self._plan_review_action or {}
        else:
            action = prev_action

        # Consume the slot so a clarify loop starts from a clean state.
        self._plan_review_action = None
        self._plan_review_event.clear()

        action_type = action.get("action", "skip")
        user_input = action.get("user_input", "")

        if action_type in ("approve", "skip"):
            await approve_text_plan(
                self, state, analysis_state, doc, action=action_type
            )
            return "approved"
        if action_type != "modify" or not user_input:
            continue

        state["user_plan_feedback"] = user_input
        self._set_status(analysis_state, TaskStatus.RUNNING)
        await self._send_state_sync(analysis_state, "plan_feedback_processing")
        plan_markdown = (
            plan_book.preview_with_pending(doc, doc.pending_proposal)
            if has_pending_revision(doc)
            else doc.markdown
        )
        judgment = await _interpret_feedback(
            self,
            state,
            analysis_state,
            doc,
            user_input,
            plan_markdown=plan_markdown,
        )
        if judgment is None:
            # The user skipped the failure dialog: keep the change and re-show.
            state["user_plan_feedback"] = None
            continue

        judgment_action = judgment.get("action")
        if judgment_action == "proceed_to_execution":
            state["user_plan_feedback"] = None
            await approve_text_plan(
                self,
                state,
                analysis_state,
                doc,
                action="approved_after_clarification",
            )
            return "approved"
        if judgment_action == "clarify_with_user":
            state["user_plan_feedback"] = None
            await self._send_message(
                "status",
                judgment.get("clarification_question") or "Could you clarify?",
                AgentType.PI,
            )
            continue

        # revise_with_bioinfo: hand the guidance back to the planning dialogue.
        guidance = judgment.get("guidance_for_bioinfo") or user_input
        state["user_plan_feedback"] = guidance
        state["plan_approved"] = False
        if has_pending_revision(doc):
            state["plan_revision_needed"] = True
        return "revise"


async def _interpret_feedback(
    self, state, analysis_state, doc, user_input, *, plan_markdown
):
    while True:
        try:
            return await self.pi_agent.interpret_user_plan_feedback(
                user_input=user_input,
                plan_markdown=plan_markdown,
            )
        except UpstreamExhaustedError as exc:
            resolution = await self._wait_for_llm_intervention(
                exc, _REVIEW_GATE_NODE, analysis_state
            )
            if resolution == LlmFailureAction.RETRY:
                continue
            if resolution == LlmFailureAction.TERMINATE:
                raise WorkflowTerminatedError(
                    "User terminated plan feedback processing"
                ) from exc
            return None


async def approve_text_plan(self, state, analysis_state, doc, *, action: str) -> None:
    """Apply the user's approval to the plan book and publish the result."""
    # An approval supersedes any feedback from an earlier modify turn: feedback
    # that was never handed to a redraft must not guide a later revision.
    state["user_plan_feedback"] = None
    if has_pending_revision(doc):
        plan_book.replace_pending(
            doc,
            doc.pending_proposal,
            reason=doc.pending_proposal_reason or "Approved plan revision",
            proposed_by="bioinformatics",
            decided_by="user",
            decision="accepted",
        )
        doc.pending_proposal = ""
        doc.pending_proposal_reason = ""
        await self._publish_plan_update(analysis_state, doc, "revised")
        state["plan_revision_resume"] = True
        state["plan_revision_needed"] = False
    elif doc.status == "draft":
        plan_book.approve(
            doc, by=["pi", "user"] if action == "approve" else ["pi"]
        )
        await self._publish_plan_update(analysis_state, doc, "approved")
    # An already approved/executing plan without a proposal has nothing left to
    # apply: only the execution plan and route flags below are synced.

    self._set_status(analysis_state, TaskStatus.RUNNING)
    plan_runtime.bind_execution_plan(analysis_state, doc)
    state["plan_approved"] = True
    # Sync the persisted carrier before the dialog-closing message so the
    # frontend status badge is current when the review dialog disappears.
    await self._send_state_sync(analysis_state, "plan_approved")
    await self._send_message(
        "plan_approved",
        {"plan_key": doc.key, "action": action},
        AgentType.PI,
    )


async def _abort_review_gate(self, state, analysis_state) -> None:
    logger.error(
        "[%s] plan review gate has no reviewable plan", getattr(self, "session_id", "?")
    )
    await self._send_message(
        "error", "Planning failed: no valid plan is available.", AgentType.PI
    )
    state["failed_node"] = PLANNING_NODE
    state["planning_result"] = {
        "error": "No valid analysis plan is available",
        "findings": [],
        "status": "failed",
    }
    state["should_continue"] = False
    analysis_state.status = TaskStatus.FAILED
    await self._send_state_sync(analysis_state, "planning_aborted")
