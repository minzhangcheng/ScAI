"""Live text-plan tool handlers for the autonomous executor.

The plan book owns the approved plan document. These handlers are the only
executor-side writers: ``update_plan`` records one finished step and
``propose_plan_change`` hands a proposal to the PI instead of letting the
executor silently deviate from the plan.
"""
from __future__ import annotations

from typing import Optional

from ...services import plan_book
from .executor_dispatch import ToolAction

#: Reply used when one of the plan tools is called in a run without a plan.
NO_ACTIVE_PLAN_REPLY = (
    "No plan is active in this run; update_plan/propose_plan_change are not needed."
)

#: Reply used after the PI escalates a proposed plan change to the user.
PLAN_CHANGE_ESCALATED_REPLY = (
    "[System: The PI escalated this change to the user. Pause and wait for the "
    "revised plan.]"
)

#: Reply used when a Chat executor run tries to change its plan mid-run.
CHAT_PLAN_CHANGE_REPLY = (
    "Chat plans cannot change during the run. Mark a step that cannot run as "
    "failed with update_plan and explain why in report_findings; the PI review "
    "decides any correction."
)

#: Reply used when a supplementary-analysis run tries to change its plan.
SUPP_PLAN_CHANGE_REPLY = (
    "Supplementary plans cannot change during the run. Mark a step that cannot "
    "run as failed with update_plan and explain why in report_findings."
)

#: Executor run kinds that write their own side plan, mapped to the document
#: stage they may use.
SIDE_PLAN_STAGES: dict[str, str] = {"chat": "chat", "supplementary": "supp"}


def reset_plan_run_state(agent) -> None:
    """Reset the per-run plan bookkeeping carried on the agent."""
    agent._plan_cells_since_tick = []
    agent._plan_pending_reminded = False


def note_plan_cell(agent, execution_count: int) -> None:
    """Remember one executed kernel cell until the next ``update_plan`` tick."""
    try:
        count = int(execution_count)
    except (TypeError, ValueError):
        return
    if count <= 0:
        return
    cells = getattr(agent, "_plan_cells_since_tick", None)
    if not isinstance(cells, list):
        cells = []
        agent._plan_cells_since_tick = cells
    if count not in cells:
        cells.append(count)


def run_plan_doc(
    state, *, run_kind: str, plan_doc_key: str | None
) -> plan_book.PlanDoc | None:
    """Return the plan document a run writes to, else ``None``.

    Ordinary runs use the workflow's active plan. Chat and supplementary runs
    may only use the side document named by their own key whose stage matches
    the run kind, and never a workflow plan. Status is not checked here: each
    caller keeps its approved/executing judgement.
    """
    kind = str(run_kind or "ordinary")
    if kind == "ordinary":
        return plan_book.active_plan_doc(state)
    expected_stage = SIDE_PLAN_STAGES.get(kind)
    if expected_stage and plan_doc_key:
        doc = plan_book.get_plan_doc(state, plan_doc_key)
        if doc is not None and doc.stage == expected_stage:
            return doc
    return None


def _active_executable_doc(context):
    """Return the plan document this run may write to, else ``None``."""
    doc = run_plan_doc(
        context.state,
        run_kind=getattr(context, "executor_run_kind", "ordinary"),
        plan_doc_key=getattr(context, "plan_doc_key", None),
    )
    if doc is None or doc.status not in {"approved", "executing"}:
        return None
    return doc


def _reply(context, tool_call, content: str) -> None:
    context.messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": content,
    })


def pending_steps_reminder(context) -> Optional[str]:
    """Return a one-shot reminder to tick pending steps before reporting.

    The reminder fires at most once per run; the second ``report_findings``
    call proceeds normally.
    """
    agent = context.agent
    if getattr(agent, "_plan_pending_reminded", False):
        return None
    doc = run_plan_doc(
        context.state,
        run_kind=getattr(context, "executor_run_kind", "ordinary"),
        plan_doc_key=getattr(context, "plan_doc_key", None),
    )
    if doc is None or doc.status not in {"approved", "executing"}:
        return None
    pending_numbers = [
        str(view.number) for view in plan_book.parse_steps(doc.markdown)
        if not view.checked
    ]
    if not pending_numbers:
        return None
    agent._plan_pending_reminded = True
    if getattr(context, "executor_run_kind", "ordinary") in SIDE_PLAN_STAGES:
        return (
            f"Plan steps {', '.join(pending_numbers)} are not ticked. Run them "
            "or mark them failed with update_plan; then call report_findings "
            "again."
        )
    return (
        f"Plan steps {', '.join(pending_numbers)} are not ticked. Run them, "
        "mark them with update_plan (failed if they cannot run), or "
        "propose_plan_change; then call report_findings again."
    )


async def handle_update_plan(context, tool_call) -> ToolAction:
    """Record one finished plan step with its produced kernel cells."""
    doc = _active_executable_doc(context)
    if doc is None:
        _reply(context, tool_call, NO_ACTIVE_PLAN_REPLY)
        return ToolAction.CONTINUE

    args = tool_call.arguments or {}
    try:
        step = int(args.get("step"))
    except (TypeError, ValueError):
        _reply(
            context,
            tool_call,
            "ERROR: update_plan requires an integer step number.",
        )
        return ToolAction.CONTINUE

    agent = context.agent
    cells = list(getattr(agent, "_plan_cells_since_tick", None) or [])
    try:
        ticked = plan_book.tick(
            doc,
            step,
            str(args.get("outcome") or ""),
            str(args.get("summary") or ""),
            cells=cells,
        )
    except plan_book.PlanBookError as exc:
        _reply(context, tool_call, str(exc))
        return ToolAction.CONTINUE

    agent._plan_cells_since_tick = []
    published = getattr(agent, "plan_published_callback", None)
    if published is not None:
        await published("tick", plan_key=doc.key)

    remaining = plan_book.pending_markdown(doc) or "(none)"
    _reply(
        context,
        tool_call,
        f"Step {ticked.number} recorded.\nRemaining steps:\n{remaining}",
    )
    return ToolAction.CONTINUE


async def handle_propose_plan_change(context, tool_call) -> ToolAction:
    """Ask the PI to accept, edit, reject or escalate a remaining-step change."""
    doc = _active_executable_doc(context)
    if doc is None:
        _reply(context, tool_call, NO_ACTIVE_PLAN_REPLY)
        return ToolAction.CONTINUE
    run_kind = getattr(context, "executor_run_kind", "ordinary")
    if run_kind in SIDE_PLAN_STAGES:
        reply = CHAT_PLAN_CHANGE_REPLY if run_kind == "chat" else SUPP_PLAN_CHANGE_REPLY
        _reply(context, tool_call, reply)
        return ToolAction.CONTINUE

    args = tool_call.arguments or {}
    reason = str(args.get("reason") or "").strip()
    new_pending_steps = str(args.get("new_pending_steps") or "").strip()
    agent = context.agent
    callback = getattr(agent, "plan_change_callback", None)
    if callable(callback):
        result = await callback(reason, new_pending_steps)
    else:
        result = {
            "decision": "reject",
            "message": "PI decision unavailable; continue with the current plan.",
            "pending": plan_book.pending_markdown(doc),
        }
    result = result or {}
    decision = str(result.get("decision") or "reject")
    message = str(result.get("message") or "").strip()

    if decision == "escalate":
        context.plan_revision_needed = True
        context.plan_revision_context = {
            "reason": reason,
            "proposal": new_pending_steps,
            "source": "propose_plan_change",
        }
        _reply(context, tool_call, PLAN_CHANGE_ESCALATED_REPLY)
        return ToolAction.BREAK

    remaining = plan_book.pending_markdown(doc) or "(none)"
    reply = f"{message}\n\nRemaining steps:\n{remaining}" if message else (
        f"Remaining steps:\n{remaining}"
    )
    _reply(context, tool_call, reply)
    return ToolAction.CONTINUE
