"""RestoreEntryPlan and one-shot entry logic for restored sessions.

Determines the correct graph entry intent and target node based on
restore metadata (``restore_resume_kind``, ``restore_start_intent``,
``restore_resume_node``) and builds a verified entry plan that the
:meth:`~backend.workflow.core.SingleCellAnalysisWorkflow._restore_entry`
node uses to route the workflow.
"""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, Field


class RestoreEntryPlan(BaseModel):
    """Describes how the workflow graph should enter after a restore.

    ``intent`` determines the graph entry strategy:

    * ``normal`` — fresh / uninteresting state; route through
      ``initialize_round`` as usual.
    * ``explicit_start`` — user clicked "Start" on an idle-restored
      session; route through ``initialize_round`` but preserve the
      current round (don't auto-increment).
    * ``graph_node`` — jump directly to ``target_node``, bypassing
      ``initialize_round``.
    * ``semantic_gate`` — waiting at a HITL gate; the existing
      ``resume_restored_wait_state`` handles this outside the graph.
    * ``terminal`` — snapshot was taken after completion; no graph
      entry needed.
    * ``idle`` — restored from a manual snapshot with no continuation
      target; do not start the graph.

    The lifecycle-only ``completed_reanalysis`` start request is normalized to
    ``normal`` here because it needs a fresh invocation with ordinary next-round
    initialization, not snapshot same-round preservation.
    """

    intent: Literal["normal", "explicit_start", "graph_node",
                    "semantic_gate", "terminal", "idle"]
    target_node: str | None = None
    workflow_state: dict[str, Any] = Field(default_factory=dict)
    preserve_round_on_initialize: bool = False
    terminal_status: Literal["completed", "stopped", "failed"] | None = None
    #: The cold-restart intent that authorized this entry (§6.5.1).  The target
    #: node consumes this exact intent in its first durable commit.
    restart_intent_id: str | None = None


def build_restore_entry_plan(
    analysis_state: Any,
    *,
    restore_start_intent: str | None = None,
) -> RestoreEntryPlan:
    """Build a ``RestoreEntryPlan`` from analysis state metadata.

    This is a pure function — no side effects, no mutation of
    *analysis_state*.  The caller (``_restore_entry`` in
    ``core.py``) applies the plan.
    """
    resume_kind = getattr(analysis_state, "restore_resume_kind", None)
    start_intent = restore_start_intent or getattr(
        analysis_state, "restore_start_intent", None,
    )

    # T3 §6.4/§6.6: a cold decision is represented by its own intent, never by
    # the snapshot restore fields.  It outranks every restore capsule because it
    # is the newer, explicitly typed authority for exactly one node.
    from ..services.restart_intent import active_restart_intent

    cold_intent = active_restart_intent(analysis_state)
    if cold_intent is not None and cold_intent.target_node:
        return RestoreEntryPlan(
            intent="graph_node",
            target_node=cold_intent.target_node,
            restart_intent_id=cold_intent.id,
            workflow_state=copy.deepcopy(
                getattr(analysis_state, "restore_resume_workflow_state", None) or {}
            ),
        )

    # Completed re-analysis needs a fresh graph invocation, but unlike an
    # idle/manual snapshot start it advances to a new round and resets the
    # previous round's plan/cache in initialize_round.
    if start_intent == "completed_reanalysis":
        return RestoreEntryPlan(
            intent="normal",
            target_node="initialize_round",
            preserve_round_on_initialize=False,
        )

    from .agent_nodes.mid_batch import pending_mid_batch_park

    pending_park = pending_mid_batch_park(analysis_state)
    if (
        pending_park is not None
        and pending_park.status in {"pending", "answering", "answered"}
    ):
        return RestoreEntryPlan(
            intent="graph_node",
            target_node="mid_batch_park",
            workflow_state=copy.deepcopy(
                getattr(analysis_state, "restore_resume_workflow_state", None) or {}
            ),
        )

    from ..services.run_budget_gate import run_budget_row

    if run_budget_row(analysis_state) is not None:
        return RestoreEntryPlan(
            intent="graph_node",
            target_node="run_budget_gate",
            workflow_state=copy.deepcopy(
                getattr(analysis_state, "restore_resume_workflow_state", None) or {}
            ),
        )

    from .gate_recovery import pending_integration_conclusion_owner

    if pending_integration_conclusion_owner(analysis_state) is not None:
        return RestoreEntryPlan(intent="graph_node", target_node="integration_synthesis")

    # explicit_start from lifecycle POST /run on idle-restored sessions
    if start_intent == "explicit_start":
        return RestoreEntryPlan(
            intent="explicit_start",
            target_node="initialize_round",
            preserve_round_on_initialize=True,
        )

    # Resume kind from dispatcher activation
    if resume_kind == "terminal":
        terminal_payload = dict(
            getattr(analysis_state, "restore_resume_workflow_state", None) or {}
        )
        terminal_status = terminal_payload.get("terminal_status")
        if terminal_status not in {"completed", "stopped", "failed"}:
            current = getattr(analysis_state, "status", None)
            terminal_status = getattr(current, "value", current)
        if terminal_status not in {"completed", "stopped", "failed"}:
            terminal_status = "completed"
        return RestoreEntryPlan(
            intent="terminal",
            terminal_status=terminal_status,
        )

    if resume_kind == "semantic_gate":
        return RestoreEntryPlan(
            intent="semantic_gate",
            target_node="wait_for_user_input",
        )

    if resume_kind == "graph_node":
        target = getattr(analysis_state, "restore_resume_node", None) or ""
        return RestoreEntryPlan(
            intent="graph_node",
            target_node=target,
            workflow_state=copy.deepcopy(
                getattr(analysis_state, "restore_resume_workflow_state", None) or {}
            ),
        )

    # Idle restore (branch_id set, no resume kind) — no auto-start
    branch_id = getattr(analysis_state, "restore_branch_id", None)
    if branch_id and not resume_kind:
        return RestoreEntryPlan(
            intent="idle",
        )

    return RestoreEntryPlan(intent="normal")
