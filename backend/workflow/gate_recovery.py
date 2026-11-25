"""Reattach a cold nonlegacy decision to its existing parked producer."""
from __future__ import annotations

from backend.models.schemas import TaskStatus
from backend.services.gate_decisions import (
    active_gate_context, effective_gate_mode, gate_context,
)
from backend.services.state_transaction import StateTransaction


def capture_cold_gate_owner(workflow, state, target):
    from backend.state import sessions
    from backend.workflow.helpers import WorkflowSupersededError

    current = sessions.get(str(state.id))
    if current is not None and current is not state:
        raise WorkflowSupersededError("The cold gate owner changed before recovery")
    binding = (target, state, current is state)
    workflow._cold_gate_owner_binding = binding
    return binding


def bind_cold_gate_state(workflow, graph_state, node):
    """Reconnect a checkpoint copy to the captured live owner exactly once."""
    binding = getattr(workflow, "_cold_gate_owner_binding", None)
    if binding is None or binding[0] != node:
        return graph_state
    from backend.state import sessions
    from backend.workflow.helpers import WorkflowSupersededError

    _, owner, was_cached = binding
    current = sessions.get(str(owner.id))
    if (current is not None and current is not owner) or (was_cached and current is None):
        raise WorkflowSupersededError("The cold gate owner changed during recovery")
    if getattr(workflow, "_restore_superseded", False) is True:
        raise WorkflowSupersededError("The cold gate workflow was replaced")
    workflow._cold_gate_owner_binding = None
    workflow._consume_restore_routing_metadata(owner)
    bound = {**graph_state, "analysis_state": owner}
    workflow._current_analysis_state = owner
    workflow._current_graph_state = bound
    workflow._state = owner
    return bound


async def _resume_bound_graph_owner(workflow, state, seed, config, target):
    """Keep the canonical owner across LangGraph checkpoint deserialization."""
    from backend.workflow.core_parts.execution import _ainvoke_durably

    binding = capture_cold_gate_owner(workflow, state, target)
    seed["_restore_entry_plan"] = {"intent": "graph_node", "target_node": target}
    transaction = StateTransaction(state)
    try:
        try:
            workflow._consume_restore_routing_metadata(state)
            await workflow.compiled_graph.aupdate_state(config, seed, as_node="restore_entry")
        except BaseException:
            transaction.rollback()
            raise
        final = await _ainvoke_durably(workflow.compiled_graph, None, config)
        return final["analysis_state"]
    finally:
        if getattr(workflow, "_cold_gate_owner_binding", None) is binding:
            workflow._cold_gate_owner_binding = None


def pending_gate_supplementary(state, gate, context):
    """Find nonterminal requests by their durable audit's exact presentation."""
    from backend.services.supplementary_budget import (
        is_terminal_supplementary_status,
    )

    ids = {record.id for record in state.gate_decision_records
           if record.gate == gate and record.gate_instance_id == context.get("instance_id")}
    return [(request_id, request) for request_id, request in
            ((state.sandbox_state or {}).get("supplementary_requests_v1") or {}).items()
            if request.get("decision_id") in ids
            and not is_terminal_supplementary_status(request.get("status"))
            and request.get("round_number") == state.current_round]


def pending_batch_review_answer(state):
    """Return the exact batch-review row that needs its parked owner."""
    pending = getattr(getattr(state, "round_loop", None), "pending_execution_review", None)
    if pending is None:
        return None
    for row in getattr(state, "escalations", None) or []:
        if row.context != "batch_review":
            continue
        if str(row.dispatch_id or "") != str(pending.dispatch_id or ""):
            continue
        if str(row.review_id or "") != str(pending.review_id or ""):
            continue
        if row.status == "open" or (
            row.status in {"answered", "timed_out"}
            and row.resolution_phase != "consumed"
        ):
            return row
    return None


def pending_integration_readiness_answer(state):
    context = gate_context(state, "integration")
    if not context.get("integration_readiness"):
        return None
    for row in getattr(state, "escalations", None) or []:
        if (
            row.gate == "integration"
            and row.gate_instance_id == context.get("instance_id")
            and (row.result_summary or {}).get("subcontext")
            == "integration_readiness"
            and row.status in {"answered", "timed_out"}
            and row.resolution_phase != "consumed"
        ):
            return row
    return None


def pending_integration_conclusion_owner(state):
    """Return the exact saved conclusion gate owner, if it is still current.

    The unfinished row, the committed integration result and its readiness
    snapshot must agree on round, lineage, result identity and fingerprint.
    A missing or replaced result is not recoverable: an answer must never be
    applied to a result this session no longer retains.
    """
    from backend.services.lineage_visibility import current_lineage_id

    lineage = current_lineage_id(state)
    current_round = int(getattr(state, "current_round", 0) or 0)
    for row in reversed(getattr(state, "escalations", None) or []):
        summary = dict(row.result_summary or {})
        if (
            row.context != "gate"
            or row.gate != "integration"
            or summary.get("subcontext")
            != "integration_conclusion_readiness"
        ):
            continue
        unfinished = row.status in {"open", "queued"} or (
            row.status in {"answered", "timed_out"}
            and row.resolution_phase != "consumed"
        )
        committed_exit = (
            row.status == "answered" and row.resolution_phase == "consumed"
            and summary.get("applied") is True
            and bool(state.final_report_requested)
        )
        if not unfinished and not committed_exit:
            continue
        if int(summary.get("round_number") or 0) != current_round:
            continue
        if str(summary.get("lineage_id") or "main") != lineage:
            continue
        identity = str(summary.get("result_identity") or "")
        fingerprint = str(summary.get("fingerprint") or "")
        if not identity or not fingerprint:
            continue
        result = next(
            (
                item
                for item in reversed(getattr(state, "round_results", None) or [])
                if str(getattr(item, "phase", "") or "") == "integration"
                and int(getattr(item, "round_number", 0) or 0) == current_round
                and str(getattr(item, "lineage_id", "main") or "main")
                == lineage
                and str(getattr(item, "result_identity_key", "") or "")
                == identity
            ),
            None,
        )
        if result is None:
            continue
        readiness = getattr(result, "conclusion_readiness", None)
        if (
            readiness is None
            or str(getattr(readiness, "scope", "") or "") != "integration"
            or int(getattr(readiness, "checked_round", 0) or 0) != current_round
            or bool(getattr(readiness, "ready", False))
            or str(getattr(readiness, "fingerprint", "") or "") != fingerprint
        ):
            continue
        return row, result, readiness
    return None


def pending_mid_batch_answer(state):
    from backend.workflow.agent_nodes.mid_batch import pending_mid_batch_park

    park = pending_mid_batch_park(state)
    if park is None:
        return None
    if park.status in {"pending", "answering", "answered"}:
        return park
    return None


def pending_run_budget_answer(state):
    from backend.services.run_budget_gate import run_budget_row

    return run_budget_row(state)


def needs_cold_gate_owner(state, checkpoint) -> bool:
    if pending_mid_batch_answer(state) is not None:
        return state.status not in {TaskStatus.STOPPED, TaskStatus.COMPLETED}
    if pending_run_budget_answer(state) is not None:
        return state.status not in {TaskStatus.STOPPED, TaskStatus.COMPLETED}
    conclusion_owner = pending_integration_conclusion_owner(state)
    if conclusion_owner is not None:
        return (
            state.status not in {TaskStatus.STOPPED, TaskStatus.COMPLETED}
            and (
                conclusion_owner[0].resolution_phase != "consumed"
                or not checkpoint
                or not checkpoint.values
                or not checkpoint.next
                or "integration_synthesis" in checkpoint.next
            )
        )
    if pending_integration_readiness_answer(state) is not None:
        return (
            state.status not in {TaskStatus.STOPPED, TaskStatus.COMPLETED}
            and (
                not checkpoint
                or not checkpoint.values
                or not checkpoint.next
            )
        )
    if pending_batch_review_answer(state) is not None:
        return (
            state.status not in {TaskStatus.STOPPED, TaskStatus.COMPLETED}
            and (
                not checkpoint
                or not checkpoint.values
                or not checkpoint.next
            )
        )
    gate, context = active_gate_context(state)
    if (
        gate not in {
        "plan_review", "plan_revision", "annotation", "direction",
        "integration", "round_acceptance",
    }
        or context.get("stop_recorded")
        or context.get("round_number") != state.current_round
        or state.status in {TaskStatus.STOPPED, TaskStatus.COMPLETED}
    ):
        return False
    parked = not checkpoint or not checkpoint.values or not checkpoint.next
    restored_semantic = (state.restore_resume_workflow_state or {}).get("semantic_gate")
    if state.restore_resume_kind == "graph_node" and restored_semantic:
        from backend.services.gate_decisions import gate_kind_for_wait_gate
        if (
            gate_kind_for_wait_gate(restored_semantic) == gate
            and context.get("snapshot_id")
            and context["snapshot_id"] == state.last_restored_snapshot_id
        ):
            return True
    if effective_gate_mode(state, gate) == "legacy":
        # A persisted native presentation of a legacy round/annotation gate is
        # still a real parked decision.  The cold owner reattaches the exact
        # wait node so a validated receipt is applied there (never at an HTTP
        # route) and an unanswered gate is presented again unchanged.
        if gate not in {"round_acceptance", "direction", "integration", "annotation"} or not parked:
            return False
        if (
            context.get("presentation_revision") is None
            or not context.get("presentation_prepared")
        ):
            return False
        if gate == "round_acceptance":
            from backend.services.gate_receipts import (
                answer_scope_matches, pending_answer,
            )

            answer = pending_answer(state, "round_acceptance")
            if answer is not None and not answer_scope_matches(
                answer, state, "round_acceptance", context,
            ):
                return False
        return True
    pending = any(
        row.gate == gate and row.gate_instance_id == context.get("instance_id")
        and (row.status == "open" or (
            row.status in {"answered", "timed_out"}
            and (row.resolution_phase != "consumed" or (
                gate in {"plan_review", "plan_revision"} and (row.result_summary or {}).get("outcome") == "revise"
            ))
        ))
        for row in state.escalations
    )
    pending = pending or bool(pending_gate_supplementary(state, gate, context))
    return pending and (
        gate == "annotation" or state.restore_resume_kind == "semantic_gate"
        or parked
    )


def _activate_answered_cold_wait(state) -> None:
    """An answered cold wait resumes active work; an open wait stays parked."""
    from backend.models.schemas import TaskStatus
    from backend.services.run_budget import (
        heartbeat, resume as budget_resume, start_active_clock,
    )

    if state.status in {
        TaskStatus.PAUSED, TaskStatus.STOPPED, TaskStatus.COMPLETED,
        TaskStatus.FAILED, TaskStatus.GENERATING_REPORT,
    }:
        return
    budget_resume(state, "offline_recovery", "")
    if not (getattr(state.budget_usage, "parked_reasons", None) or {}):
        start_active_clock(state)
        heartbeat(state)


async def resume_cold_gate_owner(workflow, state, checkpoint, config):
    from backend.services.plan_format import ensure_plan_writable
    from backend.workflow.core_parts.execution import _ainvoke_durably

    # A cold decision owner must never become an execution entry for a
    # historical structured session, even if a stale restore target remains.
    ensure_plan_writable(state)

    gate, context = active_gate_context(state)
    seed = dict(checkpoint.values) if checkpoint and checkpoint.values else workflow._make_initial_workflow_state(
        state, current_round=state.current_round,
    )
    seed.update({
        key: value for key, value in (state.restore_resume_workflow_state or {}).items()
        if key not in {"analysis_state", "messages"}
    })
    seed["analysis_state"] = state
    seed.pop("messages", None)  # This graph channel appends on update.
    workflow._current_analysis_state = state
    workflow._current_graph_state = seed
    workflow._state = state
    pending_mid = pending_mid_batch_answer(state)
    if pending_mid is not None:
        if str(getattr(pending_mid, "status", "")) == "answered":
            _activate_answered_cold_wait(state)
        return await _resume_bound_graph_owner(workflow, state, seed, config, "mid_batch_park")
    pending_budget = pending_run_budget_answer(state)
    if pending_budget is not None:
        if str(getattr(pending_budget, "status", "")) in {"answered", "timed_out"}:
            _activate_answered_cold_wait(state)
        return await _resume_bound_graph_owner(workflow, state, seed, config, "run_budget_gate")
    pending_conclusion = pending_integration_conclusion_owner(state)
    if pending_conclusion is not None:
        # The integration owner reuses the committed result/readiness snapshot
        # and the exact persisted question. It must not repeat synthesis,
        # claims, counters, reports or question creation.
        row, _result, _readiness = pending_conclusion
        if str(getattr(row, "status", "")) in {"answered", "timed_out"}:
            _activate_answered_cold_wait(state)
        return await _resume_bound_graph_owner(workflow, state, seed, config, "integration_synthesis")
    if pending_integration_readiness_answer(state) is not None:
        # The integration owner rechecks the persisted inputs and applies the
        # user's exact retry/subset/stop choice without replaying model calls.
        _activate_answered_cold_wait(state)
        return await _resume_bound_graph_owner(workflow, state, seed, config, "integration_synthesis")
    pending_batch = pending_batch_review_answer(state)
    if pending_batch is not None:
        # Batch-review answers are consumed by the bioinformatics review owner,
        # not by a gate-context apply.  The node finds the durable pending
        # review/cache and reuses it without replaying execution.
        if str(getattr(pending_batch, "status", "")) in {"answered", "timed_out"}:
            _activate_answered_cold_wait(state)
        target = "bioinformatics_analysis"
        seed["_restore_entry_plan"] = {
            "intent": "graph_node", "target_node": target,
        }
        transaction = StateTransaction(state)
        try:
            workflow._consume_restore_routing_metadata(state)
            await workflow.compiled_graph.aupdate_state(
                config, seed, as_node="restore_entry",
            )
        except BaseException:
            transaction.rollback()
            raise
        final = await _ainvoke_durably(workflow.compiled_graph, None, config)
        return final["analysis_state"]
    if any(
        row.gate == gate
        and row.gate_instance_id == context.get("instance_id")
        and row.status in {"answered", "timed_out"}
        and row.resolution_phase != "consumed"
        for row in (getattr(state, "escalations", None) or [])
    ):
        _activate_answered_cold_wait(state)
    if gate == "annotation":
        # Annotation is an executor callback, not a graph node. Reuse only its
        # confirmation loop; repeating annotation/validation would change the
        # evidence the already-published question asks about.
        from backend.workflow.annotation_parts.callback import resume_parked_annotation_confirmation

        await resume_parked_annotation_confirmation(workflow, state)
        if state.status == TaskStatus.STOPPED or not state.annotation_state.confirmed:
            return state
        from backend.services.escalations import record_resolution
        transaction = StateTransaction(state)
        try:
            for row in state.escalations:
                if (row.gate == gate and row.gate_instance_id == context.get("instance_id")
                        and row.status in {"answered", "timed_out"} and row.resolution_phase != "consumed"):
                    record_resolution(row, "consumed", row.result_summary or {})
            state.status = TaskStatus.RUNNING
            await workflow._send_state_sync(state, "annotation_resumed", raise_on_save_error=True)
        except BaseException:
            transaction.rollback()
            raise
        # The confirmation loop already applied the receipt; continue at the
        # node that follows annotation, through the bound-owner helper so the
        # checkpoint copy cannot replace the canonical state.
        return await _resume_bound_graph_owner(
            workflow, state, seed, config, "bioinformatics_analysis",
        )
    elif gate in {"plan_review", "plan_revision"}:
        if state.current_plan is None or str(state.current_plan.id) != context.get("plan_id"):
            raise ValueError("A cold plan decision does not match the saved plan")
        seed["planning_stage"] = context.get("stage") or "full"
        target = "user_review_gate"
    else:
        # Round acceptance must enter the gate's own wait node so a durable
        # receipt is applied there and an unanswered gate is re-presented with
        # its existing identity.  Bound owner: no copy overwrites the answer.
        return await _resume_bound_graph_owner(
            workflow, state, seed, config, "wait_for_user_input",
        )
    seed["_restore_entry_plan"] = {"intent": "graph_node", "target_node": target}
    transaction = StateTransaction(state)
    try:
        workflow._consume_restore_routing_metadata(state)
        # Schedule the exact owner in the existing durable graph. No fresh
        # initialize_round entry or implicit answer is manufactured.
        await workflow.compiled_graph.aupdate_state(config, seed, as_node="restore_entry")
    except BaseException:
        transaction.rollback()
        raise
    final = await _ainvoke_durably(workflow.compiled_graph, None, config)
    return final["analysis_state"]
