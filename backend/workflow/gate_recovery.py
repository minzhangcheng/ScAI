"""Reattach a cold nonlegacy decision to its existing parked producer."""
from __future__ import annotations

from backend.models.schemas import TaskStatus
from backend.services.gate_decisions import (
    active_gate_context, effective_gate_mode, gate_context,
)
from backend.services.state_transaction import StateTransaction


def pending_gate_supplementary(state, gate, context):
    """Find nonterminal requests by their durable audit's exact presentation."""
    ids = {record.id for record in state.gate_decision_records
           if record.gate == gate and record.gate_instance_id == context.get("instance_id")}
    return [(request_id, request) for request_id, request in
            ((state.sandbox_state or {}).get("supplementary_requests_v1") or {}).items()
            if request.get("decision_id") in ids and request.get("status") not in {"settled", "failed"}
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
        or effective_gate_mode(state, gate) == "legacy"
        or context.get("stop_recorded")
        or context.get("round_number") != state.current_round
        or state.status in {TaskStatus.STOPPED, TaskStatus.COMPLETED}
    ):
        return False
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
        or not checkpoint or not checkpoint.values or not checkpoint.next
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
        seed["_restore_entry_plan"] = {
            "intent": "graph_node", "target_node": "mid_batch_park",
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
    pending_budget = pending_run_budget_answer(state)
    if pending_budget is not None:
        if str(getattr(pending_budget, "status", "")) in {"answered", "timed_out"}:
            _activate_answered_cold_wait(state)
        seed["_restore_entry_plan"] = {
            "intent": "graph_node", "target_node": "run_budget_gate",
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
    if pending_integration_readiness_answer(state) is not None:
        # The integration owner rechecks the persisted inputs and applies the
        # user's exact retry/subset/stop choice without replaying model calls.
        _activate_answered_cold_wait(state)
        seed["_restore_entry_plan"] = {
            "intent": "graph_node", "target_node": "integration_synthesis",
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
        from backend.workflow import annotation
        from backend.workflow.annotation_parts import callback

        ann = state.annotation_state
        if ann is None:
            raise ValueError("A cold annotation decision has no saved annotation payload")
        callback.bind_facade(annotation)
        annotations = workflow._annotations_from_cluster_annotations(ann.cluster_annotations)
        markers = {item.cluster_id: list(item.key_markers) for item in ann.cluster_annotations}
        result = {"annotations": annotations, "tissue_summary": ann.tissue_summary}
        await callback.review_and_confirm_annotations(
            workflow, {"state": state, "result": result, "annotations": annotations},
            markers, ann.tissue, ann.organism,
            annotation_source=ann.annotation_source, resume_parked=True,
        )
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
        target = "bioinformatics_analysis"
    elif gate in {"plan_review", "plan_revision"}:
        if state.current_plan is None or str(state.current_plan.id) != context.get("plan_id"):
            raise ValueError("A cold plan decision does not match the saved plan")
        seed["planning_stage"] = context.get("stage") or "full"
        target = "user_review_gate"
    else:
        target = "wait_for_user_input"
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
