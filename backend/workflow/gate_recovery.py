"""Reattach a cold nonlegacy decision to its existing parked producer."""
from __future__ import annotations

from backend.models.schemas import TaskStatus
from backend.services.gate_decisions import active_gate_context, effective_gate_mode
from backend.services.state_transaction import StateTransaction


def pending_gate_supplementary(state, gate, context):
    """Find nonterminal requests by their durable audit's exact presentation."""
    ids = {record.id for record in state.gate_decision_records
           if record.gate == gate and record.gate_instance_id == context.get("instance_id")}
    return [(request_id, request) for request_id, request in
            ((state.sandbox_state or {}).get("supplementary_requests_v1") or {}).items()
            if request.get("decision_id") in ids and request.get("status") not in {"settled", "failed"}
            and request.get("round_number") == state.current_round]


def needs_cold_gate_owner(state, checkpoint) -> bool:
    gate, context = active_gate_context(state)
    if (
        gate not in {"plan_review", "annotation", "direction", "integration", "round_acceptance"}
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
                gate == "plan_review" and (row.result_summary or {}).get("outcome") == "revise"
            ))
        ))
        for row in state.escalations
    )
    pending = pending or bool(pending_gate_supplementary(state, gate, context))
    return pending and (
        gate == "annotation" or state.restore_resume_kind == "semantic_gate"
        or not checkpoint or not checkpoint.values or not checkpoint.next
    )


async def resume_cold_gate_owner(workflow, state, checkpoint, config):
    from backend.workflow.core_parts.execution import _ainvoke_durably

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
    elif gate == "plan_review":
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
