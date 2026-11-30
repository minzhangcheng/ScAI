"""Reattach a cold nonlegacy decision to its existing parked producer."""
from __future__ import annotations

import logging

from backend.models.schemas import TaskStatus
from backend.services.gate_decisions import (
    active_gate_context, effective_gate_mode, gate_context,
)
from backend.services.state_transaction import StateTransaction

logger = logging.getLogger(__name__)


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


async def _resume_bound_graph_owner(
    workflow, state, seed, config, target, *, restart_intent_id=None,
):
    """Keep the canonical owner across LangGraph checkpoint deserialization."""
    from backend.workflow.core_parts.execution import _ainvoke_durably

    binding = capture_cold_gate_owner(workflow, state, target)
    plan = {"intent": "graph_node", "target_node": target}
    if restart_intent_id:
        # §6.5.1: the entry plan names the intent that authorized this entry, so
        # the target's first commit consumes exactly that intent.
        plan["restart_intent_id"] = str(restart_intent_id)
    seed["_restore_entry_plan"] = plan
    transaction = StateTransaction(state)
    try:
        try:
            workflow._consume_restore_routing_metadata(state)
            await workflow.compiled_graph.aupdate_state(config, seed, as_node="restore_entry")
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        final = await _ainvoke_durably(workflow.compiled_graph, None, config)
        return final["analysis_state"]
    finally:
        if getattr(workflow, "_cold_gate_owner_binding", None) is binding:
            workflow._cold_gate_owner_binding = None


def supplementary_request_matches_gate(state, request, gate, context, *, request_id):
    """Require the request and its available admission evidence to name this gate."""
    from backend.services.lineage_visibility import current_lineage_id, record_visible_for_state
    from backend.services.supplementary_budget import (
        is_terminal_supplementary_status, supplementary_admission_decision,
        supplementary_charges, supplementary_target_gate,
    )

    if not isinstance(request, dict) or is_terminal_supplementary_status(request.get("status")):
        return False
    instance = context.get("instance_id")
    if (not instance or context.get("terminal_recorded") or context.get("stop_recorded")
            or supplementary_target_gate(request.get("target")) != gate):
        return False
    if request.get("gate_instance_id") and request["gate_instance_id"] != instance:
        return False
    revision = request.get("presentation_revision")
    if revision is not None and str(revision) != str(context.get("presentation_revision")):
        return False
    round_number = int(state.current_round or 0)
    for recorded in (context.get("round_number"), request.get("round_number")):
        if recorded is not None and str(recorded) != str(round_number):
            return False

    charges = [c for c in supplementary_charges(state) if c.request_id == request_id]
    if len(charges) > 1:
        return False
    charge = charges[0] if charges else None
    if charge and (charge.gate != gate or charge.round_number != round_number
                   or not record_visible_for_state(charge, state)
                   or (request.get("charge_id") and charge.id != request["charge_id"])
                   or (charge.gate_instance_id and charge.gate_instance_id != instance)):
        return False
    decision_id = request.get("decision_id") or (charge.decision_id if charge else None)
    decision = None
    if decision_id:
        rows = [row for row in state.gate_decision_records if row.id == decision_id]
        if rows:
            decision = supplementary_admission_decision(state, request, charge=charge)
            if not decision or decision.gate_instance_id != instance or decision.gate != gate:
                return False
        elif not charge or charge.decision_id != decision_id or charge.gate_instance_id != instance:
            return False
    if charge and not charge.gate_instance_id and decision is None:
        return False
    source = request.get("client_lineage_id")
    if source and source != current_lineage_id(state):
        # The same gate in a sibling is never authority. The original exact
        # charge or decision must actually be visible to this restored branch.
        return any(row and row.lineage_id == source for row in (charge, decision))
    return True


def pending_gate_supplementary(state, gate, context):
    """Find nonterminal requests bound to the parked producer's presentation."""
    requests = (state.sandbox_state or {}).get("supplementary_requests_v1") or {}
    return [(key, row) for key, row in requests.items()
            if supplementary_request_matches_gate(state, row, gate, context, request_id=key)]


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
    from backend.services.restart_intent import (
        AUTH_GRANTED, active_restart_intent, restart_authorization, waiting_gate_start_action,
    )

    intent = active_restart_intent(state)
    if state.status == TaskStatus.PAUSED and intent is None:
        # A user hold (or a suspended intent) authorizes no cold owner.  Only
        # the explicit Resume may change that (§6.4.1).
        return False
    if intent is not None and intent.kind in {
        "cold_gate_consumer", "cold_answer_redrive",
    }:
        # §6.4.1: the intent authorizes the cold owner, not the checkpoint's
        # parked-ness.  When it names a gate/instance, that is the one it means.
        if (
            state.status not in {TaskStatus.STOPPED, TaskStatus.COMPLETED}
            and restart_authorization(
                state, gate=intent.gate, instance_id=intent.instance_id,
            ) == AUTH_GRANTED
        ):
            return True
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
    from backend.services.gate_presentation import unpublished_final_round_gate
    if unpublished_final_round_gate(state) and waiting_gate_start_action(state) == "resume":
        return True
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
    if gate in {"plan_review", "plan_revision"}:
        from backend.services.gate_receipts import answer_scope_matches, pending_answer

        answer = pending_answer(state, gate)
        if answer is not None:
            return (
                answer_scope_matches(answer, state, gate, context)
                and state.current_plan is not None
                and str(state.current_plan.id) == context.get("plan_id")
            )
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


async def resume_cold_restart_intent(workflow, state, checkpoint, config):
    """Seed the graph at the node an armed restart intent names (§6.4.1/§6.5).

    Returns the workflow result when the intent owned this resume, or ``None``
    when it did not (no intent, no target node, or an intent whose target has
    already committed, in which case the ordinary checkpoint restore owns the
    remainder).
    """
    from backend.services.plan_format import ensure_plan_writable
    from backend.services.restart_intent import (
        AUTH_GRANTED, active_restart_intent, reconcile_restart_intent_handoff,
        restart_authorization,
    )

    if reconcile_restart_intent_handoff(state):
        # §6.5.4: the handoff result exists, so the intent is repaired to
        # consumed and the target re-enters on its ordinary checkpoint,
        # reusing the dispatch/budget question it already wrote.
        return None
    intent = active_restart_intent(state)
    if intent is None or not intent.target_node:
        return None
    if intent.host_answer:
        from backend.services.restart_intent import HOST_ANSWER_NODES, matching_host_answer
        if (intent.target_node != HOST_ANSWER_NODES[intent.host_answer.kind]
                or not matching_host_answer(state, intent)):
            return state
    if restart_authorization(state) != AUTH_GRANTED:
        # Suspended between arming and reconnect: nobody advances (§6.4.2).
        logger.info(
            "[%s] Restart intent %s is not authorized; holding",
            getattr(workflow, "session_id", ""), intent.id,
        )
        return state

    ensure_plan_writable(state)
    seed = dict(checkpoint.values) if checkpoint and checkpoint.values else (
        workflow._make_initial_workflow_state(
            state, current_round=state.current_round,
        )
    )
    seed["analysis_state"] = state
    seed.pop("messages", None)
    if intent.kind in {"cold_plan_review", "cold_plan_decision"}:
        seed["planning_stage"] = str(
            getattr(getattr(state, "current_plan", None), "stage", "") or "full"
        )
    workflow._current_analysis_state = state
    workflow._current_graph_state = seed
    workflow._state = state
    # §6.5.3: re-read the authorization inside the commit mutex.  A Pause that
    # landed between the check above and this line must stop the seeding.
    if restart_authorization(state) != AUTH_GRANTED:
        logger.info(
            "[%s] Restart intent %s was suspended before its graph seed",
            getattr(workflow, "session_id", ""), intent.id,
        )
        return state
    if intent.host_answer:
        _activate_answered_cold_wait(state)
    logger.info(
        "[%s] Cold restart intent %s (%s) → seeding %s",
        getattr(workflow, "session_id", ""), intent.id, intent.kind,
        intent.target_node,
    )
    return await _resume_bound_graph_owner(
        workflow, state, seed, config, intent.target_node,
        restart_intent_id=intent.id,
    )


async def resume_cold_gate_owner(workflow, state, checkpoint, config):
    from backend.services.plan_format import ensure_plan_writable
    from backend.services.restart_intent import active_restart_intent
    from backend.workflow.core_parts.execution import _ainvoke_durably

    cold_intent = active_restart_intent(state)
    cold_intent_id = cold_intent.id if cold_intent is not None else None

    # A cold decision owner must never become an execution entry for a
    # historical structured session, even if a stale restore target remains.
    ensure_plan_writable(state)

    # A cold supplementary grant names its request directly.  That request --
    # not whatever gate happens to be active -- is the owner: its target picks
    # the node that can re-enter the queued supplement after the rebuild.
    if cold_intent is not None and cold_intent.supplementary_request_id:
        request_map = (
            (getattr(state, "sandbox_state", None) or {}).get(
                "supplementary_requests_v1"
            )
        )
        record = (
            request_map.get(str(cold_intent.supplementary_request_id))
            if isinstance(request_map, dict) else None
        )
        target_node = {
            "annotation": "bioinformatics_analysis",
            "direction": "wait_for_user_input",
            "round": "wait_for_user_input",
        }.get(str((record or {}).get("target") or ""))
        if target_node:
            seed = dict(checkpoint.values) if checkpoint and checkpoint.values else (
                workflow._make_initial_workflow_state(
                    state, current_round=state.current_round,
                )
            )
            seed["analysis_state"] = state
            seed.pop("messages", None)
            workflow._current_analysis_state = state
            workflow._current_graph_state = seed
            workflow._state = state
            return await _resume_bound_graph_owner(
                workflow, state, seed, config, target_node,
                restart_intent_id=cold_intent_id,
            )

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
        return await _resume_bound_graph_owner(
            workflow, state, seed, config, "mid_batch_park",
            restart_intent_id=cold_intent_id,
        )
    pending_budget = pending_run_budget_answer(state)
    if pending_budget is not None:
        if str(getattr(pending_budget, "status", "")) in {"answered", "timed_out"}:
            _activate_answered_cold_wait(state)
        return await _resume_bound_graph_owner(
            workflow, state, seed, config, "run_budget_gate",
            restart_intent_id=cold_intent_id,
        )
    pending_conclusion = pending_integration_conclusion_owner(state)
    if pending_conclusion is not None:
        # The integration owner reuses the committed result/readiness snapshot
        # and the exact persisted question. It must not repeat synthesis,
        # claims, counters, reports or question creation.
        row, _result, _readiness = pending_conclusion
        if str(getattr(row, "status", "")) in {"answered", "timed_out"}:
            _activate_answered_cold_wait(state)
        return await _resume_bound_graph_owner(
            workflow, state, seed, config, "integration_synthesis",
            restart_intent_id=cold_intent_id,
        )
    if pending_integration_readiness_answer(state) is not None:
        # The integration owner rechecks the persisted inputs and applies the
        # user's exact retry/subset/stop choice without replaying model calls.
        _activate_answered_cold_wait(state)
        return await _resume_bound_graph_owner(
            workflow, state, seed, config, "integration_synthesis",
            restart_intent_id=cold_intent_id,
        )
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
            **({"restart_intent_id": cold_intent_id} if cold_intent_id else {}),
        }
        transaction = StateTransaction(state)
        try:
            workflow._consume_restore_routing_metadata(state)
            await workflow.compiled_graph.aupdate_state(
                config, seed, as_node="restore_entry",
            )
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        final = await _ainvoke_durably(workflow.compiled_graph, None, config)
        return final["analysis_state"]
    from backend.services.gate_presentation import unpublished_final_round_gate
    owed_gate = unpublished_final_round_gate(state)
    if owed_gate and cold_intent is None:
        from backend.constants import GATE_DIRECTION_SELECTION, GATE_INTEGRATION_SELECTION, GATE_ROUND_WAIT
        seed["semantic_gate"] = {
            "direction": GATE_DIRECTION_SELECTION,
            "integration": GATE_INTEGRATION_SELECTION,
            "round_acceptance": GATE_ROUND_WAIT,
        }[owed_gate]
        seed["current_round"] = state.current_round
        return await _resume_bound_graph_owner(workflow, state, seed, config, "wait_for_user_input")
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
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        # The confirmation loop already applied the receipt; continue at the
        # node that follows annotation, through the bound-owner helper so the
        # checkpoint copy cannot replace the canonical state.
        return await _resume_bound_graph_owner(
            workflow, state, seed, config, "bioinformatics_analysis",
            restart_intent_id=cold_intent_id,
        )
    elif gate in {"plan_review", "plan_revision"}:
        if state.current_plan is None or str(state.current_plan.id) != context.get("plan_id"):
            raise ValueError("A cold plan decision does not match the saved plan")
        seed["planning_stage"] = context.get("stage") or "full"
        return await _resume_bound_graph_owner(
            workflow, state, seed, config, "user_review_gate",
            restart_intent_id=cold_intent_id,
        )
    # Round acceptance, direction and integration use the same waiting node.
    return await _resume_bound_graph_owner(
        workflow, state, seed, config, "wait_for_user_input",
        restart_intent_id=cold_intent_id,
    )
