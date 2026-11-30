"""Read the one published human decision from the same owners as the answer routes."""
from datetime import datetime, timezone
from urllib.parse import quote

from backend.constants import WaitInputReason
from backend.models.schemas import TaskStatus
from backend.services.gate_presentation import WAIT_STATUS_BY_GATE, presentation_material, unpublished_final_round_gate
from backend.services.plan_format import is_structured_read_only
from backend.services.supplementary_authority import presentation_retired

from backend.services.escalations import host_question_ready, open_escalation
from backend.services.gate_decisions import gate_context
from backend.services.research_mandate import blocking_reasons
from backend.services.text_answer_proposal import current_text_proposal


def _ready_row(state, row, protocol):
    if row.publication_pending:
        return False
    if row.context in {"mid_batch", "batch_review"}:
        projection = (state.public_mid_batch_park_projection() if row.context == "mid_batch"
                      else state.public_batch_review_projection())
        return bool(projection and projection["escalation_id"] == row.id and projection["ready"])
    if (row.result_summary or {}).get("subcontext") in {"run_budget", "integration_conclusion_readiness"}:
        return host_question_ready(row)
    return (protocol["ready"] and protocol["gate"] == row.gate
            and protocol["instance_id"] == row.gate_instance_id)


def _option(label, action, body, endpoint=None):
    option = {"label": label, "action": action, "answer_body": body}
    if endpoint:
        option["answer_endpoint"] = endpoint
    return option


def _native_options(state, gate, base, protocol, context):
    if gate in {"plan_review", "plan_revision"}:
        endpoint = base + "/plan-review"
        plan_id = protocol["plan_id"]
        if not plan_id:
            return None
        options = [_option("Approve plan", "approve", {"action": "approve", "plan_id": plan_id}),
                   _option("Request changes", "modify", {"action": "modify", "plan_id": plan_id})]
        return "Review the current analysis plan", endpoint, options
    if gate == "round_acceptance":
        return "Review the current round", base + "/human-input", [_option("Continue", "continue", {"message": ""})]
    if gate == "annotation":
        return "Review the current annotations", base + "/confirm-annotations", [
            _option("Confirm annotations", "accept_pi_labels", {"annotations": []})]
    if gate not in {"direction", "integration"}:
        return None
    endpoint = base + "/choose-direction"
    candidates = (state.integration_gate_candidates if gate == "integration"
                  else getattr(state.exploration_report, "research_direction_candidates", []))
    options = []
    for candidate in candidates or []:
        direction = candidate.get("direction")
        if direction:
            options.append(_option(direction, "select", {"directions": [{"direction": direction}]}))
    if not context.get("supplementary_budget_blocked"):
        options.append(_option("Let PI decide", "let_pi_decide", {"let_pi_decide": True}))
    if gate == "integration":
        options.append(_option("Finalize", "finalize", {}, base + "/finalize-from-integration"))
    if not options:
        return None
    return "Choose the next research direction", endpoint, options


def _blocking(state, protocol, *, reason_cache=None):
    base = "/api/session/" + quote(str(state.id), safe="")
    row = open_escalation(state)
    if row:
        if not _ready_row(state, row, protocol):
            return None
        same_gate = bool(row.gate and protocol["gate"] == row.gate and protocol["instance_id"] == row.gate_instance_id)
        reasons = blocking_reasons(state, row, cache=reason_cache)
        human = any(reason["requires_human"] for reason in reasons)
        confirm = human or row.category in {"hard", "authority"} or bool(row.hard_trigger) or bool(same_gate and protocol["hard_wait"])
        options = [_option(option.label, option.action, {"option_index": index})
                   for index, option in enumerate(row.question.options)]
        return {
            "session_id": str(state.id), "gate": row.gate, "context": row.context,
            "subcontext": (row.result_summary or {}).get("subcontext"), "primary_trigger": row.hard_trigger,
            "question_text": row.followup_question or row.question.text, "options": options,
            "question": row.question.model_dump(mode="json"),
            "pending_proposal": current_text_proposal(state, row),
            "reasons": reasons, "requires_human": human, "requires_confirmation": confirm,
            "hard_wait": confirm or row.deadline_at is None,
            "deadline_at": row.deadline_at.isoformat() if row.deadline_at and not confirm else None,
            "answer_endpoint": f"{base}/escalations/{quote(str(row.id), safe='')}/answer",
            "ids": {"escalation_id": row.id, "gate_instance_id": row.gate_instance_id,
                    "presentation_revision": protocol["presentation_revision"] if same_gate else None,
                    "question_revision": row.question_revision},
        }
    gate = protocol["gate"]
    if not gate or protocol["mode"] != "legacy" or not protocol["presentation_ready"] or protocol["presentation_revision"] is None:
        return None
    context = gate_context(state, gate)
    if (context.get("terminal_recorded") or context.get("stop_recorded") or context.get("presentation_resolved")
            or protocol.get("answer_state") or presentation_retired(context)
            or WAIT_STATUS_BY_GATE.get(gate) != state.status or state.wait_input_reason in tuple(WaitInputReason)
            or context.get("round_number") != state.current_round):
        return None
    native = _native_options(state, gate, base, protocol, context)
    if native is None:
        return None
    question, endpoint, options = native
    reasons = blocking_reasons(
        state, {**context, "gate": gate}, cache=reason_cache,
    )
    human = any(r["requires_human"] for r in reasons)
    return {
        "session_id": str(state.id), "gate": gate, "context": "gate", "subcontext": None,
        "primary_trigger": protocol["trigger_code"] or None, "question_text": question, "options": options,
        "material": presentation_material(state, gate),
        "reasons": reasons, "requires_human": human, "requires_confirmation": human or protocol["hard_wait"],
        "hard_wait": human or protocol["hard_wait"] or protocol["wait_seconds"] == -1,
        "deadline_at": None if human else protocol["deadline_at"], "answer_endpoint": endpoint,
        "ids": {"escalation_id": None, "gate_instance_id": protocol["instance_id"],
                "presentation_revision": protocol["presentation_revision"], "question_revision": None},
    }


def analysis_run_projection(state):
    raw = state.status.value
    if raw in {"failed", "completed", "stopped"}:
        return {"run_state": raw, "blocking": None}
    if raw == "paused":
        from backend.services.restart_intent import active_restart_intent
        if active_restart_intent(state):
            return {"run_state": "running", "blocking": None}
        # Explicit Pause parks the budget clock. Immediate Stop records a durable
        # decision, even on sessions without a budget or an active gate.
        stop = state.stop_decisions[-1] if state.stop_decisions else {}
        pauses = [when for key, when in state.budget_usage.parked_reasons.items() if key.startswith("pause:")]
        stopped = stop.get("action") == "stop"
        if stopped and pauses:
            try:
                recorded = datetime.fromisoformat(stop.get("recorded_at", ""))
                stopped = recorded.timestamp() > max(p.replace(tzinfo=p.tzinfo or timezone.utc).timestamp() for p in pauses)
            except (TypeError, ValueError):
                stopped = False
        return {"run_state": "stopped" if stopped else "paused", "blocking": None}
    if not raw.startswith("waiting_") or is_structured_read_only(state):
        return {"run_state": raw, "blocking": None}
    # One projection reuses the exact open question's reasons; nothing here
    # survives this call.
    reason_cache: dict = {}
    protocol = state.public_gate_protocol(reason_cache=reason_cache)
    blocking = _blocking(state, protocol, reason_cache=reason_cache)
    if (not blocking and not open_escalation(state) and not protocol["answer_state"]
            and not protocol["presentation_ready"] and state.wait_input_reason not in tuple(WaitInputReason)
            and (protocol.get("mode") or state.research_mandate.autonomy) == "legacy"):
        gate = protocol["gate"] or ("plan_review" if state.status == TaskStatus.WAITING_PLAN_REVIEW
                                    else unpublished_final_round_gate(state))
        if gate and WAIT_STATUS_BY_GATE.get(gate) == state.status:
            return {"run_state": raw, "blocking": None, "prepare_presentation": True}
    return {"run_state": "needs_decision" if blocking else raw, "blocking": blocking}
