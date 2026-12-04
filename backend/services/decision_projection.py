"""Read the one published human decision from the same owners as the answer routes."""
from datetime import datetime, timezone
from urllib.parse import quote

from backend.constants import WaitInputReason
from backend.models.schemas import TaskStatus
from backend.services.gate_presentation import WAIT_STATUS_BY_GATE, presentation_material, unpublished_final_round_gate
from backend.services.plan_format import is_structured_read_only
from backend.services.supplementary_authority import presentation_retired

from backend.services.escalations import host_question_ready, open_escalation
from backend.services.gate_decisions import (
    PRESENTATION_EXPIRED, PRESENTATION_NO_WAIT, PRESENTATION_RUNNING,
    gate_context, native_human_reason, presentation_timing_status,
)
from backend.services.unattended_policy import bound_choice, quality_timer_hold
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


def _public_timer(source, deadline, *, live):
    """A recoverable clock exposes its deadline only while a consumer is live."""
    if not source:
        return {"timeout_source": None, "deadline_at": None}
    if live:
        return {"timeout_source": source, "deadline_at": deadline}
    return {"timeout_source": None, "deadline_at": None,
            "timer_unavailable": "no_consumer"}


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


def _row_timeout_source(state, row, reasons):
    """Return the source of the clock currently armed on this published row."""
    if row.deadline_at is None or row.paused_remaining_seconds is not None:
        return None
    summary = row.result_summary or {}
    if row.timeout_source == "unattended" or "unattended_policy" in summary:
        return "unattended" if bound_choice(state, row, reasons=reasons) else None
    if (row.category != "judgement" or row.hard_trigger
            or row.soft_timeout_seconds is None or row.soft_timeout_seconds < 0
            or any(reason["requires_human"] for reason in reasons)
            or quality_timer_hold(state, row, reasons)):
        return None
    if row.context == "batch_review":
        from backend.services.escalations import _batch_recommended_action
        if row.mode == "manual" or _batch_recommended_action(row.question) is None:
            return None
        if row.timeout_source in {"round_wait", "soft"}:
            return row.timeout_source
        # Rows that predate the source field still retain the captured mandate.
        if row.mode == "legacy" and row.mandate_snapshot and row.mandate_snapshot.soft_escalation_timeout_seconds < 0:
            return "round_wait"
        return "soft"
    if row.mode != "tiered":
        return None
    if row.context == "mid_batch":
        from backend.workflow.agent_nodes.mid_batch import MID_BATCH_CONTINUE, normalize_mid_batch_action
        # An opt-in mid-batch question must have its own verified B5b binding.
        if getattr(row.mandate_snapshot, "unattended_hard_wait_seconds", None) is not None:
            return None
        index = row.question.recommended
        if index is None or not 0 <= index < len(row.question.options):
            return None
        try:
            action = normalize_mid_batch_action(row.question.options[index].action)
        except ValueError:
            return None
        return "soft" if action["action"] == MID_BATCH_CONTINUE else None
    from backend.services.escalations import recommended_timer_action, timer_applicable
    from backend.services.gate_actions import GateActionError, validate_gate_action
    ctx = gate_context(state, row.gate)
    if (summary.get("subcontext") or ctx.get("escalation_id") != row.id
            or ctx.get("question_revision") != row.question_revision):
        return None
    action = recommended_timer_action(row, row.gate)
    if not timer_applicable(row.gate, action):
        return None
    try:
        validate_gate_action(state, row.gate, action, actor="timer")
    except GateActionError:
        return None
    return "soft"


def _blocking(state, protocol, *, live, reason_cache=None):
    base = "/api/session/" + quote(str(state.id), safe="")
    row = open_escalation(state)
    if row:
        if not _ready_row(state, row, protocol):
            return None
        same_gate = bool(row.gate and protocol["gate"] == row.gate and protocol["instance_id"] == row.gate_instance_id)
        reasons = blocking_reasons(state, row, cache=reason_cache)
        human = any(reason["requires_human"] for reason in reasons)
        confirm = human or row.category in {"hard", "authority"} or bool(row.hard_trigger) or bool(same_gate and protocol["hard_wait"])
        source = _row_timeout_source(state, row, reasons)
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
            **_public_timer(
                source, row.deadline_at.isoformat() if source else None, live=live,
            ),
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
    eligible = (protocol["deadline_at"] and protocol["remaining_seconds"] is not None
                and presentation_timing_status(state, gate) in {
                    PRESENTATION_RUNNING, PRESENTATION_EXPIRED, PRESENTATION_NO_WAIT,
                } and native_human_reason(state, gate, reasons=reasons) is None)
    return {
        "session_id": str(state.id), "gate": gate, "context": "gate", "subcontext": None,
        "primary_trigger": protocol["trigger_code"] or None, "question_text": question, "options": options,
        "material": presentation_material(state, gate),
        "reasons": reasons, "requires_human": human, "requires_confirmation": human or protocol["hard_wait"],
        "hard_wait": human or protocol["hard_wait"] or protocol["wait_seconds"] == -1,
        **_public_timer(
            "round_wait" if eligible else None,
            protocol["deadline_at"] if eligible else None, live=live,
        ),
        "answer_endpoint": endpoint,
        "ids": {"escalation_id": None, "gate_instance_id": protocol["instance_id"],
                "presentation_revision": protocol["presentation_revision"], "question_revision": None},
    }


def analysis_run_projection(state, *, consumer="live"):
    """Project one session; ``consumer`` is a ``session_gate_consumer_state``."""
    takeover_state = {"takeover_closing": "running", "cleanup_pending": "cleanup_pending"}.get(consumer)
    live = consumer == "live"
    raw = state.status.value
    if raw in {"failed", "completed", "stopped"}:
        return {"run_state": raw, "blocking": None}
    if raw == "paused":
        from backend.services.restart_intent import active_restart_intent
        if active_restart_intent(state):
            return {"run_state": takeover_state or "running", "blocking": None}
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
        return {"run_state": takeover_state or raw, "blocking": None}
    if state.wait_input_reason == WaitInputReason.LLM_FAILURE.value:
        info = state.llm_failure_info or {}
        failure_kind = str(info.get("failure_kind") or "")
        if failure_kind == "foundation_checkpoint_unavailable":
            return {
                "run_state": "needs_decision",
                "blocking": {
                    "kind": "web_intervention",
                    "reason": "foundation_checkpoint_unavailable",
                    "answerable_via": "web",
                    "detail": str(info.get("error") or "")[:4000],
                    "options": [
                        "recapture",
                        "continue_without_checkpoint",
                        "stop_and_report",
                    ],
                    "requires_human": True,
                    "hard_wait": True,
                },
            }
        if failure_kind in {
            "plan_lineage_unresolved",
            "plan_declaration_unresolved",
        }:
            actions = [
                str(item) for item in (info.get("allowed_actions") or [])
                if str(item) in {"retry", "skip", "terminate"}
            ]
            blocking = {
                "kind": "web_intervention",
                "reason": failure_kind,
                "answerable_via": "web",
                "detail": str(info.get("detail") or "")[:4000],
                "options": actions or ["retry", "terminate"],
                "requires_human": True,
                "hard_wait": True,
            }
            if failure_kind == "plan_lineage_unresolved":
                # "retry" means "re-plan from the committed predecessor"
                # unless the caller has none, in which case it means "keep
                # this revision" (the one-shot PI finalizer path).
                blocking["replan_available"] = bool(
                    info.get("replan_available", True)
                )
            return {"run_state": "needs_decision", "blocking": blocking}
    # One projection reuses the exact open question's reasons; nothing here
    # survives this call.
    reason_cache: dict = {}
    protocol = state.public_gate_protocol(live=live, reason_cache=reason_cache)
    blocking = _blocking(state, protocol, live=live, reason_cache=reason_cache)
    if takeover_state:
        if not blocking:
            return {"run_state": takeover_state, "blocking": None}
        if blocking.get("timer_unavailable") == "no_consumer":
            # A replacement is already arranged. Keep the question available
            # while its timer has no consumer to drive it.
            if consumer == "cleanup_pending":
                blocking["timer_unavailable"] = "cleanup_pending"
            else:
                del blocking["timer_unavailable"]
            return {"run_state": takeover_state, "blocking": blocking}
    if (not blocking and not open_escalation(state) and not protocol["answer_state"]
            and not protocol["presentation_ready"] and state.wait_input_reason not in tuple(WaitInputReason)
            and (protocol.get("mode") or state.research_mandate.autonomy) == "legacy"):
        gate = protocol["gate"] or ("plan_review" if state.status == TaskStatus.WAITING_PLAN_REVIEW
                                    else unpublished_final_round_gate(state))
        if gate and WAIT_STATUS_BY_GATE.get(gate) == state.status:
            return {"run_state": raw, "blocking": None, "prepare_presentation": True}
    return {"run_state": "needs_decision" if blocking else raw, "blocking": blocking}
