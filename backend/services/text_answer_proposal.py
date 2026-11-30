"""The exact free-text effect the user is being asked to authorize."""
from copy import deepcopy
from uuid import uuid4

from backend.services.batch_answer_validation import AUTHORIZATION_FIELDS, validate_batch_answer
from backend.services.escalations import answer_digest
from backend.services.gate_actions import validate_gate_action
from backend.services.gate_decisions import gate_context
from backend.services.run_budget_gate import validate_run_budget_action


def high_impact(row, action):
    kind = action.get("action")
    return bool(
        kind in {"stop", "stop_analysis", "end_analysis", "finalize", "stop_integration",
                 "stop_run_budget", "extend_run_budget", "accept_run_budget_limitations",
                 "finalize_with_limitations", "accept_design"}
        or action.get("continuation") == "end_analysis"
        or action.get("control_action") in {"stop", "end_analysis"}
        or AUTHORIZATION_FIELDS.intersection(action)
        or (row.gate == "direction" and kind == "select" and not action.get("selections"))
    )


def proposal_scope(state, row, text_digest):
    context = gate_context(state, row.gate) if row.gate else {}
    revision = context.get("presentation_revision") if row.gate_instance_id == context.get("instance_id") else None
    return {
        "session_id": str(state.id), "lineage_id": state.restore_branch_id or "main",
        "escalation_id": row.id, "gate_instance_id": row.gate_instance_id,
        "question_revision": row.question_revision, "presentation_revision": revision,
        "question_digest": answer_digest({"question": row.question.model_dump(mode="json"),
                                          "followup": row.followup_question, "count": row.free_text_followup_count}),
        "text_digest": text_digest,
    }


def validated_proposal_action(state, row, action):
    subcontext = (row.result_summary or {}).get("subcontext")
    options = row.question.options
    if row.context == "batch_review":
        action = validate_batch_answer(action, plan_stage=row.stage or getattr(state.current_plan, "stage", ""),
            published_options=options, trigger=row.hard_trigger or (row.result_summary or {}).get("trigger", ""), actor="user")
    elif row.context == "mid_batch" or subcontext in {
        "integration_readiness", "integration_conclusion_readiness", "run_budget",
    }:
        submitted = answer_digest(action)
        published = any(answer_digest(option.action) == submitted for option in options)
        if (not published and subcontext == "run_budget"
                and action.get("action") == "accept_run_budget_limitations"):
            # The confirmation displays the limitations expanded from this row.
            # Accept that representation only while the same option and terms exist.
            published = any(
                option.action == {"action": "accept_run_budget_limitations"}
                and answer_digest(validate_run_budget_action(state, row, option.action)) == submitted
                for option in options
            )
        if not published:
            raise ValueError("The proposed decision is not a published option")
        if subcontext == "run_budget":
            action = validate_run_budget_action(state, row, action)
        elif row.context == "mid_batch":
            from backend.workflow.agent_nodes.mid_batch import normalize_mid_batch_action
            action = normalize_mid_batch_action(action)
    else:
        action = validate_gate_action(state, row.gate, action, actor="user")
    return deepcopy(action)


def build_proposal(state, row, action, text, scope):
    action = validated_proposal_action(state, row, action)
    return {"token": uuid4().hex, "scope": scope, "text": text,
            "action": action, "action_digest": answer_digest(action)}


def current_text_proposal(state, row):
    proposal = row.pending_text_proposal or {}
    scope = proposal.get("scope")
    if (row.status == "open" and isinstance(scope, dict)
            and scope == proposal_scope(state, row, answer_digest({"text": proposal.get("text")}))):
        return proposal
    return None
