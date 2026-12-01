"""Plan-format detection and read-only enforcement for legacy sessions."""
from __future__ import annotations

from typing import Any, Literal, Optional


class StructuredReadOnlyError(RuntimeError):
    """The session contains a legacy structured plan and cannot execute."""


def plan_format(state: Any) -> Literal["structured", "text"]:
    value = str(getattr(state, "plan_format", "structured") or "structured")
    return "text" if value == "text" else "structured"


def _has_structured_plan(plan: Any) -> bool:
    if plan is None:
        return False
    body = str(getattr(plan, "body", "") or "").strip()
    structured_markers = bool(
        getattr(plan, "steps", None)
        or getattr(plan, "scope_contract_version", None)
        or getattr(plan, "foundation_inventory_id", None)
    )
    if body:
        # A body-bearing plan is text only when it has no structured steps.
        # Foundation scope fields are legitimate metadata on an executable text
        # plan (the Host writes them during scope correction), so they do not
        # turn the plan into a read-only structured artifact. A forged body over
        # structured steps is still a structured producer artifact.
        return bool(getattr(plan, "steps", None))
    return bool(
        structured_markers
        or str(getattr(plan, "status", "") or "") in {"approved", "pi_reviewing"}
        or getattr(plan, "approved_at", None)
    )


def _body_plan_ids(state: Any) -> set[str]:
    ids: set[str] = set()
    for plan in [
        getattr(state, "current_plan", None),
        *(getattr(state, "plan_versions", None) or []),
    ]:
        if plan is not None and str(getattr(plan, "body", "") or "").strip():
            ids.add(str(getattr(plan, "id", "") or ""))
    for entry in getattr(state, "plan_dialogue_history", None) or []:
        if not isinstance(entry, dict):
            continue
        raw_plan = entry.get("plan")
        if isinstance(raw_plan, dict) and str(raw_plan.get("body") or "").strip():
            ids.add(str(raw_plan.get("id") or ""))
    return ids


def _retained_plan_map(state: Any) -> dict[str, Any]:
    plans: dict[str, Any] = {}
    for plan in [
        getattr(state, "current_plan", None),
        *(getattr(state, "plan_versions", None) or []),
    ]:
        plan_id = str(getattr(plan, "id", "") or "") if plan is not None else ""
        if plan_id:
            plans[plan_id] = plan
    for entry in getattr(state, "plan_dialogue_history", None) or []:
        if not isinstance(entry, dict):
            continue
        raw_plan = entry.get("plan")
        if not isinstance(raw_plan, dict):
            continue
        plan_id = str(raw_plan.get("id") or "")
        if plan_id:
            plans.setdefault(plan_id, raw_plan)
    return plans


def _raw_plan_is_structured(raw_plan: Any) -> bool:
    if not isinstance(raw_plan, dict):
        return False
    body = str(raw_plan.get("body") or "").strip()
    structured_markers = bool(
        raw_plan.get("steps")
        or raw_plan.get("scope_contract_version")
        or raw_plan.get("foundation_inventory_id")
    )
    if body:
        return bool(raw_plan.get("steps"))
    return bool(
        structured_markers
        or str(raw_plan.get("status") or "") in {"approved", "pi_reviewing"}
        or raw_plan.get("approved_at")
    )


def _historical_plan_references(state: Any) -> set[str]:
    """Plan ids retained by records that can own a historical plan version."""
    references: set[str] = set()
    for collection in (
        "code_history",
        "publication_figures",
        "publication_tables",
        "figure_revision_tasks",
        "analysis_log",
        "batch_reviews",
        "accepted_foundation_inventories",
        "cohort_declarations",
        "adata_checkpoints",
        "gate_decision_records",
    ):
        for record in getattr(state, collection, None) or []:
            if isinstance(record, dict):
                values = [
                    record.get("plan_id"),
                    record.get("source_plan_id"),
                    *(record.get("consumer_plan_ids") or []),
                ]
            else:
                values = [
                    getattr(record, "plan_id", None),
                    getattr(record, "source_plan_id", None),
                    *(getattr(record, "consumer_plan_ids", None) or []),
                ]
            references.update(str(value) for value in values if str(value or ""))
    loop = getattr(state, "round_loop", None)
    if loop is not None:
        for record in (
            getattr(loop, "additional_execution_dispatches", None) or []
        ):
            plan_id = str(getattr(record, "plan_id", "") or "")
            if plan_id:
                references.add(plan_id)
        for holder in (
            getattr(loop, "pending_execution_review", None),
            getattr(loop, "pending_text_revision_dispatch", None),
        ):
            plan_id = str(getattr(holder, "plan_id", "") or "")
            if plan_id:
                references.add(plan_id)
    return references


def structured_artifacts_present(state: Any) -> bool:
    """Detect actual structured artifacts regardless of a client marker."""
    if _has_structured_plan(getattr(state, "current_plan", None)):
        return True
    for plan in getattr(state, "plan_versions", None) or []:
        if _has_structured_plan(plan):
            return True
    for entry in getattr(state, "plan_dialogue_history", None) or []:
        if isinstance(entry, dict) and _raw_plan_is_structured(
            entry.get("plan")
        ):
            return True
    text_plan_ids = _body_plan_ids(state)
    plan_map = _retained_plan_map(state)
    code_plan_ids = {
        str(getattr(receipt, "plan_id", "") or "")
        for receipt in (getattr(state, "code_history", None) or [])
    }
    for plan_id in _historical_plan_references(state):
        plan = plan_map.get(plan_id)
        if plan is not None:
            if _has_structured_plan(plan):
                return True
            continue
        # Only execution evidence treats an unresolvable plan id as a
        # historical structured reference. Auxiliary artifacts may retain ids
        # from deleted auxiliary plans and must not lock a valid text session.
        if plan_id in code_plan_ids and plan_id not in text_plan_ids:
            return True
    for field in ("post_execution_reviews", "plan_evidence_reconciliations"):
        for record in getattr(state, field, None) or []:
            if not isinstance(record, dict):
                continue
            plan_id = str(record.get("plan_id") or "")
            if plan_id and plan_id not in text_plan_ids:
                return True
    return False


def _unused_pending_session(state: Any) -> bool:
    if getattr(state, "status", None) != "pending" or getattr(state, "analysis_phase", None) != "exploration":
        return False
    if not hasattr(state, "model_dump"):
        return False
    # Only setup metadata and the original inputs may differ from a new
    # session. Unknown execution fields retain the read-only classification.
    setup_fields = {
        "id", "user_id", "name", "created_at", "updated_at", "last_sync_timestamp",
        "scai_version", "state_version", "lifecycle_generation", "artifact_registry_version",
        "data_files", "treatment_groups", "biochemistry_indicators", "generic_upload_receipts",
        "detected_sample_counts", "bulk_input_profiles", "initial_instruction", "research_mandate",
        "max_rounds", "round_wait_seconds", "max_directions_per_gate", "plan_review_wait_seconds",
        "auto_approve_plans", "max_integration_cycles", "independent_reviewer_enabled",
        "custom_prompts", "custom_models", "custom_temperatures", "agent_server_configs",
        "deg_thresholds", "agent_vision_settings", "literature_config", "config_snapshot",
        "sandbox_state", "round_loop", "budget_usage",
    }
    if state.model_dump(exclude_defaults=True, exclude=setup_fields):
        return False
    if state.budget_usage.model_dump(exclude_defaults=True, exclude={"updated_at"}):
        return False
    sandbox = getattr(state, "sandbox_state", None) or {}
    loop = state.round_loop.model_dump(exclude_defaults=True)
    if loop and not (loop == {"phase": "closed"} and sandbox.get("plan_read_only_notice")):
        return False
    return (
        not sandbox.get("runtime_revision") and not sandbox.get("saved_runtime_revision")
        and not (sandbox.keys() - {"plan_read_only_notice", "runtime_revision", "saved_runtime_revision"})
    )


def is_structured_read_only(state: Any) -> bool:
    if plan_format(state) != "text":
        return True
    return structured_artifacts_present(state)


def ensure_plan_writable(state: Any) -> None:
    if is_structured_read_only(state):
        raise StructuredReadOnlyError(
            "This session contains a legacy structured plan and cannot run new "
            "analysis. Results, reports, exports and snapshots remain available."
        )


def apply_structured_read_only(state: Any) -> bool:
    """Withdraw execution affordances from a legacy session.

    Returns whether anything actually changed, so a load path only persists a
    session whose stored state was not already normalized.
    """
    if plan_format(state) == "structured" and _unused_pending_session(state):
        state.plan_format = "text"
        sandbox = getattr(state, "sandbox_state", None)
        if sandbox:
            sandbox.pop("plan_read_only_notice", None)
        return True
    if not is_structured_read_only(state):
        return False
    from backend.models.schemas import TaskStatus
    from backend.services.escalations import withdraw_escalations

    changed = False
    try:
        if withdraw_escalations(state, reason="structured_read_only"):
            changed = True
    except Exception:
        pass
    contexts = getattr(state, "pending_gate_context", None)
    if isinstance(contexts, dict) and contexts:
        contexts.clear()
        changed = True
    waiting = {
        TaskStatus.WAITING_PLAN_REVIEW,
        TaskStatus.WAITING_ANNOTATION,
        TaskStatus.WAITING_INPUT,
        TaskStatus.WAITING_SPECIES_INPUT,
        TaskStatus.RUNNING,
    }
    # GENERATING_REPORT is a permitted read-only report lifecycle.  Pausing it
    # here would interrupt the report-only output structured sessions may keep.
    if getattr(state, "status", None) in waiting:
        state.pre_pause_status = None
        state.status = TaskStatus.PAUSED
        changed = True
    for field_name, cleared in (
        ("wait_input_reason", None),
        ("human_input_requested", False),
        ("llm_failure_info", None),
        ("agent_disabled_info", None),
    ):
        if getattr(state, field_name, None) not in (None, False):
            setattr(state, field_name, cleared)
            changed = True
    loop = getattr(state, "round_loop", None)
    if loop is not None and str(getattr(loop, "phase", "") or "") != "closed":
        loop.phase = "closed"
        changed = True
    sandbox_state = dict(getattr(state, "sandbox_state", None) or {})
    notice = (
        "Legacy structured sessions are read-only. Results, reports, exports "
        "and snapshots remain available."
    )
    if sandbox_state.get("plan_read_only_notice") != notice:
        sandbox_state["plan_read_only_notice"] = notice
        state.sandbox_state = sandbox_state
        changed = True
    return changed
