"""Results-only export/import and snapshot preservation of loop identity."""
from __future__ import annotations

import copy

import pytest

from backend.models.schemas import AnalysisState
from backend.services.adata_checkpoints.reconcile import scrub_runtime_dependent_state
from backend.services.loop_recovery import (
    LoopSealError,
    mark_loop_runtime_unavailable,
    seal_imported_loop_state,
)


def _payload() -> dict:
    state = AnalysisState(
        id="s", user_id="u", plan_format="text", current_round=2,
    )
    from backend.models.schemas import AnalysisPlan
    from backend.models.schema_parts.cohort import CohortDeclaration
    from backend.models.schema_parts.round_loop import (
        DispatchRecord, PendingBatchReview, ReviewContinuation,
    )

    plan = AnalysisPlan(
        id="plan-1", phase="exploration", stage="stage1",
        body="# Plan", status="approved",
        bioinformatics_run_scope_id="run-1",
        bioinformatics_settlement_scope_id="settle-1",
    )
    state.current_plan = plan
    state.plan_versions = [plan.model_copy(deep=True)]
    state.cohort_declarations = [CohortDeclaration(
        id="cohort-1", plan_id="plan-1", plan_version="plan-1",
        scope="full", accepted_by="user",
    )]
    state.bioinformatics_settlement_attempt_ids = {"settle-1": ["e1"]}
    state.round_loop.additional_execution_dispatches = [
        DispatchRecord(
            dispatch_id="dispatch-1", round_number=2,
            budget_scope="r2:stage1", stage="stage1",
            plan_id="plan-1", plan_version="plan-1",
            kind="additional", state="executing",
            run_scope_id="run-1",
        ),
        DispatchRecord(
            dispatch_id="dispatch-done", round_number=1,
            budget_scope="r1:stage1", stage="stage1",
            plan_id="plan-1", plan_version="plan-1",
            kind="initial", state="completed",
        ),
    ]
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="batch-1", dispatch_id="dispatch-1",
        round_number=2, budget_scope="r2:stage1", plan_id="plan-1",
        review_id="review-1",
    )
    state.round_loop.execution_review_continuation = ReviewContinuation(
        action="continue_workflow", review_id="review-0",
        dispatch_id="dispatch-done", reason="closed",
    )
    state.round_loop.budget_extensions = []
    return state.model_dump(mode="json")


def test_results_only_scrub_keeps_history_and_marks_only_active_dispatches():
    payload = _payload()
    before = copy.deepcopy(payload)
    scrubbed = scrub_runtime_dependent_state(payload)
    loop = scrubbed["round_loop"]
    active = next(
        item for item in loop["additional_execution_dispatches"]
        if item["dispatch_id"] == "dispatch-1"
    )
    done = next(
        item for item in loop["additional_execution_dispatches"]
        if item["dispatch_id"] == "dispatch-done"
    )
    assert active["runtime_resume_available"] is False
    assert active["continuation_note"]
    assert "runtime" in active["continuation_note"].lower()
    assert done["runtime_resume_available"] is None
    assert loop["pending_execution_review"]["runtime_resume_available"] is False
    assert scrubbed["plan_versions"][0]["bioinformatics_run_scope_id"] is None
    assert scrubbed["current_plan"]["bioinformatics_settlement_scope_id"] is None
    assert scrubbed["bioinformatics_settlement_attempt_ids"] == {}
    # Durable audit and counters stay; no fresh budget record is invented.
    assert scrubbed["cohort_declarations"] == before["cohort_declarations"]
    assert len(loop["additional_execution_dispatches"]) == 2
    assert loop["budget_extensions"] == []


def test_runtime_unavailable_marking_is_honest_and_idempotent():
    state = AnalysisState(id="s", user_id="u", plan_format="text", current_round=1)
    from backend.models.schemas import AnalysisPlan
    from backend.models.schema_parts.round_loop import DispatchRecord

    state.current_plan = AnalysisPlan(
        id="plan-1", phase="exploration", stage="stage1",
        body="# Plan", status="approved",
        bioinformatics_run_scope_id="run-1",
        bioinformatics_settlement_scope_id="settle-1",
    )
    state.round_loop.additional_execution_dispatches = [DispatchRecord(
        dispatch_id="dispatch-1", round_number=1,
        budget_scope="r1:stage1", stage="stage1",
        plan_id="plan-1", plan_version="plan-1",
        state="executing", run_scope_id="run-1",
    )]
    assert mark_loop_runtime_unavailable(state) is True
    record = state.round_loop.additional_execution_dispatches[0]
    assert record.runtime_resume_available is False
    assert record.run_scope_id is None
    assert state.current_plan.bioinformatics_run_scope_id is None
    assert mark_loop_runtime_unavailable(state) is False


def test_loop_seal_rejects_duplicate_or_missing_identity_without_mutation():
    state = AnalysisState(id="s", user_id="u", plan_format="text", current_round=1)
    from backend.models.schema_parts.round_loop import DispatchRecord

    state.round_loop.additional_execution_dispatches = [DispatchRecord(
        dispatch_id="same", round_number=1, budget_scope="r1:stage1",
        stage="stage1", plan_id="p", plan_version="p",
    )]
    seal_imported_loop_state(state)
    state.round_loop.additional_execution_dispatches.append(
        state.round_loop.additional_execution_dispatches[0].model_copy(deep=True)
    )
    with pytest.raises(LoopSealError, match="duplicate imported dispatch"):
        seal_imported_loop_state(state)


def test_structured_snapshot_restore_is_a_paused_read_only_copy():
    from backend.services.legacy_state_sanitizer import sanitize_legacy_state
    from backend.models.schemas import AnalysisPlan, TaskStatus

    state = AnalysisState(user_id="u", current_round=2)
    state.current_plan = AnalysisPlan(
        id="structured", phase="innovation", stage="full",
        steps=[], status="approved",
    )
    state.status = TaskStatus.WAITING_INPUT
    from backend.services.escalations import enqueue_escalation

    enqueue_escalation(state, __import__(
        "backend.services.escalations", fromlist=["build_safe_escalation"]
    ).build_safe_escalation(
        state, "round_acceptance", reason="test",
        mandate=state.research_mandate,
        context={"instance_id": "i", "round_number": 2},
    ))
    assert sanitize_legacy_state(state, workflow_active=False) is True
    assert state.status == TaskStatus.PAUSED
    assert state.round_loop.phase == "closed"
    assert not [row for row in state.escalations if row.status in {"open", "queued"}]
    assert state.pending_gate_context == {}
    assert state.sandbox_state["plan_read_only_notice"]


def test_restore_arm_keeps_structured_copy_paused_and_withdraws_gates(
    monkeypatch, tmp_path,
):
    from backend.models.schemas import (
        AnalysisPlan, EscalationOption, EscalationQuestion, EscalationRequest, TaskStatus,
    )
    from backend.services.gate_decisions import begin_gate_context
    from backend.services.round_snapshots import restore as restore_mod

    monkeypatch.setattr(
        "backend.config.get_session_workspace", lambda session_id: tmp_path,
    )
    state = AnalysisState(
        id="child", user_id="u", plan_format="text", current_round=2,
        status=TaskStatus.WAITING_INPUT,
    )
    state.current_plan = AnalysisPlan(
        id="structured", phase="innovation", stage="full",
        body="", steps=[], status="approved",
    )
    context = begin_gate_context(
        state, "round_acceptance", round_number=2, stage="full",
    )
    row = EscalationRequest(
        gate="round_acceptance",
        gate_instance_id=context["instance_id"],
        round_number=2,
        stage="full",
        question=EscalationQuestion(
            text="Continue?",
            options=[EscalationOption(label="Continue", action={"action": "continue"})],
        ),
        category="judgement",
        mode="manual",
        status="open",
    )
    state.escalations.append(row)

    restore_mod._arm(
        state,
        {"gate": "round_acceptance", "restored_status": "waiting_input"},
        "source",
        "snapshot-1",
        {},
    )
    assert state.status == TaskStatus.PAUSED
    assert state.round_loop.phase == "closed"
    assert row.status == "withdrawn"
    assert state.pending_gate_context == {}
    assert state.sandbox_state["plan_read_only_notice"]


def test_two_restore_owners_preserve_exact_unfinished_dispatch_and_budget(monkeypatch, tmp_path):
    from backend.models.schemas import AnalysisPlan, RoundResult
    from backend.models.schema_parts.round_loop import DispatchRecord, PendingDispatchIntent
    from backend.services.round_snapshots.restore import _arm
    from backend.services.execution_cycles import (
        record_dispatch, record_budget_extension, additional_cycles_used,
        budget_extension_total,
    )
    from backend.services.lineage_visibility import record_visible_for_state

    monkeypatch.setattr("backend.config.get_session_workspace", lambda _id: tmp_path)
    state = AnalysisState(id="source", user_id="u", plan_format="text", current_round=2)
    state.current_plan = AnalysisPlan(
        id="p", phase="innovation", stage="full", body="# Plan\n\nAnalyze the direction.",
        status="approved", round_number=2,
    )
    state.round_results = [RoundResult(round_number=1, lineage_id="main")]
    intent = PendingDispatchIntent(
        dispatch_id="unfinished", plan_id="p", plan_version="p", stage="full",
        budget_scope="r2:full", kind="additional",
    )
    record_dispatch(state, intent=intent).state = "executing"
    grant = record_budget_extension(
        state, budget_scope="r2:full", extra_cycles=2, escalation_id="grant-main",
    )
    capsule = {"gate": "round_acceptance", "restored_status": "waiting_input"}
    _arm(state, capsule, "source", "snapshot-1", {})
    first_branch = state.restore_branch_id
    state = AnalysisState.model_validate_json(state.model_dump_json())
    # A source record unavailable at the first restore cannot become visible
    # merely because another unfinished record shares its round.
    foreign = DispatchRecord(
        dispatch_id="not-inherited", round_number=2, stage="full", budget_scope="r2:full",
        plan_id="p", plan_version="p", kind="additional", lineage_id="main",
    )
    state.round_loop.additional_execution_dispatches.append(foreign)
    _arm(state, capsule, "child", "snapshot-2", {})
    state = AnalysisState.model_validate_json(state.model_dump_json())
    assert state.restore_branch_id != first_branch
    assert additional_cycles_used(state, budget_scope="r2:full") == 1
    assert budget_extension_total(state, "r2:full") == 2
    assert not record_visible_for_state(foreign, state)
    assert record_dispatch(state, intent=intent).dispatch_id == "unfinished"
    assert len(state.round_loop.additional_execution_dispatches) == 2
    assert record_budget_extension(
        state, budget_scope="r2:full", extra_cycles=2, escalation_id="grant-main",
    ).id == grant.id
    sibling_grant = grant.model_copy(update={"id": "foreign-grant", "lineage_id": "sibling"})
    state.round_loop.budget_extensions.append(sibling_grant)
    assert budget_extension_total(state, "r2:full") == 2
