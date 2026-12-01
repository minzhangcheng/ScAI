"""Text-plan foundation evidence, Host scope stamping and approval boundaries."""
from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.agents import bioinformatics_agent as facade
from backend.agents.bioinformatics import executor_execute
from backend.models.schemas import (
    AcceptedFoundationInventory,
    AnalysisPhase,
    AnalysisPlan,
    AnalysisState,
    DataFile,
    PlanAnalysisScope,
    PlanStep,
    ResearchMandate,
    TaskStatus,
)
from backend.models.schema_parts.adata_checkpoints import (
    AdataCheckpointRecord,
    canonical_id_set_digest,
)
from backend.services import plan_scope
from backend.services.plan_scope import (
    PlanScopeStatus,
    _accepted_round1_foundation_plan,
    _eligible_foundation_receipts,
    capture_accepted_foundation_inventory,
    clone_foundation_inventories_for_branch,
    foundation_evidence_report,
    render_innovation_scope_context,
    resolve_foundation_inventory,
    scope_correction_budget,
    validate_plan_scope_for_approval,
)
from backend.workflow.planning_parts import dialogue


@pytest.fixture(autouse=True)
def _isolate_session_registry():
    """The cold approval paths register their states in the process-wide
    session registry; restore it so later suites (auth ownership, config
    fan-out) never see these synthetic sessions."""
    from backend.state import sessions

    before = dict(sessions)
    yield
    sessions.clear()
    sessions.update(before)


def _text_plan(
    plan_id="round1-plan",
    *,
    round_number=1,
    stage="full",
    status="approved",
    revision_of=None,
    body="# Plan\n\nLoad and summarize the cohort.",
    steps=None,
    **updates,
) -> AnalysisPlan:
    payload = dict(
        id=plan_id,
        phase="exploration",
        stage=stage,
        round_number=round_number,
        body=body,
        steps=list(steps or []),
        status=status,
        revision_of=revision_of,
        cohort_declaration_draft={"scope": "full"},
    )
    payload.update(updates)
    return AnalysisPlan(**payload)


def _bulk_state(*, current_round=1, **updates) -> AnalysisState:
    state = AnalysisState(
        user_id="scope-0683",
        plan_format="text",
        current_round=current_round,
        analysis_phase=AnalysisPhase.EXPLORATION,
        data_files=[DataFile(
            filename="bulk_counts.tsv",
            file_path="/tmp/bulk_counts.tsv",
            section="sequencing",
            data_type="bulk RNA-seq",
        )],
        research_mandate=ResearchMandate(objective="x"),
        **updates,
    )
    return state


def _single_cell_state(*, current_round=1, **updates) -> AnalysisState:
    state = AnalysisState(
        user_id="scope-0683",
        plan_format="text",
        current_round=current_round,
        analysis_phase=AnalysisPhase.EXPLORATION,
        data_files=[DataFile(
            filename="cells.h5ad",
            file_path="/tmp/cells.h5ad",
            section="sequencing",
            data_type="scRNA-seq",
        )],
        research_mandate=ResearchMandate(objective="x"),
        **updates,
    )
    return state


def _receipt(
    state: AnalysisState,
    execution_id: str,
    *,
    code: str = "print('completed foundation work')",
    output: str = "completed",
    error: str | None = None,
    run_kind: str = "ordinary",
    modalities=None,
) -> object:
    executor_execute.bind_facade(facade)
    purpose, step_ids, binding_status, binding_reason = (
        executor_execute.execution_plan_binding(
            state, {"execution_purpose": "planned"}
        )
    )
    receipt = executor_execute.build_code_execution_receipt(
        state,
        code,
        SimpleNamespace(output=output, error=error, figures=[]),
        0.1,
        purpose,
        step_ids,
        {"cohort_generation": 1, "cohort_digest": "a" * 64},
        [],
        binding_status,
        binding_reason,
        [],
        executor_context=SimpleNamespace(
            executor_run_kind=run_kind,
            executor_run_scope_id="round1-run",
            executor_settlement_scope_id="round1-settlement",
            supplementary_request_id=None,
            resolved_adata_source_context={},
            adata_source=state.current_plan.adata_source,
        ),
        input_cohort={},
        execution_id=execution_id,
    )
    if modalities is not None:
        receipt.analysis_modalities = list(modalities)
    return receipt


def _checkpoint(
    plan_id: str,
    attempt_ids,
    *,
    checkpoint_id="checkpoint-r1",
    stage="stage1",
    boundary="stage1_complete",
) -> AdataCheckpointRecord:
    ids = sorted({str(value) for value in attempt_ids if str(value)})
    return AdataCheckpointRecord(
        checkpoint_id=checkpoint_id,
        status="available",
        boundary=boundary,
        boundary_event_id=f"event-{checkpoint_id}",
        round_number=1,
        planning_stage=stage,
        session_lineage_id="main",
        adata_lineage_id="adata-lineage-r1",
        source_plan_id=plan_id,
        blob_sha256="b" * 64,
        blob_relative_path=f"adata-checkpoints/blobs/{'b' * 64}.h5ad",
        size_bytes=1,
        n_obs=1,
        n_vars=1,
        source_preparation_ids_at_capture=["prep-r1"],
        source_preparation_id_count_at_capture=1,
        source_preparation_id_set_digest_at_capture=(
            canonical_id_set_digest(["prep-r1"])
        ),
        attempt_execution_ids_at_capture=ids,
        attempt_execution_id_count_at_capture=len(ids),
        attempt_execution_id_set_digest_at_capture=(
            canonical_id_set_digest(ids)
        ),
        execution_ids_at_capture=ids,
        execution_id_count_at_capture=len(ids),
        execution_id_set_digest_at_capture=canonical_id_set_digest(ids),
    )


def _inventory(
    *,
    inventory_id="foundation-v1-r1",
    plan_id="round1-plan",
    lineage_id="main",
    steps=None,
) -> AcceptedFoundationInventory:
    return AcceptedFoundationInventory(
        inventory_id=inventory_id,
        round_number=1,
        plan_id=plan_id,
        planning_stage="stage1",
        lineage_id=lineage_id,
        adata_checkpoint_id="checkpoint-r1",
        steps=list(steps or []),
    )


def _innovation_state(*, current_round=2, **updates) -> AnalysisState:
    state = AnalysisState(
        user_id="scope-0683",
        plan_format="text",
        current_round=current_round,
        analysis_phase=AnalysisPhase.INNOVATION,
        accepted_foundation_inventories=[_inventory()],
        research_mandate=ResearchMandate(objective="x"),
        **updates,
    )
    return state


# --------------------------------------------------------------- A1.1-A1.5


def test_bulk_text_plan_with_a_production_receipt_resolves_and_approves():
    """#1: a real text receipt is unverified and still evidences bulk work."""
    state = _bulk_state()
    round1 = _text_plan("round1-plan", stage="full", status="approved")
    state.current_plan = round1
    receipt = _receipt(state, "bulk-receipt", modalities=["bulk_rna_seq"])
    state.code_history = [receipt]

    inventory = resolve_foundation_inventory(state)

    assert receipt.plan_binding_status == "unverified"
    assert receipt.plan_step_ids == []
    assert inventory is not None
    assert inventory.evidence_execution_ids == ["bulk-receipt"]
    assert inventory.steps == []

    state.current_round = 2
    second = _text_plan("round2-plan", round_number=2, status="user_reviewing")
    state.current_plan = second
    decision = validate_plan_scope_for_approval(state, second)

    assert decision.valid is True
    assert decision.corrected_by == "host_text_plan_binding"
    assert second.scope_contract_version == plan_scope.SCOPE_CONTRACT_VERSION
    assert second.foundation_inventory_id == inventory.inventory_id


def test_bounded_inventory_keeps_the_bulk_receipt_from_the_tail():
    """#2: a pandas receipt and 600 plan-level receipts still keep bulk evidence."""
    state = _bulk_state()
    plan = _text_plan("round1-plan", stage="full", status="approved")
    state.current_plan = plan
    receipts = [_receipt(state, "pandas-receipt", code="import pandas")]
    for index in range(599):
        receipts.append(_receipt(
            state, f"receipt-{index:03d}", code=f"print({index})",
        ))
    receipts.append(_receipt(
        state, "bulk-tail", code="print('counts')",
        modalities=["bulk_rna_seq"],
    ))
    state.code_history = receipts

    inventory = resolve_foundation_inventory(state)

    assert inventory is not None
    assert "bulk-tail" in inventory.evidence_execution_ids
    assert len(inventory.evidence_execution_ids) == 512
    assert inventory.evidence_execution_ids[0] == "bulk-tail"


def test_plan_level_receipt_filters_reject_wrong_identity_and_kind():
    """#3: receipt-level negatives are excluded before any inventory is written."""
    state = _bulk_state()
    plan = _text_plan("round1-plan", stage="full", status="approved")
    state.current_plan = plan
    base = _receipt(state, "base", modalities=["bulk_rna_seq"])

    negatives = []
    wrong_round = copy.deepcopy(base)
    wrong_round.id = "wrong-round"
    wrong_round.round_number = 2
    negatives.append(wrong_round)
    wrong_branch = copy.deepcopy(base)
    wrong_branch.id = "wrong-branch"
    wrong_branch.lineage_id = "branch-x"
    negatives.append(wrong_branch)
    wrong_plan = copy.deepcopy(base)
    wrong_plan.id = "wrong-plan"
    wrong_plan.plan_id = "other-plan"
    negatives.append(wrong_plan)
    failed = copy.deepcopy(base)
    failed.id = "failed"
    failed.execution_status = "failed"
    negatives.append(failed)
    partial = copy.deepcopy(base)
    partial.id = "partial"
    partial.execution_status = "partial"
    negatives.append(partial)
    chat = copy.deepcopy(base)
    chat.id = "chat"
    chat.executor_run_kind = "chat"
    chat.execution_purpose = "supplementary"
    negatives.append(chat)
    supplementary = copy.deepcopy(base)
    supplementary.id = "supplementary"
    supplementary.execution_purpose = "supplementary"
    negatives.append(supplementary)

    for receipt in negatives:
        state.code_history = [receipt]
        state.accepted_foundation_inventories = []
        assert _eligible_foundation_receipts(
            state,
            plan_id="round1-plan",
            round_number=1,
            lineage_id="main",
        ) == []
        assert resolve_foundation_inventory(state) is None

    mixed = copy.deepcopy(base)
    mixed.id = "mixed-bulk"
    single = copy.deepcopy(base)
    single.id = "single-cell"
    single.analysis_modalities = ["single_cell"]
    state.code_history = [mixed, single]
    state.accepted_foundation_inventories = []
    assert resolve_foundation_inventory(state) is None


def test_superseded_revision_is_not_used_when_the_accepted_version_has_no_receipt():
    """#4: v2 is accepted and v1's receipts never stand in for it."""
    state = _bulk_state(current_round=2)
    v1 = _text_plan("v1", round_number=1, status="approved")
    v2 = _text_plan(
        "v2", round_number=1, status="approved", revision_of="v1",
    )
    state.current_plan = v2
    state.plan_versions = [v1, v2]

    selected = _accepted_round1_foundation_plan(state, "main")
    assert selected is not None and selected.id == "v2"

    state.current_round = 1
    state.current_plan = v1
    receipt = _receipt(state, "v1-receipt", modalities=["bulk_rna_seq"])
    receipt.plan_id = "v1"
    state.current_round = 2
    state.current_plan = v2
    state.code_history = [receipt]

    assert resolve_foundation_inventory(state) is None
    assert state.accepted_foundation_inventories == []


def test_stage1_plan_is_preferred_over_a_different_stage2_plan():
    """#5: Stage 2 receipts cannot become the second-round foundation."""
    state = _bulk_state(current_round=2)
    stage1 = _text_plan(
        "stage1-plan", round_number=1, stage="stage1", status="approved",
    )
    stage2 = _text_plan(
        "stage2-plan", round_number=1, stage="stage2", status="approved",
    )
    state.current_round = 1
    state.current_plan = stage2
    state.plan_versions = [stage1, stage2]
    receipt = _receipt(state, "stage2-receipt", modalities=["bulk_rna_seq"])
    receipt.plan_id = "stage2-plan"
    state.current_round = 2
    state.code_history = [receipt]
    state.current_plan = None

    selected = _accepted_round1_foundation_plan(state, "main")
    assert selected is not None and selected.id == "stage1-plan"
    assert resolve_foundation_inventory(state) is None
    assert state.accepted_foundation_inventories == []


def test_dialogue_history_is_only_the_legacy_fallback():
    """#6: retained plan_versions suppress the dialogue-history fallback."""
    state = _bulk_state(current_round=1)
    plan = _text_plan("dialogue-plan", round_number=1, status="approved")
    state.current_plan = plan
    receipt = _receipt(state, "dialogue-receipt", modalities=["bulk_rna_seq"])
    state.code_history = [receipt]
    state.plan_dialogue_history = [{
        "round": 1,
        "pi_decision": "approved",
        "plan": plan.model_dump(mode="json"),
    }]
    state.current_plan = None

    inventory = resolve_foundation_inventory(state)
    assert inventory is not None and inventory.plan_id == "dialogue-plan"

    state = _bulk_state(current_round=1)
    fallback = _text_plan("dialogue-plan", round_number=1, status="approved")
    state.current_plan = fallback
    other_receipt = _receipt(
        state, "other-receipt", modalities=["bulk_rna_seq"],
    )
    other_receipt.plan_id = "dialogue-plan"
    state.code_history = [other_receipt]
    state.plan_dialogue_history = [{
        "round": 1,
        "pi_decision": "approved",
        "plan": fallback.model_dump(mode="json"),
    }]
    state.plan_versions = [_text_plan(
        "version-plan", round_number=1, status="approved",
    )]
    state.current_plan = None

    selected = _accepted_round1_foundation_plan(state, "main")
    assert selected is not None and selected.id == "version-plan"
    # The version plan has no receipt, so the dialogue fallback is not used.
    assert resolve_foundation_inventory(state) is None


# --------------------------------------------------------------- A1.6-A1.7


def test_checkpoint_reconstruction_keeps_the_exact_captured_intersection():
    """#7: text-plan reconstruction never widens the checkpoint's attempt set."""
    state = _single_cell_state()
    plan = _text_plan("round1-plan", stage="stage1", status="approved")
    state.current_plan = plan
    state.code_history = [
        _receipt(state, "attempt-1", modalities=["single_cell"]),
        _receipt(state, "attempt-2", modalities=["single_cell"]),
        _receipt(state, "later-attempt", modalities=["single_cell"]),
    ]
    state.adata_checkpoints = [
        _checkpoint("round1-plan", ["attempt-1", "attempt-2"]),
    ]

    inventory = resolve_foundation_inventory(state)

    assert inventory is not None
    assert inventory.evidence_execution_ids == ["attempt-1", "attempt-2"]
    assert "later-attempt" not in inventory.evidence_execution_ids


def test_normal_capture_uses_only_ordinary_attempts_inside_the_checkpoint():
    """#8: chat and post-checkpoint receipts are not captured as foundation."""
    state = _single_cell_state()
    plan = _text_plan("round1-plan", stage="stage1", status="approved")
    state.current_plan = plan
    state.code_history = [
        _receipt(state, "attempt-1", modalities=["single_cell"]),
        _receipt(
            state, "attempt-chat", run_kind="chat",
            modalities=["single_cell"],
        ),
        _receipt(state, "attempt-later", modalities=["single_cell"]),
    ]
    checkpoint = _checkpoint("round1-plan", ["attempt-1", "attempt-chat"])

    inventory = capture_accepted_foundation_inventory(
        state, plan, checkpoint,
    )

    assert inventory.evidence_execution_ids == ["attempt-1"]


def test_missing_plan_falls_back_to_the_step_receipt_reconstruction():
    """#9: a step receipt without a retained plan still rebuilds legacy identity."""
    state = _single_cell_state()
    structured = _text_plan(
        "structured-plan", round_number=1, stage="stage1", status="approved",
        body="",
        steps=[PlanStep(
            id=1,
            title="Cluster",
            method="scanpy.tl.leiden",
            analysis_scope=PlanAnalysisScope(
                relationship="new", cohort_scope="full",
            ),
        )],
    )
    state.current_plan = structured
    receipt = _receipt(state, "step-receipt")
    receipt.plan_id = "missing-plan"
    receipt.plan_step_ids = [1]
    receipt.plan_binding_status = "candidate"
    state.current_plan = None
    state.plan_versions = []
    state.code_history = [receipt]
    state.adata_checkpoints = [
        _checkpoint("missing-plan", ["step-receipt"]),
    ]

    inventory = resolve_foundation_inventory(state)

    assert inventory is not None
    assert inventory.provenance == "reconstructed"
    assert inventory.steps[0].plan_step_id == 1
    assert inventory.steps[0].evidence_execution_ids == ["step-receipt"]


def test_steps_empty_inventory_renders_and_clones():
    """#10: an accepted text-plan inventory with no steps is usable."""
    state = _innovation_state(current_round=2)
    plan = _text_plan("round2-plan", round_number=2, status="user_reviewing")
    state.current_plan = plan

    rendered = render_innovation_scope_context(state, plan=plan)
    assert "foundation-v1-r1" in rendered

    copied = clone_foundation_inventories_for_branch(
        state, source_lineage_id="main", branch_id="branch-1",
    )
    assert copied == 1
    branch_inventory = next(
        inventory for inventory in state.accepted_foundation_inventories
        if inventory.lineage_id == "branch-1"
    )
    assert branch_inventory.steps == []


# ------------------------------------------------------------------- A2


def _scoped_step() -> PlanStep:
    return PlanStep(
        id=1,
        title="Sensitivity analysis",
        method="scanpy.tl.leiden",
        analysis_scope=PlanAnalysisScope(
            relationship="new", cohort_scope="full",
        ),
    )


def test_text_plan_identity_fields_are_host_stamped_without_spending_budget():
    """#11: every text-plan version is stamped and the correction budget is 0."""
    state = _innovation_state(current_round=2)
    versions = [
        _text_plan(f"plan-{index}", round_number=2, status="user_reviewing")
        for index in range(1, 4)
    ]

    for plan in versions:
        decision = validate_plan_scope_for_approval(state, plan)
        assert decision.valid is True
        assert decision.corrected is True
        assert decision.corrected_by == "host_text_plan_binding"
        assert plan.scope_contract_version == plan_scope.SCOPE_CONTRACT_VERSION
        assert plan.foundation_inventory_id == "foundation-v1-r1"
        assert decision.corrected_by != "bounded_correction"

    assert state.plan_scope_correction_attempts == {}
    assert scope_correction_budget(state, versions[-1])["attempts"] == 0


def test_host_binding_is_refused_when_foundation_lineage_is_wrong(monkeypatch):
    """#12: a lineage error is INVALID and never host-stamped."""
    state = _innovation_state(current_round=2)
    plan = _text_plan("plan-1", round_number=2, status="user_reviewing")
    wrong = _inventory(lineage_id="branch-other")
    monkeypatch.setattr(
        plan_scope, "resolve_foundation_inventory", lambda *a, **k: wrong,
    )

    decision = validate_plan_scope_for_approval(state, plan)

    assert decision.status is PlanScopeStatus.INVALID
    assert "foundation_lineage" in decision.error_codes
    assert decision.corrected is False
    assert decision.corrected_by is None
    assert plan.scope_contract_version is None
    assert plan.foundation_inventory_id is None


def test_structured_plan_still_uses_the_one_shot_correction_budget():
    """#13: structured plans keep the original bounded correction."""
    state = _innovation_state(current_round=2)
    first = _text_plan(
        "structured-1", round_number=2, status="user_reviewing",
        body="",
        steps=[_scoped_step()],
    )

    decision = validate_plan_scope_for_approval(state, first)

    assert decision.valid is True
    assert decision.corrected_by == "bounded_correction"
    assert scope_correction_budget(state, first)["attempts"] == 1
    assert state.plan_scope_correction_attempts

    second = _text_plan(
        "structured-2", round_number=2, status="user_reviewing",
        body="",
        steps=[_scoped_step()],
    )
    rejected = validate_plan_scope_for_approval(state, second)

    assert rejected.valid is False
    assert "scope_correction_exhausted" in rejected.error_codes
    assert rejected.corrected_by is None


def test_legacy_approved_replay_remains_valid():
    """#14: the legacy approved shortcut is unchanged."""
    state = _innovation_state(current_round=2)
    plan = _text_plan(
        "legacy-plan", round_number=2, status="approved",
        scope_contract_version=None, foundation_inventory_id=None,
    )

    decision = validate_plan_scope_for_approval(
        state, plan, allow_legacy_approved=True,
    )

    assert decision.valid is True
    assert decision.corrected is False
    assert decision.corrected_by is None
    assert plan.scope_contract_version is None
    assert plan.foundation_inventory_id is None


# ------------------------------------------------------------------- A4


def _routing_stub():
    from backend.workflow.routing import RoutingMixin

    class _Stub(RoutingMixin):
        session_id = "scope-0683"
        config = SimpleNamespace(max_rounds=5, convergence_rounds=3)

    return _Stub()


def _planning_workflow():
    from backend.workflow import planning as planning_facade

    dialogue.bind_facade(planning_facade)
    wf = SimpleNamespace(
        session_id="scope-0683",
        config=SimpleNamespace(max_rounds=5, convergence_rounds=3),
        _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(),
        _require_core_agent=AsyncMock(return_value=None),
        _build_planning_context=lambda _state: {},
        _report_direction_coverage_gaps=AsyncMock(),
        _unattended_gate_retries={},
        bioinformatics_agent=SimpleNamespace(
            generate_analysis_plan=AsyncMock(
                return_value=_text_plan(
                    "generated-plan", round_number=1, stage="stage2",
                    status="draft", body="# Generated plan\n\nQC.",
                )
            ),
            reset_history=None,
        ),
        pi_agent=SimpleNamespace(
            review_bioinfo_plan=AsyncMock(return_value={
                "decision": "approved",
                "feedback": "",
                "modifications": [],
                "adata_source": None,
            }),
        ),
    )
    return wf


@pytest.mark.asyncio
async def test_stage2_evidence_wait_resumes_and_plans_once():
    """#15: real routing clears the wait and the planner runs once."""
    state = AnalysisState(
        user_id="scope-0683",
        plan_format="text",
        current_round=1,
        analysis_phase=AnalysisPhase.EXPLORATION,
        research_mandate=ResearchMandate(objective="x"),
    )
    wf = _planning_workflow()
    graph = {
        "analysis_state": state,
        "planning_stage": "stage2",
        "should_continue": True,
    }

    waiting = await dialogue.prepare_planning_dialogue(wf, graph)

    assert waiting["plan_scope_waiting_for_input"] is True
    assert wf.bioinformatics_agent.generate_analysis_plan.await_count == 0
    assert _routing_stub()._after_input_wait(waiting) == "resume_planning"

    state.accepted_foundation_inventories = [_inventory(steps=[])]
    available = await dialogue.prepare_planning_dialogue(wf, graph)

    assert "_continue" in available
    assert graph["plan_scope_waiting_for_input"] is False
    assert graph["plan_scope_failure"] is None
    assert state.foundation_evidence_pending is None
    assert _routing_stub()._after_planning_dialogue(graph) != "wait_input"

    ctx = await dialogue.run_planning_dialogue_rounds(wf, available, graph)
    assert wf.bioinformatics_agent.generate_analysis_plan.await_count == 1
    assert state.current_plan.id == "generated-plan"
    assert ctx["_continue"] is True


@pytest.mark.asyncio
async def test_non_innovation_planning_clears_stale_evidence_wait_flags():
    """#16: an exploration planning run does not inherit a stale evidence wait."""
    state = AnalysisState(
        user_id="scope-0683",
        plan_format="text",
        current_round=1,
        analysis_phase=AnalysisPhase.EXPLORATION,
        research_mandate=ResearchMandate(objective="x"),
    )
    state.current_plan = _text_plan(
        "exploration-plan", round_number=1, stage="full", status="approved",
    )
    state.foundation_evidence_pending = {"available": False, "missing": ["x"]}
    wf = _planning_workflow()
    graph = {
        "analysis_state": state,
        "planning_stage": "full",
        "plan_scope_waiting_for_input": True,
        "plan_scope_failure": {"status": "evidence_missing"},
        "should_continue": True,
    }

    ctx = await dialogue.prepare_planning_dialogue(wf, graph)

    assert "_continue" in ctx
    assert graph["plan_scope_waiting_for_input"] is False
    assert graph["plan_scope_failure"] is None
    assert state.foundation_evidence_pending is None


# ------------------------------------------------------------------- A5


def _online_workflow():
    from backend.workflow.core import SingleCellAnalysisWorkflow

    wf = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "scope-0683"
    wf._settings_provider = None
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    wf._wait_for_llm_intervention = AsyncMock()
    return wf


def _online_gate_state(plan):
    from backend.services.gate_decisions import (
        begin_gate_context,
        bind_gate_mandate,
        gate_context,
    )

    state = AnalysisState(
        user_id="scope-0683",
        plan_format="text",
        current_round=2,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        research_mandate=ResearchMandate(objective="x"),
    )
    state.current_plan = plan
    begin_gate_context(
        state, "plan_review", round_number=2, stage=plan.stage,
        plan_id=plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    context = gate_context(state, "plan_review")
    context["pending_actor"] = "user"
    context["pending_action"] = {"action": "approve"}
    return state


def _stage2_text_plan(plan_id="stage2-plan", **updates):
    return _text_plan(
        plan_id, round_number=2, stage="stage2", status="user_reviewing",
        **updates,
    )


@pytest.mark.asyncio
async def test_approval_entries_refuse_missing_foundation_evidence(monkeypatch):
    """#17: online, both cold paths and Co-PI all stop before approval writes."""
    from backend.routes import interaction
    from backend.tests.test_phase2_plan_revision_flow import (
        _revision, _state as _revision_state,
    )
    from backend.tests.test_phase2_review_fixes import (
        _plan_gate_state, _stage2_plan,
    )
    from backend.workflow.planning_parts.dialogue import (
        _approve_text_revision_directly,
    )

    # Online approval: the pre-validation records a wait and never approves.
    online_plan = _stage2_text_plan()
    online_state = _online_gate_state(online_plan)
    online_wf = _online_workflow()
    online_graph = {"plan_approved": False}
    assert await online_wf._approve_plan(
        online_graph, online_plan, online_state, "approved",
    ) is False
    assert online_plan.status != "approved"
    assert online_state.round_loop.pending_text_revision_dispatch is None
    assert online_graph["plan_scope_waiting_for_input"] is True

    # First cold path (row-backed): the caller transaction restores the state.
    cold_plan = _stage2_plan()
    cold_state, cold_row = _plan_gate_state(cold_plan)
    cold_row_before = (
        cold_row.status, cold_row.answer_digest, cold_row.deadline_at,
        cold_row.resolution_phase,
    )
    cold_status_before = cold_state.status
    from backend.services.restart_intent import restart_intent_of

    cold_intent_before = restart_intent_of(cold_state)
    with pytest.raises(HTTPException) as cold_error:
        await interaction._answer_escalation_locked(
            "s", cold_state, cold_row, action={"action": "approve"},
        )
    assert cold_error.value.status_code == 409
    assert cold_error.value.detail["code"] == "plan_scope_evidence_missing"
    assert cold_error.value.detail["return_to_gate"] is True
    assert (
        cold_row.status, cold_row.answer_digest, cold_row.deadline_at,
        cold_row.resolution_phase,
    ) == cold_row_before
    assert cold_state.status == cold_status_before
    assert cold_state.current_plan.status != "approved"
    assert cold_state.round_loop.pending_text_revision_dispatch is None
    assert restart_intent_of(cold_state) is cold_intent_before

    # Second cold path (legacy route): 409 and the stored gate stays intact.
    legacy_plan = _text_plan(
        "plan-2", round_number=2, stage="stage2", status="user_reviewing",
        revision_of="plan-1", change_explanation="Rework.",
    )
    legacy_prev = _text_plan(
        "plan-1", round_number=2, stage="stage2", status="approved",
        approved_by="user",
    )
    legacy_state = AnalysisState(
        user_id="user-1",
        status=TaskStatus.WAITING_PLAN_REVIEW,
        plan_format="text",
        current_round=2,
        research_mandate=ResearchMandate(objective="x"),
    )
    legacy_state.current_plan = legacy_plan
    legacy_state.plan_versions = [legacy_prev]
    from backend.services.gate_decisions import (
        begin_gate_context, prepare_gate_presentation,
    )

    begin_gate_context(
        legacy_state, "plan_revision", round_number=2, stage="stage2",
        plan_id=legacy_plan.id,
    )
    presentation, _created = prepare_gate_presentation(
        legacy_state, "plan_revision", wait_seconds=0, plan_id=legacy_plan.id,
    )
    legacy_status_before = legacy_state.status
    from backend.services.restart_intent import restart_intent_of

    legacy_intent_before = restart_intent_of(legacy_state)
    legacy_context_before = dict(
        __import__(
            "backend.services.gate_decisions", fromlist=["gate_context"]
        ).gate_context(legacy_state, "plan_revision")
    )

    async def owner(*_args, **_kwargs):
        return legacy_state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(
        interaction, "async_save_session", AsyncMock(return_value=True),
    )
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", AsyncMock())
    monkeypatch.setattr(interaction, "notify_reconnect", AsyncMock())
    from backend.models.api_requests import PlanReviewRequest

    request = SimpleNamespace(state=SimpleNamespace(user_id="user-1"))
    with pytest.raises(HTTPException) as legacy_error:
        await interaction.submit_plan_review(
            "session-1", request, PlanReviewRequest(
                action="approve", origin="user",
                gate_instance_id=presentation["instance_id"],
                presentation_revision=presentation["presentation_revision"],
            ),
        )
    assert legacy_error.value.status_code == 409
    assert legacy_error.value.detail["code"] == "plan_scope_evidence_missing"
    reloaded = AnalysisState.model_validate_json(
        legacy_state.model_dump_json()
    )
    assert reloaded.current_plan.status == "user_reviewing"
    assert reloaded.round_loop.pending_text_revision_dispatch is None
    assert reloaded.status == legacy_status_before
    assert restart_intent_of(reloaded) is None
    assert legacy_intent_before is None
    from backend.services.gate_decisions import gate_context

    assert (
        gate_context(reloaded, "plan_revision").get("instance_id")
        == legacy_context_before.get("instance_id")
    )

    # Co-PI / finalizer direct approval: returns to the user gate.
    co_pi_state = _revision_state("tiered")
    co_pi_state.accepted_foundation_inventories = []
    co_pi_plan = _revision()
    co_pi_owner = SimpleNamespace(
        session_id="s", _send_state_sync=AsyncMock(),
    )
    approved = await _approve_text_revision_directly(
        co_pi_owner, {}, co_pi_state, co_pi_plan,
        previous_plan=co_pi_state.current_plan,
    )
    assert approved is False
    assert co_pi_plan.status == "user_reviewing"
    assert co_pi_state.round_loop.pending_text_revision_dispatch is None
    from backend.services.gate_decisions import gate_context

    trigger = gate_context(
        co_pi_state, "plan_revision",
    )["forced_hard_trigger"]
    assert trigger["code"] == "plan_scope_evidence_missing"


@pytest.mark.asyncio
async def test_approval_entries_stamp_identity_fields_when_evidence_is_available(
    monkeypatch,
):
    """#18: the same entries write both Host identity fields on approval."""
    from backend.routes import interaction
    from backend.tests.test_phase2_plan_revision_flow import (
        _revision, _state as _revision_state,
    )
    from backend.tests.test_phase2_review_fixes import (
        _plan_gate_state, _stage2_plan,
    )
    from backend.workflow.planning_parts.dialogue import (
        _approve_text_revision_directly,
    )

    online_plan = _stage2_text_plan()
    online_state = _online_gate_state(online_plan)
    online_state.accepted_foundation_inventories = [_inventory()]
    online_wf = _online_workflow()
    online_graph = {"plan_approved": False}
    assert await online_wf._approve_plan(
        online_graph, online_plan, online_state, "approved",
    ) is True
    assert online_plan.scope_contract_version == plan_scope.SCOPE_CONTRACT_VERSION
    assert online_plan.foundation_inventory_id == "foundation-v1-r1"
    assert online_graph["plan_scope_correction_used"] is False

    cold_plan = _stage2_plan()
    cold_state, cold_row = _plan_gate_state(cold_plan)
    cold_state.accepted_foundation_inventories = [_inventory()]
    answer = await interaction._apply_structured_answer(
        "s", cold_state, cold_row, {"action": "approve"},
        coordinator={"workflow": None},
    )
    assert answer["applied"] is True
    assert cold_plan.scope_contract_version == plan_scope.SCOPE_CONTRACT_VERSION
    assert cold_plan.foundation_inventory_id == "foundation-v1-r1"

    co_pi_state = _revision_state("tiered")
    co_pi_plan = _revision()
    co_pi_owner = SimpleNamespace(
        session_id="s", _send_state_sync=AsyncMock(),
    )
    approved = await _approve_text_revision_directly(
        co_pi_owner, {}, co_pi_state, co_pi_plan,
        previous_plan=co_pi_state.current_plan,
    )
    assert approved is True
    assert co_pi_plan.scope_contract_version == plan_scope.SCOPE_CONTRACT_VERSION
    assert co_pi_plan.foundation_inventory_id == "foundation-v1-r1"

    # Legacy cold route: the same identity stamping happens through the HTTP
    # approval boundary when the workflow is gone.
    from backend.models.api_requests import PlanReviewRequest
    from backend.routes import interaction
    from backend.services.gate_decisions import (
        begin_gate_context, prepare_gate_presentation,
    )

    legacy_plan = _text_plan(
        "plan-2", round_number=2, stage="stage2", status="user_reviewing",
        revision_of="plan-1", change_explanation="Rework.",
    )
    legacy_prev = _text_plan(
        "plan-1", round_number=2, stage="stage2", status="approved",
        approved_by="user",
    )
    legacy_state = AnalysisState(
        user_id="user-1",
        status=TaskStatus.WAITING_PLAN_REVIEW,
        plan_format="text",
        current_round=2,
        research_mandate=ResearchMandate(objective="x"),
        accepted_foundation_inventories=[_inventory()],
    )
    legacy_state.current_plan = legacy_plan
    legacy_state.plan_versions = [legacy_prev]
    begin_gate_context(
        legacy_state, "plan_revision", round_number=2, stage="stage2",
        plan_id=legacy_plan.id,
    )
    presentation, _created = prepare_gate_presentation(
        legacy_state, "plan_revision", wait_seconds=0, plan_id=legacy_plan.id,
    )

    async def owner(*_args, **_kwargs):
        return legacy_state

    monkeypatch.setattr(interaction, "require_session_ownership", owner)
    monkeypatch.setattr(interaction, "workflows", {})
    monkeypatch.setattr(
        interaction, "async_save_session", AsyncMock(return_value=True),
    )
    monkeypatch.setattr(interaction, "_pause_and_restart_ws", AsyncMock())
    monkeypatch.setattr(interaction, "notify_reconnect", AsyncMock())
    request = SimpleNamespace(state=SimpleNamespace(user_id="user-1"))
    response = await interaction.submit_plan_review(
        "session-1", request, PlanReviewRequest(
            action="approve", origin="user",
            gate_instance_id=presentation["instance_id"],
            presentation_revision=presentation["presentation_revision"],
        ),
    )
    assert response.success is True
    assert legacy_plan.status == "approved"
    assert legacy_plan.scope_contract_version == plan_scope.SCOPE_CONTRACT_VERSION
    assert legacy_plan.foundation_inventory_id == "foundation-v1-r1"


@pytest.mark.asyncio
async def test_online_inner_scope_failure_rolls_back_before_recording_rejection(
    monkeypatch,
):
    """#19: a failure after the outer check cannot persist an approved state."""
    from backend.services.plan_scope import (
        PlanScopeStatus, PlanScopeValidationResult,
    )

    plan = _stage2_text_plan()
    state = _online_gate_state(plan)
    state.accepted_foundation_inventories = [_inventory()]
    wf = _online_workflow()
    real = plan_scope.validate_plan_scope_for_approval
    calls = {"count": 0}

    def fail_inside(current_state, current_plan, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return real(current_state, current_plan, **kwargs)
        return PlanScopeValidationResult(
            status=PlanScopeStatus.EVIDENCE_MISSING,
            errors=["the inventory disappeared between checks"],
            error_codes=["foundation_evidence_missing"],
            missing=["accepted Round 1 foundation inventory"],
            detail="the inventory disappeared between checks",
        )

    monkeypatch.setattr(
        plan_scope, "validate_plan_scope_for_approval", fail_inside,
    )

    assert await wf._approve_plan(
        {"plan_approved": False}, plan, state, "approved",
    ) is False
    assert plan.status != "approved"
    assert state.round_loop.pending_text_revision_dispatch is None
    assert state.gate_decision_records
    assert state.gate_decision_records[-1].action["applied"] is False


@pytest.mark.asyncio
async def test_finalizer_revision_approval_uses_the_same_scope_gate():
    """#17 (finalizer entry): a commit still needs foundation evidence."""
    from backend.tests.test_phase2_plan_revision_flow import (
        _revision, _state as _revision_state,
    )
    from backend.workflow.planning_parts.dialogue import (
        _finalize_text_plan_from_dialogue,
    )

    state = _revision_state("tiered")
    state.accepted_foundation_inventories = []
    state.plan_versions = [state.current_plan]
    final_plan = _revision()
    owner = SimpleNamespace(
        session_id="s",
        _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(),
        pi_agent=SimpleNamespace(
            generate_final_plan_from_dialogue=AsyncMock(return_value={
                "decision": "commit",
                "plan": final_plan,
            }),
        ),
    )
    graph = {"analysis_state": state, "plan_approved": False}

    await _finalize_text_plan_from_dialogue(
        owner, state, graph, [], 1, "max_rounds",
        planning_stage="stage2",
    )

    assert graph["plan_approved"] is False
    assert final_plan.status == "user_reviewing"
    assert state.round_loop.pending_text_revision_dispatch is None


def test_report_uses_the_accepted_plan_identity_for_missing_receipts():
    """A superseded version's receipts do not satisfy the missing list."""
    state = _bulk_state()
    v1 = _text_plan("v1", round_number=1, status="approved")
    v2 = _text_plan(
        "v2", round_number=1, status="approved", revision_of="v1",
    )
    state.current_plan = v1
    receipt = _receipt(state, "v1-bulk", modalities=["bulk_rna_seq"])
    receipt.plan_id = "v1"
    state.code_history = [receipt]
    state.current_plan = v2
    state.plan_versions = [v1, v2]
    state.current_round = 2
    state.accepted_foundation_inventories = []

    report = foundation_evidence_report(state)

    assert report["available"] is False
    assert "approved Round 1 plan" not in report["missing"]
    assert "successful Round 1 execution receipts" in report["missing"]
