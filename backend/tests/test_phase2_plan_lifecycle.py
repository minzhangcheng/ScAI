"""Text plan authoring, host-bound declarations and approval lifecycle."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents.bioinformatics_agent import BioinformaticsAgent
from backend.agents.bioinformatics import planning as planning_module
from backend.agents.bioinformatics.planning import PlanningMixin
from backend.models.plan_text import plan_body, structured_payload_as_text
from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    GateDecision,
    ResearchMandate,
    TaskStatus,
)
from backend.models.schema_parts.analysis import (
    BulkInputProfile,
    DataFile,
    SampleCountRecord,
    TreatmentGroup,
)
from backend.models.schema_parts.session import (
    AcceptedFoundationInventory,
    AcceptedFoundationStep,
)
from backend.models.schema_parts.working_memory import DesignMap
from backend.models.schema_parts.round_loop import PendingBatchReview
from backend.services.gate_decisions import (
    begin_gate_context,
    bind_gate_mandate,
    gate_context,
)
from backend.services.plan_versions import (
    PlanVersionError,
    bind_cohort_declaration,
    cohort_declaration_for_plan,
)
from backend.services.plan_scope import render_innovation_text_context
from backend.workflow import SingleCellAnalysisWorkflow


def _state(*, autonomy="manual") -> AnalysisState:
    return AnalysisState(
        user_id="owner",
        plan_format="text",
        current_round=2,
        status=TaskStatus.WAITING_PLAN_REVIEW,
        research_mandate=ResearchMandate(objective="x", autonomy=autonomy),
    )


def _plan(stage="full", **overrides) -> AnalysisPlan:
    payload = dict(
        id=f"plan-{stage}",
        phase="exploration",
        stage=stage,
        body="# Approved plan\n\nQC, cluster and annotate.",
        cohort_declaration_draft={"scope": "full"},
        steps=[],
        status="user_reviewing",
        approved_by="user",
    )
    payload.update(overrides)
    return AnalysisPlan(**payload)


class _PlanAgent(PlanningMixin):
    _research_context_block = lambda self, state: ""
    _method_decision_guidance_block = lambda self, *parts: ""
    _call_text_plan_json = AsyncMock()

    async def _notify(self, *args, **kwargs):
        return None


class _GuidanceEnabledPlanAgent(_PlanAgent):
    """Exercise the real guidance path with a provider that opts in."""

    _method_decision_guidance_block = PlanningMixin._method_decision_guidance_block

    def __init__(self):
        self._provider = SimpleNamespace(
            get_method_decision_guidance_enabled=lambda: True,
        )


@pytest.mark.asyncio
async def test_text_generation_is_body_canonical_and_requires_declaration():
    agent = _PlanAgent()
    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "# Plan\n\nRun QC and clustering.",
        "cohort_declaration": {"scope": "full"},
    })
    plan = await BioinformaticsAgent._generate_text_analysis_plan(
        agent,
        _state(),
        pi_tasks=["QC"],
        overview="strategy",
        phase="exploration",
        planning_stage="stage1",
        previous_results=None,
        existing_plan=None,
    )
    assert plan_body(plan) == "# Plan\n\nRun QC and clustering."
    assert plan.steps == []
    assert plan.cohort_declaration_draft["scope"] == "full"
    assert plan.overview

    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "",
        "cohort_declaration": {"scope": "full"},
    })
    with pytest.raises(planning_module.PlanGenerationFailure):
        await BioinformaticsAgent._generate_text_analysis_plan(
            agent, _state(), pi_tasks=[], overview="", phase="exploration",
            planning_stage="stage1", previous_results=None, existing_plan=None,
        )


@pytest.mark.asyncio
async def test_missing_declaration_or_revision_explanation_is_technical_failure():
    agent = _PlanAgent()
    agent._call_text_plan_json = AsyncMock(return_value={"body": "# Plan"})
    with pytest.raises(planning_module.PlanGenerationFailure):
        await BioinformaticsAgent._generate_text_analysis_plan(
            agent, _state(), pi_tasks=[], overview="", phase="exploration",
            planning_stage="stage1", previous_results=None, existing_plan=None,
        )

    current = _plan()
    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "# Plan\n\nRevised.",
        "cohort_declaration": {"scope": "full"},
    })
    with pytest.raises(planning_module.PlanGenerationFailure):
        await BioinformaticsAgent._generate_text_analysis_plan(
            agent, _state(), pi_tasks=[], overview="", phase="exploration",
            planning_stage="full", previous_results=None, existing_plan=current,
        )


@pytest.mark.asyncio
async def test_tolerated_json_steps_are_rendered_once_without_step_control():
    agent = _PlanAgent()
    structured = {
        "overview": "A plan",
        "steps": [
            {"id": 1, "title": "QC", "method": "scanpy.pp.filter_cells"},
        ],
    }
    agent._call_text_plan_json = AsyncMock(return_value={
        "steps": structured["steps"],
        "cohort_declaration": {"scope": "full"},
    })
    plan = await BioinformaticsAgent._generate_text_analysis_plan(
        agent, _state(), pi_tasks=[], overview="", phase="exploration",
        planning_stage="stage1", previous_results=None, existing_plan=None,
    )
    assert "QC" in plan.body
    assert plan.steps == []
    assert plan.body == structured_payload_as_text({"steps": structured["steps"]}).strip()


def test_foundation_text_context_is_neutral_and_has_no_scope_schema():
    state = _state()
    state.current_plan = _plan()
    context = render_innovation_text_context(state, plan=state.current_plan)
    assert "analysis_scope" not in context
    assert "scope_contract_version" not in context


class _Workflow:
    session_id = "s"
    _settings_provider = None
    _plan_review_event = asyncio.Event()
    _plan_review_action = None
    _pause_event = asyncio.Event()
    _pause_transition_event = asyncio.Event()
    _send_message = AsyncMock()
    _send_state_sync = AsyncMock()

    def __init__(self):
        self.pi_agent = SimpleNamespace(
            review_bioinfo_plan=AsyncMock(),
            process_user_plan_feedback=AsyncMock(),
        )


@pytest.mark.asyncio
async def test_manual_text_approval_writes_version_declaration_and_intent():
    from backend.workflow import planning

    state = _state()
    # Round 1 exploration plans do not require a Round 1 foundation inventory;
    # this test exercises the approval writes, not the Innovation scope gate.
    state.current_round = 1
    plan = _plan()
    state.current_plan = plan
    wf = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._settings_provider = None
    wf._plan_review_event = asyncio.Event()
    wf._plan_review_action = None
    wf._pause_event = asyncio.Event()
    wf._pause_transition_event = asyncio.Event()
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    ensure = begin_gate_context(
        state, "plan_review", round_number=1, stage="full", plan_id=plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    ensure["pending_actor"] = "user"
    ensure["pending_action"] = {"action": "approve"}
    ok = await wf._approve_plan(
        {"plan_approved": False}, plan, state, "approved",
    )
    assert ok is True
    assert plan.status == "approved"
    assert cohort_declaration_for_plan(state, plan) is not None
    assert [version.id for version in state.plan_versions] == [plan.id]
    intent = state.round_loop.pending_text_revision_dispatch
    assert intent is not None and intent.plan_id == plan.id
    assert intent.kind == "initial"
    assert state.gate_decision_records[0].gate == "plan_review"


@pytest.mark.asyncio
async def test_stage2_approval_consumes_stage2_planning_continuation():
    from backend.models.schema_parts.round_loop import ReviewContinuation

    state = _state()
    state.round_loop.execution_review_continuation = ReviewContinuation(
        action="stage2_planning", review_id="review-1",
        dispatch_id="dispatch-1", reason="stage1 closed",
    )
    plan = _plan(stage="stage2")
    plan.status = "approved"
    state.current_plan = plan
    ensure = begin_gate_context(
        state, "plan_review", round_number=2, stage="stage2", plan_id=plan.id,
    )
    bind_gate_mandate(state, "plan_review")
    ensure["pending_actor"] = "user"
    ensure["pending_action"] = {"action": "approve"}
    wf = SingleCellAnalysisWorkflow.__new__(SingleCellAnalysisWorkflow)
    wf.session_id = "s"
    wf._settings_provider = None
    wf._send_message = AsyncMock()
    wf._send_state_sync = AsyncMock()
    assert await wf._approve_plan(
        {"plan_approved": False}, plan, state, "approved",
        allow_legacy_approved=True,
    ) is True
    assert state.round_loop.execution_review_continuation.consumed is True


def test_declaration_rejects_wrong_plan_identity_and_conflict():
    state = _state()
    plan = _plan()
    from backend.models.schema_parts.cohort import CohortDeclarationDraft

    draft = CohortDeclarationDraft.model_validate({"scope": "full"})
    first = bind_cohort_declaration(
        state, plan, draft, actor="user", decision_id="d1",
    )
    with pytest.raises(PlanVersionError):
        bind_cohort_declaration(
            state, plan, {"scope": "subset", "subset_rule": "T cells only"},
            actor="user", decision_id="d2",
        )
    assert plan.cohort_declaration_id == first.id
    assert len(state.cohort_declarations) == 1


@pytest.mark.asyncio
async def test_text_finalizer_commit_goes_through_user_gate(monkeypatch):
    from backend.workflow.planning_parts import dialogue
    from backend.models.schemas import AnalysisPlan

    state = _state()
    state.current_plan = None
    wf = SimpleNamespace(
        session_id="s",
        pi_agent=SimpleNamespace(
            generate_final_plan_from_dialogue=AsyncMock(return_value={
                "decision": "commit",
                "plan": AnalysisPlan(
                    id="final-plan", phase="exploration", stage="full",
                    body="# Final\n\nComplete.", steps=[],
                    status="user_reviewing",
                    cohort_declaration_draft={"scope": "full"},
                ),
            }),
        ),
        _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(),
        _report_direction_coverage_gaps=AsyncMock(),
    )
    workflow_state = {"analysis_state": state, "plan_approved": False}
    await dialogue._finalize_text_plan_from_dialogue(
        wf, state, workflow_state, [], 6, "max_rounds",
    )
    assert state.current_plan.body == "# Final\n\nComplete."
    assert workflow_state["plan_approved"] is False
    assert workflow_state.get("failed_node") is None


@pytest.mark.asyncio
async def test_text_finalizer_withdrawal_closes_without_dispatch_or_charge(
    monkeypatch,
):
    from backend.workflow.planning_parts import dialogue
    from backend.workflow.agent_nodes import text_plan_batch
    from backend.models.schema_parts.round_loop import (
        PendingBatchReview, RoundLoopState,
    )

    state = _state()
    state.current_plan = _plan(stage="stage1")
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="batch-1", dispatch_id="dispatch-1",
        round_number=2, budget_scope="r2:stage1", plan_id="plan-stage1",
        plan_version_text="plan-stage1", review_id="review-1",
        batch={"status": "completed"}, review={
            "control_action": "request_changes",
            "requested_change": "redo clustering",
            "reasoning": "clustering mismatch",
        },
    )
    wf = SimpleNamespace(
        session_id="s",
        pi_agent=SimpleNamespace(
            generate_final_plan_from_dialogue=AsyncMock(return_value={
                "decision": "withdraw",
                "withdraw_reason": "The requested contrast cannot be identified.",
                "withdraw_continuation": "stage2_planning",
            }),
        ),
        _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(),
        _report_direction_coverage_gaps=AsyncMock(),
    )
    async def persist(owner, st):
        return True

    monkeypatch.setattr(text_plan_batch, "persist_review_state", persist)
    workflow_state = {"analysis_state": state, "plan_revision_needed": True}
    await dialogue._finalize_text_plan_from_dialogue(
        wf, state, workflow_state, [], 6, "max_rounds",
    )
    continuation = state.round_loop.execution_review_continuation
    assert continuation.origin == "pi_withdrawal"
    assert continuation.action == "stage2_planning"
    assert continuation.review_available is False
    assert state.round_loop.pending_execution_review is None
    assert state.batch_reviews[-1].origin == "pi_withdrawal"
    assert state.round_loop.additional_execution_dispatches == []
    assert state.round_loop.budget_extensions == []
    assert workflow_state["plan_approved"] is False


def _design_state() -> AnalysisState:
    state = _state()
    control = TreatmentGroup(id="g1", name="Control", sample_count=3)
    treated = TreatmentGroup(id="g2", name="Treatment_A", sample_count=2, order=1)
    state.treatment_groups = [control, treated]
    state.data_files = [
        DataFile(
            id="f1", filename="SAMPLE_bulk_counts.csv", file_path="/tmp/f1.csv",
            section="sequencing", data_type="bulk RNA-seq", group_id="g1",
        ),
        DataFile(
            id="f2", filename="SAMPLE_bulk_counts2.csv", file_path="/tmp/f2.csv",
            section="sequencing", data_type="bulk RNA-seq", group_id="g2",
        ),
    ]
    state.detected_sample_counts = [
        SampleCountRecord(
            group_id="g1", group_name="Control", section="sequencing",
            data_type="bulk RNA-seq", detected_count=3, declared_count=3,
        ),
        SampleCountRecord(
            group_id="g2", group_name="Treatment_A", section="sequencing",
            data_type="bulk RNA-seq", detected_count=2, declared_count=2,
        ),
    ]
    state.design_maps = [DesignMap(
        data_type="bulk RNA-seq",
        object_name="adata",
        sample_key={"sample_id": "obs_names"},
        sample_to_group={"Ctrl_1": "Control", "Ctrl_2": "Control", "TrtA_1": "Treatment_A"},
        verified=True,
        source="profiling",
        evidence="obs column sample_id",
    )]
    state.bulk_input_profiles = [BulkInputProfile(
        source_file_id="f1", shape=[120, 4],
        candidate_sample_columns=["Ctrl_1", "Ctrl_2", "TrtA_1"],
        declared_scale="counts", profile_status="complete",
    )]
    state.accepted_foundation_inventories = [AcceptedFoundationInventory(
        inventory_id="inv-1", round_number=1, plan_id="plan-stage1",
        planning_stage="stage1",
        steps=[AcceptedFoundationStep(
            plan_step_id=1, title="QC", method="scanpy",
            evidence_execution_ids=["exec-1"],
        )],
    )]
    return state


def _design_map(*, object_name: str, labels: list[str], verified: bool) -> DesignMap:
    return DesignMap(
        data_type="bulk RNA-seq",
        object_name=object_name,
        sample_key={"sample_id": "obs_names"},
        sample_to_group={label: "Control" for label in labels},
        verified=verified,
        source="profiling",
        evidence="obs column sample_id",
    )


def test_shared_plan_context_carries_host_facts_without_file_names_as_labels():
    agent = _PlanAgent()
    state = _design_state()
    block = agent._plan_shared_context(
        state, phase="exploration", planning_stage="full",
        pi_tasks=["compare treated against control"],
        overview="use the observed bulk design",
    )
    assert "compare treated against control" in block
    assert "use the observed bulk design" in block
    assert "Ctrl_1" in block and "'Ctrl_1' -> 'Control'" in block
    assert "group name='Control'" in block
    assert "Bulk RNA-seq independent-unit counts" in block
    assert "Host-observed bulk input profiles" in block
    assert "inventory_id=inv-1" in block and "'QC'" in block
    assert "evidence=['exec-1']" in block
    assert "Do not assert that any other object or result is still loaded" in block
    assert "SAMPLE_bulk_counts.csv" not in block


def test_shared_plan_context_marks_missing_sample_map_unverifiable():
    agent = _PlanAgent()
    state = _state()
    state.data_files = [DataFile(
        id="f1", filename="counts.csv", file_path="/tmp/f1.csv",
        section="sequencing", data_type="bulk RNA-seq",
    )]
    block = agent._plan_shared_context(
        state, phase="exploration", planning_stage="full",
        pi_tasks=[], overview="",
    )
    assert "Exact sample labels cannot be verified" in block
    assert "counts.csv" not in block


@pytest.mark.asyncio
async def test_revision_prompt_uses_pi_intent_and_drops_dead_sandbox_context():
    agent = _PlanAgent()
    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "# Revised plan\n\nUse the requested contrast.",
        "change_explanation": "added the requested contrast",
        "cohort_declaration": {"scope": "full"},
    })
    state = _design_state()
    state.sandbox_state = {
        "pending_revision_context": {"legacy": "DEAD-CONTEXT"},
        "pending_revision_reason": "DEAD-REASON",
    }
    plan = await BioinformaticsAgent._revise_text_analysis_plan(
        agent, state,
        current_plan=_plan(),
        pi_feedback="requested change: add the treated-versus-control contrast",
        pi_tasks=["TASK-ALPHA"],
        overview="OVERVIEW-BETA",
        pi_modifications=[],
    )
    prompt = agent._call_text_plan_json.await_args.args[0]
    assert "TASK-ALPHA" in prompt
    assert "OVERVIEW-BETA" in prompt
    assert "requested change: add the treated-versus-control contrast" in prompt
    assert "Execution context at the request" not in prompt
    assert "DEAD-CONTEXT" not in prompt
    assert "DEAD-REASON" not in prompt
    assert plan.revision_reason.startswith("requested change")


def test_shared_plan_context_follows_the_observed_modality():
    agent = _PlanAgent()
    bulk = _design_state()
    bulk_block = agent._plan_shared_context(
        bulk, phase="exploration", planning_stage="full", pi_tasks=[], overview="",
    )
    assert "bulk RNA-seq:" in bulk_block
    assert "Control=3" in bulk_block and "Treatment_A=2" in bulk_block
    assert "scRNA-seq:" not in bulk_block

    single = _state()
    single.treatment_groups = [
        TreatmentGroup(id="g1", name="Control", sample_count=2),
        TreatmentGroup(id="g2", name="Treated", sample_count=2, order=1),
    ]
    single.data_files = [DataFile(
        id="f1", filename="single.loom", file_path="/tmp/single.loom",
        section="sequencing", data_type="loom",
    )]
    single.detected_sample_counts = [
        SampleCountRecord(
            group_id="g1", group_name="Control", section="sequencing",
            data_type="loom", detected_count=2,
        ),
        SampleCountRecord(
            group_id="g2", group_name="Treated", section="sequencing",
            data_type="loom", detected_count=2,
        ),
    ]
    single_block = agent._plan_shared_context(
        single, phase="exploration", planning_stage="full", pi_tasks=[], overview="",
    )
    assert "scRNA-seq:" in single_block
    assert "Control=2" in single_block and "Treated=2" in single_block
    assert "bulk RNA-seq: " not in single_block


def test_method_guidance_body_survives_its_own_prompt_budget():
    from backend.services.method_decision_cards import guidance_for_query

    agent = _GuidanceEnabledPlanAgent()
    state = _design_state()
    state.initial_instruction = "bulk RNA-seq differential expression treated control"
    block = agent._plan_shared_context(
        state, phase="exploration", planning_stage="full", pi_tasks=[], overview="",
    )
    guidance = guidance_for_query(
        "bulk RNA-seq differential expression treated control\nexploration"
    )
    assert guidance
    assert guidance[:120] in block
    assert "Non-binding Method Decision Guidance" in block
    assert "method decision guidance truncated" not in block
    assert "method and evidence boundary truncated" not in block
    assert "Explain any unresolved material" in block
    assert "key_decision_points" not in block


@pytest.mark.asyncio
async def test_initial_prompt_renders_guidance_without_structured_contract():
    agent = _GuidanceEnabledPlanAgent()
    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "# Plan\n\nUse the observed bulk design and state the inferential limits.",
        "cohort_declaration": {"scope": "full"},
    })
    state = _design_state()
    state.initial_instruction = "bulk RNA-seq differential expression treated control"
    await BioinformaticsAgent._generate_text_analysis_plan(
        agent, state, pi_tasks=[], overview="",
        phase="exploration", planning_stage="full",
        previous_results=None, existing_plan=None,
    )
    prompt = agent._call_text_plan_json.await_args.args[0]
    assert "Non-binding Method Decision Guidance" in prompt
    assert "[decision card:" in prompt
    assert "key_decision_points" not in prompt
    assert "do not emit a step schema" in prompt.lower()


def test_shared_plan_context_keeps_verified_maps_beyond_the_old_union_cut():
    agent = _PlanAgent()
    state = _design_state()
    state.design_maps = [
        _design_map(object_name=f"stale{i}", labels=[f"OLD_{i}"], verified=False)
        for i in range(9)
    ] + [_design_map(object_name="adata", labels=["CUR_1", "CUR_2"], verified=True)]
    block = agent._plan_shared_context(
        state, phase="exploration", planning_stage="full", pi_tasks=[], overview="",
    )
    assert "Verified sample-to-group maps (exact case preserved):" in block
    assert "'CUR_1' -> 'Control'" in block
    assert "No verified sample-to-group map is recorded" not in block
    assert "OLD_0" not in block
    assert "OLD_8" not in block


def test_shared_plan_context_discloses_verified_map_omissions():
    agent = _PlanAgent()
    state = _design_state()
    state.design_maps = [
        _design_map(object_name="adata", labels=["CUR"], verified=True).model_copy(update={"group_key": f"group_{i}"})
        for i in range(10)
    ]
    block = agent._plan_shared_context(
        state, phase="exploration", planning_stage="full", pi_tasks=[], overview="",
    )
    assert "'group_7'" in block
    assert "'group_8'" not in block
    assert "2 further verified sample-to-group maps omitted" in block
    assert "No verified sample-to-group map is recorded" not in block


def test_shared_plan_context_discloses_truncated_foundation_steps_and_overview():
    agent = _PlanAgent()
    state = _design_state()
    state.accepted_foundation_inventories[0].steps = [
        AcceptedFoundationStep(
            plan_step_id=i, title=f"STEP-{i}", method="scanpy",
            evidence_execution_ids=[],
        )
        for i in range(1, 36)
    ]
    overview = "PLAN-OVERVIEW " + "o" * 5_000
    block = agent._plan_shared_context(
        state, phase="exploration", planning_stage="full", pi_tasks=[], overview=overview,
    )
    assert "5 further accepted foundation steps omitted" in block
    assert "STEP-31" not in block
    assert "PI overview truncated at 4000 characters" in block
    assert "PLAN-OVERVIEW" in block
    assert "[... plan input context truncated" not in block


def test_shared_plan_context_distinguishes_declared_and_detected_counts():
    agent = _PlanAgent()
    state = _design_state()
    state.detected_sample_counts[0].detected_count = 4
    block = agent._plan_shared_context(
        state, phase="exploration", planning_stage="full", pi_tasks=[], overview="",
    )
    assert "declared 3 sample(s)" in block
    assert "detected by modality [bulk RNA-seq: 4]" in block
    assert "CONFLICT: user declared 3; the detected counts above are authoritative" in block
    assert "file counts, not sample counts" not in block


def test_shared_plan_context_does_not_claim_unrecorded_objects():
    agent = _PlanAgent()
    block = agent._plan_shared_context(
        _state(), phase="exploration", planning_stage="full", pi_tasks=[], overview="",
    )
    assert "No accepted foundation inventory is recorded" in block
    assert "Do not claim that prior results or objects are currently loaded" in block


@pytest.mark.asyncio
async def test_initial_prompt_carries_stage_phase_and_pi_intent():
    agent = _PlanAgent()
    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "# Stage2 plan\n\nCompare the treated group against control "
                "using the observed bulk design and report the inferential limits.",
        "cohort_declaration": {"scope": "full"},
    })
    state = _design_state()
    await BioinformaticsAgent._generate_text_analysis_plan(
        agent, state,
        pi_tasks=["TASK-STAGE2"], overview="OVERVIEW-STAGE2",
        phase="innovation", planning_stage="stage2",
        previous_results={}, existing_plan=None,
    )
    prompt = agent._call_text_plan_json.await_args.args[0]
    assert "Planning stage: stage2" in prompt
    assert "Phase: innovation" in prompt
    assert "TASK-STAGE2" in prompt and "OVERVIEW-STAGE2" in prompt
    assert "do not emit a step schema" in prompt.lower()


@pytest.mark.asyncio
async def test_execution_request_changes_reaches_the_revision_prompt(monkeypatch):
    from backend.workflow.planning_parts import dialogue
    import backend.workflow.planning as planning_facade

    dialogue.bind_facade(planning_facade)
    captured = {}

    class _RevisionAgent(PlanningMixin):
        model = "test-model"

        def reset_history(self):
            return None

        async def revise_plan_incrementally(self, **kwargs):
            captured.update(kwargs)
            return await BioinformaticsAgent._revise_text_analysis_plan(
                self,
                kwargs["state"],
                current_plan=kwargs["current_plan"],
                pi_feedback=kwargs["pi_feedback"],
                pi_tasks=kwargs["pi_tasks"],
                overview=kwargs["overview"],
                pi_modifications=kwargs["pi_modifications"],
            )

    agent = _RevisionAgent()
    agent._call_text_plan_json = AsyncMock(return_value={
        "body": "# Revised plan\n\nAdd the treated-versus-control contrast and "
                "state the inferential limits.",
        "change_explanation": "Added the requested contrast.",
        "cohort_declaration": {"scope": "full"},
    })

    state = _design_state()
    state.current_plan = _plan(stage="stage2", status="approved")
    state.research_mandate = ResearchMandate(objective="x", autonomy="manual")
    wf = SimpleNamespace(
        session_id="s",
        bioinformatics_agent=agent,
        pi_agent=SimpleNamespace(
            review_bioinfo_plan=AsyncMock(return_value={
                "decision": "approved", "feedback": "ok", "modifications": [],
            }),
        ),
        _require_core_agent=AsyncMock(return_value=None),
        _build_planning_context=lambda st: {"batch_results": "QC done"},
        _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(),
        _wait_for_llm_intervention=AsyncMock(),
    )
    workflow_state = {
        "analysis_state": state,
        "pi_instructions": {
            "bioinformatics_tasks": ["TASK-ALPHA"],
            "overview": "OVERVIEW-BETA",
        },
        "planning_stage": "stage2",
        "plan_revision_needed": True,
        "plan_revision_context": {
            "control_action": "request_changes",
            "requested_change": "add the treated-versus-control contrast",
            "reasoning": "the current plan omits the key contrast",
            "review_id": "review-1",
            "dispatch_id": "dispatch-1",
        },
    }
    import json
    workflow_state["user_plan_feedback"] = json.dumps({
        "type": "edit_plan_deliverables", "plan_id": state.current_plan.id,
        "deliverables": [{"id": "contrast", "kind": "table", "text": "Contrasts"}],
        "feedback": "Keep this table.",
    })
    ctx = await dialogue.prepare_planning_dialogue(wf, workflow_state)
    assert "add the treated-versus-control contrast" in ctx["execution_revision_feedback"]
    assert "review-1" in ctx["execution_revision_feedback"]

    await dialogue.run_planning_dialogue_rounds(wf, ctx, workflow_state)
    assert [item.id for item in state.current_plan.deliverables] == ["contrast"]
    assert captured["pi_tasks"] == ["TASK-ALPHA"]
    prompt = agent._call_text_plan_json.await_args.args[0]
    assert "add the treated-versus-control contrast" in prompt
    assert "the current plan omits the key contrast" in prompt
    assert "review-1" in prompt
    assert "TASK-ALPHA" in prompt and "OVERVIEW-BETA" in prompt
    assert "Execution context at the request" not in prompt


def test_cold_recovery_repopulates_the_execution_revision_request():
    from backend.services.loop_recovery import hydrate_continuation_channels

    state = _design_state()
    state.current_plan = _plan(stage="stage2", status="approved")
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="b1", dispatch_id="dispatch-1", round_number=2,
        budget_scope="r2:stage2", plan_id="plan-stage2",
        plan_version_text="plan-stage2", review_id="review-1",
        review={
            "control_action": "request_changes",
            "requested_change": "add the treated-versus-control contrast",
            "reasoning": "the current plan omits the key contrast",
            "issues": "missing contrast",
        },
        # A restart after the continuation save; an unapplied decision is
        # re-applied by the batch-review owner instead (0.68.2 B3.4).
        continuation_applied=True,
    )
    workflow_state = {}
    hydrate_continuation_channels(state, workflow_state)
    context = workflow_state["plan_revision_context"]
    assert workflow_state["plan_revision_needed"] is True
    assert context["review_id"] == "review-1"
    assert context["dispatch_id"] == "dispatch-1"
    assert context["requested_change"] == "add the treated-versus-control contrast"
    assert context["reasoning"] == "the current plan omits the key contrast"


def test_shared_plan_context_omits_whole_blocks_and_keeps_method_guidance():
    agent = _GuidanceEnabledPlanAgent()
    state = _design_state()
    state.accepted_foundation_inventories[0].steps = [
        AcceptedFoundationStep(
            plan_step_id=i, title=f"STEP-{i} " + "s" * 180,
            method="scanpy", evidence_execution_ids=[],
        )
        for i in range(1, 36)
    ]
    state.design_maps = [
        _design_map(
            object_name="adata",
            labels=[f"CUR_{j}" for j in range(40)],
            verified=True,
        )
        for i in range(10)
    ]
    state.bulk_input_profiles = [
        BulkInputProfile(
            source_file_id=f"f{i}", shape=[120 + i, 4],
            candidate_sample_columns=[f"S{j}" for j in range(80)],
            declared_scale="counts", profile_status="complete",
        )
        for i in range(6)
    ]
    block = agent._plan_shared_context(
        state, phase="exploration", planning_stage="full",
        pi_tasks=[f"TASK-{i} " + "t" * 700 for i in range(20)],
        overview="PLAN-OVERVIEW " + "o" * 4_000,
    )

    assert "plan input block(s) omitted from the middle" in block
    # A character cut would lose these mid-context sections entirely.
    assert "## Method and evidence boundary" in block
    assert "Non-binding Method Decision Guidance" in block
