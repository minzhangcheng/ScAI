"""Phase 2 pure services and durable routing precedence."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.models.schemas import (
    AnalysisPlan, AnalysisState, BatchReview, CodeExecution, CohortDeclaration,
    CohortDeclarationDraft, DesignMap, DesignObservation,
    DirectionDiscoveryReadiness,
    DispatchRecord, PendingBatchReview, PendingDispatchIntent, ResearchMandate,
    RoundLoopState, RoundResult, RoundStopRecommendation, TreatmentGroup,
)
from backend.agents.bioinformatics.planning import (
    PlanGenerationFailure, _validate_text_plan_envelope,
)
from backend.models.schema_parts.mandate import CohortAuthorization
from backend.services.cohort_design import (
    declaration_signature, design_change_trigger, evaluate_plan_cohort_trigger,
    mandate_authorization, validate_declaration,
)
from backend.services.execution_cycles import (
    additional_cycles_limit, additional_cycles_remaining, additional_cycles_used,
    budget_scope, record_budget_extension, record_dispatch,
)
from backend.services.finding_evidence import bind_finding_evidence
from backend.services.plan_versions import (
    bind_cohort_declaration, cohort_declaration_for_plan, install_revision,
    record_approved_version,
)
from backend.services.review_history import (
    bounded_review_projection, iter_review_history, unified_review_is_superseded,
)
from backend.workflow.loop_state import resolve_loop_entry


def _state(**kwargs):
    return AnalysisState(user_id="u", plan_format="text", **kwargs)


def _plan(**kwargs):
    defaults = dict(
        id="plan-1", phase="exploration", stage="stage1",
        body="# plan", status="approved",
    )
    defaults.update(kwargs)
    return AnalysisPlan(**defaults)


def _intent(dispatch_id, *, kind="initial", plan_id="plan-1", scope="r1:stage1"):
    return PendingDispatchIntent(
        dispatch_id=dispatch_id, plan_id=plan_id, plan_version=plan_id,
        stage="stage1", budget_scope=scope, kind=kind,
        mandate_snapshot=ResearchMandate(version=1),
    )


def test_per_stage_cycles_are_independent_and_failed_cycles_count():
    state = _state(current_round=1)
    record_dispatch(state, intent=_intent("i1"))
    for index in range(3):
        record_dispatch(
            state, intent=_intent(f"a{index}", kind="additional"),
        )
    assert additional_cycles_used(state, budget_scope="r1:stage1") == 3
    assert additional_cycles_remaining(state, budget_scope="r1:stage1") == 0
    # A separate stage has its own initial + three cycles.
    assert additional_cycles_used(state, budget_scope="r1:stage2") == 0
    assert additional_cycles_remaining(state, budget_scope="r1:stage2") == 3
    record_budget_extension(
        state, budget_scope="r1:stage1", extra_cycles=2, reason="user grant",
    )
    assert additional_cycles_limit(state, budget_scope="r1:stage1") == 5
    assert additional_cycles_remaining(state, budget_scope="r1:stage1") == 2


def test_budget_scope_encodes_round_and_stage():
    state = _state(current_round=4)
    plan = _plan(stage="stage2")
    state.current_plan = plan
    assert budget_scope(state) == "r4:stage2"


def test_loop_precedence_summary_then_round_stop_then_continuation():
    state = _state(current_round=1)
    stop = RoundStopRecommendation(
        round_number=1, lineage_id="main", review_id="r", dispatch_id="d",
        resume_stage="stage2",
    )
    state.round_loop.round_stop_recommendation = stop
    state.round_results = [RoundResult(
        round_number=1, lineage_id="main",
        pi_stop_recommendation={"action": "end_analysis"},
    )]
    assert resolve_loop_entry(state).round_stop_recommendation is stop
    state.round_loop.user_summary_requested = True
    entry = resolve_loop_entry(state)
    assert entry.user_summary_requested is True
    assert entry.phase == "stopped"


def test_loop_precedence_revision_before_discussion():
    state = _state(current_round=2)
    plan = _plan(id="plan-2", status="approved", stage="stage2")
    state.current_plan = plan
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="b", dispatch_id="d", round_number=2,
        budget_scope="r2:stage2", plan_id=plan.id,
        review={"control_action": "request_changes"},
    )
    intent = PendingDispatchIntent(
        dispatch_id="new", plan_id=plan.id, plan_version=plan.id,
        stage="stage2", budget_scope="r2:stage2", kind="initial",
        mandate_snapshot=ResearchMandate(),
    )
    state.round_loop.pending_text_revision_dispatch = intent
    entry = resolve_loop_entry(state)
    assert entry.pending_revision_matches is True
    assert entry.pending_request_changes is False


def test_loop_precedence_final_continuation_wins_review_retry():
    state = _state(current_round=1)
    state.current_plan = _plan()
    state.round_loop.pending_execution_review = PendingBatchReview(
        batch_id="b", dispatch_id="d", round_number=1,
        budget_scope="r1:stage1", plan_id="plan-1", review={},
    )
    from backend.models.schema_parts.round_loop import ReviewContinuation

    state.round_loop.execution_review_continuation = ReviewContinuation(
        action="continue_workflow", origin="co_pi",
    )
    entry = resolve_loop_entry(state)
    assert entry.pending_continuation_resume is True
    assert entry.pending_review_retry is False


def test_cohort_declaration_normalization_and_unknown_groups():
    state = _state(treatment_groups=[
        TreatmentGroup(id="g1", name="Control"),
        TreatmentGroup(id="g2", name="Treated"),
    ])
    payload = validate_declaration(state, _plan(), {
        "scope": "subset", "excluded_groups": ["Control"],
        "excluded_samples": ["s1"], "regrouping": None,
    })
    assert payload["excluded_groups"] == ["g1"]
    assert payload["excluded_samples"] == ["s1"]
    with pytest.raises(ValueError):
        validate_declaration(state, _plan(), {
            "scope": "subset", "excluded_groups": ["missing"],
        })
    with pytest.raises(ValueError):
        validate_declaration(state, _plan(), {
            "scope": "full", "excluded_groups": ["Control"],
        })


def test_mandate_authorization_is_exact_and_typed():
    mandate = ResearchMandate(cohort_authorization=CohortAuthorization(
        allowed_excluded_samples=["s1"],
        allowed_excluded_groups=["g1"],
        allowed_regroupings=["merge A into B"],
    ))
    declaration = {
        "scope": "subset", "excluded_samples": ["s1"],
        "excluded_groups": ["g1"], "regrouping": "merge A into B",
    }
    assert mandate_authorization(mandate, declaration) is True
    assert mandate_authorization(mandate, {
        **declaration, "excluded_samples": ["s2"],
    }) is False
    assert mandate_authorization(mandate, {
        **declaration, "regrouping": "some other merge",
    }) is False


def test_bind_declaration_is_idempotent_and_rejects_conflict():
    state = _state(treatment_groups=[TreatmentGroup(id="g1", name="Control")])
    plan = _plan()
    first = bind_cohort_declaration(
        state, plan, {"scope": "subset", "excluded_groups": ["g1"]},
        actor="user", decision_id="dec", mandate=ResearchMandate(version=3),
    )
    second = bind_cohort_declaration(
        state, plan, {"scope": "subset", "excluded_groups": ["Control"]},
        actor="user", decision_id="dec", mandate=ResearchMandate(version=3),
    )
    assert first.id == second.id
    assert plan.cohort_declaration_id == first.id
    assert first.mandate_version == 3
    with pytest.raises(ValueError):
        bind_cohort_declaration(
            state, plan, {"scope": "full"},
            actor="user", decision_id="dec", mandate=ResearchMandate(),
        )


def test_install_revision_requires_explanation_and_archives_old():
    state = _state(current_plan=_plan())
    with pytest.raises(ValueError):
        install_revision(state, _plan(id="plan-2", revision_of="plan-1"))
    new = _plan(
        id="plan-2", revision_of="plan-1", body="# revised",
        change_explanation="Add QC sensitivity.",
    )
    install_revision(state, new)
    assert [item.id for item in state.plan_versions] == ["plan-1"]
    assert state.current_plan.id == "plan-2"


def test_design_observation_trigger_and_exact_user_consent():
    state = _state(
        treatment_groups=[
            TreatmentGroup(id="g1", name="Control"),
            TreatmentGroup(id="g2", name="Treated"),
        ],
        research_mandate=ResearchMandate(
            cohort_authorization=CohortAuthorization(
                allowed_excluded_samples=["s1"],
                allowed_excluded_groups=[],
                allowed_regroupings=[],
            ),
        ),
    )
    declaration = CohortDeclaration(
        plan_id="p", plan_version="p", scope="subset",
        excluded_samples=["s1"],
    )
    observation = DesignObservation(
        map_id="m", object_name="adata", measurable=True, complete=True,
        map_verified=True, samples_before=["s1", "s2"],
        samples_after=["s2"], samples_removed=["s1"],
    )
    result = design_change_trigger(
        state, declaration, [observation], mandate=state.research_mandate,
    )
    assert result["trigger"] is False
    observation2 = DesignObservation(
        map_id="m", object_name="adata", measurable=True, complete=True,
        map_verified=True, samples_before=["s2"], samples_after=[],
        samples_removed=["s2"],
    )
    result2 = design_change_trigger(
        state, declaration, [observation2], mandate=state.research_mandate,
    )
    assert result2["trigger"] is True
    assert result2["undeclared_changes"][0]["sample"] == "s2"


def test_text_plan_envelope_requires_meaningful_body_and_host_identity():
    # A meaningful tolerated-JSON plan is rendered once into a text body.
    body, draft = _validate_text_plan_envelope({
        "steps": [{
            "id": 1,
            "title": "Quality control",
            "method": "scanpy.pp.filter_cells",
            "rationale": "Remove empty droplets before clustering.",
        }],
        "cohort_declaration": {"scope": "full"},
    })
    assert "Quality control" in body
    assert draft["scope"] == "full"

    with pytest.raises(PlanGenerationFailure):
        _validate_text_plan_envelope({
            "steps": [],
            "cohort_declaration": {"scope": "full"},
        })
    with pytest.raises(PlanGenerationFailure):
        _validate_text_plan_envelope({
            "body": "# Analysis Plan",
            "cohort_declaration": {"scope": "full"},
        })
    with pytest.raises(PlanGenerationFailure):
        _validate_text_plan_envelope({
            "id": "forged-host-plan",
            "body": "# Plan\n\nRun QC and cluster.",
            "cohort_declaration": {"scope": "full"},
        })
    with pytest.raises(PlanGenerationFailure):
        _validate_text_plan_envelope({
            "body": "# Plan\n\nRun QC and cluster.",
            "cohort_declaration": {
                "scope": "full", "plan_id": "forged",
            },
        })
    with pytest.raises(PlanGenerationFailure):
        _validate_text_plan_envelope({
            "body": "# Plan\n\nRun QC and cluster.",
            "cohort_declaration": {},
        })


def test_design_consent_does_not_authorize_sample_addition_or_ambiguous_regrouping():
    state = _state(
        treatment_groups=[
            TreatmentGroup(id="g1", name="Control"),
            TreatmentGroup(id="g2", name="Treated"),
        ],
        research_mandate=ResearchMandate(
            cohort_authorization=CohortAuthorization(
                allowed_excluded_samples=["s1"],
                allowed_excluded_groups=[],
                allowed_regroupings=[],
            ),
        ),
    )
    declaration = CohortDeclaration(
        plan_id="p", plan_version="p", scope="subset",
        excluded_samples=["s1"],
    )
    added = DesignObservation(
        map_id="m", object_name="adata", measurable=True, complete=True,
        map_verified=True, samples_before=["s2"], samples_after=["s1", "s2"],
        samples_added=["s1"],
    )
    result = design_change_trigger(
        state, declaration, [added], mandate=state.research_mandate,
    )
    assert result["trigger"] is True
    assert result["undeclared_changes"][0]["kind"] == "sample_added"

    ambiguous = DesignObservation(
        map_id="m", object_name="adata", measurable=True, complete=True,
        map_verified=True, samples_before=["s1", "s2"],
        samples_after=["s1", "s2"], samples_moved={"s2": "g1"},
    )
    declaration.regrouping = "groups were adjusted"
    result = design_change_trigger(
        state, declaration, [ambiguous], mandate=state.research_mandate,
    )
    assert result["trigger"] is True

    declaration.regrouping = "s2 moved to g1"
    result = design_change_trigger(
        state, declaration, [ambiguous], mandate=state.research_mandate,
    )
    # Declared semantic match is still not enough without the captured typed
    # mandate authorization.
    assert result["trigger"] is True


def test_finding_evidence_requires_exact_receipt_identity():
    receipt = CodeExecution(
        id="e1", code="print(1)", execution_status="succeeded",
        evidence_schema_version=2, round_number=1, lineage_id="main",
        plan_id="p", analysis_generation=1, cohort_generation=2,
        cohort_digest="digest", adata_source_preparation_id="prep",
    )
    record = {
        "id": "f", "text": "Finding", "round_number": 1,
        "lineage_id": "main", "plan_id": "p", "analysis_generation": 1,
        "cohort_generation": 2, "cohort_digest": "digest",
        "adata_source_preparation_id": "prep",
        "claimed_evidence_execution_ids": ["e1", "missing"],
    }
    bound = bind_finding_evidence(record, {"e1": receipt})
    assert bound["evidence_execution_ids"] == ["e1"]
    assert bound["evidence_status"] == "unverified"
    assert bound["semantic_status"] == "unverified"


def test_review_history_dedupes_action_identity_and_marks_superseded():
    state = _state()
    request = BatchReview(
        id="action-1", review_attempt_id="attempt", dispatch_id="d",
        round_number=1, budget_scope="r1:stage1", plan_id="p",
        plan_version="p", actor="co_pi", control_action="request_changes",
        requested_changes="redo", lineage_id="main",
        mandate_snapshot=ResearchMandate(),
    )
    close = BatchReview(
        id="action-2", review_attempt_id="attempt", dispatch_id="d",
        round_number=1, budget_scope="r1:stage1", plan_id="p",
        plan_version="p", actor="co_pi", control_action="close_review",
        continuation="continue_workflow", lineage_id="main",
        mandate_snapshot=ResearchMandate(),
    )
    state.batch_reviews = [request, close, request.model_copy(deep=True)]
    history = iter_review_history(state)
    assert [item["id"] for item in history] == ["action-1", "action-2"]
    assert unified_review_is_superseded(history, history[0]) is True
    projection = bounded_review_projection(state, lineage_id="main")
    assert projection[0]["superseded"] is True


@pytest.mark.asyncio
async def test_direction_preflight_reuses_identical_inputs_and_detects_empty(monkeypatch):
    from backend.services.execution_readiness import prepare_direction_discovery

    state = _state(current_round=1, current_plan=_plan(stage="stage2"))
    calls = {"candidates": 0, "score": 0, "literature": 0}

    class PI:
        last_candidate_generation_error = ""
        last_candidate_scoring_error = ""

        async def generate_raw_direction_candidates(self, state, result):
            calls["candidates"] += 1
            return []

        async def score_directions_with_evidence(self, state, result, raw, evidence):
            calls["score"] += 1
            from backend.models.schemas import ExplorationReport
            return ExplorationReport()

    class Lit:
        async def evaluate_direction_literature_search(self, *args, **kwargs):
            calls["literature"] += 1
            return []

    handler = SimpleNamespace(pi_agent=PI(), literature_agent=Lit())
    provisional = RoundResult(round_number=1, bioinformatics_findings=["x"])
    first = await prepare_direction_discovery(
        handler, state, provisional_result=provisional, graph_state={},
    )
    second = await prepare_direction_discovery(
        handler, state, provisional_result=provisional, graph_state={},
    )
    assert first.ready is True and first.assessed_empty is True
    assert second.ready is True
    assert calls == {"candidates": 1, "score": 1, "literature": 0}
    assert state.direction_discovery_readiness.consumed is False


def test_integration_readiness_does_not_drop_missing_directions():
    from backend.services.execution_readiness import assess_integration_readiness

    state = _state()
    result = assess_integration_readiness(
        state, {"d1": RoundResult(round_number=1), "d2": None},
    )
    assert result.ready is False
    assert "d2" in result.missing
    assert result.prepared["available"] == ["d1"]
