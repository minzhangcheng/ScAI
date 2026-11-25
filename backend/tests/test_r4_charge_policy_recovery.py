"""Historical defaults cannot create permission to run a supplementary request."""
import pytest
from backend.models.schemas import AnalysisState, BudgetExtension, ResearchMandate
from backend.services.supplementary_budget import ensure_request_admission, SupplementaryBudgetError
from backend.services.run_budget import check_run_budget
from backend.tests.test_supplementary_budget_charges import _state, _charge


@pytest.mark.parametrize("evidence", ["matching", "other_gate", "other_lineage", "empty_decision"])
def test_recovering_an_unbilled_request_requires_its_own_supplementary_decision(evidence):
    from backend.models.schemas import GateDecisionRecord
    from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate

    state = _state()
    gate = begin_gate_context(state, "annotation", round_number=2)
    bind_gate_mandate(state, "annotation")
    state.gate_decision_records.append(GateDecisionRecord(
        id="d", gate="annotation", gate_instance_id=gate["instance_id"], round_number=2, actor="user",
        lineage_id="sibling" if evidence == "other_lineage" else "main",
        action={} if evidence == "empty_decision" else {"action": "supplementary"},
    ))
    request = {
        "request_id": "r", "decision_id": "d", "target": "annotation", "round_number": 2,
        "gate_instance_id": "unrelated" if evidence == "other_gate" else gate["instance_id"],
        "budget_scope": "r2:full",
    }
    if evidence == "matching":
        charge = ensure_request_admission(state, request)
        assert charge.actor == "user" and not charge.counts_toward_budget
        assert charge.gate_instance_id == gate["instance_id"]
    else:
        with pytest.raises(SupplementaryBudgetError):
            ensure_request_admission(state, request)
        assert request["admission_uncertain"] and not state.round_loop.supplementary_charges


@pytest.mark.parametrize("recorded_policy", ["missing", "unlimited", "one-minute"])
def test_original_authority_survives_two_loads_and_a_mandate_edit(tmp_path, recorded_policy):
    state = _state()
    _charge(state, "requested")
    raw = state.model_dump(mode="json")
    charge = raw["round_loop"]["supplementary_charges"][0]
    if recorded_policy == "missing":
        del charge["mandate_snapshot"]
    elif recorded_policy == "unlimited":
        charge["mandate_snapshot"]["budget"] = None
    else:
        charge["mandate_snapshot"]["budget"] = {"max_wall_clock_minutes": 1}
    loaded = AnalysisState.model_validate(raw)
    path = tmp_path / "session.json"
    path.write_text(loaded.model_dump_json())
    restored = AnalysisState.model_validate_json(path.read_bytes())
    restored.budget_usage.accumulated_active_seconds = 120
    restored.research_mandate = ResearchMandate(version=9, budget={"max_wall_clock_minutes": 240})
    request = {"request_id": "requested"}
    if recorded_policy == "missing":
        assert "mandate_snapshot" in restored.round_loop.supplementary_charges[0].provenance_missing
        with pytest.raises(SupplementaryBudgetError):
            ensure_request_admission(restored, request)
        assert request["admission_uncertain"]
    elif recorded_policy == "one-minute":
        with pytest.raises(SupplementaryBudgetError) as blocked:
            ensure_request_admission(restored, request)
        assert blocked.value.code == "wall_clock_budget_exhausted"
    else:
        assert ensure_request_admission(restored, request).mandate_snapshot.budget is None
    assert len(restored.round_loop.supplementary_charges) == 1


def test_untraceable_old_time_extension_cannot_enlarge_frozen_policy():
    state = _state()
    frozen = ResearchMandate(budget={"max_wall_clock_minutes": 1})
    state.budget_usage.accumulated_active_seconds = 120
    state.round_loop.budget_extensions = [BudgetExtension(
        id="old", budget_scope="r2:full", round_number=2, limit_kind="wall_clock",
        extra_wall_clock_minutes=60, budget_policy_digest="",
    )]
    issues = check_run_budget(state, mandate=frozen)
    wall = [entry for entry in issues if entry.get("limit_kind") == "wall_clock"]
    assert len(wall) == 1 and wall[0]["limit_seconds"] == 60


@pytest.mark.parametrize("authorized_minutes,expected_limit", [(1, 31), (2, 1)])
def test_old_grant_resolves_its_own_saved_time_policy(tmp_path, authorized_minutes, expected_limit):
    from backend.services.run_budget_gate import build_run_budget_row, apply_run_budget_grant, mark_answered

    state = _state()
    frozen = ResearchMandate(version=1, budget={"max_wall_clock_minutes": 1})
    state.research_mandate = ResearchMandate(version=2, budget={"max_wall_clock_minutes": authorized_minutes})
    state.budget_usage.accumulated_active_seconds = 10000
    question = build_run_budget_row(
        state, issues=check_run_budget(state, mandate=state.research_mandate),
        admission_identity=("main", 2), resume_target="dispatch", budget_scope="r2:stage2", stage="stage2",
    )
    action = question.question.options[0].action
    state.escalations = [question]
    grant = apply_run_budget_grant(state, question, action)
    mark_answered(question, action)
    question.resolution_phase = "consumed"
    assert grant.escalation_id == question.id
    grant.budget_policy_digest = ""
    state.research_mandate = ResearchMandate(version=3, budget={"max_wall_clock_minutes": 240})
    path = tmp_path / "session.json"
    path.write_text(state.model_dump_json())
    restored = AnalysisState.model_validate_json(path.read_bytes())
    wall, = check_run_budget(restored, mandate=frozen)
    assert wall["limit_seconds"] == expected_limit * 60
