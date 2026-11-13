"""Design observations, rejected attempts and dispatch-owned handoff memory."""
from __future__ import annotations

from types import SimpleNamespace

from backend.models.schemas import AnalysisPlan, AnalysisState, ResearchMandate
from backend.models.schema_parts.working_memory import (
    AnalysisJournal,
    DesignMap,
    HandoffItem,
    HandoffRecord,
)
from backend.services.batch_dossier import build_batch_dossier
from backend.services.cohort_design import design_change_trigger
from backend.services.working_memory.context import render_lineage_lines
from backend.services.working_memory.design import (
    aggregate_design_observations,
    compute_design_observation,
)
from backend.services.working_memory.recall import recall_text
from backend.services.working_memory.rejected import record_rejected_attempt
from backend.services.working_memory.lineage import map_id_for_value


def _map(object_name: str, verified: bool = True) -> DesignMap:
    return DesignMap(
        data_type="scRNA-seq",
        object_name=object_name,
        sample_key={"kind": "obs", "value": "sample"},
        sample_to_group={"s1": "g1", "s2": "g2"},
        group_key="group",
        verified=verified,
        contributing_group_ids=["g1", "g2"],
    )


def _view(design_map: DesignMap, counts, groups) -> dict:
    map_id = map_id_for_value({
        "data_type": design_map.data_type,
        "object_name": design_map.object_name,
        "sample_key": design_map.sample_key,
        "group_key": design_map.group_key,
    })
    return {
        "map_id": map_id,
        "object_name": design_map.object_name,
        "matched_by": "named_object",
        "measurable": True,
        "complete": True,
        "samples": counts,
        "sample_groups": groups,
    }


def test_two_objects_remain_distinct_and_cell_loss_is_cumulative():
    first = _map("adata")
    second = _map("subset")
    before = {
        "design_views": [
            _view(first, {"s1": 100, "s2": 80}, {"s1": ["G1"], "s2": ["G2"]}),
            _view(second, {"s1": 100, "s2": 80}, {"s1": ["G1"], "s2": ["G2"]}),
        ],
    }
    after = {
        "design_views": [
            _view(first, {"s1": 30, "s2": 80}, {"s1": ["G1"], "s2": ["G2"]}),
            _view(second, {"s1": 25, "s2": 80}, {"s1": ["G1"], "s2": ["G2"]}),
        ],
    }
    observations = compute_design_observation([first, second], before, after)
    assert len(observations) == 2
    assert {item.object_name for item in observations} == {"adata", "subset"}

    # Two successive executions of the same object compose from the first
    # baseline to the last count, so cumulative >50% loss is visible even when
    # neither execution alone crossed the threshold.
    execution_one = compute_design_observation(
        [first],
        {"design_views": [_view(first, {"s1": 100}, {"s1": ["G1"]})]},
        {"design_views": [_view(first, {"s1": 60}, {"s1": ["G1"]})]},
    )[0]
    execution_two = compute_design_observation(
        [first],
        {"design_views": [_view(first, {"s1": 60}, {"s1": ["G1"]})]},
        {"design_views": [_view(first, {"s1": 30}, {"s1": ["G1"]})]},
    )[0]
    assert "s1" not in execution_one.over_half_loss_samples
    aggregated = aggregate_design_observations([execution_one, execution_two])
    assert aggregated[0].over_half_loss_samples == ["s1"]
    assert aggregated[0].cell_loss_fraction["s1"] == 0.7


def test_unverified_map_is_disclosed_as_unmeasurable_not_silently_dropped():
    design_map = _map("adata", verified=False)
    observation = compute_design_observation(
        [design_map],
        {"design_views": [_view(design_map, {"s1": 10}, {"s1": ["G1"]})]},
        {"design_views": [_view(design_map, {"s1": 5}, {"s1": ["G1"]})]},
    )[0]
    result = design_change_trigger(
        AnalysisState(user_id="u", plan_format="text"),
        {"scope": "full", "excluded_samples": [], "excluded_groups": [],
         "regrouping": None, "subset_rule": None},
        [observation],
        mandate=ResearchMandate(),
    )
    assert result["trigger"] is False
    assert result["unmeasurable"]
    assert "not verified" in result["unmeasurable"][0]["reason"]


def test_rejected_attempt_is_idempotent_and_visible_in_memory():
    state = AnalysisState(user_id="u", plan_format="text")
    review = {
        "review_id": "review-1",
        "dispatch_id": "dispatch-1",
        "round_number": 2,
        "plan_id": "plan-1",
        "requested_change": "Repeat clustering.",
        "reasoning": "Resolution changed.",
    }
    record_rejected_attempt(
        state, review=review, batch={}, execution_ids=["e1", "e2", "e1"],
    )
    record_rejected_attempt(
        state, review=review, batch={}, execution_ids=["e1"],
    )
    assert len(state.analysis_journal.rejected_attempts) == 1
    assert state.analysis_journal.rejected_attempts[0]["execution_ids"] == ["e1", "e2"]
    lineage = "\n".join(render_lineage_lines(state))
    assert "Rejected review-1" in lineage
    recalled = recall_text(state, kind="journal", identifier="review-1")
    assert "rejected attempt review-1" in recalled
    assert "e1, e2" in recalled


def test_dossier_handoff_is_exact_to_its_dispatch():
    state = AnalysisState(user_id="u", plan_format="text", current_round=1)
    state.current_plan = AnalysisPlan(
        id="plan-1", phase="exploration", stage="stage1",
        body="# Plan", status="approved",
    )
    state.analysis_journal = AnalysisJournal(handoffs=[
        HandoffRecord(
            run_key="run-1", dispatch_id="dispatch-1",
            items=[HandoffItem(kind="done", text="old handoff")],
        ),
        HandoffRecord(
            run_key="run-2", dispatch_id="dispatch-2",
            items=[HandoffItem(kind="done", text="current handoff")],
        ),
    ])
    dispatch = SimpleNamespace(
        dispatch_id="dispatch-2", budget_scope="r1:stage1", stage="stage1",
    )
    dossier = build_batch_dossier(
        state, {"findings": [], "finding_records": [], "figures": []},
        plan=state.current_plan, dispatch=dispatch, batch_id="batch-2",
    )
    assert dossier["handoff"]["dispatch_id"] == "dispatch-2"
    assert dossier["handoff"]["items"][0]["text"] == "current handoff"
