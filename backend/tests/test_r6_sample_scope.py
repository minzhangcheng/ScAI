"""A plan's sample labels must be checked against the selected data source."""
import pytest

from backend.models.schemas import AnalysisState, CohortDeclaration
from backend.services.plan_versions import bind_cohort_declaration
from backend.tests.test_phase2_plan_lifecycle import _design_map, _design_state, _plan


@pytest.mark.parametrize("case,label,outcome", [
    ("unverified", "new", False),
    ("matching", "sample-a", True),
    ("matching", "typo", "reject"),
    ("other_object", "other-only", "reject"),
    ("other_modality", "other-only", "reject"),
    ("disagreeing", "unseen", None),
    ("agreeing", "sample-b", True),
    ("agreeing", "unseen", "reject"),
])
def test_declaration_uses_matching_verified_maps(case, label, outcome):
    state = _design_state()
    plan = _plan()
    first = _design_map(object_name="adata", labels=["sample-a", "sample-b"], verified=case != "unverified")
    state.design_maps = [first]
    if case in {"other_object", "other_modality", "disagreeing", "agreeing"}:
        second = first.model_copy(deep=True)
        second.sample_to_group = ({"sample-a": "Treatment_A", "sample-b": "Control"}
                                  if case == "agreeing" else {"other-only": "Control"})
        second.group_key = "alternative_group"
        if case == "other_object":
            second.object_name = "another_object"
        elif case == "other_modality":
            second.data_type = "scRNA-seq"
        state.design_maps.append(second)
    def bind():
        return bind_cohort_declaration(state, plan, {"scope": "subset", "excluded_samples": [label]},
                                       actor="user", decision_id="accept")
    if outcome == "reject":
        with pytest.raises(ValueError, match="unknown sample"):
            bind()
        assert not state.cohort_declarations
    else:
        result = bind()
        assert result.labels_verified is outcome
        reloaded = AnalysisState.model_validate_json(state.model_dump_json())
        persisted = reloaded.cohort_declarations[0]
        assert persisted.labels_verified is outcome
        if case in {"agreeing", "disagreeing"}:
            maps = persisted.label_source_maps
            assert len(maps) == 2
            assert len({m["content_digest"] for m in maps}) == 2
            assert len({m["label_digest"] for m in maps}) == (1 if case == "agreeing" else 2)
            assert len({m["group_key"] for m in maps}) == 2


def test_old_declaration_preserves_unknown_verification():
    legacy = CohortDeclaration.model_validate({"plan_id": "p", "plan_version": "p", "scope": "full"})
    assert legacy.labels_verified is None


@pytest.mark.parametrize("invalid", ["missing", "stale", "other_lineage"])
def test_unavailable_selected_binding_cannot_authorize_current_object_labels(invalid):
    from backend.models.schemas import AdataLiveBindingRecord, AdataSourceSelection

    state = _design_state()
    if invalid != "missing":
        state.adata_live_bindings.append(AdataLiveBindingRecord(
            binding_id="selected", name="adata", anchor_name="anchor_adata", mode_created="live_binding",
            adata_lineage_id="al-test", preparation_id="prep-test",
            session_lineage_id="another" if invalid == "other_lineage" else "main",
            status="stale" if invalid == "stale" else "registered",
        ))
    selected = AdataSourceSelection(mode="live_binding", live_binding_id="selected")
    recorded = bind_cohort_declaration(
        state, _plan(adata_source=selected), {"scope": "subset", "excluded_samples": ["from-other-input"]},
        actor="user", decision_id="reviewed",
    )
    assert recorded.labels_verified is None


def test_replaying_an_accepted_historical_declaration_preserves_unknown_evidence():
    state = _design_state()
    plan = _plan()
    state.cohort_declarations = [CohortDeclaration(
        plan_id=plan.id, plan_version=plan.id, scope="subset", excluded_samples=["old-sample"],
        accepted_by="user", accepted_decision_id="historical",
    )]
    reloaded = AnalysisState.model_validate_json(state.model_dump_json())
    retained = bind_cohort_declaration(
        reloaded, plan, {"scope": "subset", "excluded_samples": ["old-sample"]},
        actor="user", decision_id="historical",
    )
    assert retained.id == state.cohort_declarations[0].id
    assert retained.labels_verified is None


def test_a_shared_object_name_does_not_merge_distinct_assay_maps():
    from backend.models.schemas import DataFile

    state = _design_state()
    state.data_files.append(DataFile(
        id="single", filename="cells.h5ad", file_path="/tmp/cells.h5ad",
        section="sequencing", data_type="scRNA-seq",
    ))
    state.design_maps.append(state.design_maps[0].model_copy(update={"data_type": "scRNA-seq"}))
    # Both assays use the same sample names. The selector names the object
    # but cannot identify which assay produced it.
    record = bind_cohort_declaration(state, _plan(), {"scope": "full"}, actor="user", decision_id="two-assays")
    assert record.labels_verified is None
