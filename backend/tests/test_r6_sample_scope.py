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
        assert reloaded.cohort_declarations[0].labels_verified is outcome


def test_old_declaration_preserves_unknown_verification():
    legacy = CohortDeclaration.model_validate({"plan_id": "p", "plan_version": "p", "scope": "full"})
    assert legacy.labels_verified is None
