"""Observed cohort removal, scoped consent and Pydantic gate rollback."""
import pytest
from pydantic import BaseModel, ConfigDict, PrivateAttr

from backend.models.schemas import (
    AnalysisState, CohortDeclaration, DesignMap, EscalationRequest,
    ResearchMandate, TreatmentGroup,
)
from backend.models.schema_parts.mandate import CohortAuthorization
from backend.services.cohort_design import exact_design_consent
from backend.services.state_transaction import StateTransaction, mark_state_commit_confirmed
from backend.services.working_memory.design import compute_design_observation, design_observation_trigger
from backend.services.working_memory.lineage import map_id_for_value


SCOPE = dict(stage="full", lineage_id="main", mandate_version=1)


def _observations(state, name, before, after, registered=None):
    design = DesignMap(object_name=name, data_type="scRNA", sample_key={"kind": "obs", "value": "sample"},
                       group_key="group", verified=True, sample_to_group=registered or {})
    map_id = map_id_for_value(design.model_dump(include={"object_name", "data_type", "sample_key", "group_key"}))

    def probe(samples):
        return {"design_views": [{
            "map_id": map_id, "object_name": name, "matched_by": "named_object",
            "measurable": True, "complete": True, "samples": {key: 5 for key in samples},
            "sample_groups": {key: value if isinstance(value, list) else [value] for key, value in samples.items()},
        }]}

    observations = compute_design_observation([design], probe(before), probe(after), state=state)
    assert observations[0].measurable and observations[0].complete
    return observations


@pytest.fixture
def cohort():
    state = AnalysisState(user_id="u", treatment_groups=[
        TreatmentGroup(id="ga", name="A"), TreatmentGroup(id="gb", name="B"),
    ])
    state.research_mandate = ResearchMandate(cohort_authorization=CohortAuthorization(
        allowed_excluded_groups=["ga"],
    ))
    declaration = CohortDeclaration(plan_id="p", plan_version="1", scope="subset", excluded_groups=["ga"], accepted_by="co_pi")
    observations = _observations(state, "rna", {"s1": "A", "s2": "B"}, {"s2": "B"})
    return state, declaration, observations


def test_group_exclusion_checks_each_object_and_only_its_own_members(cohort):
    state, declaration, observations = cohort
    authorized = design_observation_trigger(state, declaration, observations)
    assert authorized["changes"] == [
        {"kind": "sample_removed", "sample": "s1"}, {"kind": "group_changed", "detail": "removed:ga"},
    ]
    assert authorized["mandate_authorized"] and not authorized["trigger"]
    wrong = _observations(state, "protein", {"s1": "B", "s2": "B"}, {"s2": "B"})
    actual = design_observation_trigger(state, declaration, observations + wrong)
    assert actual["trigger"] and actual["undeclared_changes"] == [{"kind": "sample_removed", "sample": "s1"}]


def test_declared_exclusion_does_not_authorize_group_addition_or_ambiguous_membership(cohort):
    state, declaration, _ = cohort
    added = _observations(state, "rna", {"s1": "B"}, {"s1": "B", "s2": "A"})
    result = design_observation_trigger(state, declaration, added)
    assert result["trigger"] and {"kind": "group_changed", "detail": "added:ga"} in result["undeclared_changes"]
    unknown = _observations(
        state, "rna", {"s1": ["A", "B"], "s2": "B"}, {"s2": "B"}, registered={"s1": "ga"},
    )
    assert design_observation_trigger(state, declaration, unknown)["trigger"]


@pytest.mark.parametrize("legacy", [False, True])
def test_consistent_unauthorized_exclusion_needs_exact_user_consent(cohort, legacy):
    state, declaration, observations = cohort
    state.research_mandate = ResearchMandate()
    observations += _observations(state, "rna", {"s2": "B"}, {"s2": "B"})
    result = design_observation_trigger(state, declaration, observations, **SCOPE)
    assert result["trigger"] and not result["undeclared_changes"] and not result["mandate_authorized"]
    consent = exact_design_consent(observations, declaration=declaration, dispatch_id="d", review_id="r", **SCOPE)
    if legacy:
        del consent["observation_version"]
        for item in consent["observations"]:
            del item["sample_to_group_before"]
    def check(obs=observations, decl=declaration, **scope):
        return design_observation_trigger(state, decl, obs, accepted_design=consent, **(SCOPE | scope))
    assert check()["accepted_design_matched"] and not check()["trigger"]
    assert check(decl=declaration.model_copy(update={"id": "another"}))["trigger"]
    assert check(mandate_version=2)["trigger"] and check(lineage_id="elsewhere")["trigger"]
    assert check(stage="stage2")["trigger"]
    if not legacy:
        wrong = _observations(state, "rna", {"s1": "B", "s2": "B"}, {"s2": "B"})
        assert check(obs=wrong + observations[1:])["trigger"]


def test_rollback_preserves_fields_set_private_extra_aliases_and_cycles():
    class Holder(BaseModel):
        model_config = ConfigDict(extra="allow")
        record: EscalationRequest
        _cycle: list = PrivateAttr(default_factory=list)

    row = EscalationRequest(question={"text": "Which?", "options": [{"label": "Review"}]})
    holder = Holder(record=row, notes=["saved"])
    holder._cycle.append(holder)
    private, extra, fields, notes = holder.__pydantic_private__, holder.model_extra, row.model_fields_set, holder.notes
    before = holder.model_dump(exclude_unset=True)
    tx = StateTransaction(holder)
    row.status = "withdrawn"
    row._publication_pending = True
    notes.append("temporary")
    holder._cycle.clear()
    object.__setattr__(holder, "__pydantic_extra__", {"replacement": []})
    object.__setattr__(holder, "__pydantic_private__", {})
    tx.rollback(RuntimeError("persistence failed"))
    assert holder.model_dump(exclude_unset=True) == before and row.model_fields_set is fields
    assert holder.model_extra is extra and holder.__pydantic_private__ is private
    assert holder.record is row and not row.publication_pending and row.__pydantic_extra__ is None
    assert holder.notes is notes and holder._cycle[0] is holder
    confirmed = StateTransaction(row)
    row.status = "answered"
    failure = RuntimeError("notification failed")
    mark_state_commit_confirmed(failure)
    confirmed.rollback(failure)
    assert row.status == "answered"
