"""B2: config export resolves excluded-group grants or reports a scoped 4xx."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.models.config_schema import ConfigV1
from backend.models.schema_parts.mandate import CohortAuthorization, ResearchMandate
from backend.models.schemas import AnalysisState, TaskStatus, TreatmentGroup
from backend.routes import v1
from backend.services.config_io import (
    CohortGrantExportError,
    apply_config_to_session,
    export_session_to_config,
)


def _state(*refs: str, names=("Control", "Treatment")) -> AnalysisState:
    return AnalysisState(
        id="session-export",
        user_id="u",
        name="Export grants",
        status=TaskStatus.PENDING,
        treatment_groups=[
            TreatmentGroup(id=f"g-{index}", name=name, sample_count=1, order=index)
            for index, name in enumerate(names)
        ],
        research_mandate=ResearchMandate(
            cohort_authorization=CohortAuthorization(
                allowed_excluded_groups=list(refs),
            ),
        ),
    )


def test_named_grant_exports_one_portable_key_and_roundtrips():
    state = _state("  control  ")
    exported = export_session_to_config(state)
    assert exported["research_mandate"]["cohort_authorization"][
        "allowed_excluded_groups"
    ] == ["control"]

    restored = apply_config_to_session(
        ConfigV1.model_validate(exported), user_id="u",
    )
    assert restored.research_mandate.cohort_authorization.allowed_excluded_groups == [
        restored.treatment_groups[0].id,
    ]


def test_group_id_grant_exports_the_same_portable_key():
    exported = export_session_to_config(_state("g-1"))
    assert exported["research_mandate"]["cohort_authorization"][
        "allowed_excluded_groups"
    ] == ["treatment"]


@pytest.mark.parametrize("ref", ["missing", ""])
def test_unresolved_grant_reference_raises_the_scoped_error(ref):
    with pytest.raises(CohortGrantExportError) as exc:
        export_session_to_config(_state(ref))
    assert exc.value.reference == ref
    assert exc.value.reason in {"unresolved", "empty"}
    if ref:
        assert repr(ref) in str(exc.value)


def test_duplicate_group_name_is_reported_as_ambiguous():
    with pytest.raises(CohortGrantExportError) as exc:
        export_session_to_config(_state("Control", names=("Control", "control")))
    assert exc.value.reference == "Control"
    assert exc.value.reason == "ambiguous"


def test_group_id_grant_stays_unambiguous_when_names_collide():
    exported = export_session_to_config(
        _state("g-0", names=("Control", "control")),
    )
    assert exported["research_mandate"]["cohort_authorization"][
        "allowed_excluded_groups"
    ] == ["control"]


def test_exact_group_id_takes_precedence_over_another_groups_name():
    state = _state("g-1", names=("g-1", "Control"))
    config = export_session_to_config(state)
    assert config["research_mandate"]["cohort_authorization"]["allowed_excluded_groups"] == ["control"]


@pytest.mark.asyncio
async def test_export_route_maps_the_scoped_error_to_409(monkeypatch):
    state = _state("missing")
    monkeypatch.setattr(
        v1, "require_session_ownership", AsyncMock(return_value=state),
    )
    request = SimpleNamespace(state=SimpleNamespace(user_id="u"))
    with pytest.raises(HTTPException) as exc:
        await v1.export_config_v1("session-export", request)
    assert exc.value.status_code == 409
    assert "missing" in exc.value.detail


@pytest.mark.asyncio
async def test_export_route_keeps_unexpected_errors_as_500(monkeypatch):
    state = _state()
    monkeypatch.setattr(
        v1, "require_session_ownership", AsyncMock(return_value=state),
    )

    def broken(_state):
        raise RuntimeError("boom")

    monkeypatch.setattr(v1, "export_session_to_config", broken)
    request = SimpleNamespace(state=SimpleNamespace(user_id="u"))
    with pytest.raises(HTTPException) as exc:
        await v1.export_config_v1("session-export", request)
    assert exc.value.status_code == 500
    assert "boom" in exc.value.detail


@pytest.mark.asyncio
async def test_export_route_returns_the_valid_roundtrip_config(monkeypatch):
    state = _state("g-0")
    monkeypatch.setattr(
        v1, "require_session_ownership", AsyncMock(return_value=state),
    )
    request = SimpleNamespace(state=SimpleNamespace(user_id="u"))
    exported = await v1.export_config_v1("session-export", request)
    assert exported["research_mandate"]["cohort_authorization"][
        "allowed_excluded_groups"
    ] == ["control"]
    restored = apply_config_to_session(
        ConfigV1.model_validate(exported), user_id="u",
    )
    assert restored.research_mandate.cohort_authorization.allowed_excluded_groups == [
        restored.treatment_groups[0].id,
    ]
