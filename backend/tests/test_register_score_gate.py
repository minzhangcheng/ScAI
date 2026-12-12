"""register_score records provenance limitations and real panel size.

Missing provenance remains visible to PI review but cannot reject registration
or decide scientific acceptance.
"""
import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.agents.bioinformatics import executor_registration
from backend.models.schemas import AnalysisState


def test_handler_records_invalid_provenance_without_rejecting_registration():
    block = inspect.getsource(executor_registration.handle_register_score)

    assert "parse_provenance" in block, "handler does not validate provenance"
    assert "prov_error" in block
    before_registration = block[:block.index("context.has_register_score = True")]
    assert "return ToolAction.CONTINUE" not in before_registration
    assert "register_score rejected" not in block
    assert "register-score-provenance" in block
    assert 'severity="advise"' in block
    assert "PI must decide" in block


def test_score_registration_no_longer_freezes_a_plan_or_checks_drift():
    block = inspect.getsource(executor_registration.handle_register_score)

    assert "diff_panels" not in block
    assert "describe_drift" not in block
    assert "scoring_plans" not in block
    assert "testing_family" in block


async def _register(
    monkeypatch, **arguments
) -> tuple[AnalysisState, SimpleNamespace]:
    """Run ``handle_register_score`` with default tool arguments overridden."""
    state = AnalysisState(id="score-session", user_id="owner", current_round=1)
    context = SimpleNamespace(
        agent=SimpleNamespace(_notify=AsyncMock()),
        state=state,
        messages=[],
        analysis_log=[],
        step_count=2,
        agent_reasoning="score the panel",
        evidence_gate_findings=[],
    )
    tool_arguments = {
        "score_name": "hallmark_enrichment",
        "method": "gseapy.prerank",
        "description": "Hallmark enrichment",
        "gene_list": ["A", "B"],
        "gene_list_source": "database:MSigDB:2024.1:mh.all",
        "definition_kind": "gene_panel",
        "testing_family": ["HALLMARK_A", "HALLMARK_B"],
        "plan_id": "legacy-plan",
    }
    tool_arguments.update(arguments)
    tool_call = SimpleNamespace(
        id="register-score",
        arguments=tool_arguments,
    )
    monkeypatch.setattr(executor_registration, "logger", MagicMock(), raising=False)
    monkeypatch.setattr(
        executor_registration, "AnalysisStep", MagicMock(), raising=False
    )
    monkeypatch.setattr(
        executor_registration, "_evidence_gate_record",
        lambda **kwargs: dict(kwargs), raising=False,
    )

    await executor_registration.handle_register_score(context, tool_call)
    return state, context


@pytest.mark.asyncio
async def test_register_score_records_testing_family_and_ignores_plan_id(monkeypatch):
    state, context = await _register(monkeypatch)

    score = state.score_definitions[0]
    assert score.testing_family == ["HALLMARK_A", "HALLMARK_B"]
    assert score.plan_id == ""
    assert "frozen plan" not in " ".join(
        score.plan_drift.get("pi_review_observations", [])
    )
    content = context.messages[-1]["content"]
    assert "plan_id" not in content
    assert "departs from plan" not in content
    assert "testing family" in content.lower() or "testing_family" in content


@pytest.mark.parametrize("value, expected", [
    (["HALLMARK_A", " HALLMARK_B ", "", "HALLMARK_A"], ["HALLMARK_A", "HALLMARK_B"]),
    ("HALLMARK_A, HALLMARK_B", ["HALLMARK_A", "HALLMARK_B"]),
    ("HALLMARK_A\nHALLMARK_B", ["HALLMARK_A", "HALLMARK_B"]),
    ("HALLMARK_A", ["HALLMARK_A"]),
    ("", []),
    (None, []),
    (42, []),
])
def test_testing_family_terms_normalizes_inputs(value, expected):
    from backend.agents.bioinformatics.executor_registration import (
        _testing_family_terms,
    )

    assert _testing_family_terms(value) == expected


@pytest.mark.asyncio
async def test_register_score_accepts_comma_separated_testing_family(monkeypatch):
    state, context = await _register(
        monkeypatch, testing_family="HALLMARK_A, HALLMARK_B"
    )

    assert state.score_definitions[0].testing_family == ["HALLMARK_A", "HALLMARK_B"]


@pytest.mark.asyncio
async def test_register_score_without_family_notes_missing_declaration(monkeypatch):
    state, context = await _register(monkeypatch, testing_family="")

    assert state.score_definitions[0].testing_family == []
    assert "No testing_family was declared" in context.messages[-1]["content"]
