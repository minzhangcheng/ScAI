"""register_score records provenance limitations and real panel size.

Missing provenance remains visible to PI review but cannot reject registration
or decide scientific acceptance.
"""
import inspect

import pytest

from backend.agents.bioinformatics import executor_registration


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


@pytest.mark.asyncio
async def test_register_score_records_testing_family_and_ignores_plan_id(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from backend.models.schemas import AnalysisState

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
    tool_call = SimpleNamespace(
        id="register-score",
        arguments={
            "score_name": "hallmark_enrichment",
            "method": "gseapy.prerank",
            "description": "Hallmark enrichment",
            "gene_list": ["A", "B"],
            "gene_list_source": "database:MSigDB:2024.1:mh.all",
            "definition_kind": "gene_panel",
            "testing_family": ["HALLMARK_A", "HALLMARK_B"],
            "plan_id": "legacy-plan",
        },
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
