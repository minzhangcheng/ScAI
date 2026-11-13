import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.agents.bioinformatics_agent import BioinformaticsAgent
from backend.models.schemas import AnalysisPlan, AnalysisState, PlanStep
from backend.utils.llm_client import UpstreamExhaustedError


def _make_agent() -> BioinformaticsAgent:
    provider = MagicMock()
    provider.get_model.return_value = "test-model"
    provider.get_system_prompt.return_value = "system"
    provider.get_temperature.return_value = 0.3
    provider.get_vision_setting.return_value = False
    provider.get_llm_client.return_value = MagicMock()
    agent = BioinformaticsAgent(settings_provider=provider, sandbox=None)
    agent.session_id = "test-session"
    return agent


def _make_state() -> AnalysisState:
    return AnalysisState(user_id="test-user")


def test_host_plan_diagnosis_survives_repeated_normalization():
    agent = _make_agent()
    parsed = agent._parse_plan_response("I'll inspect the data first.")
    prepared = agent._prepare_plan_data(parsed)

    assert agent._prepare_plan_data(prepared) == prepared
    assert "model signal" not in prepared["parse_error"]
    assert json.loads(json.dumps(prepared))["parse_error"] == str(prepared["parse_error"])


@pytest.mark.asyncio
async def test_structured_revision_is_refused_without_mutating_completed_steps():
    agent = _make_agent()
    state = _make_state()
    agent.chat_without_history = AsyncMock(return_value='''{
        "steps": [
            {"id": 1, "title": "Mutated", "method": "wrong", "rationale": "wrong", "depends_on": ["new_step"]},
            {"id": "new_step", "title": "New prerequisite", "method": "correct", "depends_on": []}
        ]
    }''')
    current_plan = AnalysisPlan(
        phase="exploration",
        stage="stage2",
        steps=[PlanStep(
            id=1,
            title="Completed original",
            method="scanpy.pp.normalize_total",
            rationale="locked",
            status="completed",
        )],
    )

    from backend.services.plan_format import StructuredReadOnlyError
    before = current_plan.model_dump_json()
    with pytest.raises(StructuredReadOnlyError):
        await agent.revise_plan_incrementally(
            state=state, current_plan=current_plan, pi_feedback="insert prerequisite",
        )
    agent.chat_without_history.assert_not_awaited()
    assert current_plan.model_dump_json() == before
