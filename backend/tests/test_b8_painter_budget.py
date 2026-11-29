"""B8: Painter generation/revision share one verified text budget."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.agents.painter_parts import protocols as painter_protocols
from backend.agents.painter_parts.prompts import (
    PainterPromptBudgetError,
    build_graphic_prompt_plan,
    build_revision_prompt_plan,
    ensure_painter_prompt_budget,
)


def _facade(system_prompt="System constraint: never fabricate evidence."):
    return SimpleNamespace(system_prompt=system_prompt, session_id="test")


def _state():
    return SimpleNamespace(
        name="Tumour microenvironment study",
        initial_instruction="Compare treatment and control groups.",
        round_results=[],
    )


def _long_summary(paragraphs=40):
    return "\n\n".join(
        f"Paragraph {index}: " + ("measured finding " * 220)
        for index in range(paragraphs)
    )


def test_generation_keeps_evidence_and_task_core_while_trimming_optional_summary():
    plan = build_graphic_prompt_plan(
        _facade(), _state(), _long_summary(), max_tokens=4_000
    )

    assert "Research Topic: Tumour microenvironment study" in plan.text
    assert "Evidence Context" in plan.text
    assert "Style Requirements:" in plan.text
    assert plan.estimated_tokens <= 4_000
    assert "budget" not in plan.text.lower()
    assert "truncated" not in plan.text.lower()
    assert "task_description" in plan.trimmed_optional
    assert plan.full_text.startswith("System constraint: never fabricate evidence.")


def test_required_evidence_section_is_not_tail_truncated_before_budgeting():
    state = _state()
    long_finding = "measured evidence " * 600 + "final measured observation"
    state.round_results = [SimpleNamespace(
        round_number=1,
        round_status="completed",
        bioinformatics_findings=[long_finding],
        pathology_findings=[],
        biochemistry_findings=[],
        literature_findings=[],
        evidence_notes=[],
    )]

    plan = build_graphic_prompt_plan(
        _facade(), state, "summary", max_tokens=10_000
    )

    assert "  - bioinformatics: " + long_finding in plan.text
    assert "truncated" not in plan.text.lower()
    assert plan.estimated_tokens <= 10_000


def test_revision_keeps_feedback_must_fix_and_evidence_while_trimming_history():
    history = [
        {"round": 1, "feedback": "old feedback " * 800, "suggestions": ["old suggestion"]},
        {"round": 2, "feedback": "more old feedback " * 800, "suggestions": []},
    ]
    plan = build_revision_prompt_plan(
        _facade(),
        state=_state(),
        original_prompt="original design " * 1500,
        feedback="Fix the axis label and the colour legend.",
        suggestions=["Add a scale bar"],
        must_fix=["Remove the unmeasured pathway", "Name the actual sample groups"],
        revision_history=history,
        max_tokens=4_000,
    )

    assert "**Evidence Boundary" in plan.text
    assert "Fix the axis label and the colour legend." in plan.text
    assert "Remove the unmeasured pathway" in plan.text
    assert "Name the actual sample groups" in plan.text
    assert "**Current Round Feedback:**" in plan.text
    assert plan.estimated_tokens <= 4_000
    assert plan.trimmed_optional
    assert plan.full_text.startswith("System constraint: never fabricate evidence.")


def test_required_section_over_budget_lists_the_section_and_makes_no_call():
    with pytest.raises(PainterPromptBudgetError) as excinfo:
        build_revision_prompt_plan(
            _facade(),
            feedback="Fix it",
            must_fix=["X" * 20_000],
            max_tokens=1_000,
        )

    assert "must_fix" in excinfo.value.over_budget_sections
    assert "must_fix" in str(excinfo.value)
    assert excinfo.value.max_tokens == 1_000


def test_final_sent_text_is_checked_again_without_tail_truncation():
    with pytest.raises(PainterPromptBudgetError) as excinfo:
        ensure_painter_prompt_budget(
            "System constraint",
            "Y" * 10_000,
            max_tokens=100,
        )

    assert "final_prompt" in excinfo.value.over_budget_sections
    assert "final_prompt" in str(excinfo.value)


def test_generation_prompt_plan_exposes_the_exact_text_and_budget():
    plan = build_graphic_prompt_plan(
        _facade(), _state(), "Short summary", max_tokens=4_000
    )
    assert plan.text
    assert plan.estimated_tokens <= plan.max_tokens
    assert plan.full_text.endswith(plan.text)


class _PainterFacade:
    session_id = "test"

    def _extract_image_from_response(self, _response):
        return "aW1hZ2U="


def _fake_runtime(system_prompt, create, *, has_vision=False):
    return SimpleNamespace(
        llm_client=SimpleNamespace(
            client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(create=create)
                )
            )
        ),
        model="image-model",
        system_prompt=system_prompt,
        temperature=0.7,
        has_vision=has_vision,
    )


@pytest.mark.asyncio
async def test_generation_sends_the_verified_text_with_the_system_constraint():
    facade = _facade()
    plan = build_graphic_prompt_plan(
        facade, _state(), _long_summary(), max_tokens=4_000
    )
    captured = {}

    async def create(**kwargs):
        captured.update(kwargs)
        return object()

    runtime = _fake_runtime(facade.system_prompt, create)
    image = await painter_protocols._chat_image_attempt(
        _PainterFacade(), plan.text, runtime=runtime
    )

    assert image == "aW1hZ2U="
    messages = captured["messages"]
    assert messages[0] == {
        "role": "system", "content": "System constraint: never fabricate evidence."
    }
    sent = messages[1]["content"]
    assert sent == plan.text
    assert "Research Topic: Tumour microenvironment study" in sent
    assert "Evidence Context" in sent
    assert (
        len(messages[0]["content"]) + 2 + len(sent) <= plan.max_chars
    )


@pytest.mark.asyncio
async def test_revision_sends_feedback_must_fix_and_evidence_within_budget():
    facade = _facade()
    history = [
        {"round": 1, "feedback": "old feedback " * 800, "suggestions": []},
        {"round": 2, "feedback": "more old feedback " * 800, "suggestions": []},
    ]
    plan = build_revision_prompt_plan(
        facade,
        state=_state(),
        original_prompt="original design " * 1500,
        feedback="Fix the axis label and the colour legend.",
        suggestions=["Add a scale bar"],
        must_fix=["Remove the unmeasured pathway"],
        revision_history=history,
        max_tokens=4_000,
        system_text=facade.system_prompt,
    )
    captured = {}

    async def create(**kwargs):
        captured.update(kwargs)
        return object()

    runtime = _fake_runtime(facade.system_prompt, create)
    await painter_protocols._chat_image_attempt(
        _PainterFacade(), plan.text, runtime=runtime
    )

    messages = captured["messages"]
    sent = messages[1]["content"]
    assert sent == plan.text
    assert "Fix the axis label and the colour legend." in sent
    assert "Remove the unmeasured pathway" in sent
    assert "**Current Round Feedback:**" in sent
    assert "**Evidence Boundary" in sent
    assert (
        len(messages[0]["content"]) + 2 + len(sent) <= plan.max_chars
    )


@pytest.mark.asyncio
async def test_protocol_attempt_makes_zero_calls_when_the_text_is_over_budget():
    create = AsyncMock()
    runtime = _fake_runtime("System constraint", create)

    with pytest.raises(PainterPromptBudgetError) as excinfo:
        await painter_protocols._chat_image_attempt(
            _PainterFacade(), "Y" * 1_000_000, runtime=runtime
        )

    assert "final_prompt" in excinfo.value.over_budget_sections
    create.assert_not_awaited()


def _agent_with(provider_system_prompt):
    from backend.agents.painter_agent import PainterAgent
    from backend.models.schemas import AgentType

    painter = object.__new__(PainterAgent)
    painter.agent_type = AgentType.PAINTER
    painter.session_id = "test"
    painter._vision_disabled_runtime = False

    llm_client = MagicMock()
    llm_client.base_url = "https://gateway.example/v1"
    llm_client.api_key = "k"
    llm_client.set_context = MagicMock()

    provider = MagicMock()
    provider.get_model.return_value = "test-model"
    provider.get_system_prompt.return_value = provider_system_prompt
    provider.get_temperature.return_value = 0.7
    provider.get_llm_client.return_value = llm_client
    provider.get_config_revision.return_value = 1
    painter._provider = provider
    painter._last_config_revision = 1
    return painter


@pytest.mark.asyncio
async def test_required_over_budget_stops_before_any_generation_call():
    painter = _agent_with("S" * 120_000)
    painter._generate_image = AsyncMock()

    with pytest.raises(PainterPromptBudgetError) as excinfo:
        await painter.generate_graphic_abstract(_state(), "summary")

    assert "system" in excinfo.value.over_budget_sections
    painter._generate_image.assert_not_awaited()


@pytest.mark.asyncio
async def test_revision_required_over_budget_stops_before_any_protocol_call():
    painter = _agent_with("System constraint.")
    painter.refresh_runtime_config_if_needed = MagicMock()
    painter._capture_runtime = MagicMock(return_value=SimpleNamespace(
        system_prompt="System constraint.",
        llm_client=SimpleNamespace(),
        model="image-model",
        temperature=0.7,
        has_vision=False,
    ))
    painter._run_protocol_cascade = AsyncMock()

    with pytest.raises(PainterPromptBudgetError) as excinfo:
        await painter.revise_graphic_abstract(
            _state(),
            "aW1hZ2U=",
            "original design",
            "Fix it",
            [],
            ["X" * 120_000],
            [],
        )

    assert "must_fix" in excinfo.value.over_budget_sections
    painter._run_protocol_cascade.assert_not_awaited()
