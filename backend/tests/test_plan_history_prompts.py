"""Recorded analysis plans are injected into PI and Chat prompts read-only."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents.pi.instructions import InstructionsMixin
from backend.agents.pi.synthesis import SynthesisMixin
from backend.models.schemas import AnalysisState
from backend.routes.chat_parts import core
from backend.services import plan_book
from backend.workflow.callbacks import CallbacksMixin


def _state_with_plans():
    state = AnalysisState(
        id="history-prompts", user_id="u", name="Study",
        initial_instruction="Study", current_round=2,
    )
    old = plan_book.create_plan_doc(
        state, round_number=1, stage="full",
        markdown="# Earlier plan\n\n## Steps\n1. QC", direction="earlier",
    )
    plan_book.approve(old, by=["pi"])
    plan_book.tick(old, 1, "done", "QC passed")
    plan_book.finish(old)
    active = plan_book.create_plan_doc(
        state, round_number=2, stage="full",
        markdown="# Active plan\n\n## Steps\n1. DE", direction="active",
    )
    plan_book.approve(active, by=["pi"])
    state.active_plan_key = active.key
    return state, old, active


def _pi_instructions():
    pi = InstructionsMixin()
    pi._LITERATURE_TOPIC_FORMAT_RULE = ""
    pi.chat = AsyncMock(return_value="{}")
    pi._safe_parse_json = lambda text, default: default
    return pi


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method", ["innovation_instruction", "innovation_instruction_pi_directed"]
)
async def test_next_round_instruction_prompt_includes_recorded_plans(method):
    state, old, active = _state_with_plans()
    pi = _pi_instructions()

    if method == "innovation_instruction":
        await pi.innovation_instruction(state, "Direction A")
    else:
        await pi.innovation_instruction_pi_directed(state)

    prompt = pi.chat.await_args_list[0].args[0]
    assert "## Recorded analysis plans" in prompt
    assert "### r01-earlier" in prompt
    assert "Treat this as read-only context." in prompt


@pytest.mark.asyncio
async def test_pi_consult_prompt_adds_earlier_plans_without_repeating_active_plan():
    host = CallbacksMixin.__new__(CallbacksMixin)
    state, old, active = _state_with_plans()
    host.session_id = state.id
    host._current_analysis_state = state
    host._current_graph_state = {"planning_stage": "stage2"}
    host._settings_provider = SimpleNamespace(get_temperature=lambda _: 0.1)
    host._send_message = AsyncMock()
    host.pi_agent = SimpleNamespace(
        chat_without_history=AsyncMock(return_value="ok")
    )

    await host._pi_callback("Which test?", "context")

    call = host.pi_agent.chat_without_history.await_args
    cache_prefix = call.kwargs.get("cache_prefix") or ""
    assert cache_prefix.count("# Active plan") == 1
    assert "## Earlier analysis plans" in cache_prefix
    assert "### r01-earlier" in cache_prefix
    assert "### r02-active" not in cache_prefix


@pytest.mark.asyncio
async def test_pi_synthesis_prompt_includes_recorded_plans():
    state, old, active = _state_with_plans()
    pi = SynthesisMixin()
    pi.refresh_runtime_config_if_needed = lambda: None
    pi.reset_history = lambda: None
    pi._safe_parse_json = lambda text, default: json.loads(text)
    pi._extract_next_steps = lambda data: []
    pi.chat = AsyncMock(return_value=json.dumps({"summary": "S"}))

    await pi.synthesize_round(state)

    prompt = pi.chat.await_args_list[0].args[0]
    assert "## Earlier analysis plans (this round's plans are in the chapter context below)" in prompt
    assert "# Earlier plan" in prompt
    assert prompt.count("# Active plan") == 1   # 只在章节上下文里出现一次


def test_chat_context_includes_recorded_plans(tmp_path, monkeypatch):
    state, old, active = _state_with_plans()
    monkeypatch.setattr(core, "get_session_workspace", lambda _: tmp_path)
    monkeypatch.setattr(core, "resolve_published_report_dir", lambda *_: tmp_path)

    context, _ = core._build_chat_context(state)

    assert "## Recorded analysis plans" in context
    assert "### r02-active" in context
