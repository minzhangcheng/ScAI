"""Chat must not delegate bioinformatics while the main workflow owns the kernel."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes.chat_parts import delegation as chat_delegation
from backend.routes.chat_parts import delegation_flow
from backend.routes.chat_parts import endpoints as chat_endpoints
from backend.state import sessions, workflows


BLOCKED = "Bioinformatics analysis is available after the main workflow has fully finished."


@pytest.fixture(autouse=True)
def _isolate_registries():
    workflows.clear()
    sessions.clear()
    yield
    workflows.clear()
    sessions.clear()


@pytest.mark.parametrize(
    "present,status,expected",
    [
        (False, TaskStatus.RUNNING, None),
        (True, TaskStatus.COMPLETED, None),
        (True, TaskStatus.FAILED, None),
        (True, TaskStatus.STOPPED, None),
        (True, TaskStatus.RUNNING, BLOCKED),
        (True, TaskStatus.WAITING_INPUT, BLOCKED),
        (True, TaskStatus.WAITING_ANNOTATION, BLOCKED),
        (True, TaskStatus.WAITING_PLAN_REVIEW, BLOCKED),
        (True, TaskStatus.PAUSED, BLOCKED),
    ],
)
def test_bio_delegation_block_reason_matrix(present, status, expected):
    state = AnalysisState(id="chat-bio-matrix", user_id="owner")
    state.status = status
    if present:
        workflows[state.id] = object()

    assert chat_delegation.bio_delegation_block_reason(state.id, state) == expected


async def _run_simple_chat(monkeypatch, state, *, client_calls):
    async def require_owner(*, session_id, user_id):
        return state

    async def resolve_config(_user_id):
        return SimpleNamespace(
            models=SimpleNamespace(pi_model="test-model"),
            temperatures=SimpleNamespace(pi=0.1),
        )

    class Client:
        async def chat(self, **kwargs):
            client_calls.append(kwargs)
            return SimpleNamespace(content="A stable answer")

        async def close(self):
            return None

    monkeypatch.setattr(chat_endpoints, "require_session_ownership", require_owner)
    monkeypatch.setattr(chat_endpoints, "resolve_config_for_user", resolve_config)
    monkeypatch.setattr(chat_endpoints, "_build_chat_context", lambda _state: ("", []))
    monkeypatch.setattr(chat_endpoints, "async_save_session", AsyncMock())
    monkeypatch.setattr(chat_delegation, "_async_save_session_under_lifecycle", AsyncMock())

    from backend.utils import agent_llm

    monkeypatch.setattr(agent_llm, "get_agent_llm_client", lambda *_args: Client())
    sessions[state.id] = state
    try:
        return await chat_endpoints.chat_with_pi(
            SimpleNamespace(state=SimpleNamespace(user_id=state.user_id)),
            state.id,
            message="hello",
            target_agents="[]",
            file_groups="[]",
            file_samples="[]",
            file_types="[]",
            message_id="",
            files=[],
        )
    finally:
        sessions.pop(state.id, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,workflow_present,expected",
    [
        (TaskStatus.RUNNING, True, True),
        (TaskStatus.WAITING_PLAN_REVIEW, True, True),
        (TaskStatus.COMPLETED, True, False),
        (TaskStatus.RUNNING, False, False),
    ],
)
async def test_system_prompt_marks_bio_delegation_unavailable(
    monkeypatch, status, workflow_present, expected,
):
    state = AnalysisState(id="chat-bio-prompt", user_id="owner")
    state.status = status
    if workflow_present:
        workflows[state.id] = object()
    calls = []

    await _run_simple_chat(monkeypatch, state, client_calls=calls)

    system_prompt = calls[0]["messages"][0]["content"]
    assert system_prompt.startswith("You are")
    marker = "Bioinformatics delegation is unavailable right now:"
    if expected:
        assert marker in system_prompt
        assert BLOCKED in system_prompt
        assert "Do not delegate to the bioinformatics agent" in system_prompt
    else:
        assert marker not in system_prompt


class _Provider:
    def __init__(self, *args, **kwargs):
        pass

    def get_model(self, _agent_name):
        return "model"

    def get_temperature(self, _agent_name):
        return 0.1

    async def budget_text_dispatch(self, *_args, **_kwargs):
        return SimpleNamespace(messages=[], max_tokens=1)

    async def acknowledge_text_dispatch(self, *_args, **_kwargs):
        return None


def _install_delegation_stubs(monkeypatch, state, executed):
    delegation_flow.bind_facade(chat_delegation)
    sent = []

    async def send_ws(session_id, msg_type, content):
        sent.append((msg_type, content))

    async def execute_agent(
        session_id, current_state, agent_name, instruction, client, callback,
        saved_files, **kwargs,
    ):
        executed.append((agent_name, session_id in workflows, current_state is state))
        return {"status": "completed", "findings": []}, []

    monkeypatch.setattr(delegation_flow, "_send_chat_ws", send_ws)
    monkeypatch.setattr(delegation_flow, "_persist_chat_terminal", AsyncMock(return_value=True))
    monkeypatch.setattr(
        delegation_flow, "_replace_latest_delegation_message",
        lambda current_state, msg: current_state.chat_messages.append(msg) or True,
    )
    monkeypatch.setattr(delegation_flow, "_build_chat_context", lambda _state: ("", []))
    monkeypatch.setattr(
        delegation_flow, "_build_synthesis_prompt",
        lambda *_args, **_kwargs: "prompt",
    )
    monkeypatch.setattr(delegation_flow, "AgentSettingsProvider", _Provider)
    monkeypatch.setattr(delegation_flow, "_execute_chat_agent", execute_agent)

    from backend.utils import agent_llm

    monkeypatch.setattr(agent_llm, "get_agent_llm_client", lambda *_args: object())

    class Manager:
        openrouter = SimpleNamespace(chat=AsyncMock(return_value=SimpleNamespace(content="done")))

    monkeypatch.setattr(delegation_flow, "CHAT_TEARDOWN_WAIT_SECONDS", 300.0)
    return sent, Manager(), SimpleNamespace()


async def _call_delegation_success(state, manager, config):
    return await delegation_flow._execute_delegation_success(
        state.id,
        state,
        {"delegates": [{"agent": "bioinformatics", "instruction": "run"}]},
        "please run it",
        [],
        manager,
        config,
        time.time(),
        [],
    )


@pytest.mark.asyncio
async def test_bio_delegation_waits_for_workflow_teardown(monkeypatch):
    state = AnalysisState(id="chat-bio-wait", user_id="owner")
    state.status = TaskStatus.COMPLETED
    state.chat_messages = [{"role": "user", "content": "please run it"}]
    sessions[state.id] = state
    workflows[state.id] = object()
    executed = []
    sent, manager, config = _install_delegation_stubs(monkeypatch, state, executed)

    async def _teardown_soon():
        await asyncio.sleep(0.2)
        workflows.pop(state.id, None)

    remover = asyncio.create_task(_teardown_soon())
    try:
        result = await asyncio.wait_for(_call_delegation_success(state, manager, config), 5)
    finally:
        await remover

    assert result is None
    assert ("chat_delegation", {"status": "waiting_workflow_teardown"}) in sent
    assert executed == [("bioinformatics", False, True)]
    assert not [msg for msg in sent if msg[0] == "chat_error"]


@pytest.mark.asyncio
async def test_bio_delegation_rejected_when_teardown_times_out(monkeypatch):
    state = AnalysisState(id="chat-bio-timeout", user_id="owner")
    state.status = TaskStatus.COMPLETED
    state.chat_messages = [{"role": "user", "content": "please run it"}]
    sessions[state.id] = state
    workflows[state.id] = object()
    executed = []
    sent, manager, config = _install_delegation_stubs(monkeypatch, state, executed)

    monkeypatch.setattr(delegation_flow, "CHAT_TEARDOWN_WAIT_SECONDS", 0.2)

    result = await asyncio.wait_for(_call_delegation_success(state, manager, config), 5)

    assert result is not None
    assert executed == []
    assert ("chat_delegation", {"status": "waiting_workflow_teardown"}) in sent
    errors = [content for msg_type, content in sent if msg_type == "chat_error"]
    assert len(errors) == 1
    assert "still saving" in errors[0]["error"]


@pytest.mark.asyncio
async def test_synthesis_dispatch_uses_the_synthesis_completion_reserve(monkeypatch):
    from backend.utils.context_budget import resolve_ceiling

    state = AnalysisState(id="chat-synthesis-reserve", user_id="owner")
    state.status = TaskStatus.COMPLETED
    state.chat_messages = [{"role": "user", "content": "please run it"}]
    sessions[state.id] = state
    workflows.pop(state.id, None)
    executed = []
    _sent, manager, config = _install_delegation_stubs(monkeypatch, state, executed)
    dispatches = []
    prompt_budgets = []

    class _SmallWindowProvider(_Provider):
        def get_context_window(self, _agent_name):
            return 8192

        async def budget_text_dispatch(self, *_args, **kwargs):
            dispatches.append(kwargs)
            return SimpleNamespace(messages=[], max_tokens=kwargs.get("max_tokens"))

    def build_prompt(*_args, char_budget=None, **_kwargs):
        prompt_budgets.append(char_budget)
        return "prompt"

    monkeypatch.setattr(delegation_flow, "AgentSettingsProvider", _SmallWindowProvider)
    monkeypatch.setattr(delegation_flow, "_build_synthesis_prompt", build_prompt)

    try:
        await asyncio.wait_for(_call_delegation_success(state, manager, config), 5)
    finally:
        sessions.pop(state.id, None)

    assert prompt_budgets == [resolve_ceiling(8192, completion_reserve=2048) * 3]
    assert len(dispatches) == 1
    assert dispatches[0]["completion_reserve"] == 2048
    assert dispatches[0]["max_tokens"] is None
