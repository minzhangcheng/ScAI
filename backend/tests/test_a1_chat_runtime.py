"""A1 chat/figure runtime ownership and per-turn transport tests."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

import backend.state as app_state
from backend.utils import runtime_apply
from backend.models.schemas import AnalysisState
from backend.routes.chat_parts import delegation, delegation_flow, endpoints, figures


@pytest.fixture(autouse=True)
def _clear_runtime_registries():
    endpoints.chat_tasks.clear()
    endpoints.chat_sandboxes.clear()
    endpoints.workflows.clear()
    app_state.report_workflows.clear()
    app_state.initializing_sessions.clear()
    app_state.initializing_session_owners.clear()
    yield
    endpoints.chat_tasks.clear()
    endpoints.chat_sandboxes.clear()
    endpoints.workflows.clear()
    app_state.report_workflows.clear()
    app_state.initializing_sessions.clear()
    app_state.initializing_session_owners.clear()


@pytest.mark.asyncio
async def test_concurrent_chat_runtime_has_one_exact_owner(monkeypatch):
    session_id = "a1-runtime"
    state = SimpleNamespace(chat_messages=[], user_id="u")
    started = asyncio.Event()
    release = asyncio.Event()

    async def run_delegation(*_args):
        started.set()
        await release.wait()

    monkeypatch.setattr(endpoints, "_run_chat_delegation", run_delegation)
    monkeypatch.setattr(endpoints, "_async_save_session_under_lifecycle", AsyncMock())
    monkeypatch.setattr(endpoints, "assert_generation_writable", lambda *_args: None)

    owner = await endpoints._publish_chat_delegation(
        session_id, state, {"plan": "test"}, "user", [], []
    )
    await started.wait()
    with pytest.raises(HTTPException) as exc:
        await endpoints._publish_chat_delegation(
            session_id, state, {"plan": "second"}, "user", [], []
        )
    assert exc.value.status_code == 409
    assert endpoints.chat_tasks[session_id] is owner
    release.set()
    await owner

    # Workflow and standalone-report owners block the shared runtime, while a
    # delegation task may reserve the runtime on behalf of its own figure or
    # bioinformatics phase without replacing its outer task identity.
    for registry in (endpoints.workflows, app_state.report_workflows):
        registry[session_id] = object()
        assert await figures._reserve_chat_runtime(session_id) is None
        registry.pop(session_id, None)

    current = asyncio.current_task()
    endpoints.chat_tasks[session_id] = current
    reservation = await figures._reserve_chat_runtime(session_id)
    assert reservation is not None
    assert endpoints.chat_tasks[session_id] is current
    await figures._release_chat_runtime(session_id, reservation)
    assert endpoints.chat_tasks[session_id] is current
    endpoints.chat_tasks.pop(session_id, None)

    reserved = asyncio.Event()
    release_runtime = asyncio.Event()

    async def hold_runtime():
        owned = await figures._reserve_chat_runtime(session_id)
        assert owned is not None
        reserved.set()
        await release_runtime.wait()
        await figures._release_chat_runtime(session_id, owned)

    first_runtime = asyncio.create_task(hold_runtime())
    await reserved.wait()
    assert await figures._reserve_chat_runtime(session_id) is None
    release_runtime.set()
    await first_runtime
    assert session_id not in endpoints.chat_tasks
    assert session_id not in app_state.initializing_sessions


@pytest.mark.asyncio
async def test_failed_sandbox_start_preserves_existing_notebook(monkeypatch):
    session_id = "a1-figure-failure"

    class _BrokenSandbox:
        km = None

        stop_calls = []

        def __init__(self, **_kwargs):
            pass

        async def start(self):
            raise RuntimeError("start failed")

        async def stop(self, **_kwargs):
            self.stop_calls.append(_kwargs)
            return None

    monkeypatch.setattr("backend.utils.sandbox.LocalJupyterSandbox", _BrokenSandbox)
    monkeypatch.setattr(figures, "resolve_config_for_user", AsyncMock(return_value=SimpleNamespace()))
    monkeypatch.setattr(figures, "get_session_states", lambda _sid: "/tmp/states")
    monkeypatch.setattr(figures, "get_session_workspace", lambda _sid: "/tmp/workspace")

    await figures._generate_figures_in_chat(session_id, SimpleNamespace(user_id="u"), ["plot"])

    assert session_id not in figures.chat_sandboxes
    assert session_id not in app_state.initializing_sessions
    # A failed start must not save the unloaded replacement notebook.
    # The instance is not retained, so inspect the class-level call record.
    assert _BrokenSandbox.stop_calls == [{"save": False}]


@pytest.mark.asyncio
async def test_per_turn_clients_close_on_success_and_failure(monkeypatch, tmp_path):
    class _Sandbox:
        km = None

        def __init__(self, **_kwargs):
            self._exec_lock = asyncio.Lock()

        async def inspect_checkpoint_adata_locked(self):
            assert self._exec_lock.locked()
            return {"canonical_present": False, "candidates": [
                {"name": "atlas", "obs_columns": ["cell_type"], "obsm": ["X_umap"]},
            ]}

        async def start(self):
            return {"session_restored": True}

        async def execute(self, _code, **_kwargs):
            return SimpleNamespace(success=True, figures=[], output="", error=None)

        async def stop(self, **_kwargs):
            return None

    clients = []
    bio_calls = 0

    def make_client(*_args, **_kwargs):
        nonlocal bio_calls
        client = MagicMock()
        if _args[2] == "workflow":
            client.chat = AsyncMock()
        else:
            bio_calls += 1
            client.chat = (
                AsyncMock(return_value=SimpleNamespace(content="```python\npass\n```"))
                if bio_calls == 1 else AsyncMock(side_effect=RuntimeError("chat failure"))
            )
        client.close = AsyncMock()
        clients.append(client)
        return client

    monkeypatch.setattr("backend.utils.sandbox.LocalJupyterSandbox", _Sandbox)
    monkeypatch.setattr(figures, "resolve_config_for_user", AsyncMock(return_value=SimpleNamespace()))
    monkeypatch.setattr(figures, "get_session_states", lambda _sid: str(tmp_path / "states"))
    monkeypatch.setattr(figures, "get_session_workspace", lambda _sid: tmp_path)
    monkeypatch.setattr(
        figures,
        "AgentSettingsProvider",
        lambda *_args, **_kwargs: SimpleNamespace(
            get_model=lambda _name: "model",
            budget_text_dispatch=AsyncMock(side_effect=lambda _name, messages, **kw:
                SimpleNamespace(messages=messages, max_tokens=kw.get("max_tokens"))),
            acknowledge_text_dispatch=AsyncMock(),
        ),
    )
    monkeypatch.setattr("backend.utils.agent_llm.get_agent_llm_client", make_client)
    monkeypatch.setattr("backend.agents.pi_agent.PIAgent", lambda **_kw: SimpleNamespace(
        set_session=lambda _sid: None,
    ))
    monkeypatch.setattr(figures, "select_chat_source", AsyncMock(return_value={
        "selection": {"mode": "current"}, "active_adata_var": "atlas",
        "uses_adata": True, "load_registered_inputs": False,
        "rationale": "Use the existing atlas",
    }))

    await figures._generate_figures_in_chat("a1-success", SimpleNamespace(user_id="u"), ["plot"])
    await figures._generate_figures_in_chat("a1-failure", SimpleNamespace(user_id="u"), ["plot"])

    assert len(clients) == 4
    for client in clients:
        client.close.assert_awaited_once()
    for client in (clients[1], clients[3]):
        client.chat.assert_awaited_once()
        prompt = client.chat.await_args.kwargs["messages"][0]["content"]
        assert "working variable: 'atlas'" in prompt
        assert "do not reload" in prompt


class _StopExecution(Exception):
    pass


@pytest.mark.asyncio
async def test_delegation_passes_plan_and_request_to_agents(monkeypatch):
    session_id = "chat-plan-pass"
    state = AnalysisState(id=session_id, user_id="owner")
    recorded = {}

    async def record(session_id_arg, state_arg, agent_name, instruction,
                     llm_client, message_callback, saved_files, *, plan=None, request=""):
        recorded.update(plan=plan, request=request)
        return {"summary": "done", "findings": []}, []

    async def stop(*_args, **_kwargs):
        raise _StopExecution

    llm_manager = SimpleNamespace(openrouter=object())
    monkeypatch.setattr(
        "backend.utils.agent_llm.get_agent_llm_client",
        lambda *_args: llm_manager.openrouter,
    )
    delegation_flow.bind_facade(delegation)
    monkeypatch.setattr(delegation_flow, "_execute_chat_agent", record)
    monkeypatch.setattr(delegation_flow, "_send_chat_ws", stop)

    with pytest.raises(_StopExecution):
        await delegation_flow._execute_delegation_success(
            session_id, state,
            {"plan": "- Score\n- Plot",
             "delegates": [{"agent": "bioinformatics", "instruction": "Do it"}]},
            "Compare observed programs", [], llm_manager, SimpleNamespace(), 0.0, [],
        )

    assert recorded == {"plan": "- Score\n- Plot", "request": "Compare observed programs"}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["workflow_running", "runtime_unavailable"])
async def test_no_chat_plan_without_bioinformatics_run(monkeypatch, path):
    session_id = "chat-no-plan"
    state = AnalysisState(id=session_id, user_id="owner")

    if path == "workflow_running":
        delegation_flow.bind_facade(delegation)
        monkeypatch.setattr(delegation_flow, "_persist_chat_terminal",
                            AsyncMock(return_value=True))
        monkeypatch.setattr(delegation_flow, "_send_chat_ws", AsyncMock())
        delegation.workflows[session_id] = object()
        result = await delegation_flow._execute_delegation_success(
            session_id, state,
            {"plan": "- Score", "delegates": [
                {"agent": "bioinformatics", "instruction": "Do it"},
            ]},
            "Analyze", [], SimpleNamespace(openrouter=object()), SimpleNamespace(),
            0.0, [],
        )
        assert result is delegation_flow._DELEGATION_STOP
    else:
        monkeypatch.setattr(delegation, "resolve_config_for_user",
                            AsyncMock(return_value=SimpleNamespace(api=None)))
        monkeypatch.setattr(delegation, "AgentSettingsProvider",
                            lambda *_args, **_kwargs: SimpleNamespace())
        monkeypatch.setattr(runtime_apply, "is_forward_resume_blocked",
                            lambda *_args, **_kwargs: True)
        result, _extra = await delegation._execute_chat_agent_inner(
            session_id, state, "bioinformatics", "Do it", None, AsyncMock(), [],
        )
        assert result["error"] == "runtime_unavailable"

    assert state.plan_docs == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("coherence", "restore_status", "expected"),
    [
        (
            "stale",
            "complete",
            "last saved runtime is behind this analysis",
        ),
        (
            "unavailable",
            "unavailable",
            "restored or imported without in-memory state",
        ),
    ],
)
async def test_chat_delegation_error_explains_stale_runtime_separately(
    monkeypatch, coherence, restore_status, expected,
):
    state = SimpleNamespace(
        id="chat-stale-wording",
        user_id="owner",
        runtime_restore_status=restore_status,
    )
    message_callback = AsyncMock()
    monkeypatch.setattr(
        delegation, "resolve_config_for_user",
        AsyncMock(return_value=SimpleNamespace(api=None)),
    )
    monkeypatch.setattr(
        delegation, "AgentSettingsProvider",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        runtime_apply, "state_runtime_coherence", lambda _state: coherence,
    )

    result, _extra = await delegation._execute_chat_agent_inner(
        "chat-stale-wording", state, "bioinformatics", "Do it", None,
        message_callback, [],
    )

    assert result["error"] == "runtime_unavailable"
    assert expected in result["summary"]
    if coherence == "stale":
        assert "in-memory state is behind" not in result["summary"]
        assert "most recent save failed" in result["summary"]
        assert "Use Recover" in result["summary"]
    message = message_callback.await_args.args[0]
    assert message.type == "error"
    assert expected in message.content
