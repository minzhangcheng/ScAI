"""Known in-process LLM failures release the in-flight execution attempt.

An attempt stays ``in_flight`` only while the process cannot know whether a
request was sent. A caught exception is a known result and may be released so
the workflow's automatic retry does not enter the acknowledgement gate. A
cancellation still means "unknown", so it keeps the attempt in flight.
"""
from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents.literature.direction_novelty import DirectionNoveltyMixin
from backend.constants import LlmFailureAction
from backend.models.schemas import AnalysisState, TaskStatus
from backend.utils.llm_client import UpstreamExhaustedError
from backend.workflow.agent_nodes import bioinformatics_node as node
from backend.workflow.helpers import (
    begin_execution_request,
    ensure_execution_attempt_id,
    execution_revision_budget_key,
    pending_execution_request,
)


def _state() -> AnalysisState:
    state = AnalysisState(user_id="known-failure", current_round=2)
    state.status = TaskStatus.RUNNING
    return state


def _provider():
    return SimpleNamespace(
        get_model=lambda _agent_name: "m-test",
        get_llm_client=lambda _agent_name: SimpleNamespace(
            base_url="http://llm.test/v1"
        ),
    )


def _workflow(*, run, intervention=None):
    return SimpleNamespace(
        session_id="known-failure",
        config=SimpleNamespace(
            plan_max_revisions=5,
            plan_end_check_max_continues=0,
            bioinfo_max_steps=5,
        ),
        _send_state_sync=AsyncMock(),
        _wait_for_llm_intervention=intervention,
        _send_message=AsyncMock(),
        _publish_plan_update=AsyncMock(),
        _figure_review_callback=None,
        _supervisor_callback=None,
        _current_graph_state=None,
        _collect_agent_suggestions=lambda _result: [],
        _settings_provider=_provider(),
        bioinformatics_agent=SimpleNamespace(
            run_autonomous_analysis=run
        ),
    )


def _ctx(state):
    return {
        "state": {"analysis_state": state},
        "analysis_state": state,
        "planning_stage": "full",
        "instruction": "run",
        "max_steps": 5,
        "all_findings": [],
        "all_figures": [],
    }


def _attempt(state):
    attempt_id, _allocated = ensure_execution_attempt_id(state, "full")
    begin_execution_request(state, attempt_id)
    assert pending_execution_request(state, "full")
    return attempt_id


@pytest.fixture(autouse=True)
def _bind_module_globals(monkeypatch):
    from backend.models.schemas import AgentType, MessageRole
    from backend.workflow import agents

    node.bind_facade(agents)
    monkeypatch.setattr(
        node, "cache_hit", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        node, "cache_invalidate", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        node, "cache_store", lambda *_args, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        node, "logger", logging.getLogger("known-failure"), raising=False
    )
    monkeypatch.setattr(node, "AgentType", AgentType, raising=False)
    monkeypatch.setattr(node, "json", json, raising=False)
    monkeypatch.setattr(node, "MessageRole", MessageRole, raising=False)
    monkeypatch.setattr(
        node, "count_saved_figures", lambda _log: 0, raising=False
    )


@pytest.mark.asyncio
async def test_known_llm_failure_releases_in_flight_attempt():
    state = _state()

    async def run(_state, _instruction, **_kwargs):
        raise UpstreamExhaustedError(
            "boom", agent_name="bioinformatics", failure_kind="upstream_exhausted"
        )

    workflow = _workflow(run=run)
    with pytest.raises(UpstreamExhaustedError, match="boom"):
        await node.execute_bioinformatics_analysis(workflow, _ctx(state))

    assert pending_execution_request(state, "full") is None
    key = execution_revision_budget_key(state, "full")
    attempt_id = state.execution_attempt_active.get(key)
    assert attempt_id
    record = state.execution_attempt_ledger[attempt_id]
    assert record["status"] == "allocated"
    assert record["next_action"] == "known_failure_retry"
    changes = [call.args[1] for call in workflow._send_state_sync.await_args_list]
    assert changes[-1] == "execution_request_known_failure"


@pytest.mark.asyncio
async def test_cancelled_run_keeps_attempt_in_flight():
    state = _state()

    async def run(_state, _instruction, **_kwargs):
        raise asyncio.CancelledError()

    workflow = _workflow(run=run)
    with pytest.raises(asyncio.CancelledError):
        await node.execute_bioinformatics_analysis(workflow, _ctx(state))

    pending = pending_execution_request(state, "full")
    assert pending is not None
    assert pending["attempt_id"] == state.execution_attempt_active[
        execution_revision_budget_key(state, "full")
    ]


@pytest.mark.asyncio
async def test_known_failure_persist_error_still_propagates_original_exception():
    state = _state()

    async def run(_state, _instruction, **_kwargs):
        raise UpstreamExhaustedError("boom", agent_name="bioinformatics")

    async def sync(_state, change_type, **_kwargs):
        if change_type == "execution_request_known_failure":
            raise RuntimeError("disk full")

    workflow = _workflow(run=run)
    workflow._send_state_sync = AsyncMock(side_effect=sync)
    with pytest.raises(UpstreamExhaustedError, match="boom"):
        await node.execute_bioinformatics_analysis(workflow, _ctx(state))

    assert pending_execution_request(state, "full") is None


@pytest.mark.asyncio
async def test_failure_info_carries_model_and_server_for_unacknowledged_request():
    state = _state()
    attempt_id = _attempt(state)
    seen = []

    async def intervene(error, _node_name, analysis_state, **_kwargs):
        seen.append(error)
        analysis_state.llm_failure_info = {
            "model": error.model,
            "llm_server": error.llm_server,
            "failure_kind": error.failure_kind,
        }
        return LlmFailureAction.SKIP

    workflow = _workflow(run=AsyncMock(), intervention=intervene)
    result = await node.execute_bioinformatics_analysis(workflow, _ctx(state))

    assert result["status"] == "request_unacknowledged"
    assert seen and seen[0].failure_kind == "execution_request_unacknowledged"
    assert state.llm_failure_info["model"] == "m-test"
    assert state.llm_failure_info["llm_server"] == "http://llm.test/v1"
    assert attempt_id


@pytest.mark.asyncio
async def test_failure_info_carries_model_and_server_for_direction_timeout(
    monkeypatch,
):
    state = AnalysisState(user_id="known-failure", current_round=2)
    monkeypatch.setattr(
        "backend.agents.literature.direction_novelty.llm_timeout_seconds",
        lambda value=None: float(value or 0.01),
    )

    class _DirectionAgent(DirectionNoveltyMixin):
        model = "m-test"
        llm_client = SimpleNamespace(base_url="http://llm.test/v1")

    async def slow():
        await asyncio.sleep(0.05)
        return "late"

    async def intervene(error, _node_name, analysis_state, **_kwargs):
        analysis_state.llm_failure_info = {
            "model": error.model,
            "llm_server": error.llm_server,
            "failure_kind": error.failure_kind,
        }
        return "skip"

    agent = _DirectionAgent()
    result = await agent._direction_llm_call_with_intervention(
        slow,
        (),
        {},
        state=state,
        phase="exploration",
        intervention_fn=intervene,
        timeout_seconds=0.01,
        agent_name="literature",
    )

    assert result is None
    assert state.llm_failure_info["model"] == "m-test"
    assert state.llm_failure_info["llm_server"] == "http://llm.test/v1"


@pytest.mark.parametrize(
    ("provider_model", "agent_model", "provider_base_url", "agent_base_url", "raises"),
    [
        ("pi-m", None, "http://pi/v1", None, False),
        ("", "own-m", "http://pi/v1", "http://own/v1", False),
        (None, None, None, None, True),
        (None, None, None, None, None),
    ],
    ids=["provider", "agent-fallback", "provider-raises", "no-provider"],
)
def test_resolve_agent_model_identity(
    provider_model, agent_model, provider_base_url, agent_base_url, raises
):
    from backend.utils.agent_identity import resolve_agent_model_identity

    agent = None
    if agent_model is not None:
        agent = SimpleNamespace(
            model=agent_model,
            llm_client=SimpleNamespace(base_url=agent_base_url),
        )
    provider = None
    if raises is not None:
        if raises:
            def fail_model(_name):
                raise RuntimeError("provider unavailable")

            provider = SimpleNamespace(
                get_model=fail_model,
                get_llm_client=fail_model,
            )
        else:
            provider = SimpleNamespace(
                get_model=lambda _name: provider_model,
                get_llm_client=lambda _name: SimpleNamespace(
                    base_url=provider_base_url
                ),
            )

    expected = (
        ("pi-m", "http://pi/v1")
        if provider_model == "pi-m"
        else ("own-m", "http://own/v1")
        if agent_model == "own-m"
        else ("", "")
    )
    assert resolve_agent_model_identity(
        "bioinformatics", provider=provider, agent=agent
    ) == expected


def test_resolve_agent_model_identity_survives_exploding_attributes():
    from backend.utils.agent_identity import resolve_agent_model_identity

    class _ExplodingAgent:
        @property
        def model(self):
            raise RuntimeError("model exploded")

        @property
        def llm_client(self):
            raise RuntimeError("client exploded")

    provider = SimpleNamespace(
        get_model=lambda _name: "pi-m",
        get_llm_client=lambda _name: None,
    )
    assert resolve_agent_model_identity(
        "bioinformatics", agent=_ExplodingAgent()
    ) == ("", "")
    assert resolve_agent_model_identity(
        "bioinformatics", provider=provider, agent=_ExplodingAgent()
    ) == ("pi-m", "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_name", "expected_model", "expected_server"),
    [
        ("pi", "pi-m", "http://pi/v1"),
        ("literature", "lit-m", "http://lit/v1"),
    ],
)
async def test_direction_timeout_reports_the_calling_agents_model(
    monkeypatch, agent_name, expected_model, expected_server
):
    monkeypatch.setattr(
        "backend.agents.literature.direction_novelty.llm_timeout_seconds",
        lambda value=None: float(value or 0.01),
    )

    class _DirectionAgent(DirectionNoveltyMixin):
        model = "lit-m"
        llm_client = SimpleNamespace(base_url="http://lit/v1")
        _provider = SimpleNamespace(
            get_model=lambda name: "pi-m" if name == "pi" else "",
            get_llm_client=lambda name: SimpleNamespace(
                base_url="http://pi/v1"
            )
            if name == "pi"
            else None,
        )

    state = AnalysisState(user_id="known-failure", current_round=2)
    seen = []

    async def slow():
        await asyncio.sleep(0.05)
        return "late"

    async def intervene(error, _node_name, analysis_state, **_kwargs):
        seen.append(error)
        return "skip"

    agent = _DirectionAgent()
    result = await agent._direction_llm_call_with_intervention(
        slow,
        (),
        {},
        state=state,
        phase="exploration",
        intervention_fn=intervene,
        timeout_seconds=0.01,
        agent_name=agent_name,
    )

    assert result is None
    assert seen
    assert (seen[0].model, seen[0].llm_server) == (
        expected_model,
        expected_server,
    )
