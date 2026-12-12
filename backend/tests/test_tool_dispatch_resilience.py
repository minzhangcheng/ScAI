"""Test that one bad tool handler result does not abort the dispatch loop.

The tool-call dispatch in run_autonomous_analysis iterates over all tool_calls
in a response. If one handler raises an unexpected exception (e.g. ValueError
from a callback), the whole loop should log the error and continue to the next
tool_call rather than propagating the exception and crashing.
"""
import pytest
from backend.agents.bioinformatics_agent import BioinformaticsAgent
from backend.agents.bioinformatics.executor_dispatch import (
    DispatchStatus,
    ToolDispatchContext,
    dispatch_tool,
)
from backend.models.schemas import AgentType, AnalysisState
from backend.tests.split_facade import setattr_facade


@pytest.mark.asyncio
async def test_dispatch_contract_covers_handler_parse_unknown_and_error():
    from unittest.mock import AsyncMock, MagicMock
    from backend.utils.llm_client import ToolCall

    messages = []
    handled = AsyncMock(return_value={"ok": True})
    failed = AsyncMock(side_effect=ValueError("broken handler"))
    context = ToolDispatchContext(
        messages=messages,
        known_tool_names=frozenset({"known", "failed"}),
        logger=MagicMock(),
        handlers={"known": handled, "failed": failed},
    )

    accepted = await dispatch_tool(
        context, ToolCall(id="accepted", name="known", arguments={})
    )
    assert accepted.status is DispatchStatus.HANDLED
    assert accepted.value == {"ok": True}

    malformed = ToolCall(id="malformed", name="known", arguments={})
    malformed.parse_error = "bad json"
    malformed.raw_arguments = "{"
    rejected = await dispatch_tool(context, malformed)
    assert rejected.status is DispatchStatus.REJECTED
    assert messages[-1] == {
        "role": "tool",
        "tool_call_id": "malformed",
        "content": (
            "ERROR: failed to parse arguments JSON for tool 'known': bad json. "
            "Raw arguments: '{'. Please retry the call with a valid JSON arguments object."
        ),
    }

    errored = await dispatch_tool(
        context, ToolCall(id="failed", name="failed", arguments={})
    )
    assert errored.status is DispatchStatus.ERROR
    assert messages[-1]["content"] == "Error processing tool 'failed': broken handler"

    unknown = await dispatch_tool(
        context, ToolCall(id="unknown", name="invented", arguments={})
    )
    assert unknown.status is DispatchStatus.REJECTED
    assert messages[-1]["content"] == (
        "ERROR: Unknown tool 'invented'. This tool does not exist. "
        "Available tools: failed, known. Please retry using one of the available tools."
    )


def test_plan_registration_tools_are_no_longer_exposed():
    from backend.agents.bioinformatics.tool_schemas import TOOLS

    names = {tool["function"]["name"] for tool in TOOLS}
    assert "register_analysis_plan" not in names
    assert "register_method_decision" not in names
    assert "register_score" in names


def _install_llm_responses(monkeypatch, responses):
    """Point the agent at a fake client that replays the given responses."""
    from unittest.mock import AsyncMock, MagicMock

    fake_client = MagicMock()
    fake_client.base_url = "https://fake.example.com/v1"
    fake_client.chat_with_tools = AsyncMock(side_effect=list(responses))
    monkeypatch.setattr(
        BioinformaticsAgent, "llm_client",
        property(lambda self: fake_client),
    )
    return fake_client


def _llm_response(tool_calls, content=""):
    from backend.utils.llm_client import LLMToolResponse

    return LLMToolResponse(
        content=content,
        tool_calls=tool_calls,
        model="test-model",
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        raw_response=None,
        raw_assistant_message=None,
    )


def _make_loop_agent(monkeypatch, tmp_path):
    """Build a BioinformaticsAgent shell that can run one executor turn loop."""
    from unittest.mock import AsyncMock, MagicMock

    # --- Minimal agent (bypass __init__) ---
    agent = BioinformaticsAgent.__new__(BioinformaticsAgent)
    agent.session_id = "test-session"
    agent.code_history = []
    agent.analysis_context = {}
    agent.last_result = None
    agent._recent_sup_feedback = set()
    agent._pause_event = None
    agent.literature_callback = None
    agent.pi_callback = None
    agent.annotate_clusters_callback = None
    agent.message_callback = None
    agent.figure_review_callback = None
    agent.supervisor_callback = None
    agent.species_validation_callback = None
    agent.marker_db_intervention_callback = None
    agent._provider = MagicMock()
    agent._provider.get_config_revision = MagicMock(return_value=0)
    agent._last_config_revision = 0
    agent.agent_type = AgentType.BIOINFORMATICS

    # --- Stub read-only properties ---
    monkeypatch.setattr(
        BioinformaticsAgent, "model",
        property(lambda self: "test-model"),
    )
    monkeypatch.setattr(
        BioinformaticsAgent, "system_prompt",
        property(lambda self: "Test bioinfo agent."),
    )
    monkeypatch.setattr(
        BioinformaticsAgent, "config",
        property(lambda self: MagicMock(temperature=0.7)),
    )
    monkeypatch.setattr(
        BioinformaticsAgent, "_static_system_prompt",
        property(lambda self: "Static bioinfo system prompt."),
    )
    monkeypatch.setattr(
        BioinformaticsAgent, "_build_dynamic_context",
        lambda self, state: "Dynamic context for test.",
    )
    monkeypatch.setattr(BioinformaticsAgent, "_set_llm_context", lambda self: None)
    monkeypatch.setattr(BioinformaticsAgent, "_notify", AsyncMock())

    # --- Sandbox stub ---
    agent.sandbox = MagicMock()
    agent.sandbox.state_dir = tmp_path / "states"
    agent.sandbox.working_dir = tmp_path
    agent.sandbox.km = MagicMock()
    agent.sandbox.start = AsyncMock()
    agent.sandbox.save_session = AsyncMock()
    agent.sandbox.get_code_history = MagicMock(return_value=[])
    # Runtime persistence synchronization is a mapping contract. A bare
    # MagicMock fabricates truthy ``.get()`` values and falsely opens the
    # recovery gate before these dispatch scenarios can run.
    agent.sandbox.sync_runtime_persistence_state = MagicMock(return_value={})

    # --- Null CheckpointManager (no-op load/save/clear) ---
    class _NullCheckpoint:
        def __init__(self, *a, **kw): pass
        async def load(self): return None
        async def save(self, data): return None
        def clear(self): pass
        def should_checkpoint(self, step): return False

    setattr_facade(
        monkeypatch, "backend.agents.bioinformatics_agent", "CheckpointManager", _NullCheckpoint
    )
    return agent


def _score_tool_call():
    from backend.utils.llm_client import ToolCall

    return ToolCall(
        id="call_score",
        name="register_score",
        arguments={
            "score_name": "test_score",
            "method": "test",
            "description": "test",
            "parameters": {},
            "gene_list": [],
            # Keep this fixture attributed; provenance behavior is covered
            # independently from dispatch resilience.
            "gene_list_source": "derived:test",
        },
    )


class TestToolDispatchResilience:

    @pytest.mark.asyncio
    async def test_one_bad_tool_result_does_not_abort_loop(self, monkeypatch, tmp_path):
        from backend.utils.llm_client import ToolCall

        agent = _make_loop_agent(monkeypatch, tmp_path)
        _install_llm_responses(
            monkeypatch,
            [
                # Response 0: consult_pi (will raise) + register_score (should succeed)
                _llm_response([
                    ToolCall(
                        id="call_1",
                        name="consult_pi",
                        arguments={"question": "test question", "context": "", "options": []},
                    ),
                    _score_tool_call(),
                ]),
                # Response 1: Text-only to let the loop exit via max_steps_reached
                _llm_response([], content="Analysis complete."),
            ],
        )

        # --- Make consult_pi callback raise ---
        async def _raising_callback(question, context):
            raise ValueError("PI agent crashed unexpectedly")

        agent.pi_callback = _raising_callback

        # --- State ---
        state = AnalysisState(id="test-session", user_id="test-user")

        # --- This call should NOT raise. Before the fix, ValueError("PI agent crashed")
        #    propagates out of the tool-dispatch loop and aborts the entire method.
        #    After the fix, the exception is caught, logged, and the loop continues
        #    to register_score. ---
        result = await agent.run_autonomous_analysis(
            state,
            initial_instruction="Run test.",
            max_steps=2,
            resume_from_checkpoint=False,
        )

        # --- Assertions ---
        # The loop completed without crashing
        assert result["status"] in ("max_steps_reached", "completed", "completed_with_fallback"), (
            f"Expected max_steps_reached/completed/completed_with_fallback, got {result['status']}"
        )

        # register_score was processed (proves the loop continued past the failing tool)
        assert any(
            s.score_name == "test_score" for s in state.score_definitions
        ), "register_score was not processed — loop likely aborted after consult_pi failed"

    @pytest.mark.asyncio
    async def test_removed_registration_tools_are_unknown(self, monkeypatch, tmp_path):
        """Deleted registration tools are rejected by the real executor dispatch.

        Exercises the production ``KNOWN_TOOL_NAMES`` set and handler map inside
        ``run_autonomous_analysis``: an LLM that still calls a removed tool must
        get the standard ``Unknown tool`` reply and the loop must continue to a
        real handler in the same response.
        """
        from backend.utils.llm_client import ToolCall

        agent = _make_loop_agent(monkeypatch, tmp_path)
        _install_llm_responses(
            monkeypatch,
            [
                _llm_response([
                    ToolCall(id="removed_plan", name="register_analysis_plan", arguments={}),
                    ToolCall(
                        id="removed_method",
                        name="register_method_decision",
                        arguments={},
                    ),
                    _score_tool_call(),
                ]),
                _llm_response([], content="Analysis complete."),
            ],
        )

        state = AnalysisState(id="test-session", user_id="test-user")
        result = await agent.run_autonomous_analysis(
            state,
            initial_instruction="Run test.",
            max_steps=2,
            resume_from_checkpoint=False,
        )

        assert result["status"] in ("max_steps_reached", "completed", "completed_with_fallback")
        unknown_steps = [
            step for step in result["analysis_log"]
            if step.step_type == "unknown_tool"
        ]
        unknown_text = "\n".join(step.text_content or "" for step in unknown_steps)
        for removed_name in ("register_analysis_plan", "register_method_decision"):
            assert f"Unknown tool '{removed_name}'" in unknown_text, (
                f"{removed_name} was not rejected as unknown; logged: {unknown_text!r}"
            )
        # The loop used the real dispatch map for the remaining call instead of
        # aborting the response after the removed tools.
        assert any(
            s.score_name == "test_score" for s in state.score_definitions
        ), "register_score was not processed — loop did not continue past removed tools"
