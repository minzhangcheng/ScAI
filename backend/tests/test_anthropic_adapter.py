from backend.utils.llm_client import _anthropic_messages_translate


from backend.utils.llm_client import _anthropic_restore_thinking


import pytest
from unittest.mock import AsyncMock, MagicMock
from backend.utils.llm_client import _AnthropicAdapter, LLMToolResponse


def _fake_anthropic(dump):
    resp = MagicMock()
    resp.model_dump.return_value = dump
    resp.model = "claude-x"
    client = MagicMock()
    client.messages = MagicMock()
    client.messages.create = AsyncMock(return_value=resp)
    return client


@pytest.mark.asyncio
async def test_anthropic_adapter_complete_with_tools_roundtrips_thinking():
    dump = {"content": [
        {"type": "thinking", "thinking": "r", "signature": "sig"},
        {"type": "tool_use", "id": "tu1", "name": "f", "input": {"a": 1}},
    ], "stop_reason": "tool_use", "usage": {"input_tokens": 1, "output_tokens": 2}}
    client = _fake_anthropic(dump)
    adapter = _AnthropicAdapter.__new__(_AnthropicAdapter)  # bypass __init__ (no real SDK)
    adapter.client = client
    adapter.agent_name = "t"
    r = await adapter.complete_with_tools(
        model="claude-x", messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}],
        tool_choice="auto", temperature=0.5, max_tokens=1000)
    assert isinstance(r, LLMToolResponse)
    assert r.tool_calls[0].name == "f"
    # thinking captured into raw_assistant_message.reasoning_details for echo
    assert r.raw_assistant_message["reasoning_details"][0]["signature"] == "sig"
    # max_tokens passed (Anthropic requires it)
    assert client.messages.create.call_args.kwargs["max_tokens"] == 1000


def test_translate_collects_leading_system_messages_in_order():
    system, out = _anthropic_messages_translate([
        {"role": "system", "content": "first"},
        {"role": "system", "content": [
            {"type": "text", "text": "second", "cache_control": {"type": "ephemeral"}},
        ]},
        {"role": "user", "content": "hello"},
    ])

    assert system == [
        {"type": "text", "text": "first"},
        {"type": "text", "text": "second", "cache_control": {"type": "ephemeral"}},
    ]
    assert out == [{"role": "user", "content": "hello"}]


def test_translate_keeps_an_ordinary_single_system_shape():
    system, out = _anthropic_messages_translate([
        {"role": "system", "content": "only system"},
        {"role": "user", "content": "hello"},
    ])

    assert system == "only system"
    assert out == [{"role": "user", "content": "hello"}]


def test_translate_keeps_the_explicit_cache_breakpoint_on_a_multi_system_prefix():
    plan = type("Plan", (), {"mode": "explicit"})()
    system, _out = _anthropic_messages_translate([
        {"role": "system", "content": "first"},
        {"role": "system", "content": "second"},
        {"role": "user", "content": "hello"},
    ], prompt_cache_plan=plan)

    assert system[0] == {"type": "text", "text": "first"}
    assert system[-1] == {
        "type": "text",
        "text": "second",
        "cache_control": {"type": "ephemeral"},
    }


@pytest.mark.parametrize("tail", [
    [{"role": "assistant", "content": "answer"}],
    [],
])
def test_translate_preserves_a_well_positioned_later_system_turn(tail):
    messages = [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "question"},
        {"role": "system", "content": "later instruction"},
        *tail,
    ]

    system, out = _anthropic_messages_translate(messages)

    assert system == "base"
    assert out == [
        {"role": "user", "content": "question"},
        {"role": "system", "content": "later instruction"},
        *tail,
    ]


def test_adapter_build_params_passes_a_well_positioned_later_system_turn():
    adapter = _AnthropicAdapter.__new__(_AnthropicAdapter)
    adapter.agent_name = "test"

    params = adapter._build_params(
        "claude-x",
        [
            {"role": "system", "content": "base"},
            {"role": "user", "content": "question"},
            {"role": "system", "content": "later instruction"},
            {"role": "assistant", "content": "answer"},
        ],
        temperature=0.2,
        max_tokens=100,
    )

    assert params["messages"] == [
        {"role": "user", "content": "question"},
        {"role": "system", "content": "later instruction"},
        {"role": "assistant", "content": "answer"},
    ]


def test_translate_preserves_a_complete_tool_result_before_a_system_turn():
    _system, out = _anthropic_messages_translate([
        {"role": "system", "content": "base"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "tu1", "type": "function",
            "function": {"name": "f", "arguments": "{}"},
        }]},
        {"role": "tool", "tool_call_id": "tu1", "content": "result"},
        {"role": "system", "content": "later instruction"},
        {"role": "assistant", "content": "answer"},
    ])

    assert out == [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": [{
            "type": "tool_use", "id": "tu1", "name": "f", "input": {},
        }]},
        {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "tu1", "content": "result",
        }]},
        {"role": "system", "content": "later instruction"},
        {"role": "assistant", "content": "answer"},
    ]


@pytest.mark.parametrize("messages", [
    # A system turn after an assistant is not "immediately after user".
    [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
        {"role": "system", "content": "misplaced"},
        {"role": "assistant", "content": "another"},
    ],
    # A system turn splitting a tool_use/tool_result pair is never allowed.
    [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "tu1", "type": "function",
            "function": {"name": "f", "arguments": "{}"},
        }]},
        {"role": "system", "content": "misplaced"},
        {"role": "tool", "tool_call_id": "tu1", "content": "result"},
    ],
    # A system turn followed by another user turn is ambiguous authority.
    [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "question"},
        {"role": "system", "content": "misplaced"},
        {"role": "user", "content": "again"},
    ],
    # A system turn with non-text content is not an Anthropic system prompt.
    [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "question"},
        {"role": "system", "content": [{"type": "image", "source": {}}]},
        {"role": "assistant", "content": "answer"},
    ],
])
def test_translate_rejects_misplaced_or_invalid_system_turns(messages):
    with pytest.raises(ValueError, match="system message"):
        _anthropic_messages_translate(messages)


def test_translate_preserves_restored_thinking_before_tool_use():
    msgs = [{
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "tu1",
            "type": "function",
            "function": {"name": "f", "arguments": "{\"a\": 1}"},
        }],
        "reasoning_details": [{
            "type": "thinking",
            "thinking": "reason...",
            "signature": "sig123",
        }],
    }]

    restored = _anthropic_restore_thinking(msgs)
    _system, out = _anthropic_messages_translate(restored)

    assert out == [{
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "reason...", "signature": "sig123"},
            {"type": "tool_use", "id": "tu1", "name": "f", "input": {"a": 1}},
        ],
    }]
