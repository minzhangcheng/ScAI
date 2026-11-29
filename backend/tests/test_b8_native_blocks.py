"""B8: ordered Anthropic blocks survive streaming and are replayed verbatim."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.utils.llm_client import (
    NATIVE_CONTENT_BLOCKS_KEY,
    _AnthropicAdapter,
    _anthropic_messages_translate,
    _tool_calls_to_raw_assistant,
    strip_native_content_blocks,
)
from backend.utils.llm_logger import _compact_messages


DUP_DUMP = {
    "content": [
        {"type": "thinking", "thinking": "chain", "signature": "sig-abc"},
        {"type": "redacted_thinking", "data": "opaque-redacted"},
        {"type": "text", "text": "I will call the tool."},
        {"type": "tool_use", "id": "tool_1", "name": "f", "input": {"a": 1}},
        {"type": "text", "text": "After the call."},
    ],
    "stop_reason": "tool_use",
    "usage": {"input_tokens": 3, "output_tokens": 4},
}

EXPECTED_BLOCKS = [
    {"type": "thinking", "thinking": "chain", "signature": "sig-abc"},
    {"type": "redacted_thinking", "data": "opaque-redacted"},
    {"type": "text", "text": "I will call the tool."},
    {"type": "tool_use", "id": "tool_1", "name": "f", "input": {"a": 1}},
    {"type": "text", "text": "After the call."},
]


def _event(event_type, **kwargs):
    return SimpleNamespace(type=event_type, **kwargs)


def _stream_events():
    return [
        _event(
            "message_start",
            message=SimpleNamespace(
                model="claude-x",
                usage=SimpleNamespace(
                    input_tokens=3,
                    cache_creation_input_tokens=None,
                    cache_read_input_tokens=None,
                ),
            ),
        ),
        _event(
            "content_block_start", index=0,
            content_block={"type": "thinking", "thinking": "chain", "signature": ""},
        ),
        _event(
            "content_block_delta", index=0,
            delta={"type": "signature_delta", "signature": "sig-abc"},
        ),
        _event("content_block_stop", index=0),
        _event(
            "content_block_start", index=1,
            content_block={"type": "redacted_thinking", "data": "opaque-redacted"},
        ),
        _event("content_block_stop", index=1),
        _event(
            "content_block_start", index=2,
            content_block={"type": "text", "text": ""},
        ),
        _event(
            "content_block_delta", index=2,
            delta={"type": "text_delta", "text": "I will call the tool."},
        ),
        _event("content_block_stop", index=2),
        _event(
            "content_block_start", index=3,
            content_block={"type": "tool_use", "id": "tool_1", "name": "f", "input": {}},
        ),
        _event(
            "content_block_delta", index=3,
            delta={"type": "input_json_delta", "partial_json": '{"a":'},
        ),
        _event(
            "content_block_delta", index=3,
            delta={"type": "input_json_delta", "partial_json": "1}"},
        ),
        _event("content_block_stop", index=3),
        _event(
            "content_block_start", index=4,
            content_block={"type": "text", "text": ""},
        ),
        _event(
            "content_block_delta", index=4,
            delta={"type": "text_delta", "text": "After the call."},
        ),
        _event("content_block_stop", index=4),
        _event("message_delta", delta={"stop_reason": "tool_use"}, usage=None),
        _event("message_stop"),
    ]


class _StartedStream:
    def __init__(self, items):
        self._items = items

    async def events(self):
        for item in self._items:
            yield item


def _adapter():
    adapter = _AnthropicAdapter.__new__(_AnthropicAdapter)
    adapter.agent_name = "test"
    return adapter


def test_non_streaming_tool_turn_keeps_block_order_signature_and_tool_id():
    response = MagicMock()
    response.model = "claude-x"
    response.model_dump.return_value = DUP_DUMP

    result = _adapter()._to_tool_response(response, "claude-x")

    assert result.native_content_blocks == EXPECTED_BLOCKS
    assert result.tool_calls[0].id == "tool_1"
    assert result.raw_assistant_message[NATIVE_CONTENT_BLOCKS_KEY] == EXPECTED_BLOCKS

    _system, translated = _anthropic_messages_translate([
        result.raw_assistant_message,
    ])
    assert translated == [{"role": "assistant", "content": EXPECTED_BLOCKS}]


@pytest.mark.asyncio
async def test_streaming_tool_turn_assembles_by_block_index_to_the_same_structure():
    result = await _adapter()._complete_stream_response(
        _StartedStream(_stream_events()), "claude-x", with_tools=True
    )

    assert result.native_content_blocks == EXPECTED_BLOCKS
    assert result.tool_calls[0].id == "tool_1"
    assert result.tool_calls[0].arguments == {"a": 1}
    assert result.raw_assistant_message[NATIVE_CONTENT_BLOCKS_KEY] == EXPECTED_BLOCKS

    _system, translated = _anthropic_messages_translate([
        result.raw_assistant_message,
    ])
    assert translated == [{"role": "assistant", "content": EXPECTED_BLOCKS}]


@pytest.mark.asyncio
async def test_streaming_and_non_streaming_tool_turns_replay_the_same_structure():
    response = MagicMock()
    response.model = "claude-x"
    response.model_dump.return_value = DUP_DUMP

    non_stream = _adapter()._to_tool_response(response, "claude-x")
    streamed = await _adapter()._complete_stream_response(
        _StartedStream(_stream_events()), "claude-x", with_tools=True
    )

    assert streamed.native_content_blocks == non_stream.native_content_blocks
    assert streamed.raw_assistant_message == non_stream.raw_assistant_message
    assert streamed.tool_calls[0].id == non_stream.tool_calls[0].id == "tool_1"
    assert _anthropic_messages_translate([
        streamed.raw_assistant_message,
    ]) == _anthropic_messages_translate([non_stream.raw_assistant_message])


def test_tool_turn_without_a_tool_use_block_returns_no_native_signature_data():
    response = MagicMock()
    response.model = "claude-x"
    response.model_dump.return_value = {
        "content": [
            {"type": "thinking", "thinking": "chain", "signature": "sig-abc"},
            {"type": "text", "text": "plain answer"},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }

    result = _adapter()._to_tool_response(response, "claude-x")

    assert result.content == "plain answer"
    assert result.native_content_blocks is None
    assert NATIVE_CONTENT_BLOCKS_KEY not in result.raw_assistant_message
    assert "reasoning_details" not in result.raw_assistant_message


@pytest.mark.asyncio
async def test_plain_stream_output_carries_no_native_signature_blocks():
    result = await _adapter()._complete_stream_response(
        _StartedStream(_stream_events()), "claude-x"
    )

    assert result.content == "I will call the tool.\nAfter the call."
    assert result.native_content_blocks is None


def test_non_native_protocols_do_not_receive_native_thinking_blocks():
    message = {
        "role": "assistant",
        "content": "public",
        "tool_calls": [{
            "id": "tool_1",
            "type": "function",
            "function": {"name": "f", "arguments": '{"a": 1}'},
        }],
        NATIVE_CONTENT_BLOCKS_KEY: EXPECTED_BLOCKS,
        "reasoning_details": [EXPECTED_BLOCKS[0]],
    }

    cleaned = strip_native_content_blocks([message])

    assert NATIVE_CONTENT_BLOCKS_KEY not in cleaned[0]
    assert "reasoning_details" not in cleaned[0]
    assert cleaned[0]["content"] == "public"
    assert cleaned[0]["tool_calls"][0]["id"] == "tool_1"


def test_logger_redacts_signatures_and_opaque_payloads():
    message = {
        "role": "assistant",
        "content": [{"type": "text", "text": "public answer"}],
        NATIVE_CONTENT_BLOCKS_KEY: EXPECTED_BLOCKS,
        "reasoning_details": [EXPECTED_BLOCKS[0]],
    }

    rendered = json.dumps(_compact_messages([message]))

    assert "public answer" in rendered
    assert "sig-abc" not in rendered
    assert "opaque-redacted" not in rendered
    assert "chain" not in rendered
