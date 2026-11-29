"""B18: session-log list bounding keeps the head and records exact omissions.

The per-session JSONL is the production transport, so the main case drives
``LLMLogger.log_interaction`` with synthetic records rather than only the
private helper.
"""
import copy
import json

import pytest

import backend.utils.llm_logger as llm_logger_module
from backend.utils.llm_logger import (
    LLMInteraction,
    _sanitize_opaque,
    get_llm_logger,
)


SESSION_ID = "synthetic-log-session"
_OMITTED_KEY = "_scai_log_omitted_list_items"


def _log_interaction(tmp_path, monkeypatch, messages):
    llm_dir = tmp_path / "llm"
    session_root = tmp_path / "sessions"
    monkeypatch.setattr(llm_logger_module, "LLM_LOG_DIR", llm_dir)
    monkeypatch.setattr(
        llm_logger_module,
        "get_session_logs",
        lambda session_id: session_root / session_id,
    )
    log = get_llm_logger()
    monkeypatch.setattr(log, "enabled", True)
    monkeypatch.setattr(log, "log_to_console", False)

    log.log_interaction(LLMInteraction(
        timestamp="2026-11-29T00:00:00",
        session_id=SESSION_ID,
        agent="test",
        model="synthetic-model",
        interaction_type="chat",
        messages=messages,
    ))

    session_path = session_root / SESSION_ID / "llm.jsonl"
    record = json.loads(session_path.read_text(encoding="utf-8").splitlines()[-1])
    daily = json.loads(
        next(llm_dir.glob("*.jsonl")).read_text(encoding="utf-8").splitlines()[-1]
    )
    return record, daily


def test_session_log_bounds_lists_once_and_keeps_exact_counts(tmp_path, monkeypatch):
    fake_marker = {_OMITTED_KEY: 99}
    deep = {"leaf": "deep"}
    for _ in range(10):
        deep = {"next": deep}
    payload = {
        "exact": [{"index": index} for index in range(50)],
        "over": [{"index": index} for index in range(60)],
        "nested": {"inner": [{"index": index} for index in range(60)]},
        "fake_short": [{"index": 0}, fake_marker],
        "fake_boundary": [{"index": index} for index in range(50)] + [fake_marker],
        "deep": deep,
        "signature": "signature-secret",
        "reasoning": "private chain",
    }
    content_block = {
        "type": "tool_use",
        "id": "tool_1",
        "name": "f",
        "input": {"items": [{"index": index} for index in range(60)]},
    }
    original = copy.deepcopy(payload)
    original_block = copy.deepcopy(content_block)

    record, daily = _log_interaction(tmp_path, monkeypatch, [
        {"role": "user", "content": "query", "payload": payload},
        {"role": "assistant", "content": [content_block]},
    ])

    logged_payload = record["messages"][0]["payload"]
    assert logged_payload["exact"] == original["exact"]
    assert logged_payload["over"][:50] == original["over"][:50]
    assert logged_payload["over"][50:] == [{_OMITTED_KEY: 10}]
    assert logged_payload["nested"]["inner"][:50] == original["nested"]["inner"][:50]
    assert logged_payload["nested"]["inner"][50:] == [{_OMITTED_KEY: 10}]
    # A user's own omission-shaped dict stays data, including at the boundary.
    assert logged_payload["fake_short"] == original["fake_short"]
    assert logged_payload["fake_boundary"][:50] == original["fake_boundary"][:50]
    assert logged_payload["fake_boundary"][50:] == [{_OMITTED_KEY: 1}]

    logged_items = record["messages"][1]["content"][0]["input"]["items"]
    assert logged_items[:50] == original_block["input"]["items"][:50]
    assert logged_items[50:] == [{_OMITTED_KEY: 10}]

    rendered = json.dumps(record)
    assert "[nested value omitted]" in rendered
    assert "signature-secret" not in rendered
    assert "private chain" not in rendered
    assert payload == original
    assert content_block == original_block
    assert "messages" not in daily
    assert daily["message_count"] == 2


@pytest.mark.parametrize(("count", "omitted"), [(50, None), (51, 1), (60, 10)])
def test_list_bound_is_exact_and_a_second_pass_keeps_it(count, omitted):
    items = [{"index": index} for index in range(count)]
    original = copy.deepcopy(items)
    once = _sanitize_opaque({"items": items, "signature": "secret"})

    if omitted is None:
        assert once["items"] == items
    else:
        assert once["items"][:50] == items[:50]
        assert once["items"][50:] == [{_OMITTED_KEY: omitted}]
    assert _sanitize_opaque(once) == once
    assert items == original

def test_bounded_list_rechecks_depth_in_the_enclosing_record():
    bounded = _sanitize_opaque([{"deep": "plain"}] * 60)
    assert _sanitize_opaque(bounded, depth=8) == ["[nested value omitted]"] * 50 + [{_OMITTED_KEY: 10}]
