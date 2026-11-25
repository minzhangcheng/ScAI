"""Tests for bioinformatics agent species validation and organism override."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from backend.models.schemas import AnalysisState, TaskStatus
from backend.workflow.callbacks import CallbacksMixin


def _build_callbacks_mixin(state):
    inst = CallbacksMixin.__new__(CallbacksMixin)
    inst.session_id = "s1"
    inst._current_analysis_state = state
    inst._species_event = asyncio.Event()
    inst._species_user_response = None
    inst._species_user_action = "submit"
    inst._species_prompt_id = None
    inst._send_state_sync = AsyncMock()
    inst._send_message = AsyncMock()
    inst._set_status = MagicMock(side_effect=lambda s, st: setattr(s, "status", st))
    inst.pi_agent = SimpleNamespace(decide_species_action=AsyncMock(return_value={"action": "keep"}))
    return inst


@pytest.mark.asyncio
@pytest.mark.parametrize("round_wait", [0, 30, -1])
async def test_gene_validation_cleanup_on_cancel(monkeypatch, round_wait):
    state = AnalysisState(user_id="u", species="Homo sapiens")
    state.status = TaskStatus.RUNNING
    state.round_wait_seconds = round_wait
    inst = _build_callbacks_mixin(state)
    monkeypatch.setattr(
        "backend.workflow.planning_parts.pi.persist_species_prompt",
        AsyncMock(return_value=None),
    )

    async def _raise(event, wait_seconds, *a, **k):
        assert wait_seconds == -1
        raise asyncio.CancelledError()
    monkeypatch.setattr("backend.workflow.callbacks.wait_with_skip_time", _raise)

    with pytest.raises(asyncio.CancelledError):
        await inst._species_validation_callback(["TP53"], "Homo sapiens",
                                                {"reasoning": "n/a", "likely_species": ""})
    assert state.species_input_info["source"] == "gene_validation"
    assert state.wait_input_reason and state.status == TaskStatus.WAITING_SPECIES_INPUT


@pytest.mark.asyncio
async def test_gene_validation_skip_keeps_species_without_model(monkeypatch):
    state = AnalysisState(user_id="u", species="Homo sapiens", current_round=1)
    state.status = TaskStatus.RUNNING
    inst = _build_callbacks_mixin(state)

    async def _skip(event, wait_seconds, *a, **k):
        inst._species_user_action = "skip"
        return True
    monkeypatch.setattr("backend.workflow.callbacks.wait_with_skip_time", _skip)
    monkeypatch.setattr(
        "backend.workflow.planning_parts.pi.persist_species_prompt",
        AsyncMock(return_value=None),
    )

    result = await inst._species_validation_callback(
        ["TP53"], "Homo sapiens",
        {"reasoning": "mouse markers", "likely_species": "Mus musculus"},
        prompt_id="gv-1", tool_call_id="call-1",
    )
    assert result == {"action": "keep", "user_input": ""}
    assert state.species == "Homo sapiens"
    inst.pi_agent.decide_species_action.assert_not_awaited()


@pytest.mark.asyncio
async def test_gene_validation_represents_same_frozen_prompt(monkeypatch):
    state = AnalysisState(user_id="u", species="Homo sapiens", current_round=1)
    state.status = TaskStatus.RUNNING
    state.species_input_info = {
        "prompt_id": "gv-1",
        "source": "gene_validation",
        "species": "Homo sapiens",
        "sample_genes": ["TP53"],
        "pi_assessment": "original",
        "assessment_digest": "digest-1",
        "tool_call_id": "call-1",
        "context": "original question",
        "suggestions": ["Keep current species and continue"],
        "round": 1,
        "attempt": 1,
    }
    inst = _build_callbacks_mixin(state)
    seen = {}

    async def _hold(event, wait_seconds, *a, **k):
        seen.update(state.species_input_info or {})
        return False
    monkeypatch.setattr("backend.workflow.callbacks.wait_with_skip_time", _hold)
    monkeypatch.setattr(
        "backend.workflow.planning_parts.pi.persist_species_prompt",
        AsyncMock(return_value=None),
    )

    result = await inst._species_validation_callback(
        ["TP53"], "Homo sapiens",
        {"reasoning": "different", "likely_species": "Mus musculus"},
        prompt_id="gv-1", tool_call_id="call-1",
        assessment_digest="digest-1",
    )
    assert result == {"action": "keep", "user_input": ""}
    assert seen["prompt_id"] == "gv-1"
    assert seen["source"] == "gene_validation"
    assert seen["context"] == "original question"


@pytest.mark.asyncio
async def test_validate_species_checkpoints_before_callback():
    from types import SimpleNamespace
    from backend.agents.bioinformatics.executor_collaboration import (
        handle_validate_species,
    )

    state = AnalysisState(user_id="u", species="Homo sapiens", current_round=1)
    state.status = TaskStatus.RUNNING
    callback = AsyncMock(return_value={"action": "keep"})
    agent = SimpleNamespace(
        _current_analysis_state=state,
        _assess_gene_species_match=AsyncMock(return_value={
            "match": False,
            "reasoning": "mismatch",
            "likely_species": "Mus musculus",
        }),
        species_validation_callback=callback,
        analysis_context={},
    )
    tool_call = SimpleNamespace(id="call-1", arguments={"gene_names": ["TP53"]})
    context = SimpleNamespace(
        agent=agent,
        state=state,
        step_count=3,
        messages=[],
        analysis_log=[],
        response_tool_calls=[{
            "id": "call-1", "name": "validate_species",
            "arguments": {"gene_names": ["TP53"]}, "index": 0,
        }],
        tool_index=0,
        save_checkpoint=AsyncMock(),
        turn_lock_owner=None,
    )

    await handle_validate_species(context, tool_call)

    saved = context.save_checkpoint.await_args
    record = saved.kwargs["pending_species_validation"]
    assert record["tool_call_id"] == "call-1"
    assert record["prompt_id"].startswith("gv_")
    assert record["assessment_digest"]
    assert callback.await_args.kwargs["prompt_id"] == record["prompt_id"]


    # Use the real cursor decoder on the bytes a stopped process would leave.
    import json
    from backend.agents.bioinformatics.executor_restore import _pending_reply_from_checkpoint
    from backend.agents.bioinformatics.executor_checkpoint import SPECIES_VALIDATION_RESUME_NOTE
    cursor = json.loads(json.dumps(saved.kwargs))
    saved_reply = [{"role": "assistant", "tool_calls": context.response_tool_calls},
                   {"role": "tool", "tool_call_id": "call-1", "content": SPECIES_VALIDATION_RESUME_NOTE}]
    restored = _pending_reply_from_checkpoint(cursor, saved_reply)
    assert restored["species_validation"]["prompt_id"] == record["prompt_id"]
    assert restored["calls"][0]["id"] == tool_call.id
    agent._restored_species_validation = restored["species_validation"]
    await handle_validate_species(context, tool_call)
    agent._assess_gene_species_match.assert_awaited_once()
    assert callback.await_args.kwargs["prompt_id"] == record["prompt_id"]


@pytest.mark.asyncio
async def test_resumed_tool_reuses_the_committed_species_change(tmp_path):
    from backend.agents.bioinformatics.executor_collaboration import handle_validate_species, _species_assessment_digest

    original = "Homo sapiens"
    assessment = {"match": False, "likely_species": "Mus musculus", "reasoning": "previous assessment"}
    digest = _species_assessment_digest(assessment)
    state = AnalysisState(user_id="u", species=original, current_round=1, status=TaskStatus.RUNNING,
                          species_input_info={"source": "gene_validation", "round": 1,
                                              "tool_call_id": "call", "prompt_id": "gv-p",
                                              "answered": True, "answer_input": "use mouse",
                                              "answer_action": "submit"})
    owner = _build_callbacks_mixin(state)
    owner.pi_agent.decide_species_action = AsyncMock(return_value={"action": "change_species", "new_species": "Mus musculus"})
    disk = tmp_path / "session.json"

    async def persist(current, change_type, **kwargs):
        assert kwargs["raise_on_save_error"]
        disk.write_text(current.model_dump_json())
    owner._send_state_sync = persist
    await owner._species_validation_callback(["X"], original, assessment, prompt_id="gv-p",
                                             tool_call_id="call", assessment_digest=digest)
    current = AnalysisState.model_validate_json(disk.read_bytes())
    saved_call = {"tool_call_id": "call", "prompt_id": "gv-p", "round_number": 1, "species": original,
                  "assessment": assessment, "assessment_digest": digest}
    agent = SimpleNamespace(_current_analysis_state=current, _restored_species_validation=saved_call,
                            _assess_gene_species_match=AsyncMock(), species_validation_callback=AsyncMock())
    context = SimpleNamespace(agent=agent, messages=[])
    await handle_validate_species(context, SimpleNamespace(id="call", arguments={"gene_names": ["X"]}))
    agent._assess_gene_species_match.assert_not_awaited()
    agent.species_validation_callback.assert_not_awaited()
    assert current.species_genes_validated and current.species == "Mus musculus"
    assert len(context.messages) == 1 and context.messages[0]["tool_call_id"] == "call"
    assert "Mus musculus" in context.messages[0]["content"]
