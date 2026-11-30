"""Bounded Supervisor handoff lifecycle and citation validation."""
import json
from types import SimpleNamespace

import pytest

from backend.models.schemas import AnalysisState, AnalysisStep, CodeExecution
from backend.services.working_memory.handoff import (
    maybe_record_handoff,
    validate_handoff_payload,
)


def _context(attempt="handoff_1", callback=None):
    state = AnalysisState(id="handoff", user_id="u")
    receipt = CodeExecution(id="exec-1", code="x = 1")
    state.code_history.append(receipt)
    step = AnalysisStep(step_number=1, step_type="execute_code", execution_id="exec-1")
    return SimpleNamespace(
        analysis_state=state,
        agent=SimpleNamespace(code_history=[receipt]),
        analysis_log=[step],
        attempt_execution_ids=["exec-1"],
        accepted_finding_records=[],
        executor_run_kind="ordinary",
        executor_run_scope_id="scope",
        executor_settlement_scope_id="settle",
        planning_stage="full",
        supervisor_handoff_callback=callback,
        handoff_attempt_id=attempt,
        handoff_attempted=False,
    )


def _valid():
    return json.dumps({"items": [{
        "kind": "done", "text": "QC ran", "execution_ids": ["exec-1"],
    }]})


@pytest.mark.asyncio
async def test_one_attempt_per_context_and_failure_does_not_retry():
    calls = []

    async def callback(request):
        calls.append(request)
        raise RuntimeError("supervisor unavailable")

    context = _context(callback=callback)
    assert await maybe_record_handoff(context) is None
    assert await maybe_record_handoff(context) is None
    assert len(calls) == 1
    assert context.analysis_state.analysis_journal.handoffs == []


@pytest.mark.asyncio
async def test_failed_attempt_is_durable_across_rebuilt_contexts():
    calls = []

    async def failing(request):
        calls.append(request)
        raise RuntimeError("supervisor unavailable")

    first = _context(attempt="handoff_retry", callback=failing)
    assert await maybe_record_handoff(first) is None
    assert calls

    async def succeeding(request):
        calls.append(request)
        return _valid()

    rebuilt = _context(attempt="handoff_retry", callback=succeeding)
    rebuilt.analysis_state = first.analysis_state
    assert await maybe_record_handoff(rebuilt) is None
    assert len(calls) == 1
    assert rebuilt.analysis_state.analysis_journal.handoffs == []


@pytest.mark.asyncio
async def test_each_invocation_gets_its_own_handoff():
    async def callback(request):
        return _valid()

    first = _context(attempt="handoff_1", callback=callback)
    second = _context(attempt="handoff_2", callback=callback)
    second.analysis_state = first.analysis_state
    a = await maybe_record_handoff(first)
    b = await maybe_record_handoff(second)
    assert a is not None and b is not None
    assert a.run_key != b.run_key
    assert len(first.analysis_state.analysis_journal.handoffs) == 2


@pytest.mark.asyncio
async def test_invalid_any_citation_drops_entire_item_and_no_callback_no_record():
    async def callback(request):
        return json.dumps({"items": [{
            "kind": "done", "text": "QC ran",
            "execution_ids": ["exec-1", "missing"],
        }]})

    context = _context(callback=callback)
    assert await maybe_record_handoff(context) is None
    assert context.analysis_state.analysis_journal.handoffs == []

    no_callback = _context(callback=None)
    assert await maybe_record_handoff(no_callback) is None


def test_payload_bounds_and_rejects_bad_shapes():
    state = AnalysisState(user_id="u")
    state.code_history.append(CodeExecution(id="exec-1", code="x"))
    assert validate_handoff_payload("not json", state=state, current_receipts=[]) == []
    items = validate_handoff_payload(
        json.dumps({"items": [{
            "kind": "done", "text": "x" * 5000,
            "execution_ids": ["exec-1"],
        }]}),
        state=state, current_receipts=[],
    )
    assert len(items) == 1
    assert len(items[0].text) < 5000


def test_invalid_id_beyond_storage_cap_still_drops_item():
    state = AnalysisState(user_id="u")
    state.code_history.append(CodeExecution(id="exec-1", code="x"))
    ids = [f"exec-{i}" for i in range(1, 13)] + ["missing-13"]
    items = validate_handoff_payload(
        json.dumps({"items": [{
            "kind": "done", "text": "long citation", "execution_ids": ids,
        }]}), state=state, current_receipts=[],
    )
    assert items == []


@pytest.mark.asyncio
async def test_finalize_run_records_handoff_once_and_keeps_run_alive():
    from backend.agents import bioinformatics_agent as facade
    from backend.agents.bioinformatics import executor_auxiliary
    from backend.models.schemas import AnalysisState
    from backend.tests.test_figure_followup_accounting import _executor_context

    executor_auxiliary.bind_facade(facade)
    state = AnalysisState(user_id="finalize-owner", current_round=1)
    state.code_history.append(CodeExecution(id="exec-final", code="x"))
    context = _executor_context(
        state, run_kind="ordinary", run_scope_id="scope-final",
        settlement_scope_id="settle-final",
    )
    context.agent = SimpleNamespace(code_history=list(state.code_history))
    context.handoff_attempt_id = "handoff-final"
    context.handoff_attempted = False
    calls = []

    async def callback(request):
        calls.append(request)
        return json.dumps({"items": [{
            "kind": "done", "text": "done", "execution_ids": ["exec-final"],
        }]})

    context.supervisor_handoff_callback = callback
    result = await executor_auxiliary.finalize_run(context)
    assert result["status"]
    assert len(calls) == 1
    assert state.analysis_journal.handoffs[0].items[0].execution_ids == ["exec-final"]


@pytest.mark.asyncio
async def test_chat_caller_merges_receipts_before_persisting_handoff(monkeypatch):
    import uuid
    from unittest.mock import AsyncMock
    from backend.agents import bioinformatics_agent as facade
    from backend.agents.bioinformatics import executor_auxiliary
    from backend.routes.chat_parts.reviews import ChatReviewCallbacks, run_reviewed_analysis
    from backend.services import session_store
    from backend.tests.test_figure_followup_accounting import _executor_context

    executor_auxiliary.bind_facade(facade)
    state = AnalysisState(id=str(uuid.uuid4()), user_id="memory-owner", current_round=1)
    snapshots = []
    save = session_store.async_save_session

    async def observed_save(session_id, current, **kwargs):
        snapshots.append(current.model_dump(mode="json"))
        return await save(session_id, current, **kwargs)

    monkeypatch.setattr(session_store, "async_save_session", observed_save)
    receipt = CodeExecution(id="current-execution", code="pass", executor_run_kind="chat")

    async def execute(current, instruction, **options):
        scope = options["run_scope_id"]
        context = _executor_context(current, run_kind="chat", run_scope_id=scope,
                                    settlement_scope_id=scope)
        context.agent.code_history = [receipt]
        context.attempt_execution_ids = [receipt.id]
        context.handoff_attempt_id = "current-handoff"
        context.handoff_attempted = False
        async def callback(request):
            assert [item["id"] for item in request["receipts"]] == [receipt.id]
            return {"items": [{"kind": "done", "text": "completed", "execution_ids": [receipt.id]}]}
        context.supervisor_handoff_callback = callback
        assert not current.code_history
        return await executor_auxiliary.finalize_run(context)

    provider = SimpleNamespace(get_model=lambda _: "model")
    pi = SimpleNamespace(review_chat_execution=AsyncMock(return_value={"decision": "accept"}))
    callbacks = ChatReviewCallbacks(state, provider, pi, AsyncMock(), AsyncMock(), None)
    async def persist(): await observed_save(state.id, state, force=True)
    await run_reviewed_analysis(
        state=state, instruction="run", bio_agent=SimpleNamespace(run_autonomous_analysis=execute),
        reviews=callbacks, persist=persist, collect_figures=lambda _: [],
        execution_context=lambda _: "observed result",
    )
    assert any(snapshot["analysis_journal"]["handoffs"] for snapshot in snapshots)
    for snapshot in snapshots:
        ids = {item["id"] for item in snapshot["code_history"]}
        for handoff in snapshot["analysis_journal"]["handoffs"]:
            assert all(set(item["execution_ids"]) <= ids for item in handoff["items"])
    from backend.config import get_session_metadata_path
    restored = AnalysisState.model_validate_json(get_session_metadata_path(state.id).read_text())
    assert restored.analysis_journal.handoffs[0].items[0].execution_ids == [receipt.id]
    assert restored.code_history[0].id == receipt.id


@pytest.mark.asyncio
async def test_error_tail_is_recalled_and_presented_to_handoff():
    from backend.services.working_memory.recall import recall_text
    seen = []

    async def callback(request):
        seen.append(request)
        return {"items": []}

    context = _context(callback=callback)
    receipt = context.analysis_state.code_history[0]
    receipt.error = "old-stack-" + "x" * 1200 + "final failure"
    receipt.output = "stdout"
    await maybe_record_handoff(context)
    displayed = seen[0]["receipts"][0]
    assert displayed["output_tail"] == "stdout"
    assert displayed["error_tail"] == receipt.error[-600:]
    remembered = recall_text(context.analysis_state, kind="receipt", query="final failure")
    assert "final failure" in remembered and "old-stack-" not in remembered
