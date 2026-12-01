"""0.68.4 evidence-count consistency, report unknowns, and dispatch refusal."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisPhase,
    AnalysisState,
    CodeExecution,
    RoundResult,
    TaskStatus,
)
from backend.routes.serialization import serialize_round_results
from backend.services.finding_evidence import bind_result_finding_evidence
from backend.services.report.lineage import build_lineage_report_state
from backend.services.report.variants_parts.detailed import (
    _technical_evidence_observations_html,
)
from backend.workflow.agent_nodes import bioinformatics_node as node
from backend.workflow.agent_nodes import text_plan_batch as batch
from backend.workflow.synthesis_parts.phases import synthesize_agent_results


@pytest.fixture(autouse=True)
def _bind_synthesis_facade():
    from backend.workflow import synthesis
    from backend.workflow.synthesis_parts import phases

    phases.bind_facade(synthesis)


def _plan(*, stage="full", plan_id="plan-1") -> AnalysisPlan:
    return AnalysisPlan(
        id=plan_id,
        phase="exploration",
        stage=stage,
        body="# Plan\n\nQC and quantify.",
        steps=[],
        status="approved",
        approved_by="user",
    )


def _state(*, current_round=2, receipts=None) -> AnalysisState:
    state = AnalysisState(
        user_id="evidence-counts",
        current_round=current_round,
        plan_format="text",
    )
    state.status = TaskStatus.RUNNING
    state.current_plan = _plan()
    state.code_history = list(receipts or [])
    return state


def _receipt(
    execution_id: str,
    *,
    output="ok",
    status="succeeded",
    round_number=2,
    plan_id="plan-1",
) -> CodeExecution:
    return CodeExecution(
        id=execution_id,
        code="print('x')",
        output=output,
        execution_status=status,
        evidence_schema_version=2,
        round_number=round_number,
        lineage_id="main",
        plan_id=plan_id,
    )


def _record(
    record_id: str,
    execution_ids,
    *,
    round_number=2,
    **extra,
) -> dict:
    record = {
        "id": record_id,
        "text": f"Finding {record_id}",
        "round_number": round_number,
        "lineage_id": "main",
        "plan_id": "plan-1",
        "evidence_execution_ids": list(execution_ids),
    }
    record.update(extra)
    return record


def _live_result(state, records) -> dict:
    result = {
        "status": "completed",
        "findings": [record["text"] for record in records],
        "finding_records": [dict(record) for record in records],
        "figures": [],
    }
    bind_result_finding_evidence(state, result)
    return result


def _round_result(result: dict) -> RoundResult:
    return RoundResult(
        round_number=2,
        lineage_id="main",
        bioinformatics_findings=list(result.get("findings") or []),
        bioinformatics_finding_records=list(
            result.get("finding_records") or []
        ),
        evidence_execution_ids=list(result.get("evidence_execution_ids") or []),
        bioinformatics_evidence_linked_count=result.get(
            "evidence_linked_count"
        ),
        bioinformatics_evidence_total_count=result.get("evidence_total_count"),
        bioinformatics_evidence_verified=result.get("evidence_verified"),
    )


def _report(rr: RoundResult, *, code_history=None, generation=0) -> RoundResult:
    state = AnalysisState(
        user_id="report",
        current_round=2,
        round_results=[rr],
        code_history=list(code_history or []),
        sandbox_state=(
            {"analysis_generation": generation} if generation else {}
        ),
    )
    return build_lineage_report_state(state, "main").round_results[0]


async def _pi_payload(state: AnalysisState, result: dict) -> dict:
    captured = {}

    async def synthesize(*_args, **kwargs):
        captured.update(kwargs)
        return RoundResult(round_number=state.current_round)

    owner = SimpleNamespace(
        session_id="pi-payload",
        _settings_provider=None,
        _send_message=AsyncMock(),
        pi_agent=SimpleNamespace(synthesize_round=synthesize),
    )

    async def require_core(*_args, **_kwargs):
        return None

    owner._require_core_agent = require_core
    state.analysis_phase = AnalysisPhase.EXPLORATION
    await synthesize_agent_results(
        owner,
        {"analysis_state": state, "bioinformatics_result": result},
    )
    return json.loads(captured["bioinformatics_result"])


def _assert_counts(
    live: dict,
    pi: dict,
    rr: RoundResult,
    report: RoundResult,
    *,
    linked: int,
    total: int,
    verified,
    execution_ids: list[str],
):
    for payload in (live, pi):
        assert payload["evidence_linked_count"] == linked
        assert payload["evidence_total_count"] == total
        assert payload["evidence_verified"] is verified
    assert live["evidence_execution_ids"] == execution_ids
    assert pi["evidence_execution_ids"] == execution_ids
    assert rr.bioinformatics_evidence_linked_count == linked
    assert rr.bioinformatics_evidence_total_count == total
    assert rr.bioinformatics_evidence_verified is verified
    assert rr.evidence_execution_ids == execution_ids
    assert report.bioinformatics_evidence_linked_count == linked
    assert report.bioinformatics_evidence_total_count == total
    assert report.bioinformatics_evidence_verified is verified
    assert report.evidence_execution_ids == execution_ids
    serialized = serialize_round_results([rr])[0]
    assert serialized["bioinformatics_evidence_linked_count"] == linked
    assert serialized["bioinformatics_evidence_total_count"] == total
    assert serialized["bioinformatics_evidence_verified"] is verified
    assert serialized["evidence_execution_ids"] == execution_ids


@pytest.mark.asyncio
async def test_all_findings_cite_one_good_and_one_failed_receipt():
    state = _state(receipts=[
        _receipt("e1"),
        _receipt("e2", output="validation failed"),
    ])
    records = [
        _record(f"f{index}", ["e1", "e2"]) for index in range(3)
    ]
    live = _live_result(state, records)
    pi = await _pi_payload(state, live)
    rr = _round_result(live)
    report = _report(rr, code_history=state.code_history)

    _assert_counts(
        live, pi, rr, report,
        linked=0, total=3, verified=False, execution_ids=[],
    )


@pytest.mark.asyncio
async def test_one_linked_and_one_unlinked_finding_stay_one_of_two():
    state = _state(receipts=[
        _receipt("e1"),
        _receipt("e2", output="execution failed"),
    ])
    records = [
        _record("f1", ["e1"]),
        _record("f2", ["e1", "e2"]),
    ]
    live = _live_result(state, records)
    pi = await _pi_payload(state, live)
    rr = _round_result(live)
    report = _report(rr, code_history=state.code_history)

    _assert_counts(
        live, pi, rr, report,
        linked=1, total=2, verified=False, execution_ids=["e1"],
    )


@pytest.mark.asyncio
async def test_identity_mismatch_is_in_the_denominator_but_never_linked():
    state = _state(receipts=[_receipt("e1")])
    records = [_record("f1", ["e1"], identity_status="mismatch")]
    live = _live_result(state, records)
    pi = await _pi_payload(state, live)
    rr = _round_result(live)
    report = _report(rr, code_history=state.code_history)

    _assert_counts(
        live, pi, rr, report,
        linked=0, total=1, verified=False, execution_ids=[],
    )


@pytest.mark.asyncio
async def test_foreign_round_record_is_excluded_from_both_counts():
    state = _state(receipts=[_receipt("e1")])
    records = [_record("f1", ["e1"], round_number=1)]
    live = _live_result(state, records)
    pi = await _pi_payload(state, live)
    rr = _round_result(live)
    report = _report(rr, code_history=state.code_history)

    _assert_counts(
        live, pi, rr, report,
        linked=0, total=0, verified=None, execution_ids=[],
    )


@pytest.mark.asyncio
async def test_stdout_failure_cannot_support_a_finding():
    state = _state(receipts=[
        _receipt("e1", output="VALIDATION FAILED: no signature genes"),
    ])
    records = [_record("f1", ["e1"])]
    live = _live_result(state, records)
    pi = await _pi_payload(state, live)
    rr = _round_result(live)
    report = _report(rr, code_history=state.code_history)

    _assert_counts(
        live, pi, rr, report,
        linked=0, total=1, verified=False, execution_ids=[],
    )


@pytest.mark.asyncio
async def test_pi_error_and_skipped_payloads_carry_counts_and_serializer_matches():
    state = _state(receipts=[_receipt("e1")])
    live = _live_result(state, [_record("f1", ["e1"])])
    rr = _round_result(live)

    error_result = {**live, "status": "failed", "error": "partial batch"}
    error_payload = await _pi_payload(state, error_result)
    skipped_result = {**live, "status": "skipped", "error": None}
    skipped_payload = await _pi_payload(state, skipped_result)

    for payload in (error_payload, skipped_payload):
        assert payload["evidence_linked_count"] == 1
        assert payload["evidence_total_count"] == 1
        assert payload["evidence_verified"] is True

    serialized = serialize_round_results([rr])[0]
    assert serialized["bioinformatics_evidence_linked_count"] == 1
    assert serialized["bioinformatics_evidence_total_count"] == 1
    assert serialized["bioinformatics_evidence_verified"] is True


# --------------------------------------------------------------------- N2


def _report_state(rr: RoundResult, *, generation=0, receipts=None):
    state = AnalysisState(
        user_id="report-unknown",
        current_round=2,
        round_results=[rr],
        code_history=list(receipts or []),
        sandbox_state=(
            {"analysis_generation": generation} if generation else {}
        ),
    )
    return state


def test_explicit_empty_records_render_zero_of_zero():
    live = _live_result(_state(), [])
    assert live["evidence_linked_count"] == 0
    assert live["evidence_total_count"] == 0
    assert live["evidence_verified"] is None
    assert live["evidence_execution_ids"] == []
    rr = _round_result(live)
    report = build_lineage_report_state(_report_state(rr), "main").round_results[0]

    assert report.bioinformatics_evidence_linked_count == 0
    assert report.bioinformatics_evidence_total_count == 0
    assert report.bioinformatics_evidence_verified is None
    rendered = _technical_evidence_observations_html(None, report)
    assert "0/0 (no findings to check)" in rendered
    assert "unknown — no structured findings to check" in rendered


def test_missing_finding_records_key_stays_unknown():
    rr = RoundResult(round_number=2)
    report = build_lineage_report_state(_report_state(rr), "main").round_results[0]

    assert report.bioinformatics_evidence_linked_count is None
    assert report.bioinformatics_evidence_total_count is None
    assert report.bioinformatics_evidence_verified is None
    rendered = _technical_evidence_observations_html(None, report)
    assert "unknown (not recorded for this historical round)" in rendered


def test_old_records_without_evidence_status_stay_unknown():
    rr = RoundResult(
        round_number=2,
        bioinformatics_finding_records=[{
            "id": "f1",
            "text": "Old finding",
            "round_number": 2,
            "lineage_id": "main",
            "plan_id": "plan-1",
            "evidence_execution_ids": ["e1"],
        }],
    )
    report = build_lineage_report_state(_report_state(rr), "main").round_results[0]

    assert report.bioinformatics_evidence_linked_count is None
    assert report.bioinformatics_evidence_total_count is None
    assert report.bioinformatics_evidence_verified is None
    assert report.evidence_execution_ids == []
    assert "unknown (not recorded for this historical round)" in (
        _technical_evidence_observations_html(None, report)
    )


@pytest.mark.parametrize("generation", [0, 1])
def test_zero_six_seven_records_are_recomputed_with_or_without_generation(generation):
    receipt = _receipt("e1")
    rr = RoundResult(
        round_number=2,
        bioinformatics_finding_records=[{
            "id": "f1",
            "text": "Legacy but measured",
            "round_number": 2,
            "lineage_id": "main",
            "plan_id": "plan-1",
            "evidence_status": "verified",
            "evidence_execution_ids": ["e1"],
        }],
    )
    report = build_lineage_report_state(
        _report_state(rr, generation=generation, receipts=[receipt]),
        "main",
    ).round_results[0]

    assert report.bioinformatics_evidence_linked_count == 1
    assert report.bioinformatics_evidence_total_count == 1
    assert report.bioinformatics_evidence_verified is True
    assert report.evidence_execution_ids == ["e1"]
    rendered = _technical_evidence_observations_html(None, report)
    assert "1/1" in rendered
    assert "all structured findings have current successful execution receipts" in rendered


def test_evidence_status_on_a_foreign_round_does_not_make_it_recorded():
    rr = RoundResult(
        round_number=2,
        bioinformatics_finding_records=[{
            "id": "f1",
            "text": "Another round",
            "round_number": 1,
            "lineage_id": "main",
            "plan_id": "plan-1",
            "evidence_status": "verified",
            "evidence_execution_ids": ["e1"],
        }],
    )
    report = build_lineage_report_state(_report_state(rr), "main").round_results[0]

    assert report.bioinformatics_evidence_linked_count is None
    assert report.bioinformatics_evidence_total_count is None
    assert report.bioinformatics_evidence_verified is None


def test_repeated_projection_keeps_the_legacy_unknown_verdict():
    rr = RoundResult(
        round_number=2,
        bioinformatics_finding_records=[{
            "id": "f1",
            "text": "Unknown linkage",
            "round_number": 2,
            "lineage_id": "main",
            "plan_id": "plan-1",
            "evidence_execution_ids": ["e1"],
        }],
    )
    state = _report_state(rr)

    first = build_lineage_report_state(state, "main").round_results[0]
    second = build_lineage_report_state(state, "main").round_results[0]

    for report in (first, second):
        assert report.bioinformatics_evidence_linked_count is None
        assert report.bioinformatics_evidence_total_count is None
        assert report.bioinformatics_evidence_verified is None
        assert report.evidence_execution_ids == []
    assert state.round_results[0].bioinformatics_evidence_linked_count is None


# --------------------------------------------------------------------- N2 collection


async def _collect(monkeypatch, result, prior):
    import backend.services.execution_cycles as cycles
    from backend.workflow import agents

    node.bind_facade(agents)
    monkeypatch.setattr(node, "cache_store", lambda *_a, **_k: None)
    monkeypatch.setattr(
        node, "persist_review_state", AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        node, "should_render_innovation_baselines", lambda _round: False,
    )
    monkeypatch.setattr(cycles, "update_dispatch", lambda *_a, **_k: None)
    monkeypatch.setattr(
        node, "_run_text_plan_batch_review", AsyncMock(return_value={}),
    )

    state = _state(current_round=2)
    owner = SimpleNamespace(
        session_id="collection",
        supervisor_agent=None,
        _send_message=AsyncMock(),
        _collect_agent_suggestions=lambda _result: [],
        bioinformatics_agent=SimpleNamespace(model="test-model"),
    )
    ctx = {
        "state": {"bioinformatics_result": prior},
        "analysis_state": state,
        "planning_stage": "full",
        "dispatch_id": "d1",
    }
    await node._collect_text_bioinformatics_results(owner, ctx, result)
    return state, result, ctx


@pytest.mark.asyncio
async def test_collection_does_not_turn_a_missing_records_key_into_empty(monkeypatch):
    state, result, ctx = await _collect(
        monkeypatch,
        {"status": "completed", "findings": [], "figures": []},
        {"findings": [], "figures": []},
    )

    assert "finding_records" not in result
    assert "finding_records" not in ctx["final_result"]
    assert "evidence_linked_count" not in result
    assert "evidence_total_count" not in result
    assert "evidence_verified" not in result


@pytest.mark.asyncio
async def test_collection_preserves_an_explicit_empty_records_list(monkeypatch):
    state, result, ctx = await _collect(
        monkeypatch,
        {
            "status": "completed",
            "findings": [],
            "finding_records": [],
            "figures": [],
        },
        {"findings": [], "figures": []},
    )

    assert result["finding_records"] == []
    assert ctx["final_result"]["finding_records"] == []
    assert result["evidence_linked_count"] == 0
    assert result["evidence_total_count"] == 0
    assert result["evidence_verified"] is None


# --------------------------------------------------------------------- N3


def _node_owner(*, run=None, review=None):
    return SimpleNamespace(
        session_id="dispatch-refusal",
        _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(),
        bioinformatics_agent=SimpleNamespace(
            run_autonomous_analysis=run or AsyncMock(),
        ),
        pi_agent=SimpleNamespace(
            review_execution_batch=review or AsyncMock(),
        ),
    )


def _node_ctx(state, *, dispatch_id=""):
    return {
        "state": {},
        "analysis_state": state,
        "planning_stage": "full",
        "instruction": "run",
        "max_steps": 5,
        "dispatch_id": dispatch_id,
    }


async def _run_node_to_finalize(monkeypatch, state, ctx):
    async def start(_owner, graph_state):
        return {"_continue": graph_state["analysis_state"]}

    async def prepare(_owner, _graph_state, _analysis_state):
        return ctx

    collect = AsyncMock()
    finalize = AsyncMock(return_value={"finalized": True})
    monkeypatch.setattr(node, "start_bioinformatics_analysis", start)
    monkeypatch.setattr(node, "prepare_bioinformatics_instruction", prepare)
    monkeypatch.setattr(node, "collect_bioinformatics_results", collect)
    monkeypatch.setattr(node, "finalize_bioinformatics_analysis", finalize)
    owner = _node_owner(run=ctx.pop("_run"), review=ctx.pop("_review"))
    result = await node.run_bioinformatics_analysis(
        owner, {"analysis_state": state},
    )
    return owner, collect, finalize, result


@pytest.mark.asyncio
async def test_empty_dispatch_id_refuses_without_executor_ledger_or_review(
    monkeypatch,
):
    import backend.services.execution_cycles as cycles
    from backend.workflow import agents

    node.bind_facade(agents)
    monkeypatch.setattr(node, "cache_hit", lambda *_a, **_k: None)
    cache_store = AsyncMock()
    monkeypatch.setattr(node, "cache_store", cache_store)
    update_dispatch = MagicMock()
    monkeypatch.setattr(cycles, "update_dispatch", update_dispatch)
    state = _state(current_round=2)
    run = AsyncMock()
    review = AsyncMock()
    ctx = {
        **_node_ctx(state, dispatch_id=""),
        "_run": run,
        "_review": review,
    }

    owner, collect, finalize, _result = await _run_node_to_finalize(
        monkeypatch, state, ctx,
    )
    refusal = finalize.call_args.args[2]

    assert refusal["dispatch_blocked"] is True
    assert ctx["state"]["dispatch_refusal_reason"] == (
        "No dispatch record owns this batch; no executor work was started."
    )
    assert run.await_count == 0
    assert cache_store.await_count == 0
    assert state.execution_attempt_ledger == {}
    assert review.await_count == 0
    assert update_dispatch.call_count == 0
    assert collect.await_count == 0
    assert finalize.await_count == 1


@pytest.mark.asyncio
async def test_vanished_dispatch_refuses_without_executor_ledger_or_review(
    monkeypatch,
):
    import backend.services.execution_cycles as cycles
    from backend.workflow import agents

    node.bind_facade(agents)
    monkeypatch.setattr(node, "cache_hit", lambda *_a, **_k: None)
    cache_store = AsyncMock()
    monkeypatch.setattr(node, "cache_store", cache_store)
    update_dispatch = MagicMock()
    monkeypatch.setattr(cycles, "update_dispatch", update_dispatch)
    state = _state(current_round=2)
    run = AsyncMock()
    review = AsyncMock()
    ctx = {
        **_node_ctx(state, dispatch_id="missing-dispatch"),
        "_run": run,
        "_review": review,
    }

    owner, collect, finalize, _result = await _run_node_to_finalize(
        monkeypatch, state, ctx,
    )
    refusal = finalize.call_args.args[2]

    assert refusal["dispatch_blocked"] is True
    assert ctx["state"]["dispatch_refusal_reason"] == (
        "The dispatch record disappeared before execution."
    )
    assert run.await_count == 0
    assert cache_store.await_count == 0
    assert state.execution_attempt_ledger == {}
    assert review.await_count == 0
    assert update_dispatch.call_count == 0
    assert collect.await_count == 0
    assert finalize.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("tail_lock", [False, True])
async def test_dispatch_blocked_run_skips_collection_and_reaches_finalize(
    monkeypatch, tail_lock,
):
    from backend.workflow import agents

    node.bind_facade(agents)
    state = _state(current_round=2)
    ctx = {
        **_node_ctx(state, dispatch_id="d1"),
        "dispatch_blocked": True,
        "state": {"analysis_state": state},
    }

    async def start(_owner, graph_state):
        return {"_continue": graph_state["analysis_state"]}

    async def prepare(_owner, _graph_state, analysis_state):
        return ctx

    collect = AsyncMock()
    finalize = AsyncMock(return_value={"finalized": True})
    monkeypatch.setattr(node, "start_bioinformatics_analysis", start)
    monkeypatch.setattr(node, "prepare_bioinformatics_instruction", prepare)
    monkeypatch.setattr(
        node, "execute_bioinformatics_analysis",
        AsyncMock(return_value={"status": "error", "dispatch_blocked": True}),
    )
    monkeypatch.setattr(node, "collect_bioinformatics_results", collect)
    monkeypatch.setattr(node, "finalize_bioinformatics_analysis", finalize)

    owner = _node_owner()
    owner._pause_bioinformatics_tail_lock = (
        asyncio.Lock() if tail_lock else None
    )
    result = await node.run_bioinformatics_analysis(
        owner, {"analysis_state": state},
    )

    assert result == {"finalized": True}
    assert collect.await_count == 0
    assert finalize.await_count == 1


@pytest.mark.asyncio
async def test_user_summary_stop_after_dispatch_refusal_ends_analysis(monkeypatch):
    from backend.workflow import agents

    node.bind_facade(agents)
    state = _state(current_round=2)
    state.round_loop.user_summary_requested = True
    state.current_plan.status = "approved"
    persist = AsyncMock(return_value=True)
    monkeypatch.setattr(node, "persist_review_state", persist)
    ctx = {
        **_node_ctx(state, dispatch_id=""),
        "dispatch_blocked": True,
        "state": {
            "analysis_state": state,
            "dispatch_refusal_reason": (
                "No dispatch record owns this batch; no executor work was started."
            ),
        },
    }

    result = await node._finalize_text_bioinformatics(
        _node_owner(),
        ctx,
        {"status": "error", "dispatch_blocked": True},
    )

    assert result["plan_revision_needed"] is False
    assert state.round_loop.execution_review_continuation.action == "end_analysis"
    assert persist.await_count == 1


# --------------------------------------------------------------------- N1


def _exhausted_state():
    from backend.workflow.helpers import (
        MAX_EXECUTION_REVISION_ATTEMPTS,
        execution_revision_budget_key,
    )

    state = _state(current_round=2)
    state.current_plan = _plan(stage="full")
    state.round_loop.pending_execution_review = None
    key = execution_revision_budget_key(state, "full")
    state.execution_revision_attempts = {
        key: MAX_EXECUTION_REVISION_ATTEMPTS,
    }
    return state


def _review_request():
    return {
        "control_action": "request_changes",
        "review": {
            "control_action": "request_changes",
            "issues": "redo the failed step",
            "reasoning": "the batch failed",
        },
    }


@pytest.mark.asyncio
async def test_budget_notice_is_sent_after_the_close_save(monkeypatch):
    state = _exhausted_state()
    order = []

    async def persist(_owner, _state):
        order.append("save")
        return True

    async def send(*_args, **_kwargs):
        order.append("notice")

    monkeypatch.setattr(batch, "persist_review_state", persist)
    owner = SimpleNamespace(
        session_id="budget", _send_message=send, _send_state_sync=AsyncMock(),
    )
    graph = {"analysis_state": state, "plan_revision_needed": True}

    result = await batch.apply_text_continuation(
        owner, state, {"status": "failed", "execution_attempt_id": "exec-budget"},
        _review_request(), graph_state=graph,
    )

    assert order == ["save", "notice"]
    assert result["execution_revision_budget_exhausted"] is True
    assert state.round_loop.execution_review_continuation.action == "end_analysis"


@pytest.mark.asyncio
async def test_failed_close_save_sends_no_notice_and_rolls_back_the_flag(
    monkeypatch,
):
    state = _exhausted_state()
    send = AsyncMock()
    monkeypatch.setattr(
        batch, "persist_review_state", AsyncMock(return_value=False),
    )
    owner = SimpleNamespace(
        session_id="budget", _send_message=send, _send_state_sync=AsyncMock(),
    )
    graph = {"analysis_state": state, "plan_revision_needed": True}

    with pytest.raises(RuntimeError):
        await batch.apply_text_continuation(
            owner, state,
            {"status": "failed", "execution_attempt_id": "exec-budget"},
            _review_request(), graph_state=graph,
        )

    assert "execution_revision_budget_exhausted" not in graph
    assert graph["plan_revision_needed"] is True
    assert send.await_count == 0


@pytest.mark.asyncio
async def test_cancellation_while_sending_the_notice_does_not_roll_back(
    monkeypatch,
):
    state = _exhausted_state()

    async def cancel(*_args, **_kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(
        batch, "persist_review_state", AsyncMock(return_value=True),
    )
    owner = SimpleNamespace(
        session_id="budget", _send_message=cancel, _send_state_sync=AsyncMock(),
    )
    graph = {"analysis_state": state, "plan_revision_needed": True}

    with pytest.raises(asyncio.CancelledError):
        await batch.apply_text_continuation(
            owner, state,
            {"status": "failed", "execution_attempt_id": "exec-budget"},
            _review_request(), graph_state=graph,
        )

    assert graph["execution_revision_budget_exhausted"] is True
    assert state.round_loop.execution_review_continuation.action == "end_analysis"


@pytest.mark.asyncio
async def test_normal_stage_one_to_stage_two_does_not_send_budget_notice(
    monkeypatch,
):
    state = _state(current_round=1)
    state.current_plan = _plan(stage="stage1")
    state.round_loop.pending_execution_review = None
    send = AsyncMock()
    monkeypatch.setattr(
        batch, "persist_review_state", AsyncMock(return_value=True),
    )
    monkeypatch.setattr(batch, "_stage1_to_stage2", lambda *_a, **_k: None)
    monkeypatch.setattr(
        batch, "_capture_stage1_technical_foundation", AsyncMock(),
    )
    owner = SimpleNamespace(
        session_id="stage1", _send_message=send, _send_state_sync=AsyncMock(),
    )
    graph = {"analysis_state": state}

    await batch.apply_text_continuation(
        owner, state, {"status": "completed", "execution_attempt_id": "exec-1"},
        {
            "control_action": "close_review",
            "review": {
                "control_action": "close_review",
                "continuation": "stage2_planning",
                "reasoning": "done",
            },
        },
        graph_state=graph,
    )

    assert "execution_revision_budget_exhausted" not in graph
    assert send.await_count == 0
    assert state.round_loop.execution_review_continuation.action == (
        "stage2_planning"
    )


def test_projection_keeps_hidden_identity_conflicts_in_the_denominator():
    rr = RoundResult(
        round_number=2,
        bioinformatics_finding_records=[{
            "id": "f1",
            "text": "Other lineage",
            "round_number": 2,
            "lineage_id": "other",
            "plan_id": "plan-1",
            "identity_status": "mismatch",
            "evidence_status": "verified",
            "evidence_execution_ids": ["e1"],
        }],
        bioinformatics_evidence_linked_count=0,
        bioinformatics_evidence_total_count=1,
        bioinformatics_evidence_verified=False,
    )
    report = build_lineage_report_state(
        _report_state(rr, generation=1, receipts=[_receipt("e1")]),
        "main",
    ).round_results[0]

    assert report.bioinformatics_finding_records == []
    assert report.bioinformatics_evidence_linked_count == 0
    assert report.bioinformatics_evidence_total_count == 1
    assert report.bioinformatics_evidence_verified is False


@pytest.mark.parametrize("generation", [0, 1])
def test_legacy_unknown_keeps_round_level_execution_ids(generation):
    rr = RoundResult(
        round_number=2,
        bioinformatics_finding_records=[],
        evidence_execution_ids=["execution-round-level"],
    )
    report = build_lineage_report_state(
        _report_state(rr, generation=generation), "main",
    ).round_results[0]

    assert report.bioinformatics_evidence_linked_count is None
    assert report.bioinformatics_evidence_total_count is None
    assert report.bioinformatics_evidence_verified is None
    assert report.evidence_execution_ids == ["execution-round-level"]
    assert "unknown (not recorded for this historical round)" in (
        _technical_evidence_observations_html(None, report)
    )


@pytest.mark.parametrize("generation", [0, 1])
def test_round_without_finding_records_keeps_persisted_counts(generation):
    rr = RoundResult(
        round_number=2,
        bioinformatics_finding_records=[],
        bioinformatics_evidence_linked_count=2,
        bioinformatics_evidence_total_count=3,
        bioinformatics_evidence_verified=False,
        evidence_execution_ids=["e1", "e2"],
    )
    report = build_lineage_report_state(
        _report_state(rr, generation=generation), "main",
    ).round_results[0]

    assert report.bioinformatics_evidence_linked_count == 2
    assert report.bioinformatics_evidence_total_count == 3
    assert report.bioinformatics_evidence_verified is False
    assert report.evidence_execution_ids == ["e1", "e2"]
    rendered = _technical_evidence_observations_html(None, report)
    assert "2/3" in rendered
    assert "one or more findings lack a current successful execution receipt" in rendered
