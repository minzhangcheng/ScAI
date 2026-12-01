"""0.68.6 human decision when the Round 1 AnnData checkpoint is unavailable."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

_CLIENTS = Path(__file__).resolve().parents[2] / "clients" / "python"
if str(_CLIENTS) not in sys.path:
    sys.path.insert(0, str(_CLIENTS))
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.models.api_requests import LlmFailureActionRequest
from backend.models.schemas import (
    APIResponse,
    AnalysisPlan,
    AnalysisState,
    CodeExecution,
    ResearchMandate,
    RoundResult,
    TaskStatus,
)
from backend.models.schema_parts.session import AcceptedFoundationInventory
from backend.services import plan_scope
from backend.services.decision_projection import analysis_run_projection
from backend.services.plan_scope import (
    accept_receipts_only_foundation,
    clone_foundation_inventories_for_branch,
    foundation_decision_candidate,
    foundation_evidence_report,
    resolve_foundation_inventory,
)
from backend.tests.test_0683_text_plan_scope import (
    _checkpoint,
    _inventory,
    _receipt,
    _single_cell_state,
    _text_plan,
)
from backend.workflow import planning as planning_facade
from backend.workflow import synthesis as synthesis_facade
from backend.workflow.planning_parts import dialogue
from backend.workflow.synthesis_parts import phases


@pytest.fixture(autouse=True)
def _isolate_session_registry():
    from backend.state import sessions

    before = dict(sessions)
    yield
    sessions.clear()
    sessions.update(before)


@pytest.fixture(autouse=True)
def _bind_facades():
    dialogue.bind_facade(planning_facade)
    phases.bind_facade(synthesis_facade)


def _state(*, round_number=1, stage="stage1", status="approved"):
    state = _single_cell_state(current_round=round_number)
    state.current_plan = _text_plan(
        "round1-plan", stage=stage, status=status,
    )
    state.code_history = []
    state.accepted_foundation_inventories = []
    return state


def _with_receipts(state, count=1, *, later=0):
    state.code_history = [
        _receipt(state, f"e{index}") for index in range(count)
    ]
    for index in range(later):
        state.code_history.append(CodeExecution(
            id=f"late{index}",
            code="print('later')",
            output="ok",
            execution_status="succeeded",
            evidence_schema_version=2,
            round_number=1,
            lineage_id="main",
            plan_id="round1-plan",
            executor_run_kind="chat",
        ))
    return state


def _graph(state, *, stage="stage2"):
    return {
        "analysis_state": state,
        "planning_stage": stage,
        "should_continue": True,
    }


def _owner(gate, *, sync=None):
    return SimpleNamespace(
        session_id="foundation-0686",
        config=SimpleNamespace(max_rounds=5, convergence_rounds=3),
        _send_message=AsyncMock(),
        _send_state_sync=sync or AsyncMock(),
        _require_core_agent=AsyncMock(return_value=None),
        _build_planning_context=lambda _state: {},
        _report_direction_coverage_gaps=AsyncMock(),
        _unattended_gate_retries={},
        _drive_hitl_gate=gate,
        bioinformatics_agent=SimpleNamespace(
            generate_analysis_plan=AsyncMock(),
            reset_history=None,
        ),
        pi_agent=SimpleNamespace(
            review_bioinfo_plan=AsyncMock(return_value={
                "decision": "approved", "feedback": "",
                "modifications": [], "adata_source": None,
            }),
        ),
    )


def _gate(return_value):
    return AsyncMock(return_value=return_value)


def _routing():
    from backend.workflow.routing import RoutingMixin

    class _Stub(RoutingMixin):
        session_id = "foundation-0686"
        config = SimpleNamespace(max_rounds=5, convergence_rounds=3)

    return _Stub()


# --------------------------------------------------------------- 1-2


@pytest.mark.asyncio
async def test_planning_entry_opens_the_foundation_question_with_token():
    state = _with_receipts(_state(), 1)
    gate = _gate("terminate")
    owner = _owner(gate)

    result = await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert result is not None
    assert gate.await_count == 1
    kwargs = gate.await_args.kwargs
    assert kwargs["auto_retry"] is False
    assert kwargs["require_explicit_resolution"] is True
    payload = kwargs["info_payload"]
    assert payload["failure_kind"] == "foundation_checkpoint_unavailable"
    assert payload["question_token"]
    assert owner.bioinformatics_agent.generate_analysis_plan.await_count == 0


def test_candidate_requires_positive_single_cell_evidence():
    pure_bulk = _state()
    pure_bulk.data_files[0].data_type = "bulk RNA-seq"
    assert foundation_decision_candidate(pure_bulk) is None

    unknown = _state()
    unknown.data_files[0].data_type = "unknown"
    unknown.code_history = [_receipt(unknown, "e1")]
    unknown.code_history[0].analysis_modalities = []
    assert foundation_decision_candidate(unknown) is None


def test_candidate_excludes_missing_receipts_and_existing_checkpoints():
    state = _state()
    assert foundation_decision_candidate(state) is None

    state = _with_receipts(_state(), 1)
    state.adata_checkpoints = [_checkpoint("round1-plan", ["e1"])]
    assert foundation_decision_candidate(state) is None

    supplementary = _checkpoint(
        "round1-plan", ["e1"], checkpoint_id="supplementary",
    ).model_copy(update={
        "boundary": "supplementary_complete",
        "supplementary_request_id": "supp-1",
    })
    state.adata_checkpoints = [supplementary]
    assert foundation_decision_candidate(state) is not None


def test_candidate_uses_the_superseding_plan_and_ignores_siblings():
    state = _with_receipts(_state(), 1)
    v1 = state.current_plan
    v2 = _text_plan(
        "plan-v2", stage="stage1", status="approved", revision_of="round1-plan",
    )
    state.current_plan = v2
    receipt = _receipt(state, "e2")
    state.code_history = [receipt]
    state.plan_versions = [v1, v2]
    candidate = foundation_decision_candidate(state)
    assert candidate["plan_id"] == "plan-v2"

    sibling = _checkpoint("plan-v2", ["e2"], checkpoint_id="sibling")
    sibling.session_lineage_id = "branch-x"
    state.adata_checkpoints = [sibling]
    assert foundation_decision_candidate(state) is not None


# --------------------------------------------------------------- 3-5


@pytest.mark.asyncio
async def test_skip_writes_receipts_only_inventory_and_continues_once():
    state = _with_receipts(_state(), 2)
    saved = []
    gate = _gate("skip")

    async def sync(_state, change, **_kwargs):
        saved.append(change)
        return True

    owner = _owner(gate, sync=sync)
    result = await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert "_continue" in result
    assert saved.count("foundation_limitation_accepted") == 1
    inventory = state.accepted_foundation_inventories[-1]
    assert inventory.foundation_mode == "receipts_only"
    assert inventory.foundation_disclosure["decided_by"] == "user"
    assert inventory.foundation_disclosure["decision_id"].startswith(
        "foundation_decision:"
    )

    reloaded = AnalysisState.model_validate_json(state.model_dump_json())
    assert resolve_foundation_inventory(reloaded) is not None
    plan = _text_plan("round2-plan", round_number=2, stage="stage2")
    plan.scope_contract_version = None
    plan.foundation_inventory_id = None
    before = dict(reloaded.plan_scope_correction_attempts or {})
    decision = plan_scope.validate_plan_scope_for_approval(reloaded, plan)
    assert decision.valid is True
    assert plan.foundation_inventory_id == inventory.inventory_id
    assert reloaded.plan_scope_correction_attempts == before


@pytest.mark.asyncio
async def test_skip_save_failure_rolls_back_and_fails_without_planning():
    state = _with_receipts(_state(), 1)

    async def sync(_state, change, **_kwargs):
        if change == "foundation_limitation_accepted":
            raise OSError("synthetic save failure")
        return True

    owner = _owner(_gate("skip"), sync=sync)
    result = await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert result["plan_scope_save_failed"] is True
    assert result["failed_node"] == "planning_dialogue"
    assert state.status is TaskStatus.FAILED
    assert state.accepted_foundation_inventories == []
    assert owner.bioinformatics_agent.generate_analysis_plan.await_count == 0
    assert _routing()._after_planning_dialogue(result) == "failed"


@pytest.mark.asyncio
async def test_skip_committed_but_notification_failed_counts_as_success():
    state = _with_receipts(_state(), 1)

    async def sync(_state, change, **_kwargs):
        if change == "foundation_limitation_accepted":
            exc = OSError("notification failed after commit")
            exc._scai_durable_state_committed = True
            raise exc
        return True

    owner = _owner(_gate("skip"), sync=sync)
    result = await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert "_continue" in result
    assert state.accepted_foundation_inventories[-1].foundation_mode == (
        "receipts_only"
    )


# --------------------------------------------------------------- 6-9


def _capture_outcome(record):
    from backend.services.adata_checkpoints.capture import CaptureOutcome

    return CaptureOutcome(record=record, published=True)


@pytest.mark.asyncio
async def test_retry_captures_then_commits_once_and_finalizes_after(
    monkeypatch,
):
    state = _with_receipts(_state(), 205)
    ids = sorted({f"e{i}" for i in range(205)})
    record = _checkpoint("round1-plan", ids[:200]).model_copy(update={
        "attempt_execution_ids_at_capture": ids[:200],
        "attempt_execution_id_count_at_capture": len(ids),
        "attempt_execution_id_set_digest_at_capture": "c" * 64,
        "execution_ids_at_capture": ids[:200],
        "execution_id_count_at_capture": len(ids),
        "execution_id_set_digest_at_capture": "c" * 64,
    })
    hook = AsyncMock(return_value=_capture_outcome(record))
    order = []
    finalize = AsyncMock(side_effect=lambda *_a, **_k: order.append("finalize"))
    from backend.workflow import adata_checkpoint_hooks as hooks

    recorded = {}
    real_capture = hooks.capture_and_persist_boundary

    async def capture_wrapper(workflow, analysis_state, **kwargs):
        recorded.update(kwargs)
        return await real_capture(workflow, analysis_state, **kwargs)

    monkeypatch.setattr(hooks, "capture_boundary_locked", hook)
    monkeypatch.setattr(
        hooks, "capture_and_persist_boundary", capture_wrapper,
    )
    monkeypatch.setattr(
        hooks, "finalize_boundary_after_state_commit", finalize,
    )
    saved = []
    gate = _gate("retry")

    async def sync(_state, change, **_kwargs):
        saved.append(change)
        order.append(change)
        return True

    owner = _owner(gate, sync=sync)
    result = await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert "_continue" in result
    kwargs = recorded
    token = gate.await_args.kwargs["info_payload"]["question_token"]
    assert kwargs["persist_state"] is False
    assert kwargs["preflight"] is False
    assert kwargs["recapture_nonce"] == token
    assert kwargs["boundary"] == "stage1_complete"
    assert kwargs["source_plan_id"] == "round1-plan"
    assert saved.count("foundation_recaptured") == 1
    assert finalize.await_count == 1
    assert order.index("foundation_recaptured") < order.index("finalize")
    inventory = state.accepted_foundation_inventories[-1]
    assert inventory.foundation_mode == "recaptured"
    assert len(inventory.evidence_execution_ids) == 205


@pytest.mark.asyncio
async def test_retry_capture_failure_is_reported_in_the_next_question(
    monkeypatch,
):
    state = _with_receipts(_state(), 1)
    from backend.workflow import adata_checkpoint_hooks as hooks

    monkeypatch.setattr(
        hooks,
        "capture_boundary_locked",
        AsyncMock(return_value=SimpleNamespace(
            record=None, disclosure="no_canonical_adata",
            error_summary=None, available=False,
        )),
    )
    gate = AsyncMock(side_effect=["retry", "skip"])
    owner = _owner(gate)

    result = await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert "_continue" in result
    assert gate.await_count == 2
    first, second = gate.await_args_list
    assert first.kwargs["info_payload"]["question_token"] != (
        second.kwargs["info_payload"]["question_token"]
    )
    assert "no_canonical_adata" in second.kwargs["info_payload"]["error"]


@pytest.mark.asyncio
async def test_retry_save_failure_rolls_back_and_fails(monkeypatch):
    state = _with_receipts(_state(), 1)
    record = _checkpoint("round1-plan", ["e1"])
    from backend.workflow import adata_checkpoint_hooks as hooks

    monkeypatch.setattr(
        hooks, "capture_boundary_locked",
        AsyncMock(return_value=_capture_outcome(record)),
    )
    monkeypatch.setattr(
        hooks, "finalize_boundary_after_state_commit", AsyncMock(),
    )

    async def sync(_state, change, **_kwargs):
        if change == "foundation_recaptured":
            raise OSError("synthetic save failure")
        return True

    sync_runtime = MagicMock()
    owner = _owner(_gate("retry"), sync=sync)
    owner.sandbox = SimpleNamespace(
        sync_runtime_persistence_state=sync_runtime,
    )
    result = await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert result["plan_scope_save_failed"] is True
    assert state.status is TaskStatus.FAILED
    assert state.accepted_foundation_inventories == []
    assert sync_runtime.call_count == 1


@pytest.mark.asyncio
async def test_retry_cancel_propagates_and_rolls_back(monkeypatch):
    state = _with_receipts(_state(), 1)
    from backend.workflow import adata_checkpoint_hooks as hooks

    monkeypatch.setattr(
        hooks, "capture_boundary_locked",
        AsyncMock(side_effect=asyncio.CancelledError()),
    )
    owner = _owner(_gate("retry"))

    with pytest.raises(asyncio.CancelledError):
        await dialogue.prepare_planning_dialogue(owner, _graph(state))
    assert state.accepted_foundation_inventories == []


# --------------------------------------------------------------- 10-11


@pytest.mark.asyncio
async def test_terminate_saves_summary_and_routes_to_report():
    state = _with_receipts(_state(), 1)
    saved = []
    gate = _gate("terminate")

    async def sync(_state, change, **_kwargs):
        saved.append(change)
        return True

    owner = _owner(gate, sync=sync)
    result = await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert state.round_loop.user_summary_requested is True
    assert state.final_report_requested is True
    assert result.get("should_continue") is False
    assert saved == ["foundation_summary_requested"]
    assert _routing()._after_planning_dialogue(result) == "report"


@pytest.mark.asyncio
async def test_global_summary_wake_is_not_consent_even_if_action_is_skip():
    state = _with_receipts(_state(), 1)

    async def gate(*_args, **_kwargs):
        state.round_loop.user_summary_requested = True
        state.final_report_requested = True
        return "skip"

    owner = _owner(gate)
    result = await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert state.accepted_foundation_inventories == []
    assert result.get("should_continue") is False
    assert _routing()._after_planning_dialogue(result) == "report"


def test_immediate_stop_does_not_write_a_report():
    from backend.services.execution_cycles import record_user_stop

    state = _with_receipts(_state(), 1)
    record_user_stop(state, reason="user_stop")
    assert state.round_loop.user_summary_requested is False
    assert state.final_report_requested is False


# --------------------------------------------------------------- 12-14


def _route_state(status=TaskStatus.WAITING_INPUT):
    state = _with_receipts(_state(), 1)
    state.status = status
    state.wait_input_reason = "llm_failure"
    state.llm_failure_info = {
        "failure_kind": "foundation_checkpoint_unavailable",
        "question_token": "token-current",
        "node_name": "planning_dialogue",
        "generation": 1,
        "agent": "bioinformatics",
    }
    return state


@pytest.mark.asyncio
async def test_action_endpoint_rejects_missing_and_stale_tokens(monkeypatch):
    from backend.routes.lifecycle_parts import interventions

    state = _route_state()
    workflow = SimpleNamespace(
        signal_llm_failure_action=MagicMock(return_value=True),
    )
    monkeypatch.setattr(interventions, "bindings", SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state),
        workflows={"s": workflow},
    ))
    from backend.constants import WaitInputReason
    monkeypatch.setattr(interventions, "TaskStatus", TaskStatus, raising=False)
    monkeypatch.setattr(interventions, "WaitInputReason", WaitInputReason, raising=False)
    monkeypatch.setattr(interventions, "HTTPException", HTTPException, raising=False)
    monkeypatch.setattr(interventions, "APIResponse", APIResponse, raising=False)
    monkeypatch.setattr(interventions, "reject_pause_landing", lambda _w: None)
    monkeypatch.setattr(
        interventions, "mark_gate_action_received", AsyncMock(),
    )
    monkeypatch.setattr(
        interventions, "send_gate_action_received", AsyncMock(),
    )
    from backend.services import plan_format
    monkeypatch.setattr(plan_format, "ensure_plan_writable", lambda _s: None)

    for token in (None, "token-from-another-presentation"):
        with pytest.raises(HTTPException) as exc:
            await interventions._llm_failure_action_locked(
                "s", "u", LlmFailureActionRequest(
                    action="retry", node_name="planning_dialogue",
                    generation=1, question_token=token,
                ),
            )
        assert exc.value.status_code == 409
        assert exc.value.detail["code"] == "stale_foundation_question"
    assert workflow.signal_llm_failure_action.call_count == 0

    ok = await interventions._llm_failure_action_locked(
        "s", "u", LlmFailureActionRequest(
            action="retry", node_name="planning_dialogue",
            generation=1, question_token="token-current",
        ),
    )
    assert ok.success is True
    assert workflow.signal_llm_failure_action.call_count == 1


@pytest.mark.asyncio
async def test_ordinary_llm_dialog_does_not_require_a_question_token(monkeypatch):
    from backend.routes.lifecycle_parts import interventions

    state = _route_state()
    state.llm_failure_info = {
        "failure_kind": "parse_error",
        "node_name": "planning_dialogue",
        "generation": 1,
    }
    workflow = SimpleNamespace(
        signal_llm_failure_action=MagicMock(return_value=True),
    )
    monkeypatch.setattr(interventions, "bindings", SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state),
        workflows={"s": workflow},
    ))
    from backend.constants import WaitInputReason
    monkeypatch.setattr(interventions, "TaskStatus", TaskStatus, raising=False)
    monkeypatch.setattr(interventions, "WaitInputReason", WaitInputReason, raising=False)
    monkeypatch.setattr(interventions, "HTTPException", HTTPException, raising=False)
    monkeypatch.setattr(interventions, "APIResponse", APIResponse, raising=False)
    monkeypatch.setattr(interventions, "reject_pause_landing", lambda _w: None)
    monkeypatch.setattr(interventions, "mark_gate_action_received", AsyncMock())
    monkeypatch.setattr(interventions, "send_gate_action_received", AsyncMock())
    from backend.services import plan_format
    monkeypatch.setattr(plan_format, "ensure_plan_writable", lambda _s: None)

    response = await interventions._llm_failure_action_locked(
        "s", "u", LlmFailureActionRequest(
            action="retry", node_name="planning_dialogue", generation=1,
        ),
    )
    assert response.success is True


@pytest.mark.asyncio
async def test_second_click_is_rejected_after_the_gate_moves(monkeypatch):
    from backend.routes.lifecycle_parts import interventions

    state = _route_state()
    workflow = SimpleNamespace(
        signal_llm_failure_action=MagicMock(return_value=True),
    )
    monkeypatch.setattr(interventions, "bindings", SimpleNamespace(
        require_session_ownership=AsyncMock(return_value=state),
        workflows={"s": workflow},
    ))
    from backend.constants import WaitInputReason
    monkeypatch.setattr(interventions, "TaskStatus", TaskStatus, raising=False)
    monkeypatch.setattr(interventions, "WaitInputReason", WaitInputReason, raising=False)
    monkeypatch.setattr(interventions, "HTTPException", HTTPException, raising=False)
    monkeypatch.setattr(interventions, "APIResponse", APIResponse, raising=False)
    monkeypatch.setattr(interventions, "reject_pause_landing", lambda _w: None)
    monkeypatch.setattr(interventions, "mark_gate_action_received", AsyncMock())
    monkeypatch.setattr(interventions, "send_gate_action_received", AsyncMock())
    from backend.services import plan_format
    monkeypatch.setattr(plan_format, "ensure_plan_writable", lambda _s: None)
    request = LlmFailureActionRequest(
        action="retry", node_name="planning_dialogue", generation=1,
        question_token="token-current",
    )
    await interventions._llm_failure_action_locked("s", "u", request)
    state.status = TaskStatus.RUNNING
    with pytest.raises(HTTPException) as exc:
        await interventions._llm_failure_action_locked("s", "u", request)
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_candidate_is_revalidated_before_skip_is_applied():
    state = _with_receipts(_state(), 1)
    existing = _inventory(inventory_id="already-there")

    async def gate(*_args, **_kwargs):
        # The evidence appeared while the dialog was open.
        state.accepted_foundation_inventories = [existing]
        return "skip"

    owner = _owner(gate)
    result = await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert "_continue" in result
    assert state.accepted_foundation_inventories == [existing]


# --------------------------------------------------------------- 15-16


@pytest.mark.asyncio
async def test_restart_reopens_the_dialog_with_a_new_token():
    state = _with_receipts(_state(), 1)
    first_gate = _gate("terminate")
    await dialogue.prepare_planning_dialogue(
        _owner(first_gate), _graph(state),
    )
    first = first_gate.await_args.kwargs["info_payload"]["question_token"]

    # Loading a paused session clears the old in-memory question.
    state.llm_failure_info = None
    state.status = TaskStatus.PAUSED
    second_gate = _gate("terminate")
    await dialogue.prepare_planning_dialogue(
        _owner(second_gate), _graph(state),
    )
    second = second_gate.await_args.kwargs["info_payload"]["question_token"]

    assert second and second != first


@pytest.mark.asyncio
async def test_wait_node_resumes_when_a_decision_is_available():
    from backend.workflow.synthesis_parts import phases

    state = _with_receipts(_state(), 1)
    report = foundation_evidence_report(state)
    state.status = TaskStatus.WAITING_INPUT
    state.foundation_evidence_pending = report
    graph = {"analysis_state": state, "plan_scope_waiting_for_input": True}

    class _Owner:
        session_id = "foundation-0686"

        def _set_status(self, analysis_state, status):
            analysis_state.status = status

        async def _send_state_sync(self, *_args, **_kwargs):
            return True

    result = await phases._wait_for_user_input(_Owner(), graph)

    assert result["should_continue"] is True
    assert _routing()._after_input_wait(result) == "resume_planning"


# --------------------------------------------------------------- 17-18


def test_branch_clone_keeps_foundation_mode_and_disclosure():
    state = _with_receipts(_state(), 1)
    candidate = foundation_decision_candidate(state)
    accept_receipts_only_foundation(
        state, candidate,
        decision_id="foundation_decision:t", decided_round=1,
        decided_stage="stage1",
    )
    clone_foundation_inventories_for_branch(
        state, source_lineage_id="main", branch_id="branch-a",
    )
    copied = next(
        item for item in state.accepted_foundation_inventories
        if item.lineage_id == "branch-a"
    )
    assert copied.foundation_mode == "receipts_only"
    assert copied.foundation_disclosure["decided_by"] == "user"
    assert copied.inherited_from_lineage_id == "main"

    state.restore_branch_id = "branch-a"
    state.sandbox_state = {
        "conclusion_limitations": [
            {"detail": f"other limitation {i}"} for i in range(45)
        ],
    }
    text = __import__(
        "backend.services.report.quality", fromlist=["x"],
    ).foundation_disclosure_caution(state)
    assert "inherited from branch main" in text

    from backend.services.report.variants_parts.detailed import (
        _technical_evidence_observations_html,
    )
    rendered = _technical_evidence_observations_html(
        state, RoundResult(round_number=2, lineage_id="branch-a"),
    )
    assert "inherited from branch main" in rendered


def test_branch_created_before_acceptance_has_no_inventory_and_still_asks():
    state = _with_receipts(_state(), 1)
    clone_foundation_inventories_for_branch(
        state, source_lineage_id="main", branch_id="branch-a",
    )
    assert state.accepted_foundation_inventories == []
    assert foundation_decision_candidate(state) is not None


def test_sibling_foundation_is_not_visible():
    state = _with_receipts(_state(), 1)
    state.accepted_foundation_inventories = [
        _inventory(inventory_id="sibling", lineage_id="branch-x")
    ]
    assert resolve_foundation_inventory(state) is None


def test_report_renders_disclosure_even_with_many_other_limitations():
    from backend.services.report.quality import build_quality_disclosures
    from backend.services.report.variants_parts.detailed import (
        _technical_evidence_observations_html,
    )

    state = _with_receipts(_state(), 1)
    candidate = foundation_decision_candidate(state)
    accept_receipts_only_foundation(
        state, candidate, decision_id="foundation_decision:r",
        decided_round=1, decided_stage="stage1",
    )
    state.sandbox_state = {
        "conclusion_limitations": [
            {"detail": f"limitation {i}"} for i in range(60)
        ],
    }
    rr = RoundResult(round_number=2, lineage_id="main")
    state.round_results = [rr]

    rendered = _technical_evidence_observations_html(state, rr)
    assert "Round 1 foundation: no AnnData checkpoint was available" in rendered
    quality = build_quality_disclosures(state)
    assert quality["cautions"][0].startswith("Round 1 foundation:")


# --------------------------------------------------------------- 19-20


def test_v1_projection_marks_needs_decision_and_sdk_raises(monkeypatch):
    from scai_client.errors import JobNeedsDecision
    from scai_client.job import Job
    from scai_client.wait_policy import blocking_timer_armed

    state = _route_state()
    projection = analysis_run_projection(state)
    assert projection["run_state"] == "needs_decision"
    blocking = projection["blocking"]
    assert blocking["reason"] == "foundation_checkpoint_unavailable"
    assert blocking["answerable_via"] == "web"
    assert blocking_timer_armed(blocking) is False

    job = Job.__new__(Job)
    job.job_id = "j"
    job._poll_status = lambda: {
        "status": state.status.value,
        "run_state": projection["run_state"],
        "blocking": projection["blocking"],
    }
    with pytest.raises(JobNeedsDecision):
        job.wait(timeout=0.1, interval=0.01)


@pytest.mark.asyncio
async def test_unattended_mode_still_waits_for_an_explicit_answer():
    state = _with_receipts(_state(), 1)
    gate = _gate("terminate")
    owner = _owner(gate)
    owner._unattended_gate_retries = {"planning_dialogue": 9}

    await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert gate.await_args.kwargs["auto_retry"] is False
    assert gate.await_args.kwargs["require_explicit_resolution"] is True


@pytest.mark.asyncio
async def test_resume_wakes_a_0685_evidence_wait_with_a_live_workflow(monkeypatch):
    from backend.routes.lifecycle_parts import run_resume

    state = _with_receipts(_state(), 1)
    report = foundation_evidence_report(state)
    state.status = TaskStatus.WAITING_INPUT
    state.wait_input_reason = None
    state.foundation_evidence_pending = report

    workflow = SimpleNamespace(signal_continue=MagicMock())
    resumed = AsyncMock(return_value=workflow)
    monkeypatch.setattr(
        run_resume, "bindings", SimpleNamespace(
            require_session_ownership=AsyncMock(return_value=state),
            workflows={"s": workflow},
            _update_session_cache=AsyncMock(),
            async_save_session=AsyncMock(return_value=True),
        ),
    )
    monkeypatch.setattr(run_resume, "_resume_workflow", resumed, raising=False)
    monkeypatch.setattr(run_resume, "APIResponse", APIResponse, raising=False)
    monkeypatch.setattr(
        run_resume, "notify_reconnect", AsyncMock(), raising=False,
    )
    from backend.services import plan_format
    monkeypatch.setattr(plan_format, "ensure_plan_writable", lambda _s: None)

    response = await run_resume._resume_analysis_locked("s", "u")

    assert response.success is True
    assert state.status is TaskStatus.RUNNING
    assert response.data["needs_reconnect"] is False
    signal = resumed.await_args.kwargs["signal_fn"]
    signal(workflow)
    assert workflow.signal_continue.call_count == 1


@pytest.mark.asyncio
async def test_resume_cold_foundation_wait_reconnects(monkeypatch):
    from backend.routes.lifecycle_parts import run_resume

    state = _with_receipts(_state(), 1)
    state.status = TaskStatus.WAITING_INPUT
    state.wait_input_reason = None
    state.foundation_evidence_pending = foundation_evidence_report(state)
    notify = AsyncMock()
    monkeypatch.setattr(
        run_resume, "bindings", SimpleNamespace(
            require_session_ownership=AsyncMock(return_value=state),
            workflows={},
            _update_session_cache=AsyncMock(),
            async_save_session=AsyncMock(return_value=True),
        ),
    )
    monkeypatch.setattr(
        run_resume, "_resume_workflow", AsyncMock(return_value=None),
        raising=False,
    )
    monkeypatch.setattr(
        run_resume, "APIResponse", APIResponse, raising=False,
    )
    monkeypatch.setattr(run_resume, "notify_reconnect", notify, raising=False)
    from backend.services import plan_format
    monkeypatch.setattr(plan_format, "ensure_plan_writable", lambda _s: None)

    response = await run_resume._resume_analysis_locked("s", "u")

    assert response.data["needs_reconnect"] is True
    assert state.status is TaskStatus.RUNNING
    assert notify.await_count == 1


# --------------------------------------------------------------- follow-up fixes


def _committed_cancel(exc_type=asyncio.CancelledError):
    exc = exc_type() if exc_type is not asyncio.CancelledError else exc_type()
    exc._scai_durable_state_committed = True
    return exc


@pytest.mark.asyncio
async def test_skip_cancellation_after_commit_does_not_roll_back_or_consent():
    state = _with_receipts(_state(), 1)

    async def sync(_state, change, **_kwargs):
        if change == "foundation_limitation_accepted":
            raise _committed_cancel()
        return True

    owner = _owner(_gate("skip"), sync=sync)
    with pytest.raises(asyncio.CancelledError):
        await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert state.accepted_foundation_inventories[-1].foundation_mode == (
        "receipts_only"
    )


@pytest.mark.asyncio
async def test_terminate_cancellation_after_commit_does_not_roll_back():
    state = _with_receipts(_state(), 1)

    async def sync(_state, change, **_kwargs):
        if change == "foundation_summary_requested":
            raise _committed_cancel()
        return True

    owner = _owner(_gate("terminate"), sync=sync)
    with pytest.raises(asyncio.CancelledError):
        await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert state.round_loop.user_summary_requested is True
    assert state.final_report_requested is True


@pytest.mark.asyncio
async def test_recapture_cancellation_after_commit_skips_finalize(monkeypatch):
    state = _with_receipts(_state(), 1)
    record = _checkpoint("round1-plan", ["e1"])
    from backend.workflow import adata_checkpoint_hooks as hooks

    monkeypatch.setattr(
        hooks, "capture_boundary_locked",
        AsyncMock(return_value=_capture_outcome(record)),
    )
    finalize = AsyncMock()
    monkeypatch.setattr(
        hooks, "finalize_boundary_after_state_commit", finalize,
    )

    async def sync(_state, change, **_kwargs):
        if change == "foundation_recaptured":
            raise _committed_cancel()
        return True

    owner = _owner(_gate("retry"), sync=sync)
    with pytest.raises(asyncio.CancelledError):
        await dialogue.prepare_planning_dialogue(owner, _graph(state))

    assert finalize.await_count == 0
    assert state.accepted_foundation_inventories[-1].foundation_mode == (
        "recaptured"
    )


def test_routing_keeps_waiting_before_failed_node():
    state = _with_receipts(_state(), 1)
    graph = {
        "analysis_state": state,
        "plan_scope_waiting_for_input": True,
        "failed_node": "planning_dialogue",
    }
    assert _routing()._after_planning_dialogue(graph) == "wait_input"
    graph["plan_scope_save_failed"] = True
    assert _routing()._after_planning_dialogue(graph) == "failed"


def test_round1_stage2_disclosure_does_not_depend_on_the_final_plan_stage():
    from backend.services.report.variants_parts.detailed import (
        _technical_evidence_observations_html,
    )

    state = _with_receipts(_state(), 1)
    candidate = foundation_decision_candidate(state)
    accept_receipts_only_foundation(
        state, candidate, decision_id="foundation_decision:r1",
        decided_round=1, decided_stage="stage2",
    )
    state.current_plan = _text_plan(
        "round2-plan", round_number=2, stage="full",
    )
    rr = RoundResult(round_number=1, lineage_id="main")
    rendered = _technical_evidence_observations_html(state, rr)

    assert "Round 1 foundation: no AnnData checkpoint was available" in rendered
    assert "Round 1 (stage2)" in rendered


@pytest.mark.asyncio
async def test_disk_load_pauses_a_foundation_dialog_and_resume_uses_a_new_token(
    monkeypatch, tmp_path,
):
    import shutil

    from backend.config import ensure_session_dirs, get_session_states
    from backend.services.session_store import (
        ensure_session_loaded, save_session_to_disk,
    )
    from backend.state import sessions

    sid = "foundation-restart-disk-0686"
    state = _with_receipts(_state(), 1)
    state.id = sid
    state.foundation_evidence_pending = foundation_evidence_report(state)
    old_token = "old-token"
    state.status = TaskStatus.WAITING_INPUT
    state.wait_input_reason = "llm_failure"
    state.llm_failure_info = {
        "failure_kind": "foundation_checkpoint_unavailable",
        "question_token": old_token,
        "node_name": "planning_dialogue",
        "generation": 1,
        "agent": "bioinformatics",
    }
    ensure_session_dirs(sid)
    try:
        save_session_to_disk(sid, state)
        sessions.pop(sid, None)

        loaded = await ensure_session_loaded(sid)
        assert loaded is not None
        assert loaded.status is TaskStatus.PAUSED
        assert loaded.wait_input_reason is None
        assert loaded.llm_failure_info is None

        gate = _gate("terminate")
        owner = _owner(gate)
        loaded.status = TaskStatus.RUNNING
        await dialogue.prepare_planning_dialogue(owner, _graph(loaded))
        new_token = gate.await_args.kwargs["info_payload"]["question_token"]
        assert new_token and new_token != old_token

        loaded.status = TaskStatus.WAITING_INPUT
        loaded.wait_input_reason = "llm_failure"
        loaded.llm_failure_info = {
            "failure_kind": "foundation_checkpoint_unavailable",
            "question_token": new_token,
            "node_name": "planning_dialogue",
            "generation": 1,
        }
        from backend.routes.lifecycle_parts import interventions
        from backend.constants import WaitInputReason
        workflow = SimpleNamespace(
            signal_llm_failure_action=MagicMock(return_value=True),
        )
        monkeypatch.setattr(interventions, "bindings", SimpleNamespace(
            require_session_ownership=AsyncMock(return_value=loaded),
            workflows={"s": workflow},
        ))
        monkeypatch.setattr(interventions, "reject_pause_landing", lambda _w: None)
        monkeypatch.setattr(interventions, "mark_gate_action_received", AsyncMock())
        monkeypatch.setattr(interventions, "send_gate_action_received", AsyncMock())
        monkeypatch.setattr(interventions, "TaskStatus", TaskStatus, raising=False)
        monkeypatch.setattr(
            interventions, "WaitInputReason", WaitInputReason, raising=False,
        )
        monkeypatch.setattr(
            interventions, "HTTPException", HTTPException, raising=False,
        )
        monkeypatch.setattr(
            interventions, "APIResponse", APIResponse, raising=False,
        )
        from backend.services import plan_format
        monkeypatch.setattr(plan_format, "ensure_plan_writable", lambda _s: None)

        with pytest.raises(HTTPException) as exc:
            await interventions._llm_failure_action_locked(
                "s", "u", LlmFailureActionRequest(
                    action="retry", node_name="planning_dialogue",
                    generation=1, question_token=old_token,
                ),
            )
        assert exc.value.status_code == 409
        assert exc.value.detail["code"] == "stale_foundation_question"
    finally:
        sessions.pop(sid, None)
        shutil.rmtree(get_session_states(sid).parent, ignore_errors=True)


@pytest.mark.asyncio
async def test_superseded_after_commit_propagates():
    from backend.workflow.helpers import WorkflowSupersededError

    state = _with_receipts(_state(), 1)

    async def sync(_state, change, **_kwargs):
        if change == "foundation_limitation_accepted":
            exc = WorkflowSupersededError("superseded")
            exc._scai_durable_state_committed = True
            raise exc
        return True

    owner = _owner(_gate("skip"), sync=sync)
    with pytest.raises(WorkflowSupersededError):
        await dialogue.prepare_planning_dialogue(owner, _graph(state))
