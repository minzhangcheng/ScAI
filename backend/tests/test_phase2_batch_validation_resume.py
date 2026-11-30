"""Live and restored decisions share the production post-proposal owner."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes import interaction
from backend.workflow.agent_nodes import text_plan_batch as batch
from backend.tests.test_phase2_review_fixes import _review_state, _batch_pending, _question


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setattr(batch, "persist_review_state", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "async_save_session", AsyncMock(return_value=True))
    monkeypatch.setattr(interaction, "_update_session_cache", AsyncMock())
    monkeypatch.setattr(interaction, "_send_gate_state_sync", AsyncMock())
    monkeypatch.setattr(interaction, "workflows", {})
    return SimpleNamespace(pi_agent=SimpleNamespace(model="test", review_execution_batch=AsyncMock()), session_id="s")


async def _saved_answer(owner, stage, *, grant_cycle=False):
    state = _review_state()
    pending, _ = _batch_pending(state)
    pending.proposal_recorded = True
    pending.review = {"control_action": "close_review", "continuation": "stage2_planning"}
    pending.projected_round_status = "completed"
    if stage == "budget":
        trigger = "execution_cycle_budget_exhausted"
        question = batch._budget_escalation_question(
            {**pending.review, "requested_change": "repeat QC"},
            scope=pending.budget_scope, issues=[{"limit_kind": "cycles", "code": trigger}],
        )
    elif stage == "readiness":
        trigger = "execution_readiness"
        question = batch._readiness_escalation_question(["QC evidence"], pending.review, stage="stage1")
    else:
        trigger = stage
        question = _question()
        question.options[0].action = dict(pending.review)
    await batch.ask_batch_review_question(
        owner, state, pending, question=question, mandate=pending.mandate_snapshot,
        row_extra={"validation_stage": stage, "trigger": trigger},
    )
    row = state.escalations[-1]
    if grant_cycle:
        selected = next(opt for opt in row.question.options if opt.action.get("extension_cycles") == 1)
    else:
        selected = next(opt for opt in row.question.options if opt.action.get("continuation") == "stage2_planning")
    await interaction._answer_batch_review_locked(state.id, state, row, action=selected.action)
    assert state.status == TaskStatus.PAUSED
    reloaded = AnalysisState.model_validate_json(state.model_dump_json())
    # Resume creates an active owner before entering the parked graph node.
    interaction.workflows[reloaded.id] = owner
    reloaded.status = TaskStatus.RUNNING
    return reloaded


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["model", "budget", "readiness"])
async def test_cold_answer_runs_only_remaining_validation(owner, monkeypatch, stage):
    state = await _saved_answer(owner, stage)
    pending = state.round_loop.pending_execution_review
    seen = []

    async def answer(owner, state, row, pending):
        seen.append(row.result_summary["validation_stage"])
        selected = next(opt for opt in row.question.options if opt.action.get("continuation") == "stage2_planning")
        await interaction._answer_batch_review_locked(state.id, state, row, action=selected.action)

    monkeypatch.setattr(batch, "_wait_for_batch_answer", answer)
    result = await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={})
    assert seen == ([] if stage == "readiness" else ["readiness"])
    assert result["control_action"] == "close_review"
    assert pending.decision_finalized
    assert "readiness" in pending.validated_stages
    assert len(state.batch_reviews) == 1
    owner.pi_agent.review_execution_batch.assert_not_awaited()
    reloaded = AnalysisState.model_validate_json(state.model_dump_json())
    await batch._run_text_plan_batch_review(owner, reloaded, {}, "stage1", graph_state={})
    assert len(reloaded.batch_reviews) == 1


@pytest.mark.asyncio
async def test_received_budget_answer_save_failure_rolls_back_grant_and_cursor(owner, monkeypatch):
    state = await _saved_answer(owner, "budget", grant_cycle=True)
    pending = state.round_loop.pending_execution_review
    row = state.escalations[-1]
    before = state.model_dump_json()
    monkeypatch.setattr(batch, "persist_review_state", AsyncMock(return_value=False))
    with pytest.raises(RuntimeError, match="validation cursor"):
        await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={})
    assert state.model_dump_json() == before
    assert state.escalations[-1] is row
    assert state.round_loop.pending_execution_review is pending
    assert not state.round_loop.budget_extensions


@pytest.mark.asyncio
async def test_final_save_failure_preserves_durable_received_cursor(owner, monkeypatch):
    state = await _saved_answer(owner, "readiness")
    snapshots = []

    async def persist(owner, state):
        snapshots.append(state.model_dump_json())
        return len(snapshots) == 1

    monkeypatch.setattr(batch, "persist_review_state", persist)
    with pytest.raises(RuntimeError, match="final batch review"):
        await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={})
    assert state.model_dump_json() == snapshots[0]
    assert not state.batch_reviews
    assert not state.round_loop.pending_execution_review.decision_finalized
    monkeypatch.setattr(batch, "persist_review_state", AsyncMock(return_value=True))
    await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={})
    assert len(state.batch_reviews) == 1


@pytest.mark.asyncio
async def test_late_model_result_cannot_override_user_stop(owner):
    from backend.services.execution_cycles import record_user_summary_request
    from backend.workflow.helpers import WorkflowTerminatedError

    state = _review_state()
    _, dispatch = _batch_pending(state)
    state.round_loop.pending_execution_review = None
    started, release = asyncio.Event(), asyncio.Event()

    async def review(*args, **kwargs):
        started.set()
        await release.wait()
        return {"control_action": "close_review", "continuation": "stage2_planning"}

    owner.pi_agent.review_execution_batch = review
    task = asyncio.create_task(batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={}))
    await asyncio.wait_for(started.wait(), 2)
    record_user_summary_request(state)
    state.status = TaskStatus.GENERATING_REPORT
    release.set()
    with pytest.raises(WorkflowTerminatedError):
        await asyncio.wait_for(task, 2)
    assert state.status == TaskStatus.GENERATING_REPORT
    assert not state.batch_reviews
    assert dispatch.review_status != "reviewed"


@pytest.mark.asyncio
async def test_cold_model_answer_keeps_exact_design_consent_through_later_readiness(owner, monkeypatch):
    from backend.models.schemas import CodeExecution
    from backend.models.schema_parts.working_memory import DesignObservation
    from backend.services.plan_versions import bind_cohort_declaration

    state = await _saved_answer(owner, "model")
    pending = state.round_loop.pending_execution_review
    bind_cohort_declaration(state, state.current_plan, {"scope": "full"}, actor="user", decision_id="approval")
    observation = DesignObservation(map_id="map", object_name="adata", measurable=True, complete=True,
        map_verified=True, samples_before=["a", "b"], samples_after=["b"], samples_removed=["a"])
    state.code_history = [CodeExecution(code="subset", dispatch_id=pending.dispatch_id, round_number=1, design_observations=[observation])]
    pending.batch["design_change"] = {"trigger": True, "undeclared_changes": [{"sample": "a"}]}
    seen, saved = [], []

    async def answer(owner, st, row, pending):
        stage = row.result_summary["validation_stage"]
        seen.append(stage)
        selected = next(opt for opt in row.question.options if opt.action.get("continuation") == "stage2_planning")
        assert bool(selected.action.get("accept_design")) == (stage == "design")
        await interaction._answer_batch_review_locked(st.id, st, row, action=selected.action)
        if stage == "readiness":
            saved.append(st.model_dump_json())
            raise asyncio.CancelledError()

    monkeypatch.setattr(batch, "_wait_for_batch_answer", answer)
    with pytest.raises(asyncio.CancelledError):
        await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={})
    assert seen == ["design", "readiness"]
    state = AnalysisState.model_validate_json(saved[-1])
    result = await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={})
    assert seen == ["design", "readiness"]
    assert result["control_action"] == "close_review"
    consent = state.batch_reviews[-1].accepted_design
    assert consent["dispatch_id"] == pending.dispatch_id
    assert consent["observations"][0]["samples_after"] == ["b"]
    assert len(state.batch_reviews) == 1


@pytest.mark.asyncio
async def test_revision_continuation_save_failure_rolls_back_state_and_graph(owner, monkeypatch):
    state = await _saved_answer(owner, "budget", grant_cycle=True)
    result = await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={})
    graph = {"planning_stage": "stage1", "plan_revision_needed": False}
    before = state.model_dump_json()
    monkeypatch.setattr(batch, "persist_review_state", AsyncMock(return_value=False))
    with pytest.raises(RuntimeError, match="plan-revision continuation"):
        await batch.apply_text_continuation(owner, state, {}, result, graph_state=graph)
    assert state.model_dump_json() == before
    assert graph == {"planning_stage": "stage1", "plan_revision_needed": False}


@pytest.mark.asyncio
async def test_readiness_model_failure_cannot_become_a_user_scientific_close(owner):
    from backend.utils.llm_client import UpstreamExhaustedError

    state = _review_state()
    pending, _ = _batch_pending(state)
    owner.pi_agent.review_execution_batch.side_effect = [
        {"control_action": "close_review", "continuation": "stage2_planning"}, {},
    ]
    with pytest.raises(UpstreamExhaustedError, match="Readiness re-review"):
        await batch._run_text_plan_batch_review(owner, state, {}, "stage1", graph_state={})
    assert not pending.decision_finalized
    assert not state.escalations
    assert not state.batch_reviews
