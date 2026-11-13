"""Late consultation results settle the authoritative session, never a graph copy."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend import state as state_module
from backend.models.schemas import AnalysisState, TaskStatus
from backend.tests.test_phase3_ledger import _pending_consult_state, _BlockingLiterature
from backend.workflow.agent_nodes import text_plan_batch
from backend.workflow.helpers import WorkflowTerminatedError


@pytest.mark.asyncio
@pytest.mark.parametrize("retain_attempt", [True, False])
async def test_late_consultation_cannot_publish_old_graph_state(monkeypatch, retain_attempt):
    old, pending = _pending_consult_state()
    literature = _BlockingLiterature()
    handler = SimpleNamespace(literature_agent=literature, _pause_event=asyncio.Event())
    handler._pause_event.set()
    monkeypatch.setitem(state_module.sessions, old.id, old)
    monkeypatch.setattr(text_plan_batch, "persist_review_state", AsyncMock(return_value=True))
    save = AsyncMock(return_value=True)
    monkeypatch.setattr("backend.services.session_store.async_save_session", save)
    task = asyncio.create_task(text_plan_batch._execute_or_reuse_review_consultation(
        handler, old, pending, plan=old.current_plan, dispatch=None,
        review=dict(pending.review),
    ))
    await asyncio.wait_for(literature.started.wait(), 2)
    current = AnalysisState.model_validate(old.model_dump(mode="json"))
    current.status = TaskStatus.STOPPED
    current.initial_instruction = "New authoritative user decision"
    current.round_loop.pending_execution_review = None
    if not retain_attempt:
        current.literature_consultations = []
    monkeypatch.setitem(state_module.sessions, old.id, current)
    literature.release.set()
    with pytest.raises(WorkflowTerminatedError):
        await asyncio.wait_for(task, 2)
    assert state_module.sessions[old.id] is current
    assert current.status == TaskStatus.STOPPED
    assert current.initial_instruction == "New authoritative user decision"
    assert old.literature_consultations[0].status == "pending"
    assert literature.calls == 1
    if retain_attempt:
        assert current.literature_consultations[0].status == "cancelled"
        save.assert_awaited_once_with(old.id, current, force=True)
    else:
        save.assert_not_awaited()


@pytest.mark.asyncio
async def test_consultation_disposition_save_failure_rolls_back_only_attempt(monkeypatch):
    state, pending = _pending_consult_state()
    from backend.services.literature_ledger import allocate_consultation
    row, _ = allocate_consultation(
        state, review_id=pending.review_id, review_attempt_id=pending.batch_id,
        dispatch_id=pending.dispatch_id, plan_id=pending.plan_id,
        round_number=pending.round_number, stage=state.current_plan.stage,
        lineage_id="main", proposal_revision=pending.proposal_revision, query="markers",
    )
    monkeypatch.setitem(state_module.sessions, state.id, state)

    async def save(*args, **kwargs):
        state.initial_instruction = "Concurrent unrelated change"
        return False

    monkeypatch.setattr("backend.services.session_store.async_save_session", save)
    with pytest.raises(RuntimeError, match="disposition"):
        await text_plan_batch._settle_exact_pending_consultation(
            SimpleNamespace(), state, row, note="cancelled",
        )
    assert row.status == "pending"
    assert row.finished_at is None
    assert state.initial_instruction == "Concurrent unrelated change"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_duplicate_full_review_does_not_repeat_provider_or_mutate_pending(monkeypatch, cancel):
    from backend.tests.test_phase3_ledger import _state, _dispatch, _ConsultPI
    from backend.models.schemas import CodeExecution

    state = _state()
    dispatch = _dispatch(state)
    state.code_history = [CodeExecution(
        id="e1", code="print('ok')", output="100 cells", execution_status="succeeded",
        evidence_schema_version=2, plan_id="plan-1", dispatch_id=dispatch.dispatch_id,
        round_number=1, analysis_generation=1, cohort_generation=1,
        cohort_digest="cohort", lineage_id="main",
    )]
    literature = _BlockingLiterature()
    pi = _ConsultPI()
    handler = SimpleNamespace(pi_agent=pi, literature_agent=literature, session_id=state.id)
    monkeypatch.setitem(state_module.sessions, state.id, state)
    monkeypatch.setattr(text_plan_batch, "persist_review_state", AsyncMock(return_value=True))
    monkeypatch.setattr("backend.services.session_store.async_save_session", AsyncMock(return_value=True))

    async def review():
        return await text_plan_batch._run_text_plan_batch_review(
            handler, state, {"findings": [], "finding_records": [], "figures": []},
            "stage1", graph_state={},
        )

    first = asyncio.create_task(review())
    await asyncio.wait_for(literature.started.wait(), 2)
    before = state.model_dump(mode="json")
    with pytest.raises(text_plan_batch.ReviewConsultationBusy):
        await review()
    assert state.model_dump(mode="json") == before
    assert pi.calls == literature.calls == 1
    if cancel:
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        restored = AnalysisState.model_validate_json(state.model_dump_json())
        assert restored.literature_consultations[0].status == "cancelled"
        assert restored.claims == []
    else:
        literature.release.set()
        result = await asyncio.wait_for(first, 2)
        assert result["control_action"] == "close_review"
        assert state.literature_consultations[0].status == "completed"
        assert len(state.claims) == 1
        assert literature.calls == 1


def test_historical_appendix_does_not_inherit_active_branch_consultation_bindings():
    from backend.models.schema_parts.ledger import LiteratureConsultation
    from backend.services.report.claim_section import build_claim_appendix_data

    state = AnalysisState(user_id="u", restore_branch_id="grandchild")
    state.inherited_record_bindings = [{
        "lineage_id": "child", "round_number": 2, "dispatch_id": "child-dispatch",
    }]
    state.literature_consultations = [LiteratureConsultation(
        id="child-consult", review_id="review", review_attempt_id="attempt",
        dispatch_id="child-dispatch", plan_id="plan", round_number=2,
        lineage_id="child", attempt_index=1, query="child-only",
    )]
    state = AnalysisState.model_validate_json(state.model_dump_json())
    assert len(build_claim_appendix_data(state, "grandchild")["literature_consultations"]) == 1
    assert build_claim_appendix_data(state, "main")["literature_consultations"] == []


def test_grandchild_reload_cannot_reassess_inherited_claim_or_leak_its_relation():
    from backend.tests.test_phase3_ledger import _state, _context
    from backend.models.schemas import RoundResult
    from backend.services import claim_ledger
    from backend.services.report.claim_section import claim_projection

    state = _state()
    claim_ledger._apply_proposals(state, [{
        "claim_key": "source", "text": "Original", "status": "supported",
    }], [], context=_context())
    original = state.claims[0].model_dump(mode="json")
    for branch in ("child", "grandchild"):
        state.restore_branch_id = branch
        state.round_results.append(RoundResult(
            round_number=1, lineage_id=branch, inherited_from_lineage_id="main",
        ))
        state = AnalysisState.model_validate_json(state.model_dump_json())
        claim_ledger._apply_proposals(state, [
            {"claim_id": original["id"], "text": "Original", "status": "refuted"},
            {"claim_key": branch, "text": "Local assessment", "status": "inconclusive"},
        ], [{"from_claim": branch, "to_claim": original["id"], "relation": "depends_on"}],
            context=_context(lineage_id=branch, source_id=branch))
        assert next(item for item in state.claims if item.id == original["id"]).model_dump(mode="json") == original
        assert claim_projection(state, "main")["claim_relations"] == []
        assert any(item.to_claim == original["id"] for item in claim_projection(state, branch)["claim_relations"])


@pytest.mark.asyncio
@pytest.mark.parametrize("save_ok", [True, False])
async def test_real_capture_catalog_commit_precedes_runtime_and_retirement(monkeypatch, tmp_path, save_ok):
    from backend.tests.test_adata_checkpoint_capture import _FakeSandbox
    from backend.tests.test_phase3_ledger import _state
    from backend.models.schemas import RoundResult
    from backend.workflow.synthesis_parts import phases
    import backend.workflow.synthesis as synthesis_facade

    state = _state()
    sandbox = _FakeSandbox()
    sandbox.state_dir = tmp_path
    checkpoint = tmp_path / f"{state.id}_bioinfo_checkpoint.json"
    checkpoint.write_text("retained executor transcript")
    trace = []

    async def save(st):
        assert checkpoint.exists()
        assert len(st.adata_checkpoints) == 1
        assert st.adata_checkpoints[0].status == "available"
        assert len(st.claims) == 1 and len(st.round_results) == 1
        trace.append("commit")
        return save_ok

    async def runtime():
        assert trace == ["commit"]
        assert checkpoint.exists()
        trace.append("runtime")
        raise OSError("postcommit runtime unavailable")

    sandbox._save_session_locked = runtime
    handler = SimpleNamespace(
        state_callback=save, session_id=state.id, sandbox=sandbox,
        _build_and_save_detailed_segment=AsyncMock(), _compact_checkpoints=AsyncMock(),
    )
    ctx = {
        "state": {}, "analysis_state": state,
        "round_result": RoundResult(round_number=1, pi_summary="Committed conclusion"),
        "bioinformatics_result": {"executor_checkpoint_name": checkpoint.name},
        "claim_proposals": [{"claim_key": "c", "text": "Conclusion", "status": "inconclusive"}],
        "claim_relations": [],
    }
    phases.bind_facade(synthesis_facade)
    if save_ok:
        await phases.persist_round_result(handler, ctx, raise_on_save_error=True)
        assert trace == ["commit", "runtime"]
        assert not checkpoint.exists()
        assert len(state.claims) == len(state.round_results) == len(state.adata_checkpoints) == 1
        assert ctx["_round_state_committed"] is True
    else:
        with pytest.raises(RuntimeError, match="force-save refused"):
            await phases.persist_round_result(handler, ctx, raise_on_save_error=True)
        assert trace == ["commit"]
        assert checkpoint.exists()
        assert state.claims == state.round_results == state.adata_checkpoints == []
