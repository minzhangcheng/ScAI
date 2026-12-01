from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from backend.agents.pi.research_planning import ResearchPlanningMixin
from backend.models.schema_parts.round_loop import PendingBatchReview, ReviewContinuation
from backend.models.schemas import AcceptedFoundationInventory, AdataSourceSelection
from backend.services.plan_approval import complete_text_plan_approval, prepare_plan_approval
from backend.tests.test_phase2_plan_lifecycle import _plan, _state
from backend.workflow import planning
from backend.workflow.planning_parts import dialogue


def _foundation_inventory() -> AcceptedFoundationInventory:
    return AcceptedFoundationInventory(
        inventory_id="foundation-v1-r1",
        round_number=1,
        plan_id="round1-plan",
        planning_stage="stage1",
        lineage_id="main",
        adata_checkpoint_id="checkpoint-r1",
        steps=[],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("revision", [False, True], ids=["initial-stage2", "execution-revision"])
async def test_stage2_fallback_dispatches_latest_draft_under_correct_plan_identity(revision):
    dialogue.bind_facade(planning)
    state = _state(autonomy="legacy")
    state.accepted_foundation_inventories = [_foundation_inventory()]
    state.current_round = 1
    predecessor = _plan(id="approved-plan", stage="stage2", status="approved")
    if revision:
        state.current_plan = predecessor
        state.round_loop.pending_execution_review = PendingBatchReview(
            batch_id="batch", dispatch_id="dispatch", round_number=1, budget_scope="r1:stage2",
            plan_id=predecessor.id, plan_version_text=predecessor.id, review_id="review",
        )
    else:
        state.round_loop.execution_review_continuation = ReviewContinuation(
            action="stage2_planning", review_id="stage1-close",
        )
    draft = _plan(
        id="draft-plan", stage="stage2", status="draft", body="Latest draft for Stage 2",
        deliverables=[{"id": "qc", "kind": "figure", "text": "QC panel"}],
        adata_source=AdataSourceSelection(mode="checkpoint_copy", checkpoint_id="draft-checkpoint"),
        adata_source_preparation_id="draft-preparation", bioinformatics_run_scope_id="draft-run",
        bioinformatics_settlement_scope_id="draft-settlement",
    )
    pi = ResearchPlanningMixin()
    pi.chat_without_history = AsyncMock(return_value="model reply")
    pi._safe_parse_json = Mock(return_value={
        "decision": "commit", "body": "Final plan", "cohort_declaration": {"scope": "full"},
        **({"change_explanation": "Requested analysis"} if revision else {}),
    })
    wf = SimpleNamespace(
        session_id=state.id, pi_agent=pi, _send_message=AsyncMock(),
        _send_state_sync=AsyncMock(), _report_direction_coverage_gaps=AsyncMock(),
    )
    ctx = {
        "analysis_state": state, "stage": "stage2", "existing_plan": draft,
        "dialogue_history": [{"round": 1, "plan": {"body": "Earlier proposal" + "x" * 10000 + "END-OF-DRAFT"}}],
        "round_num": 6, "finalization_reason": "max_rounds",
    }
    graph = {"analysis_state": state, "planning_stage": "stage2", "plan_revision_needed": revision}
    await dialogue.finalize_planning_dialogue(wf, ctx, graph)
    final = state.current_plan
    prompt = pi.chat_without_history.await_args.args[0]
    assert draft.body in prompt and "Earlier proposal" in prompt and "END-OF-DRAFT" not in prompt
    assert final.stage == "stage2" and final.body == "Final plan"
    assert final.deliverables == draft.deliverables
    assert final.adata_source == draft.adata_source
    assert final.adata_source_preparation_id == "draft-preparation"
    assert final.bioinformatics_run_scope_id == "draft-run"
    assert final.bioinformatics_settlement_scope_id == "draft-settlement"
    if revision:
        assert graph["plan_approved"] and final.revision_of == predecessor.id
        assert [plan.id for plan in state.plan_versions].count(predecessor.id) == 1
        assert state.round_loop.pending_execution_review is None
    else:
        assert final.revision_of is None and not graph["plan_approved"]
        prepare_plan_approval(state, final)
        complete_text_plan_approval(
            state, final, actor="user", decision_id="approve", mandate=state.research_mandate,
            planning_stage=graph["planning_stage"],
        )
        assert state.round_loop.execution_review_continuation.consumed
    intent = state.round_loop.pending_text_revision_dispatch
    assert intent.plan_id == final.id and intent.stage == "stage2"
