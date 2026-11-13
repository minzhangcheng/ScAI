"""Dispatch admission, withdrawal and per-stage cycle accounting."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.models.schemas import (
    AnalysisPlan,
    AnalysisState,
    ResearchMandate,
    TaskStatus,
)
from backend.models.schema_parts.round_loop import PendingDispatchIntent
from backend.services.execution_cycles import (
    additional_cycles_limit,
    additional_cycles_remaining,
    additional_cycles_used,
    clear_user_summary_stop,
    record_budget_extension,
    record_dispatch,
    record_user_summary_request,
)
from backend.workflow.agent_nodes.bioinformatics_dispatch import (
    _bind_bioinformatics_dispatch_boundary,
    _execution_cache_key,
)


def _state(stage="stage1") -> AnalysisState:
    state = AnalysisState(
        user_id="u", plan_format="text", current_round=2,
        research_mandate=ResearchMandate(),
    )
    state.current_plan = AnalysisPlan(
        id=f"plan-{stage}", phase="exploration", stage=stage,
        body="# Plan", status="approved", approved_by="co_pi",
        cohort_declaration_id="cohort-1",
    )
    return state


async def _persist_true():
    return True


def _intent(dispatch_id, *, kind="initial", scope="r2:stage1") -> PendingDispatchIntent:
    stage = scope.split(":", 1)[1]
    return PendingDispatchIntent(
        dispatch_id=dispatch_id, plan_id=f"plan-{stage}",
        plan_version=f"plan-{stage}", stage=stage,
        budget_scope=scope, kind=kind,
        mandate_snapshot=ResearchMandate(),
    )


def test_initial_is_free_and_failed_additional_cycles_still_count():
    state = _state()
    initial = record_dispatch(state, intent=_intent("d0"))
    assert initial.kind == "initial"
    assert additional_cycles_used(state, budget_scope="r2:stage1") == 0

    for index in range(3):
        record = record_dispatch(
            state, intent=_intent(f"d{index + 1}", kind="additional"),
        )
        record.state = "failed"
    assert additional_cycles_used(state, budget_scope="r2:stage1") == 3
    assert additional_cycles_remaining(
        state, budget_scope="r2:stage1", mandate=ResearchMandate(),
    ) == 0

    record_budget_extension(state, budget_scope="r2:stage1", extra_cycles=2)
    assert additional_cycles_limit(
        state, budget_scope="r2:stage1", mandate=ResearchMandate(),
    ) == 5
    assert additional_cycles_remaining(
        state, budget_scope="r2:stage1", mandate=ResearchMandate(),
    ) == 2


def test_stages_and_rounds_have_independent_scopes():
    state = _state()
    record_dispatch(state, intent=_intent("stage1", scope="r2:stage1"))
    record_dispatch(
        state, intent=_intent("stage2-initial", scope="r2:stage2"),
    )
    record_dispatch(
        state,
        intent=_intent("stage2-extra", kind="additional", scope="r2:stage2"),
    )
    state.current_round = 3
    record_dispatch(
        state,
        intent=_intent("round3", scope="r3:stage1"),
    )
    assert additional_cycles_used(state, budget_scope="r2:stage1") == 0
    assert additional_cycles_used(state, budget_scope="r2:stage2") == 1
    assert additional_cycles_used(state, budget_scope="r3:stage1") == 0
    record_dispatch(
        state,
        intent=_intent("round3-extra", kind="additional", scope="r3:stage1"),
    )
    assert additional_cycles_used(state, budget_scope="r3:stage1") == 1
    assert additional_cycles_remaining(
        state, budget_scope="r2:stage1", mandate=ResearchMandate(),
    ) == 3


@pytest.mark.asyncio
async def test_budget_refused_intent_creates_no_record_or_execution():
    state = _state()
    for index in range(3):
        record = record_dispatch(
            state, intent=_intent(f"d{index}", kind="additional"),
        )
        record.state = "failed"
    intent = _intent("refused", kind="additional")
    state.round_loop.pending_text_revision_dispatch = intent
    blocked = await _bind_bioinformatics_dispatch_boundary(
        SimpleNamespace(session_id="s"), {}, state, "stage1", _persist_true,
    )
    assert blocked is not None
    assert blocked["max_steps"] == 0
    assert blocked["instruction"] == ""
    assert not any(
        record.dispatch_id == "refused"
        for record in state.round_loop.additional_execution_dispatches
    )
    assert intent.dispatch_id == "refused"


def test_dispatch_id_is_idempotent_and_cache_key_is_dispatch_scoped():
    state = _state()
    first = record_dispatch(state, intent=_intent("d1"))
    second = record_dispatch(state, intent=_intent("d1"))
    assert first is second
    key_one = _execution_cache_key(state, "stage1", "d1")
    key_two = _execution_cache_key(state, "stage1", "d2")
    assert key_one != key_two
    assert "d1" in key_one


def test_summary_cancels_active_dispatch_keeps_charge_and_clears_only_on_start():
    state = _state()
    initial = record_dispatch(state, intent=_intent("d0"))
    initial.state = "completed"
    active = record_dispatch(
        state, intent=_intent("d1", kind="additional"),
    )
    active.state = "executing"
    record_user_summary_request(state, reason="stop")
    assert active.state == "cancelled"
    assert active.result_status == "cancelled_by_user"
    assert state.round_loop.user_summary_requested is True
    assert state.round_loop.phase == "stopped"
    assert state.final_report_requested is True
    assert additional_cycles_used(state, budget_scope="r2:stage1") == 1
    # The charge is not refunded by the summary or by a later Start.
    assert clear_user_summary_stop(state) is True
    assert state.round_loop.user_summary_requested is False
    assert active.state == "cancelled"
    assert additional_cycles_used(state, budget_scope="r2:stage1") == 1
    assert clear_user_summary_stop(state) is False
