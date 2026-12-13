"""Supplementary-analysis side plans (``supp-NNN``) live with the run."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from backend.services import plan_book, supp_plans
from backend.workflow.core_parts import supplementary
from backend.tests.test_supplementary_request_persistence import (
    _capture_and_settle,
    _queued_state,
    _supplementary_workflow,
)


@pytest.mark.parametrize("tasks,expected", [
    (["Score programs", " ", "Plot UMAP"], ["Score programs", "Plot UMAP"]),
    ([], []),
    ([None, ""], []),
])
def test_supp_plan_markdown(tasks, expected):
    text = supp_plans.supp_plan_markdown(tasks, request="compare donors")
    if not expected:
        assert text == ""
    else:
        assert text.startswith(
            "# Supplementary analysis\n\nRequest: compare donors"
        )
        steps = plan_book.parse_steps(plan_book.normalize_plan_markdown(text))
        assert [s.title for s in steps] == expected


@pytest.mark.asyncio
async def test_supplementary_run_ticks_and_finishes_its_plan(monkeypatch):
    state = _queued_state()
    workflow = _supplementary_workflow(
        state, {"bioinformatics_tasks": ["Score programs", "Plot UMAP"]}, AsyncMock())
    workflow._publish_plan_update = AsyncMock()
    monkeypatch.setattr(
        "backend.services.session_store.async_save_session", AsyncMock())
    monkeypatch.setattr(
        "backend.workflow.adata_checkpoint_hooks.capture_and_persist_boundary",
        _capture_and_settle,
    )

    await supplementary._run_supplementary_analysis(
        workflow, state, "supp-request", "round")

    doc = state.plan_docs[-1]
    assert doc.key == "supp-001" and doc.stage == "supp" and doc.status == "finished"
    assert state.active_plan_key != doc.key
    kwargs = workflow.bioinformatics_agent.run_autonomous_analysis.await_args.kwargs
    assert kwargs["plan_doc_key"] == "supp-001" and kwargs["run_kind"] == "supplementary"
    record = state.sandbox_state["supplementary_requests_v1"]["supp-request"]
    assert record["plan_key"] == "supp-001"
    changes = [c.args[2] for c in workflow._publish_plan_update.await_args_list]
    assert changes == ["created", "finished"]


@pytest.mark.asyncio
async def test_cancelled_supplementary_plan_is_saved_finished_before_event(monkeypatch):
    state = _queued_state()
    workflow = _supplementary_workflow(
        state, {"bioinformatics_tasks": ["Score programs"]}, AsyncMock())
    workflow.bioinformatics_agent.run_autonomous_analysis.side_effect = (
        asyncio.CancelledError()
    )
    events = []

    async def save(_sid, saved_state, **_kw):
        docs = [d for d in saved_state.plan_docs if d.stage == "supp"]
        events.append(("save", docs[-1].status if docs else None))

    async def publish(_state, doc, change):
        events.append(("publish", change))

    workflow._publish_plan_update = AsyncMock(side_effect=publish)
    monkeypatch.setattr("backend.services.session_store.async_save_session", save)

    with pytest.raises(asyncio.CancelledError):
        await supplementary._run_supplementary_analysis(
            workflow, state, "supp-request", "round")

    record = state.sandbox_state["supplementary_requests_v1"]["supp-request"]
    assert record["status"] == "interrupted"
    assert events.index(("save", "finished")) < events.index(("publish", "finished"))


@pytest.mark.asyncio
async def test_no_bioinformatics_tasks_creates_no_plan(monkeypatch):
    state = _queued_state()
    workflow = _supplementary_workflow(state, {}, AsyncMock())
    workflow._publish_plan_update = AsyncMock()
    monkeypatch.setattr(
        "backend.services.session_store.async_save_session", AsyncMock())
    monkeypatch.setattr(
        "backend.workflow.adata_checkpoint_hooks.capture_and_persist_boundary",
        _capture_and_settle,
    )
    await supplementary._run_supplementary_analysis(
        workflow, state, "supp-request", "round")
    assert not any(d.stage == "supp" for d in state.plan_docs)
