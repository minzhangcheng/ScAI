"""A ticked Chat plan step is persisted when it happens (D7)."""

import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from backend.config import ensure_session_dirs, get_session_plans
from backend.models.schemas import AnalysisState
from backend.routes.chat_parts.delegation import _build_execution_context
from backend.routes.chat_parts.reviews import ChatReviewCallbacks, run_reviewed_analysis
from backend.services import plan_book
from backend.services.session_store import async_save_session, ensure_session_loaded
from backend.state import sessions


def _execution(number, used):
    return {
        "status": "completed", "steps_executed": used,
        "findings": [f"finding-{number}"],
        "attempt_execution_ids": [f"e-{number}"],
        "code_history": [{"id": f"e-{number}", "code": f"code_{number}()", "error": None}],
        "analysis_log": [{"id": f"log-{number}", "step_number": number,
                          "step_type": "execute_code", "execution_id": f"e-{number}"}],
    }


def _run_fixture(session_id):
    state = AnalysisState(id=session_id, user_id="owner")
    pi = SimpleNamespace(
        review_chat_execution=AsyncMock(return_value={"decision": "accept"})
    )
    provider = SimpleNamespace(get_model=lambda name: "model")
    send = AsyncMock()
    callbacks = ChatReviewCallbacks(state, provider, pi, send, AsyncMock(), None)
    agent = SimpleNamespace(run_autonomous_analysis=AsyncMock())
    return state, agent, callbacks, send


async def _tick_first_step(agent, state_arg, kwargs):
    doc = plan_book.get_plan_doc(state_arg, kwargs["plan_doc_key"])
    plan_book.tick(doc, 1, "done", "ok")
    await agent.plan_published_callback("tick", plan_key=doc.key)
    return doc


async def _publish_tick(agent, state, plan_key):
    doc = plan_book.get_plan_doc(state, plan_key)
    plan_book.tick(doc, 1, "done", "ok")
    await agent.plan_published_callback("tick", plan_key=doc.key)


@pytest.mark.asyncio
async def test_chat_tick_reaches_render_and_persist():
    session_id = "chat-tick-publish"
    ensure_session_dirs(session_id)
    state, agent, callbacks, send = _run_fixture(session_id)
    inside_tick = [False]
    observed = []

    async def persist():
        doc = state.plan_docs[-1]
        path = get_session_plans(session_id) / f"{doc.key}.md"
        observed.append(
            (inside_tick[0], "- [x] 1." in path.read_text(encoding="utf-8"))
        )

    async def callback_then_release(state_arg, instruction, **kwargs):
        # Tick first, then let the test observe whether the publication
        # itself flushed the state before the executor returned.
        doc = plan_book.get_plan_doc(state_arg, kwargs["plan_doc_key"])
        plan_book.tick(doc, 1, "done", "ok")
        inside_tick[0] = True
        try:
            await agent.plan_published_callback("tick", plan_key=doc.key)
        finally:
            inside_tick[0] = False
        return _execution(1, 1)

    agent.run_autonomous_analysis.side_effect = callback_then_release
    await run_reviewed_analysis(
        state=state, instruction="Compare observed programs", bio_agent=agent,
        reviews=callbacks, persist=persist, collect_figures=lambda scopes: [],
        execution_context=_build_execution_context,
        plan="- Score programs\n- Plot UMAP",
        request="Compare observed programs",
    )

    assert any(inside and checked for inside, checked in observed), observed
    tick_events = [
        call.args[1] for call in send.await_args_list
        if len(call.args) > 1 and call.args[0] == "plan_updated"
        and call.args[1].get("change") == "tick"
    ]
    assert tick_events and tick_events[0]["key"] == state.plan_docs[-1].key


@pytest.mark.asyncio
async def test_chat_tick_survives_reload_and_orphan_sweep():
    session_id = "chat-tick-reload"
    ensure_session_dirs(session_id)
    state, agent, callbacks, _send = _run_fixture(session_id)

    async def persist():
        await async_save_session(session_id, state, force=True)

    async def fake_run(state_arg, instruction, **kwargs):
        await _tick_first_step(agent, state_arg, kwargs)
        return _execution(1, 1)

    agent.run_autonomous_analysis.side_effect = fake_run
    await run_reviewed_analysis(
        state=state, instruction="Compare observed programs", bio_agent=agent,
        reviews=callbacks, persist=persist, collect_figures=lambda scopes: [],
        execution_context=_build_execution_context,
        plan="- Score programs\n- Plot UMAP",
        request="Compare observed programs",
    )
    chat_key = state.plan_docs[-1].key

    sessions.pop(session_id, None)
    loaded = await ensure_session_loaded(session_id)
    try:
        assert loaded is not None
        doc = plan_book.get_plan_doc(loaded, chat_key)
        assert doc is not None and doc.status == "finished"
        steps = plan_book.parse_steps(doc.markdown)
        assert steps[0].checked is True
        assert "Not run" not in "".join(steps[0].lines)
        assert all(
            "Not run" in "".join(step.lines) for step in steps[1:]
        ), [step.lines for step in steps[1:]]
    finally:
        sessions.pop(session_id, None)
