"""Exercise durable cold clock classifications through the public prepare route."""
from datetime import datetime, timedelta, timezone

import pytest

from backend.models.schemas import AnalysisState
from backend.routes import interaction
from backend.services.gate_decisions import gate_context, publish_gate_presentation
from backend.tests.test_gate_presentation_prepare import _call, _state


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["unverifiable", "offline_expired", "paused_zero", "no_wait", "future"])
async def test_prepare_classifies_persisted_clock_once(monkeypatch, tmp_path, case):
    state = _state()
    wait = 0 if case == "no_wait" else 30
    state.round_wait_seconds = wait
    context = publish_gate_presentation(state, "plan_review", wait_seconds=wait, plan_id=state.current_plan.id)
    revision = context["presentation_revision"]
    if case == "unverifiable":
        context["deadline_at"] = "broken"
    elif case == "offline_expired":
        context["deadline_at"] = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    elif case == "paused_zero":
        context["deadline_at"] = None
        context["paused_remaining_seconds"] = 0.0
    deadline = context["deadline_at"]
    file = tmp_path / "session.json"
    file.write_text(state.model_dump_json())
    state = AnalysisState.model_validate_json(file.read_bytes())
    monkeypatch.setattr(interaction, "workflows", {})
    first, _, _ = await _call(monkeypatch, state)
    assert first.data["prepared"]
    current = gate_context(state, "plan_review")
    if case in {"unverifiable", "offline_expired"}:
        assert current["wait_seconds"] == -1 and current["deadline_at"] is None
        if case == "unverifiable":
            assert current["timing_source"] == "unverifiable"
    else:
        assert current["presentation_revision"] == revision
        if case == "paused_zero":
            assert current["paused_remaining_seconds"] == 0 and current["deadline_at"] is None
        elif case == "future":
            assert current["deadline_at"] == deadline
        else:
            assert current["wait_seconds"] == 0
    second, saved, _ = await _call(monkeypatch, state)
    assert second.data["presentation_revision"] == first.data["presentation_revision"]
    saved.assert_not_awaited()
