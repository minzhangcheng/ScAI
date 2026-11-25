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


@pytest.mark.asyncio
async def test_cold_prepare_binds_the_new_plan_and_rechecks_its_hard_wait(monkeypatch, tmp_path):
    from backend.services.gate_presentation import plan_gate_presentation_spec

    state = _state()
    monkeypatch.setattr(interaction, "workflows", {})
    first, _, _ = await _call(monkeypatch, state)
    original = first.data["instance_id"], first.data["presentation_revision"]
    assert not first.data["hard_wait"]
    state.current_plan = state.current_plan.model_copy(update={
        "id": "plan-2", "body": "New plan with a different cohort.",
        "cohort_declaration_draft": {"scope": "subset", "excluded_samples": ["s1"]},
    })
    disk = tmp_path / "session.json"
    disk.write_text(state.model_dump_json())
    restored = AnalysisState.model_validate_json(disk.read_bytes())
    assert plan_gate_presentation_spec(restored, "plan_review")[1]
    second, saved, _ = await _call(monkeypatch, restored)
    assert (second.data["instance_id"], second.data["presentation_revision"]) != original
    assert second.data["material"]["plan_id"] == second.data["plan_id"] == "plan-2"
    assert second.data["hard_wait"] and second.data["wait_seconds"] == -1
    assert not second.data["deadline_at"]
    saved.assert_awaited_once()


@pytest.mark.asyncio
async def test_offline_manual_wait_survives_the_next_live_message(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from backend.workflow.gate_protocol import publish_native_presentation

    state = _state()
    saved = publish_gate_presentation(state, "plan_review", wait_seconds=30, plan_id=state.current_plan.id)
    saved["deadline_at"] = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    monkeypatch.setattr(interaction, "workflows", {})
    first, _, _ = await _call(monkeypatch, state)
    assert first.data["wait_seconds"] == -1
    workflow = SimpleNamespace(_send_state_sync=AsyncMock())
    live = await publish_native_presentation(
        workflow, state, "plan_review", wait_seconds=30, plan_id=state.current_plan.id,
    )
    assert live["wait_seconds"] == -1 and live["timing_source"] == "offline_expired"
    assert live["deadline_at"] is None
    assert live["presentation_revision"] == first.data["presentation_revision"]
