"""Native presentation publication, supplement successors and prepare material."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.models.schemas import AnalysisState, TaskStatus
from backend.services.gate_decisions import (
    PRESENTATION_EXPIRED,
    begin_gate_context,
    gate_context,
    gate_presentation_remaining,
    presentation_prepared_key,
    presentation_timing_status,
    publish_gate_presentation,
)
from backend.services.gate_presentation import prepare_stopped_gate
from backend.services.gate_receipts import record_pending_answer
from backend.tests.test_gate_presentation_prepare import _call, _state


def _workflow_stub():
    saved = []

    async def sync(state, change_type, **kwargs):
        saved.append((change_type, kwargs.get("raise_on_save_error")))

    return SimpleNamespace(
        session_id="s", _send_state_sync=sync, saved=saved,
    )


def test_supplement_successor_keeps_its_frozen_window_on_reopen(monkeypatch):
    clock = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(
        "backend.services.gate_decisions._utcnow", lambda: clock,
    )
    state = AnalysisState(
        user_id="owner", status=TaskStatus.WAITING_INPUT,
        current_round=2, round_wait_seconds=60, plan_format="text",
    )
    begin_gate_context(
        state, "round_acceptance", round_number=2, stage="innovation",
    )
    first_revision = publish_gate_presentation(
        state, "round_acceptance", wait_seconds=60,
    )["presentation_revision"]
    context = gate_context(state, "round_acceptance")
    context["presentation_resolved"] = True
    context["deadline_at"] = None
    clock += timedelta(seconds=61)
    successor = publish_gate_presentation(
        state, "round_acceptance", wait_seconds=60,
        supplement_id="supp_successor",
    )

    assert successor["presentation_revision"] > first_revision
    assert gate_presentation_remaining(
        state, "round_acceptance",
    ) == pytest.approx(60.0, abs=0.01)
    assert gate_context(state, "round_acceptance")[
        "presentation_supplement_id"
    ] == "supp_successor"

    restored = AnalysisState.model_validate_json(state.model_dump_json())
    reopened, created = prepare_stopped_gate(restored, "round_acceptance")
    assert created is False
    assert reopened["presentation_revision"] == successor[
        "presentation_revision"
    ]
    assert reopened["deadline_at"] == successor["deadline_at"]

    # The successor's id is part of the idempotency key: a different
    # supplement (or none) is a different presentation.
    assert presentation_prepared_key(
        gate="round_acceptance", wait_seconds=60,
        supplement_id="supp_successor",
    ) != presentation_prepared_key(
        gate="round_acceptance", wait_seconds=60,
    )


@pytest.mark.asyncio
async def test_publish_native_presentation_saves_before_returning(monkeypatch):
    from backend.workflow.gate_protocol import publish_native_presentation

    state = AnalysisState(
        user_id="owner", status=TaskStatus.WAITING_INPUT,
        current_round=1, round_wait_seconds=30, plan_format="text",
    )
    begin_gate_context(
        state, "direction", round_number=1, stage="exploration",
    )
    workflow = _workflow_stub()

    identity = await publish_native_presentation(
        workflow, state, "direction",
        wait_seconds=30, change_type="waiting_input",
    )

    assert workflow.saved == [("waiting_input", True)]
    assert identity["instance_id"] == gate_context(
        state, "direction",
    )["instance_id"]
    assert identity["presentation_revision"] == 1
    assert identity["state_version"] == state.state_version
    assert identity["lineage_id"] == "main"


@pytest.mark.asyncio
async def test_first_live_entry_after_restart_makes_an_expired_clock_manual():
    from backend.workflow.gate_protocol import publish_native_presentation

    state = AnalysisState(
        user_id="owner", status=TaskStatus.WAITING_INPUT,
        current_round=2, round_wait_seconds=30, plan_format="text",
    )
    begin_gate_context(
        state, "round_acceptance", round_number=2, stage="innovation",
    )
    publish_gate_presentation(
        state, "round_acceptance", wait_seconds=30,
    )
    gate_context(state, "round_acceptance")["deadline_at"] = (
        datetime.now(timezone.utc) - timedelta(minutes=5)
    ).isoformat()
    assert presentation_timing_status(
        state, "round_acceptance",
    ) == PRESENTATION_EXPIRED
    workflow = _workflow_stub()

    identity = await publish_native_presentation(
        workflow, state, "round_acceptance", wait_seconds=30,
    )

    context = gate_context(state, "round_acceptance")
    assert context["timing_source"] == "offline_expired"
    assert context["wait_seconds"] == -1
    assert context["deadline_at"] is None
    assert identity["wait_seconds"] == -1


@pytest.mark.asyncio
async def test_cold_prepare_returns_material_and_version(monkeypatch):
    state = _state()
    monkeypatch.setattr("backend.routes.interaction.workflows", {})

    response, save, _ = await _call(monkeypatch, state)

    data = response.data
    assert data["prepared"] is True
    assert data["gate"] == "plan_review"
    assert data["identity_gate"] == "plan_review"
    assert data["state_version"] == state.state_version
    assert data["lineage_id"] == "main"
    material = data["material"]
    assert material["plan_id"] == "plan-1"
    assert material["plan_body"] == "Do the thing."
    assert material["instance_id"] == data["instance_id"]
    assert material["presentation_revision"] == data["presentation_revision"]
    assert material["state_version"] == data["state_version"]
    save.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False])
async def test_prepare_freezes_a_received_answer(monkeypatch, live):
    state = _state()
    presentation = publish_gate_presentation(
        state, "plan_review", wait_seconds=30, plan_id="plan-1",
    )
    record_pending_answer(
        state,
        "plan_review",
        instance_id=presentation["instance_id"],
        presentation_revision=presentation["presentation_revision"],
        digest="digest-1",
        text="looks good",
    )
    if live:
        monkeypatch.setattr(
            "backend.routes.interaction.workflows", {"s": MagicMock()},
        )
    else:
        monkeypatch.setattr("backend.routes.interaction.workflows", {})

    response, save, _ = await _call(monkeypatch, state)

    data = response.data
    assert data["instance_id"] == presentation["instance_id"]
    assert data["presentation_revision"] == presentation[
        "presentation_revision"
    ]
    assert data["deadline_at"] == presentation["deadline_at"]
    assert data["answer_state"] == "answer_received"
    assert data["resume_required"] is (not live)
    assert data["created"] is False
    save.assert_not_awaited()
