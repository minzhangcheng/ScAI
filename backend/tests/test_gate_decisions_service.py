"""Pure gate-decision service: identity, context, idempotency, API shape."""
import json

import pytest
from pydantic import ValidationError

from backend.models.schemas import AnalysisState
from backend.services.gate_decisions import (
    begin_gate_context,
    gate_context,
    gate_decision_id,
    gate_kind_for_wait_gate,
    latest_gate_decision,
    mark_gate_context,
    record_gate_decision,
)


def _state():
    return AnalysisState(user_id="owner", current_round=3)


def test_record_appends_and_returns_validated_record():
    state = _state()
    record = record_gate_decision(
        state,
        gate="plan_review",
        actor="user",
        action={"action": "approve"},
        stage="stage1",
        decision_id="d1",
    )
    assert record.id == "d1"
    assert state.gate_decision_records == [record]
    assert latest_gate_decision(state, "plan_review", 3) is record


def test_idempotent_by_decision_id_returns_existing_unchanged():
    state = _state()
    first = record_gate_decision(
        state, gate="annotation", actor="timer",
        action={"accepted": "pi_labels"}, decision_id="same",
    )
    original = first.model_dump()
    second = record_gate_decision(
        state, gate="annotation", actor="user",
        action={"overrides": ["1"]}, decision_id="same",
    )
    assert second is first
    assert second.model_dump() == original
    assert len(state.gate_decision_records) == 1


def test_ensure_gate_context_preserves_zero_round():
    from backend.services.gate_decisions import ensure_gate_context

    state = _state()
    first = begin_gate_context(state, "round_acceptance", round_number=0)
    second = ensure_gate_context(state, "round_acceptance", round_number=0)
    assert second["instance_id"] == first["instance_id"]


def test_gate_decision_id_is_uuid4_retained_per_instance():
    state = _state()
    first = gate_decision_id(state, "round_acceptance")
    assert len(first) == 32 and first == first.lower()
    assert gate_decision_id(state, "round_acceptance") == first
    begin_gate_context(state, "round_acceptance", round_number=3)
    second = gate_decision_id(state, "round_acceptance")
    assert second != first


def test_context_identity_survives_json_reload_and_fresh_instance_differs():
    state = _state()
    begin_gate_context(state, "direction", round_number=3, stage="exploration")
    decision_id = gate_decision_id(state, "direction")
    reloaded = AnalysisState.model_validate_json(state.model_dump_json())
    assert gate_decision_id(reloaded, "direction") == decision_id
    assert gate_context(reloaded, "direction")["instance_id"] == (
        gate_context(state, "direction")["instance_id"]
    )
    begin_gate_context(reloaded, "direction", round_number=3, stage="exploration")
    assert gate_decision_id(reloaded, "direction") != decision_id


def test_context_snapshot_fills_only_tracked_records_of_same_instance():
    state = _state()
    context = begin_gate_context(state, "annotation", round_number=3)
    instance_id = context["instance_id"]
    record = record_gate_decision(
        state,
        gate="annotation",
        actor="user",
        action={"overrides": []},
        decision_id=gate_decision_id(state, "annotation"),
    )
    assert record.snapshot_id is None
    mark_gate_context(
        state, "annotation", instance_id=instance_id,
        snapshot_id="snap-1",
    )
    assert record.snapshot_id == "snap-1"

    begin_gate_context(state, "annotation", round_number=3)
    mark_gate_context(
        state, "annotation", instance_id=instance_id,
        snapshot_id="snap-stale",
    )
    assert record.snapshot_id == "snap-1"
    assert gate_context(state, "annotation")["snapshot_id"] is None


def test_delegation_user_is_not_downgraded_to_timer():
    state = _state()
    begin_gate_context(state, "integration", round_number=3)
    mark_gate_context(state, "integration", delegated_by="user")
    mark_gate_context(state, "integration", delegated_by="timer")
    assert gate_context(state, "integration")["delegated_by"] == "user"


def test_gate_kind_mapping_is_complete():
    assert gate_kind_for_wait_gate("round_wait") == "round_acceptance"
    assert gate_kind_for_wait_gate("direction_selection") == "direction"
    assert gate_kind_for_wait_gate("integration_selection") == "integration"
    assert gate_kind_for_wait_gate("annotation_confirmation") == "annotation"
    assert gate_kind_for_wait_gate("plan_revision") == "plan_revision"
    assert gate_kind_for_wait_gate("unknown") is None


def test_invalid_metadata_raises_instead_of_silently_dropping():
    state = _state()
    with pytest.raises(ValidationError):
        record_gate_decision(
            state, gate="not-a-gate", actor="user", action={},
        )
    assert state.gate_decision_records == []


def test_phase1_fields_are_in_public_api_dict():
    state = _state()
    record_gate_decision(
        state, gate="direction", actor="user", action={"selections": []},
        decision_id="d-api",
    )
    payload = state.to_api_dict()
    json.dumps(payload)
    assert payload["gate_decision_records"][0]["id"] == "d-api"
    assert "pending_gate_context" not in payload
    assert "research_mandate" in payload
    assert "escalations" in payload
