"""Read-only structured session enforcement and content detection."""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from backend.models.schemas import AnalysisPlan, AnalysisState, PlanStep, TaskStatus
from backend.services.legacy_state_sanitizer import sanitize_legacy_state
from backend.services.plan_format import (
    StructuredReadOnlyError, apply_structured_read_only, ensure_plan_writable,
    is_structured_read_only, structured_artifacts_present,
)
from backend.services.session_factory import new_session_state


def _structured_state():
    return AnalysisState(
        user_id="u",
        status=TaskStatus.WAITING_PLAN_REVIEW,
        current_plan=AnalysisPlan(
            phase="exploration", status="approved",
            steps=[PlanStep(id=1, title="legacy", method="scanpy")],
        ),
    )


def test_missing_marker_is_structured_read_only_even_when_empty():
    state = AnalysisState(user_id="u")
    assert is_structured_read_only(state) is True
    with pytest.raises(StructuredReadOnlyError):
        ensure_plan_writable(state)


def test_tampered_text_marker_does_not_upgrade_structured_artifacts():
    state = _structured_state()
    state.plan_format = "text"
    assert structured_artifacts_present(state) is True
    assert is_structured_read_only(state) is True


def test_new_text_session_is_writable_until_structured_content_appears():
    state = new_session_state(user_id="u")
    assert is_structured_read_only(state) is False
    ensure_plan_writable(state)
    state.current_plan = AnalysisPlan(
        phase="exploration",
        steps=[PlanStep(id=1, title="legacy", method="scanpy")],
    )
    assert is_structured_read_only(state) is True


def test_sanitize_withdraws_gates_and_pauses_structured_session():
    state = _structured_state()
    from backend.models.schemas import EscalationQuestion
    from backend.models.schema_parts.escalations import EscalationRequest

    state.escalations = [EscalationRequest(
        context="gate", gate="plan_review",
        question=EscalationQuestion(text="decide", options=[{"label": "a", "action": {}}]),
    )]
    state.pending_gate_context = {"plan_review": {"instance_id": "i"}}
    state.wait_input_reason = "x"
    # A simultaneous retired-foundation migration must not short-circuit the
    # read-only normalization.
    state.sandbox_state = {"stage1_foundation_v1": {"legacy": True}}
    changed = sanitize_legacy_state(state, workflow_active=False)
    assert changed is True
    assert state.status == TaskStatus.PAUSED
    assert state.pending_gate_context == {}
    assert state.escalations[0].status == "withdrawn"
    assert state.round_loop.phase == "closed"
    assert state.sandbox_state["plan_read_only_notice"]


def test_read_only_enforcement_is_idempotent_and_reports_actual_change():
    state = _structured_state()
    assert apply_structured_read_only(state) is True
    assert apply_structured_read_only(state) is False
    assert sanitize_legacy_state(state, workflow_active=False) is False


@pytest.mark.asyncio
async def test_non_owner_preflight_never_runs_mutating_loader(monkeypatch):
    from backend.services import session_store
    from backend.utils.auth import _require_session_ownership_with_loader

    calls = []

    async def loader(session_id):
        calls.append(session_id)
        raise AssertionError("the mutating loader must not run for a non-owner")

    async def owner_identity(session_id):
        return "owner"

    monkeypatch.setattr(
        session_store, "load_session_owner_identity", owner_identity,
    )
    with pytest.raises(HTTPException) as caught:
        await _require_session_ownership_with_loader(
            "session-1", "other-user", loader,
        )
    assert caught.value.status_code == 404
    assert calls == []


def test_read_only_keeps_permitted_report_generation_status():
    state = _structured_state()
    state.status = TaskStatus.GENERATING_REPORT
    assert apply_structured_read_only(state) is True
    assert state.status == TaskStatus.GENERATING_REPORT
    assert state.sandbox_state["plan_read_only_notice"]


def test_loaded_upload_only_legacy_session_can_start():
    from backend.models.schemas import TreatmentGroup
    state = AnalysisState(user_id="u", treatment_groups=[TreatmentGroup(name="A", sample_count=2)])
    assert sanitize_legacy_state(state)
    assert state.plan_format == "text"
    ensure_plan_writable(state)
    assert not sanitize_legacy_state(state)


@pytest.mark.parametrize("field,value", [
    ("current_plan", AnalysisPlan(phase="exploration", status="draft")),
    ("plan_dialogue_history", [{"comment": "planned previously"}]),
    ("current_round", 1),
])
def test_legacy_pending_history_survives_normalization_as_read_only(field, value):
    state = AnalysisState(user_id="u")
    setattr(state, field, value)
    sanitize_legacy_state(state)
    assert state.plan_format == "structured"
    with pytest.raises(StructuredReadOnlyError):
        ensure_plan_writable(state)
