"""Ownerless questions cannot start a countdown through a queue shortcut."""
import pytest

from backend.models.schemas import EscalationRequest
from backend.services.escalations import enqueue_escalation, promote_queued_escalation
from backend.tests.test_phase4_review_fixes import _state, _question


@pytest.mark.parametrize("entry", ["new", "duplicate", "direct"])
def test_no_owner_keeps_row_queued_without_starting_its_clock(entry):
    state = _state()
    row = EscalationRequest(
        id="future", context="gate", gate="plan_review", gate_instance_id="absent-owner",
        question=_question(), status="queued", soft_timeout_seconds=30,
    )
    if entry != "new":
        state.escalations = [row]
    if entry == "direct":
        assert promote_queued_escalation(state, "plan_review", "absent-owner") is None
    else:
        enqueue_escalation(state, row if entry == "new" else row.model_copy(deep=True))
    assert len(state.escalations) == 1
    assert state.escalations[0].status == "queued"
    assert state.escalations[0].deadline_at is None
