import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.models.schemas import TaskStatus
from backend.services import independent_review
from backend.services.reviewer_material import compact_review_material, completion_truncated
from backend.tests.test_phase4_review_fixes import _state, _WF, _no_save


def test_oversized_descriptions_keep_all_target_ids_and_resolvable_descriptions():
    targets = [{"id": str(i), "description": "long description " * 500} for i in range(100)]
    original = {"direction_candidates": targets}
    result = json.loads(compact_review_material(original))
    assert result["descriptions_shortened"] is False
    assert list(result["description_refs"].values()) == [targets[0]["description"]]
    compacted = result["material"]["direction_candidates"]
    assert [item["id"] for item in compacted] == [item["id"] for item in targets]
    assert all(item["description"]["description_ref"] in result["description_refs"] for item in compacted)
    assert original["direction_candidates"][0]["description"].endswith("description ")
    unique = [{"id": str(i), "description": str(i) + " detail" * 1200} for i in range(40)]
    shortened = json.loads(compact_review_material({"targets": unique}))
    assert shortened["descriptions_shortened"] is True
    assert [t["id"] for t in shortened["material"]["targets"]] == [t["id"] for t in unique]
    assert compact_review_material({"source_record_ids": ["identity" * 10000]}) is None


@pytest.mark.parametrize("raw,expected", [
    ({"choices": [{"finish_reason": "length"}]}, True),
    ({"stop_reason": "end_turn"}, False),
    ({"incomplete_details": {"reason": "max_output_tokens"}}, True),
    ({"status": "completed"}, False),
    ({"status": "completed", "choices": [{"finish_reason": "content_filter"}]}, None),
    ({}, None),
])
def test_truncation_evidence_only_counts_known_stop_reasons(raw, expected):
    assert completion_truncated(SimpleNamespace(raw_response=raw)) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("errors,expected_calls,outcome", [
    ([httpx.ConnectError("unavailable")] * 2, 3, "agree"),
    ([httpx.ConnectError("unavailable")] * 3, 3, "failed"),
    ([httpx.ReadTimeout("unknown after send")], 1, "failed"),
])
async def test_only_establishment_failures_retry_and_retries_are_audited(monkeypatch, errors, expected_calls, outcome):
    monkeypatch.setattr(independent_review, "_persist", _no_save)
    state = _state(status=TaskStatus.RUNNING)
    state.independent_reviewer_enabled = True
    state.pending_gate_context["direction"] = {"instance_id": "g"}
    answer = {"outcome": "agree", "completion_truncated": False}
    call = AsyncMock(side_effect=[*errors, answer])
    wf = _WF(SimpleNamespace(model="test", review_independent_decision=call))
    args = dict(kind="direction", proposal={"action": "select"}, gate="direction", gate_instance_id="g",
                round_number=1, mandate=state.research_mandate)
    record = await independent_review.review_decision(wf, state, **args)
    assert call.await_count == expected_calls and record.outcome == outcome
    assert len(record.technical_retries) == expected_calls - 1
    record.status = "pending"  # Simulated restored persisted in-flight attempt.
    assert (await independent_review.review_decision(wf, state, **args)).status == "uncertain"
    assert call.await_count == expected_calls
    assert "replayed" in independent_review.review_disclosure(record) or "replayed" in record.stale_reason

@pytest.mark.asyncio
async def test_provider_truncation_precludes_agreement(monkeypatch):
    monkeypatch.setattr(independent_review, "_persist", _no_save)
    state = _state(status=TaskStatus.RUNNING)
    state.independent_reviewer_enabled = True
    state.pending_gate_context["direction"] = {"instance_id": "g"}
    review_call = AsyncMock(return_value={"outcome": "agree", "completion_truncated": True})
    wf = _WF(SimpleNamespace(model="test", review_independent_decision=review_call))
    record = await independent_review.review_decision(
        wf, state, kind="direction", proposal={"action": "select"}, gate="direction",
        gate_instance_id="g", round_number=1, mandate=state.research_mandate,
    )
    assert (record.completion_truncated, record.outcome) == (True, "malformed")
