"""0.68.9: checklist errors are corrected once, then fail visibly."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from backend.agents.bioinformatics_agent import BioinformaticsAgent
from backend.agents.bioinformatics.planning import PlanGenerationFailure
from backend.models.schema_parts.session import (
    MAX_PLAN_DELIVERABLES,
    PLAN_DELIVERABLE_TEXT_LIMIT,
    PlanChecklistEdit,
)


def _agent(responses):
    provider = MagicMock()
    provider.get_model.return_value = "test-model"
    provider.get_system_prompt.return_value = "system"
    provider.get_temperature.return_value = 0.3
    provider.get_vision_setting.return_value = False
    provider.get_llm_client.return_value = MagicMock()
    agent = BioinformaticsAgent(settings_provider=provider, sandbox=None)
    agent.session_id = "test-session"
    agent._call_planning_llm = AsyncMock(side_effect=responses)
    return agent


def _items(count, *, text="Figure one"):
    return [
        {"id": f"d{index}", "kind": "figure", "text": text}
        for index in range(count)
    ]


def _payload(items=None):
    data = {
        "body": "# Plan\n\nQC and annotate.",
        "cohort_declaration": {
            "scope": "full",
            "excluded_samples": [],
            "excluded_groups": [],
            "regrouping": None,
            "subset_rule": None,
        },
    }
    if items is not None:
        data["deliverables"] = items
    return json.dumps(data)


@pytest.mark.asyncio
async def test_first_round_checklist_error_is_corrected_with_the_count():
    agent = _agent([_payload(_items(MAX_PLAN_DELIVERABLES + 1)), _payload(_items(3))])
    payload = await agent._call_text_plan_json(
        "prompt", phase="exploration", planning_stage="stage1", revision=False,
    )
    assert len(payload["deliverables"]) == 3
    correction = agent._call_planning_llm.await_args_list[1].args[0]
    assert "at most 20 items" in correction


@pytest.mark.asyncio
async def test_checklist_structural_error_twice_fails_the_plan():
    agent = _agent([
        _payload(_items(MAX_PLAN_DELIVERABLES + 1)),
        _payload(_items(MAX_PLAN_DELIVERABLES + 1)),
    ])
    with pytest.raises(PlanGenerationFailure, match="at most 20 items"):
        await agent._call_text_plan_json(
            "prompt", phase="exploration", planning_stage="stage1", revision=False,
        )


@pytest.mark.asyncio
async def test_only_over_long_text_is_clamped_after_the_correction():
    long_text = "Keep this commitment. " * 80
    agent = _agent([
        _payload([{"id": "d1", "kind": "figure", "text": long_text}]),
        _payload([{"id": "d1", "kind": "figure", "text": long_text}]),
    ])
    payload = await agent._call_text_plan_json(
        "prompt", phase="exploration", planning_stage="stage1", revision=False,
    )
    delivered = payload["deliverables"][0]["text"]
    assert len(delivered) <= PLAN_DELIVERABLE_TEXT_LIMIT
    assert delivered.endswith("\u2026")
    correction = agent._call_planning_llm.await_args_list[1].args[0]
    assert "500" in correction


@pytest.mark.asyncio
async def test_duplicate_ids_are_never_accepted():
    duplicate = [
        {"id": "same", "kind": "figure", "text": "a"},
        {"id": "same", "kind": "table", "text": "b"},
    ]
    agent = _agent([_payload(duplicate), _payload(duplicate)])
    with pytest.raises(PlanGenerationFailure, match="duplicate deliverable id"):
        await agent._call_text_plan_json(
            "prompt", phase="exploration", planning_stage="stage1", revision=False,
        )


def test_user_checklist_edit_stays_strict():
    with pytest.raises(ValidationError):
        PlanChecklistEdit(
            type="edit_plan_deliverables",
            plan_id="plan-1",
            deliverables=_items(MAX_PLAN_DELIVERABLES + 1),
        )
    with pytest.raises(ValidationError):
        PlanChecklistEdit(
            type="edit_plan_deliverables",
            plan_id="plan-1",
            deliverables=[{
                "id": "d1", "kind": "figure",
                "text": "x" * (PLAN_DELIVERABLE_TEXT_LIMIT + 1),
            }],
        )


@pytest.mark.asyncio
async def test_correction_lists_every_checklist_error():
    """One correction round must name all violations, not just the first."""
    bad = _items(MAX_PLAN_DELIVERABLES + 1)
    bad[0] = {"id": "d0", "kind": "video", "text": ""}
    bad[1] = {"id": "d1", "kind": "figure", "text": "x" * (PLAN_DELIVERABLE_TEXT_LIMIT + 40)}
    bad[2] = {"id": "d2", "kind": "figure", "text": "dup"}
    bad[3] = {"id": "d2", "kind": "table", "text": "dup"}
    agent = _agent([_payload(bad), _payload(_items(3))])
    payload = await agent._call_text_plan_json(
        "prompt", phase="exploration", planning_stage="stage1", revision=False,
    )
    assert len(payload["deliverables"]) == 3
    correction = agent._call_planning_llm.await_args_list[1].args[0]
    assert "at most 20 items" in correction
    assert "invalid kind 'video'" in correction
    assert "text is empty" in correction
    assert "limit 500" in correction
    assert "duplicate deliverable id: d2" in correction
