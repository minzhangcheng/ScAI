"""Tests for the text-plan drafting and PI decision contracts (P2 B3)."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.agents.bioinformatics import planning as planning_module
from backend.agents.bioinformatics import shared as bio_shared
from backend.agents.bioinformatics import text_planning as text_planning_module
from backend.agents.bioinformatics.planning import PlanningMixin
from backend.agents.bioinformatics.text_planning import TextPlanningMixin
from backend.agents.bioinformatics_agent import BioinformaticsAgent
from backend.agents.pi.text_plan import TextPlanMixin
from backend.agents.pi.text_plan_response import (
    normalize_end_check,
    normalize_plan_change_decision,
    normalize_text_plan_review,
)
from backend.agents.pi_agent import PIAgent
from backend.constants import PROFILED_OBJECTS_KEY
from backend.models.schemas import AnalysisState, DataFile
from backend.services.bulk_input_profile import ensure_bulk_input_profiles
from backend.utils.llm_client import UpstreamExhaustedError


def _make_bio_agent() -> BioinformaticsAgent:
    provider = MagicMock()
    provider.get_model.return_value = "test-model"
    provider.get_system_prompt.return_value = "system"
    provider.get_temperature.return_value = 0.3
    provider.get_vision_setting.return_value = False
    provider.get_llm_client.return_value = MagicMock()
    agent = BioinformaticsAgent(settings_provider=provider, sandbox=None)
    agent.session_id = "test-session"
    return agent


def _make_pi_agent() -> PIAgent:
    provider = MagicMock()
    provider.get_model.return_value = "test/model"
    provider.get_system_prompt.return_value = ""
    provider.get_temperature.return_value = 0.3
    provider.get_llm_client.return_value = MagicMock()
    agent = PIAgent(settings_provider=provider)
    agent.set_session("test-session")
    return agent


def _make_state() -> AnalysisState:
    return AnalysisState(user_id="test-user")


def test_mixins_are_composed_into_agents():
    assert issubclass(BioinformaticsAgent, TextPlanningMixin)
    assert issubclass(PIAgent, TextPlanMixin)


@pytest.mark.parametrize("value, allow_return, expected", [
    ({"decision": "return", "comments": "c"}, False, "approve"),
    ({"decision": "edit", "markdown": ""}, True, "approve"),
    ({"decision": "nonsense"}, True, "return"),
    ({"decision": "edit", "markdown": "1. A"}, True, "edit"),
    ({"decision": "approve", "markdown": "ignored"}, True, "approve"),
    ({"decision": "RETURN"}, True, "return"),
])
def test_normalize_text_plan_review_rewrites(value, allow_return, expected):
    result = normalize_text_plan_review(value, allow_return=allow_return)

    assert result["decision"] == expected
    assert isinstance(result.get("markdown", ""), str)
    assert isinstance(result.get("comments", ""), str)


def test_normalize_text_plan_review_prefixes_blocked_return_comment():
    result = normalize_text_plan_review(
        {"decision": "return", "comments": "the plan is vague"}, allow_return=False
    )

    assert result["decision"] == "approve"
    assert result["comments"].startswith("[return not allowed; approved]")
    assert "the plan is vague" in result["comments"]


def test_normalize_text_plan_review_keeps_pi_adata_source():
    result = normalize_text_plan_review(
        {"decision": "approve", "adata_source": {"mode": "current"}},
        allow_return=True,
    )
    omitted = normalize_text_plan_review({"decision": "approve"}, allow_return=True)

    assert result["adata_source"].mode == "current"
    assert "adata_source" not in omitted


@pytest.mark.parametrize("value, allow_change, expected", [
    ({"decision": "accept"}, True, "accept"),
    ({"decision": "edit", "pending_markdown": "1. B"}, True, "edit"),
    ({"decision": "edit", "pending_markdown": ""}, True, "accept"),
    ({"decision": "nonsense"}, True, "reject"),
    ({"decision": "accept"}, False, "reject"),
    ({"decision": "edit", "pending_markdown": "1. B"}, False, "reject"),
    ({"decision": "escalate"}, False, "escalate"),
])
def test_normalize_plan_change_decision_rewrites(value, allow_change, expected):
    result = normalize_plan_change_decision(value, allow_change=allow_change)

    assert result["decision"] == expected
    assert isinstance(result.get("pending_markdown", ""), str)
    assert isinstance(result.get("guidance", ""), str)


def test_normalize_plan_change_decision_blocks_change_at_revision_cap():
    result = normalize_plan_change_decision(
        {"decision": "accept", "pending_markdown": "1. B"},
        allow_change=False,
    )

    assert result["decision"] == "reject"
    assert result["guidance"].startswith("Revision limit reached.")


@pytest.mark.parametrize("value, expected", [
    ({"decision": "continue", "new_steps": "1. X", "note": "n"}, "continue"),
    ({"decision": "accept"}, "accept"),
    ({"decision": "nonsense"}, "accept"),
    ({"decision": "CONTINUE"}, "continue"),
    ({}, "accept"),
])
def test_normalize_end_check_accepts_only_continue(value, expected):
    result = normalize_end_check(value)

    assert result["decision"] == expected
    assert isinstance(result.get("new_steps", ""), str)
    assert isinstance(result.get("note", ""), str)


def test_normalize_end_check_numbers_list_steps():
    result = normalize_end_check(
        {"decision": "continue", "new_steps": ["GSEA", " ", "Trajectory"]}
    )
    assert result["new_steps"] == "1. GSEA\n2. Trajectory"


def test_steps_text_strips_list_markers():
    result = normalize_end_check(
        {
            "decision": "continue",
            "new_steps": ["- [ ] QC", "- [x] DE", "* GSEA", "2) Trajectory", "3. Velocity"],
        }
    )
    assert result["new_steps"] == "1. QC\n2. DE\n3. GSEA\n4. Trajectory\n5. Velocity"


def test_normalize_plan_change_decision_numbers_list_steps():
    result = normalize_plan_change_decision(
        {"decision": "edit", "pending_markdown": ["Run DE", "Run GSEA"]},
        allow_change=True,
    )
    assert result["decision"] == "edit"
    assert result["pending_markdown"] == "1. Run DE\n2. Run GSEA"


@pytest.mark.asyncio
async def test_draft_text_plan_retries_once_then_raises():
    agent = _make_bio_agent()
    agent._call_planning_llm = AsyncMock(
        side_effect=["no list here", "still nothing"]
    )

    with pytest.raises(UpstreamExhaustedError) as caught:
        await agent.draft_text_plan(
            _make_state(),
            stage="full",
            phase="exploration",
            pi_tasks=["QC the data"],
            overview="Explore the data",
        )

    assert agent._call_planning_llm.await_count == 2
    assert caught.value.failure_kind == "parse_error"
    assert caught.value.agent_name == "bioinformatics"
    first_prompt = agent._call_planning_llm.call_args_list[0].args[0]
    second_prompt = agent._call_planning_llm.call_args_list[1].args[0]
    assert second_prompt != first_prompt
    assert "checklist" in second_prompt.lower()


@pytest.mark.asyncio
async def test_draft_text_plan_success_on_retry():
    agent = _make_bio_agent()
    agent._call_planning_llm = AsyncMock(
        side_effect=["no list", "## Steps\n1. Inspect the loaded object"]
    )

    text = await agent.draft_text_plan(
        _make_state(),
        stage="full",
        phase="exploration",
        pi_tasks=["QC the data"],
        overview="Explore the data",
    )

    assert "Inspect the loaded object" in text
    assert agent._call_planning_llm.await_count == 2


@pytest.mark.asyncio
async def test_draft_text_plan_returns_first_valid_response():
    agent = _make_bio_agent()
    response = "# Plan\nGoal: g\n## Steps\n1. A\n2. B"
    agent._call_planning_llm = AsyncMock(return_value=response)

    text = await agent.draft_text_plan(
        _make_state(),
        stage="stage1",
        phase="exploration",
        pi_tasks=["QC the data"],
        overview="Explore the data",
    )

    assert text == response
    assert agent._call_planning_llm.await_count == 1
    prompt = agent._call_planning_llm.call_args.args[0]
    assert "Do NOT output JSON" in prompt
    assert "figure_requirements" in prompt
    assert "## Revisions" in prompt
    assert prompt.rstrip().endswith("Respond in English only.")


@pytest.mark.asyncio
async def test_draft_text_plan_revision_attaches_frozen_steps():
    agent = _make_bio_agent()
    agent._call_planning_llm = AsyncMock(return_value="2. New downstream step")

    text = await agent.draft_text_plan(
        _make_state(),
        stage="stage2",
        phase="innovation",
        pi_tasks=["Run DE"],
        overview="Compare groups",
        history_text="Round 1 plan",
        feedback="Use Wilcoxon",
        current_markdown="## Steps\n- [x] 1. QC\n- [ ] 2. Old step",
        frozen_markdown="## Steps\n- [x] 1. QC\n  - **Done** · cells 1–3",
    )

    assert text == "2. New downstream step"
    prompt = agent._call_planning_llm.call_args.args[0]
    assert "1. QC" in prompt
    assert "2. Old step" in prompt
    assert "new unexecuted steps" in prompt
    assert "start at 2" in prompt
    assert "Wilcoxon" in prompt or "wilcoxon" in prompt.lower()
    assert "Round 1 plan" in prompt


@pytest.mark.asyncio
async def test_review_text_plan_parses_json():
    agent = _make_pi_agent()
    agent.chat_without_history = AsyncMock(
        return_value=json.dumps(
            {"decision": "edit", "markdown": "1. X", "comments": "c"}
        )
    )

    result = await agent.review_text_plan(
        _make_state(),
        plan_markdown="# P\n## Steps\n1. A",
        stage="stage1",
        allow_return=True,
    )

    assert result == {"decision": "edit", "markdown": "1. X", "comments": "c"}
    call = agent.chat_without_history.call_args
    assert call.kwargs["cache_prefix"]
    assert call.args[0].startswith(call.kwargs["cache_prefix"])
    assert call.args[0].rstrip().endswith("Respond in English only.")


@pytest.mark.asyncio
async def test_review_text_plan_parse_error_raises():
    agent = _make_pi_agent()
    agent.chat_without_history = AsyncMock(return_value="The plan looks fine.")

    with pytest.raises(UpstreamExhaustedError) as caught:
        await agent.review_text_plan(
            _make_state(),
            plan_markdown="# P\n## Steps\n1. A",
            stage="stage1",
            allow_return=False,
        )

    assert caught.value.failure_kind == "parse_error"
    assert caught.value.agent_name == "pi"


@pytest.mark.asyncio
async def test_decide_plan_change_uses_normalizer():
    agent = _make_pi_agent()
    agent.chat_without_history = AsyncMock(
        return_value=json.dumps(
            {"decision": "accept", "pending_markdown": "1. B", "guidance": ""}
        )
    )

    result = await agent.decide_plan_change(
        _make_state(),
        plan_markdown="# P\n## Steps\n- [x] 1. A\n- [ ] 2. B",
        reason="The data lacks spliced layers",
        proposal="1. Use DPT instead",
        allow_change=False,
    )

    assert result["decision"] == "reject"
    assert result["guidance"].startswith("Revision limit reached.")
    prompt = agent.chat_without_history.call_args.args[0]
    assert "DPT" in prompt
    assert "escalate" in prompt


@pytest.mark.asyncio
async def test_end_of_run_check_parses_json():
    agent = _make_pi_agent()
    agent.chat_without_history = AsyncMock(
        return_value=json.dumps(
            {"decision": "continue", "new_steps": "1. Add a figure", "note": "missing figure"}
        )
    )

    result = await agent.end_of_run_check(
        _make_state(),
        plan_markdown="# P\n## Steps\n- [x] 1. A\n- [ ] 2. B",
        findings=["C3 expands in the treated group"],
        observations=[{"severity": "advise", "detail": "UMAP missing"}],
    )

    assert result == {
        "decision": "continue",
        "new_steps": "1. Add a figure",
        "note": "missing figure",
    }
    prompt = agent.chat_without_history.call_args.args[0]
    assert "C3 expands" in prompt
    assert "UMAP missing" in prompt
    assert "at most 5" in prompt


@pytest.mark.asyncio
async def test_interpret_user_plan_feedback_reuses_feedback_normalizer():
    agent = _make_pi_agent()
    agent.chat_without_history = AsyncMock(
        return_value=json.dumps(
            {
                "intent": "modify",
                "action": "revise_with_bioinfo",
                "guidance_for_bioinfo": "Add a comparison",
            }
        )
    )

    result = await agent.interpret_user_plan_feedback(
        user_input="Please add a comparison",
        plan_markdown="# P\n## Steps\n1. A",
    )

    assert result["action"] == "revise_with_bioinfo"
    assert result["guidance_for_bioinfo"] == "Add a comparison"


@pytest.mark.asyncio
async def test_interpret_user_plan_feedback_falls_back_to_user_input():
    agent = _make_pi_agent()
    agent.chat_without_history = AsyncMock(return_value="{}")

    result = await agent.interpret_user_plan_feedback(
        user_input="Add a sensitivity analysis",
        plan_markdown="# P\n## Steps\n1. A",
    )

    assert result["action"] == "revise_with_bioinfo"
    assert result["guidance_for_bioinfo"] == "Add a sensitivity analysis"


# --- Fix round 1: prompt blocks must be shared, not copied ------------------


def _make_state_with_profiles(tmp_path) -> AnalysisState:
    path = tmp_path / "bulk.csv"
    path.write_text(
        "feature,control_1,treated_1,note\nA,1,2,x\nB,3.5,-1,y\n",
        encoding="utf-8",
    )
    state = AnalysisState(
        id="text-plan-shared",
        user_id="test-user",
        current_round=1,
        data_files=[DataFile(
            id="bulk-file",
            filename="bulk.csv",
            file_path=str(path),
            data_type="bulk RNA-seq",
            section="sequencing",
        )],
    )
    state.bulk_input_profiles = ensure_bulk_input_profiles(state)
    state.sandbox_state = {PROFILED_OBJECTS_KEY: ["adata"]}
    return state


def test_text_planning_mixin_precedes_planning_mixin():
    mro = BioinformaticsAgent.__mro__

    assert mro.index(TextPlanningMixin) < mro.index(PlanningMixin)


def test_prompt_blocks_are_shared_between_the_two_planners():
    assert (
        planning_module.build_bulk_profile_block
        is bio_shared.build_bulk_profile_block
    )
    assert (
        planning_module.build_loaded_objects_block
        is bio_shared.build_loaded_objects_block
    )
    assert (
        text_planning_module.build_bulk_profile_block
        is bio_shared.build_bulk_profile_block
    )
    assert (
        text_planning_module.build_loaded_objects_block
        is bio_shared.build_loaded_objects_block
    )
    assert not hasattr(text_planning_module, "_bulk_input_note")
    assert not hasattr(text_planning_module, "_loaded_objects_note")


def test_shared_loaded_objects_block_keeps_the_sample_count_warning(tmp_path):
    state = _make_state_with_profiles(tmp_path)

    note = bio_shared.build_loaded_objects_block(state, first_plan=True)

    assert "ALREADY LOADED in the analysis kernel as: adata" in note
    assert (
        "Do NOT plan a step whose acceptance condition restates how many "
        "samples are expected" in " ".join(note.split())
    )
    assert "the counts above are the measurement, not a target" in " ".join(
        note.split()
    )
    assert bio_shared.build_loaded_objects_block(state, first_plan=False) == ""


def test_shared_bulk_profile_block_renders_host_facts(tmp_path):
    state = _make_state_with_profiles(tmp_path)

    block = bio_shared.build_bulk_profile_block(state)

    assert block.startswith("\n\n## Host-observed bulk input facts\n")
    assert "These facts do not select a statistical method." in block
    assert "candidate_sample_columns=['control_1', 'treated_1']" in block
    assert bio_shared.build_bulk_profile_block(_make_state()) == ""


@pytest.mark.asyncio
async def test_draft_text_plan_uses_the_shared_prompt_blocks(tmp_path):
    state = _make_state_with_profiles(tmp_path)
    agent = _make_bio_agent()
    agent._call_planning_llm = AsyncMock(return_value="# P\nGoal: g\n## Steps\n1. A")

    await agent.draft_text_plan(
        state,
        stage="full",
        phase="exploration",
        pi_tasks=["QC the data"],
        overview="Explore the data",
    )

    prompt = agent._call_planning_llm.call_args.args[0]
    assert bio_shared.build_bulk_profile_block(state) in prompt
    assert bio_shared.build_loaded_objects_block(state, first_plan=True) in prompt
    flat = " ".join(prompt.split())
    assert "acceptance condition restates how many samples are expected" in flat


@pytest.mark.asyncio
async def test_draft_text_plan_omits_the_loaded_note_outside_round_one(tmp_path):
    state = _make_state_with_profiles(tmp_path)
    state.current_round = 2
    agent = _make_bio_agent()
    agent._call_planning_llm = AsyncMock(return_value="# P\nGoal: g\n## Steps\n1. A")

    await agent.draft_text_plan(
        state,
        stage="full",
        phase="exploration",
        pi_tasks=["QC the data"],
        overview="Explore the data",
    )

    prompt = agent._call_planning_llm.call_args.args[0]
    assert "ALREADY LOADED" not in prompt
    assert bio_shared.build_bulk_profile_block(state) in prompt
