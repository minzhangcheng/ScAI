"""Table cases for post-merge / pre-release source defects."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import AnalysisPlan, AnalysisState, ResearchMandate


def test_T_SRC_POST_S9_SERIALIZER_IS_PURE_AND_JSON_SAFE():
    from backend.services.review_serialization import serialize_review_record
    from backend.models.schema_parts.outputs import PublicationTable

    table = PublicationTable(
        id="t", name="T", description="d", csv_path="t.csv",
        plan_binding_status="bound",
    )
    payload = serialize_review_record({
        "status": "completed", "tables": [table],
    })
    assert payload["status"] == "completed"
    assert payload["tables"][0]["id"] == "t"
    assert payload["tables"][0]["plan_binding_status"] == "bound"


@pytest.mark.asyncio
async def test_T_SRC_PRE_R3_text_gate_evidence_is_the_plan_body_not_step_ids():
    from backend.agents.pi.gate_decisions import GateDecisionMixin

    captured = {}

    async def policy(state, gate, evidence, *, gate_context=None):
        captured["evidence"] = evidence
        return None

    owner = SimpleNamespace(_gate_policy_decision=policy)
    state = AnalysisState(user_id="u", plan_format="text", current_round=1)
    plan = AnalysisPlan(
        id="p", phase="exploration", stage="full",
        body="# Plan\n\nUse paired samples for the contrast.",
        steps=[], status="user_reviewing",
    )
    await GateDecisionMixin.gate_plan_decision(owner, state, plan)
    evidence = captured["evidence"]
    assert "paired samples" in evidence
    assert "Steps:" not in evidence
    assert "single-cell RNA-seq" not in evidence


@pytest.mark.asyncio
async def test_T_SRC_PRE_R3_text_planning_review_reads_body_domain_neutral():
    from backend.agents.pi.research_planning import ResearchPlanningMixin

    prompts = []

    class Owner:
        async def chat(self, prompt, temperature=0.2):
            prompts.append(prompt)
            return '{"decision":"approved","feedback":"ok","modifications":[]}'

        _safe_parse_json = staticmethod(
            lambda response, default=None: __import__("json").loads(response)
        )

    plan = AnalysisPlan(
        id="p", phase="exploration", stage="stage1",
        body="# Plan\n\nQC and cluster.", steps=[], status="user_reviewing",
    )
    state = AnalysisState(user_id="u", plan_format="text", current_round=1)
    reviewed = await ResearchPlanningMixin._review_text_bioinfo_plan(
        Owner(), state, plan, 1,
    )
    assert reviewed["decision"] == "approved"
    assert "QC and cluster." in prompts[0]
    assert "single-cell RNA-seq" not in prompts[0]
    assert "Step 1" not in prompts[0]


def test_T_SRC_POST_A4_SPLIT_FACADE_DOUBLE_BIND_IS_STABLE():
    from types import ModuleType
    from backend.workflow.planning_parts import dialogue

    def example(value):
        return value + 1

    facade = ModuleType("facade")
    facade.example = example
    dialogue.bind_facade(facade)
    first = dialogue.example
    dialogue.bind_facade(facade)
    assert dialogue.example is first


@pytest.mark.asyncio
async def test_plan_revision_model_prompt_and_decision_keep_captured_gate_identity():
    import json
    from backend.agents.pi.gate_decisions import GateDecisionMixin
    from backend.services.gate_decisions import begin_gate_context, bind_gate_mandate
    from backend.workflow.gate_protocol import call_gate_model, decision_gate_context

    state = AnalysisState(user_id="u", plan_format="text", current_round=1,
        research_mandate=ResearchMandate(objective="captured revision", version=2))
    state.current_plan = AnalysisPlan(id="revision", phase="exploration", stage="stage1",
        body="# Revised plan\nAnalyze the retained samples.", status="user_reviewing")
    begin_gate_context(state, "plan_revision", round_number=1, stage="stage1", plan_id="revision")
    bind_gate_mandate(state, "plan_revision")
    state.research_mandate = ResearchMandate(objective="later edit", version=3)
    pi = GateDecisionMixin()
    pi.chat = AsyncMock(return_value=json.dumps({"gate": "plan_revision", "outcome": "decide", "action": {"action": "approve"}}))
    pi._safe_parse_json = lambda text, default: json.loads(text)
    pi.review_bioinfo_plan = pi.gate_plan_decision
    result = await call_gate_model(SimpleNamespace(pi_agent=pi), state, "plan_revision", decision_gate_context(state, "plan_revision"))
    assert result.gate == "plan_revision"
    prompt = pi.chat.await_args.args[0]
    assert "Gate: plan_revision" in prompt
    assert "captured revision" in prompt
    assert "later edit" not in prompt
