"""Measured memory budget and deterministic layer allocation tests."""
from backend.services.working_memory.budget import (
    MEMORY_MAX_TOKENS,
    allocate_layer_budgets,
    compute_memory_budget,
    join_bounded_transcript,
    trim_lines_to_tokens,
)
import pytest
from backend.utils.context_budget import estimate_text_tokens, estimate_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [64_000, 128_000, 200_000, 1_000_000])
async def test_actual_prompt_tools_compaction_and_transcript_capacity(window):
    import json
    from backend.config import SystemConfig
    from backend.models.schemas import AnalysisState
    from backend.agents.bioinformatics_agent import BioinformaticsAgent, _DYNAMIC_CONTEXT_PREFIX
    from backend.agents.bioinformatics.executor_prompt import build_static_executor_prompt
    from backend.agents.bioinformatics.tool_schemas import TOOLS
    from backend.services.working_memory.context import build_memory_context_async
    agent = BioinformaticsAgent.__new__(BioinformaticsAgent)
    agent.sandbox = None
    agent._resolve_context_window = lambda: window
    static = build_static_executor_prompt(
        SystemConfig().prompts.bioinformatics_prompt, "single-cell RNA-seq",
    )
    schemas = json.dumps(TOOLS, sort_keys=True)
    instruction, base = "Run the approved analysis", "registered data context"
    result = await build_memory_context_async(
        agent, AnalysisState(user_id="u"), instruction=instruction,
        static_prompt=static, tool_schemas_json=schemas,
        include_approved_plan=False, base_dynamic_context=base,
    )
    plan = result.budget
    assert plan.post_compaction_target == agent.COMPACT_TARGET_TOKENS
    assert estimate_text_tokens(result.block) <= plan.memory_budget <= MEMORY_MAX_TOKENS
    if not plan.floor_satisfied:
        assert plan.memory_budget == 0 and result.block == "" and result.diagnostic
        return
    assert plan.post_compaction_target - plan.protected_tokens - plan.memory_budget >= plan.transcript_floor
    # Fill the entire allocated memory allowance, including the API's schema
    # cost, then exercise the production compactor with substantial transcript.
    anchors = [
        {"role": "system", "content": static + "\n" + schemas},
        {"role": "user", "content": _DYNAMIC_CONTEXT_PREFIX + "\n" + base
         + "\n" + "m" * (plan.memory_budget * 3)},
    ]
    messages = [*anchors, {"role": "user", "content": "Analysis instruction: " + instruction}]
    messages.extend({"role": "assistant", "content": str(i) + "x" * 3500}
                    for i in range(plan.post_compaction_target // 1000 + 30))
    compacted, changed = agent._compact_context(messages, plan.post_compaction_target)
    assert changed and compacted[:2] == anchors
    assert estimate_tokens(compacted) <= plan.post_compaction_target
    assert plan.post_compaction_target - estimate_tokens(anchors) - estimate_text_tokens(instruction) >= plan.transcript_floor


def test_floor_and_zero_budget():
    plan = compute_memory_budget(
        context_window=64_000, fixed_tokens=30_000,
        base_dynamic_tokens=5_000,
    )
    assert plan.memory_budget == 0
    assert plan.reason


def test_memory_minimum_respects_available_transcript_room():
    args = dict(context_window=100_000, fixed_tokens=16_808, base_dynamic_tokens=0)
    roomy = compute_memory_budget(**args)
    assert roomy.formula_budget == 0
    assert roomy.memory_budget > 0 and not roomy.reason
    for remaining in (0, 1):
        limit = roomy.fixed_tokens + roomy.transcript_floor + remaining
        constrained = compute_memory_budget(**args, post_compaction_target=limit)
        assert constrained.memory_budget == remaining
        assert bool(constrained.reason) == (remaining == 0)


def test_layer_shares_and_redistribution():
    allocation = allocate_layer_budgets(
        {"kernel": 100, "lineage": 600, "handoff": 50, "findings": 10},
        1_000,
    )
    assert allocation.total <= 1_000
    assert allocation.budgets["kernel"] == 100
    assert allocation.budgets["lineage"] >= 400
    assert sum(allocation.budgets.values()) == allocation.total


def test_trim_oldest_and_transcript_floor_compactor():
    lines = ["kernel"] + [f"old line {i} " + ("x" * 100) for i in range(50)]
    kept, omitted = trim_lines_to_tokens(lines, 40)
    assert omitted is True
    assert len(kept) < len(lines)
    assert kept[0] == "kernel"
    assert trim_lines_to_tokens(lines, 0) == ([], True)

    messages = [{"role": "system", "content": "system"},
                {"role": "user", "content": "dynamic"}]
    messages += [
        {"role": "user", "content": f"older {i} " + ("x" * 2000)}
        for i in range(20)
    ]
    messages.append({"role": "user", "content": "recent instruction"})
    target = 4000
    from backend.agents.bioinformatics_agent import BioinformaticsAgent
    agent = BioinformaticsAgent.__new__(BioinformaticsAgent)
    agent._resolve_context_window = lambda: 1_000_000
    assert agent.COMPACT_TARGET_TOKENS > 0
    result, compacted = agent._compact_context(messages, target_tokens=target)
    assert compacted is True
    assert result[0]["role"] == "system"


def test_bounded_transcript_includes_old_and_omits_with_marker():
    entries = [f"entry {i} " + ("y" * 1000) for i in range(20)]
    full = join_bounded_transcript(entries[:2], max_tokens=1000)
    assert "entry 0" in full and "entry 1" in full
    bounded = join_bounded_transcript(entries, max_tokens=1000)
    assert "earlier transcript entries omitted" in bounded
    assert "entry 19" in bounded
