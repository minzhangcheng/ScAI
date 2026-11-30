"""Measured working-memory budget and deterministic bounded rendering."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List, Sequence, Tuple

from ...utils.context_budget import estimate_text_tokens

MEMORY_MAX_CONTEXT_FRACTION = 0.20
MEMORY_MAX_TOKENS = 24_000
MEMORY_GUARANTEED_TOKENS = 2_000
MEMORY_INPUT_FRACTION = 0.25
TRANSCRIPT_FLOOR_FRACTION = 0.40
EXECUTOR_COMPLETION_RESERVE = 32_768
MEMORY_LAYER_SHARES = {
    "kernel": 0.25,
    "lineage": 0.40,
    "handoff": 0.30,
    "findings": 0.05,
}
LAYER_PRIORITY = ("kernel", "lineage", "handoff", "findings")
MAX_AUXILIARY_TRANSCRIPT_TOKENS = 12_000


@dataclass(frozen=True)
class MemoryBudgetPlan:
    context_window: int
    available_input: int
    fixed_tokens: int
    protected_tokens: int
    post_compaction_target: int
    transcript_floor: int
    formula_budget: int
    memory_budget: int
    floor_satisfied: bool
    reason: str = ""


@dataclass
class LayerAllocation:
    requests: Dict[str, int]
    budgets: Dict[str, int] = field(default_factory=dict)
    total: int = 0


def compute_memory_budget(
    *,
    context_window: int,
    fixed_tokens: int,
    base_dynamic_tokens: int,
    completion_reserve: int = EXECUTOR_COMPLETION_RESERVE,
    post_compaction_target: int | None = None,
) -> MemoryBudgetPlan:
    context_window = max(0, int(context_window or 0))
    fixed_tokens = max(0, int(fixed_tokens or 0))
    base_dynamic_tokens = max(0, int(base_dynamic_tokens or 0))
    available = max(0, context_window - max(0, int(completion_reserve)))
    target = available if post_compaction_target is None else max(
        0, min(available, int(post_compaction_target)),
    )
    floor = int(math.ceil(available * TRANSCRIPT_FLOOR_FRACTION))
    protected = fixed_tokens + base_dynamic_tokens
    formula = max(
        0,
        min(
            int(context_window * MEMORY_MAX_CONTEXT_FRACTION),
            MEMORY_MAX_TOKENS,
            int(available * MEMORY_INPUT_FRACTION) - fixed_tokens,
        ),
    )
    floor_ceiling = max(0, target - floor - protected)
    guarantee = min(MEMORY_GUARANTEED_TOKENS, int(context_window * MEMORY_MAX_CONTEXT_FRACTION), MEMORY_MAX_TOKENS)
    budget = min(max(formula, guarantee), floor_ceiling)
    reason = ""
    if available <= 0:
        reason = "completion reserve consumes the context window"
    elif protected > target - floor:
        reason = "transcript floor already unreachable without memory"
    elif floor_ceiling <= 0:
        reason = "measured transcript floor has no memory room"
    elif budget == 0:
        reason = "memory fraction has no room"
    return MemoryBudgetPlan(
        context_window=context_window,
        available_input=available,
        fixed_tokens=fixed_tokens,
        protected_tokens=protected,
        post_compaction_target=target,
        transcript_floor=floor,
        formula_budget=formula,
        memory_budget=budget,
        floor_satisfied=protected <= max(0, target - floor),
        reason=reason,
    )


def allocate_layer_budgets(requests: Dict[str, int], budget: int) -> LayerAllocation:
    budget = max(0, int(budget))
    caps = {
        name: int(max(0, budget) * MEMORY_LAYER_SHARES[name])
        for name in LAYER_PRIORITY
    }
    used = {name: min(max(0, int(requests.get(name, 0))), caps[name])
            for name in LAYER_PRIORITY}
    remaining = max(0, budget - sum(used.values()))
    deficits = {
        name: max(0, int(requests.get(name, 0)) - used[name])
        for name in LAYER_PRIORITY
    }
    # Redistribute unused share deterministically by layer priority.
    for name in LAYER_PRIORITY:
        if remaining <= 0:
            break
        add = min(remaining, deficits[name])
        used[name] += add
        remaining -= add
    return LayerAllocation(
        requests={k: max(0, int(v)) for k, v in requests.items()},
        budgets=used,
        total=sum(used.values()),
    )


def trim_lines_to_tokens(lines: Sequence[str], limit: int) -> Tuple[List[str], bool]:
    """Keep whole leading lines within *limit* tokens.

    Returns the kept lines and whether anything was omitted. Callers put the
    newest or highest-value lines first so deterministic trimming removes the
    oldest detail.
    """
    limit = max(0, int(limit))
    if limit <= 0:
        return [], bool(lines)
    kept: List[str] = []
    omitted = False
    for line in lines:
        cost = estimate_text_tokens("\n".join([*kept, line]))
        if kept and cost > limit:
            omitted = True
            break
        if not kept and cost > limit and limit > 0:
            # Keep a bounded prefix of the first line rather than an empty view.
            chars = max(1, limit * 3)
            kept.append(str(line)[:chars])
            omitted = len(str(line)) > chars
            break
        kept.append(line)
    return kept, omitted


def join_bounded_transcript(
    entries: Sequence[str], max_tokens: int = MAX_AUXILIARY_TRANSCRIPT_TOKENS,
) -> str:
    """Return all transcript entries when they fit, else a newest-fitting tail.

    The oldest omitted entries become one explicit marker line. A single
    oversized newest entry is head-truncated while preserving its tail.
    """
    entries = [str(item) for item in (entries or []) if str(item)]
    if not entries or max_tokens <= 0:
        return ""
    full = "\n\n".join(entries)
    if estimate_text_tokens(full) <= max_tokens:
        return full
    kept: List[str] = []
    marker = f"[Host: {len(entries)} earlier transcript entries omitted for budget]"
    content_limit = max(0, max_tokens - estimate_text_tokens(marker) - 2)
    for entry in reversed(entries):
        candidate = "\n\n".join(reversed([*kept, entry]))
        if estimate_text_tokens(candidate) <= content_limit:
            kept.append(entry)
            continue
        if content_limit > 0 and not kept:
            kept.append(entry[-max(1, content_limit * 3):])
        break
    omitted = len(entries) - len(kept)
    marker = f"[Host: {omitted} earlier transcript entries omitted for budget]"
    result = "\n\n".join([marker, *reversed(kept)])
    if estimate_text_tokens(result) > max_tokens:
        result = result[:max_tokens * 3]
    return result
