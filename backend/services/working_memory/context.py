"""Layer collection and bounded dynamic-context rendering."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ...utils.context_budget import FRAMING_RESERVE_TOKENS, estimate_text_tokens
from .budget import (
    MemoryBudgetPlan,
    allocate_layer_budgets,
    compute_memory_budget,
    trim_lines_to_tokens,
)
from .lineage import build_probe_spec, managed_names_for, map_id_for_value, mark_run_start_uncertainty
from .probe import ProbeOutcome, probe_kernel
from .visibility import MemoryVisibility

logger = logging.getLogger(__name__)

MAX_HANDOFFS = 16
MAX_LINEAGE_EVENTS = 200


@dataclass
class MemoryBuildResult:
    block: str
    probe: ProbeOutcome
    budget: MemoryBudgetPlan
    layers: Dict[str, List[str]] = field(default_factory=dict)
    diagnostic: str = ""


def _content_digest(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8", "surrogatepass")).hexdigest()[:12]


def collect_prior_findings(state: Any, visibility: Optional[MemoryVisibility] = None) -> List[Dict[str, Any]]:
    """Collect retained finding records with collision-free display IDs."""
    visibility = visibility or MemoryVisibility(state)
    by_id: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    def _add(record: Dict[str, Any]) -> None:
        rid = str(record.get("id") or "").strip()
        if not rid or not visibility.visible(record):
            return
        if rid not in by_id:
            by_id[rid] = dict(record)
            order.append(rid)
        # A duplicate ID is one finding source, not a merge surface. The first
        # source in explicit precedence order (RoundResult, then analysis_log)
        # keeps its own status/text/citations coherently.

    # Prior-round retained records.
    for round_result in getattr(state, "round_results", None) or []:
        if not visibility.in_scope(round_result):
            continue
        round_number = int(getattr(round_result, "round_number", 0) or 0)
        records = list(getattr(round_result, "bioinformatics_finding_records", None) or [])
        for index, raw in enumerate(records):
            if not isinstance(raw, dict) or not str(raw.get("text") or "").strip():
                continue
            record = dict(raw)
            record.setdefault("round_number", round_number)
            rid = str(record.get("id") or "").strip()
            if not rid:
                rid = (
                    f"legacy:round:{round_number}:{index}:"
                    f"{_content_digest(record.get('text', ''))}"
                )
                record["id"] = rid
            record["_source"] = "round"
            _add(record)
        if not records:
            for index, text in enumerate(getattr(round_result, "bioinformatics_findings", None) or []):
                if not str(text or "").strip():
                    continue
                rid = (
                    f"legacy:round:{round_number}:{index}:"
                    f"{_content_digest(str(text))}"
                )
                _add({
                    "id": rid,
                    "text": str(text),
                    "evidence_status": "unverified",
                    "round_number": round_number,
                    "_source": "round_legacy",
                })

    # Current/prior-stage retained analysis-log records.
    for step_index, step in enumerate(getattr(state, "analysis_log", None) or []):
        if str(getattr(step, "step_type", "")) != "report_findings" or not visibility.visible(step):
            continue
        round_number = int(getattr(step, "round_number", 0) or 0)
        for index, raw in enumerate(getattr(step, "finding_records", None) or []):
            if not isinstance(raw, dict) or not str(raw.get("text") or "").strip():
                continue
            record = dict(raw)
            record.setdefault("round_number", round_number)
            rid = str(record.get("id") or "").strip()
            if not rid:
                rid = (
                    f"legacy:log:{round_number}:{step_index}:{index}:"
                    f"{_content_digest(record.get('text', ''))}"
                )
                record["id"] = rid
            record["_source"] = "analysis_log"
            _add(record)
        if not getattr(step, "finding_records", None):
            for index, raw_text in enumerate(getattr(step, "findings", None) or []):
                text = str(raw_text or "").strip()
                if not text:
                    continue
                rid = (
                    f"legacy:log:{round_number}:{step_index}:{index}:"
                    f"{_content_digest(text)}"
                )
                _add({
                    "id": rid,
                    "text": text,
                    "evidence_status": "unverified",
                    "round_number": round_number,
                    "_source": "analysis_log_legacy",
                })
    return [by_id[rid] for rid in order]


def _method_text(state: Any, execution_id: str, visibility: MemoryVisibility) -> str:
    decisions = [
        item for item in (getattr(state, "method_decisions", None) or [])
        if str(getattr(item, "execution_id", "") or "") == execution_id and visibility.visible(item)
    ]
    if not decisions:
        return ""
    parts = []
    for index, item in enumerate(decisions[:2]):
        text = str(getattr(item, "method", "") or "").strip()
        if not text:
            continue
        rationale = str(getattr(item, "rationale", "") or "").strip()
        if rationale and index == 0:
            text += f" ({rationale[:180]})"
        diagnostics = [
            str(value)[:120]
            for value in (getattr(item, "diagnostics", None) or [])[:2]
        ]
        if diagnostics:
            text += " [diagnostics: " + "; ".join(diagnostics) + "]"
        parts.append(text)
    if len(decisions) > 2:
        parts.append(f"+{len(decisions) - 2} more decision(s)")
    return "; ".join(parts)


def render_lineage_lines(state: Any) -> List[str]:
    visibility = MemoryVisibility(state)
    journal = getattr(state, "analysis_journal", None)
    objects = dict(getattr(journal, "objects", None) or {})
    lines: List[str] = []
    for object_name in sorted(objects):
        lineage = objects[object_name]
        events = [event for event in (lineage.events or []) if visibility.visible(event)]
        if not events:
            continue
        latest_for_target: Dict[str, str] = {}
        for event in events:
            for target in event.targets:
                if target.endswith(":static_mutator"):
                    continue
                latest_for_target[target] = event.execution_id
        full_ids = set(latest_for_target.values())
        header = f"- {object_name}:"
        if lineage.unconfirmed and lineage.latest_execution_id not in visibility.hidden_receipt_ids:
            header += f" [unconfirmed: {lineage.unconfirmed_reason or 'kernel differs'}]"
        lines.append(header)
        # Newest first: budget trimming drops the oldest tail, never the
        # latest-write explanation.
        full_events = [event for event in reversed(events) if event.execution_id in full_ids]
        superseded = [
            event for event in reversed(events)
            if event.execution_id not in full_ids and any(
                not target.endswith(":static_mutator") for target in event.targets
            )
        ]
        for event in full_events[:MAX_LINEAGE_EVENTS]:
            my_targets = [
                target for target in event.targets
                if latest_for_target.get(target) == event.execution_id
            ]
            detail = "; ".join(str(change) for change in (event.changes or []))
            if event.purpose:
                detail = f"{event.purpose[:160]}; {detail}" if detail else event.purpose[:160]
            method = _method_text(state, event.execution_id, visibility)
            if method:
                detail = f"{detail} [method: {method}]" if detail else f"[method: {method}]"
            if event.mutators:
                detail = f"{detail} [static: {', '.join(event.mutators[:4])}]"
            if event.observed != "complete":
                detail += f" [observed: {event.observed}]"
            latest = " [latest write for " + ", ".join(my_targets[:3]) + "]" if my_targets else ""
            lines.append(f"  ← {event.execution_id} {detail}{latest}")
        observations = [event for event in reversed(events) if not event.targets]
        for event in observations[:3]:
            lines.append(
                f"  observation {event.execution_id} [{event.observed}]: "
                + "; ".join(event.changes)[:300]
            )
        all_ids = [event.execution_id for event in reversed(events)]
        # A compact id-only index survives aggressive layer compression and
        # keeps old execution IDs reachable through recall.
        lines.append("  history index: " + ", ".join(dict.fromkeys(all_ids))[:3000])
        if superseded:
            shown = ", ".join(
                f"{event.execution_id}"
                + (f" [{', '.join(event.targets[:3])}]" if event.targets else "")
                for event in superseded[:40]
            )
            lines.append("  earlier writes (superseded): " + shown)
    attempts = [item for item in (getattr(journal, "rejected_attempts", None) or [])
                if isinstance(item, dict) and visibility.visible(item)]
    for attempt in reversed(attempts[-5:]):
        lines.append(
            "- Rejected "
            f"{attempt.get('review_id') or 'attempt'} "
            f"(dispatch {attempt.get('dispatch_id') or '?'}, "
            f"round {attempt.get('round_number') or '?'}): "
            f"{str(attempt.get('requested_change') or '')[:300]}"
        )
    return lines

def _format_obs_columns(columns: Iterable[Dict[str, Any]]) -> str:
    parts = []
    for column in columns or []:
        name = str(column.get("name") or "")
        dtype = str(column.get("dtype") or "")
        count = column.get("n_categories")
        first = column.get("first_values") or []
        extra = f", {count} categories" if count is not None else ""
        if first:
            extra += ", first=" + "/".join(str(v)[:20] for v in first[:3])
        parts.append(f"{name}({dtype}{extra})")
    return "; ".join(parts)


def render_kernel_lines(state: Any, probe: ProbeOutcome) -> List[str]:
    if not probe.ok:
        return [
            "Kernel state unavailable: the host probe failed or returned no valid "
            f"marker ({probe.reason or 'unknown reason'}). Do not infer that "
            "objects are absent; inspect the kernel before relying on state."
        ]
    payload = probe.probe or {}
    if not payload.get("complete"):
        inventory_state = "partial/truncated observation"
    else:
        inventory_state = "complete observation"
    lines = [f"Probe: {inventory_state}; live public objects={len(payload.get('object_names') or [])}"]
    active = str(
        ((getattr(state, "sandbox_state", None) or {}).get(
            "resolved_adata_source_context_v1", {}
        ) or {}).get("active_adata_var") or "none"
    )
    lines.append(f"Active AnnData variable: {active}")
    cohort = (getattr(state, "sandbox_state", None) or {}).get("cohort_identity_v1") or {}
    if cohort:
        lines.append(
            f"Cohort: generation={cohort.get('cohort_generation', 0)}; "
            f"n_obs={cohort.get('n_obs', 0)}; n_vars={cohort.get('n_vars', 0)}; "
            f"digest={str(cohort.get('cohort_digest') or '')[:16] or 'none'}"
        )
    by_name = {
        str(obj.get("name")): obj
        for obj in (payload.get("objects") or [])
        if isinstance(obj, dict)
    }
    maps_by_id = {}
    for item in (getattr(state, "design_maps", None) or []):
        try:
            key = map_id_for_value({
                "data_type": item.data_type,
                "object_name": item.object_name,
                "sample_key": item.sample_key,
                "group_key": item.group_key,
            })
        except Exception:
            continue
        maps_by_id[key] = item
    mapped_objects = {
        str(getattr(item, "object_name", "") or "")
        for item in (getattr(state, "design_maps", None) or [])
    }
    all_names = [str(name) for name in (payload.get("object_names") or [])]
    if all_names:
        lines.append("Live object inventory: " + ", ".join(all_names[:128]))
    omitted = int(payload.get("omitted_object_count") or 0)
    if omitted:
        lines.append(f"{omitted} live object(s) omitted from detailed inventory by probe caps.")
    for name in all_names:
        obj = by_name.get(name)
        if not obj:
            lines.append(f"- {name}: inventory only (detail omitted by probe caps)")
            continue
        if obj.get("kind") in ("dataframe", "array"):
            lines.append(
                f"- {name}: {obj.get('kind')} {tuple(obj.get('shape') or [])}; "
                "not an AnnData and not in persisted lineage diffs"
            )
            for view in (obj.get("design_views") or []):
                if not view.get("measurable"):
                    lines.append("  design view: not measurable for this object")
                    continue
                samples = dict(view.get("samples") or {})
                groups = dict(view.get("sample_groups") or {})
                group_text = ""
                if groups:
                    group_text = "; group labels=" + ", ".join(
                        f"{key}:{'/'.join(str(v) for v in vals[:2])}"
                        for key, vals in list(groups.items())[:6]
                    )
                design_map = maps_by_id.get(str(view.get("map_id") or ""))
                status = (
                    "verified" if design_map is not None and design_map.verified
                    else "unverified"
                )
                if design_map is not None:
                    counts = {}
                    for sample in samples:
                        group_id = design_map.sample_to_group.get(sample)
                        if group_id:
                            counts[group_id] = counts.get(group_id, 0) + 1
                    if counts:
                        group_text += "; samples per group=" + ", ".join(
                            f"{group_id}={count}" for group_id, count in list(counts.items())[:8]
                        )
                label = (
                    "bulk matrix-axis sample labels (not cells)"
                    if view.get("bulk_axis") else "samples"
                )
                lines.append(
                    f"  design view ({label}; map {status}): "
                    + ", ".join(f"{k}={v}" for k, v in list(samples.items())[:12])
                    + group_text
                )
            continue
        if obj.get("kind") == "other":
            lines.append(f"- {name}: other live object (value not inspected)")
            continue
        if obj.get("detail_omitted"):
            lines.append(f"- {name}: AnnData detail omitted by probe cap")
            continue
        lines.append(
            f"- {name}: AnnData {tuple(obj.get('shape') or [])}; "
            f"X={obj.get('scale_class') or 'unknown'}; "
            f"uns['log1p']={'yes' if obj.get('log1p_present') else 'no'}; "
            f"raw={'yes' if obj.get('raw_present') else 'no'}"
        )
        if obj.get("obs_columns"):
            lines.append("  obs: " + _format_obs_columns(obj.get("obs_columns") or []))
        if obj.get("var_columns"):
            lines.append(
                "  var: " + "; ".join(
                    f"{column.get('name')}({column.get('dtype')})"
                    for column in (obj.get("var_columns") or [])
                )
            )
        key_sets = obj.get("key_sets") or {}
        for ns in ("obsm", "obsp", "uns", "layers"):
            if key_sets.get(ns):
                lines.append(f"  {ns}: " + ", ".join(str(v) for v in key_sets[ns][:20]))
        if obj.get("missing_required_hashes"):
            lines.append(
                "  required hashes unavailable: "
                + ", ".join(str(v) for v in obj["missing_required_hashes"][:8])
            )
        if not obj.get("hash_complete", True):
            lines.append("  value-hash coverage is partial for this object.")
        views = list(obj.get("design_views") or [])
        # Probe also returns a flat design_views list; object detail carries the
        # same per-object views. Prefer the local list to avoid duplicates.
        for view in views:
            if not view.get("measurable"):
                lines.append(
                    "  design view: not measurable for this object with the registered key"
                )
                continue
            samples = dict(view.get("samples") or {})
            groups = dict(view.get("sample_groups") or {})
            design_map = maps_by_id.get(str(view.get("map_id") or ""))
            status = (
                "verified" if design_map is not None and design_map.verified
                else "unverified"
            )
            group_counts = {}
            if design_map is not None:
                for sample, count in samples.items():
                    gid = design_map.sample_to_group.get(sample)
                    if gid:
                        group_counts[gid] = group_counts.get(gid, 0) + 1
            group_text = ""
            if groups:
                group_text = "; group labels=" + ", ".join(
                    f"{key}:{'/'.join(str(v) for v in vals[:2])}"
                    for key, vals in list(groups.items())[:6]
                )
            if group_counts:
                group_text += "; samples per group=" + ", ".join(
                    f"{gid}={count}" for gid, count in list(group_counts.items())[:8]
                )
            label = (
                "bulk matrix-axis sample labels (not cells)"
                if view.get("bulk_axis") else "samples/cells"
            )
            lines.append(
                f"  design view ({label}; map {status}): "
                + ", ".join(f"{k}={v}" for k, v in list(samples.items())[:12])
                + group_text
            )
        if not views and name not in mapped_objects:
            lines.append(
                "  design view: no registered design map; sample/group "
                "changes are not measurable for this object"
            )
    return lines


def render_handoff_lines(state: Any) -> List[str]:
    journal = getattr(state, "analysis_journal", None)
    visibility = MemoryVisibility(state)
    handoffs = [(handoff, items) for handoff in (getattr(journal, "handoffs", None) or [])
                if (items := visibility.handoff_items(handoff)) is not None]
    lines: List[str] = []
    for index, (handoff, items) in enumerate(reversed(handoffs)):
        if index >= MAX_HANDOFFS:
            lines.append(
                f"- handoff {handoff.id} ({handoff.run_kind}, round "
                f"{handoff.round_number}): older handoff summarized by id"
            )
            continue
        lines.append(
            f"- handoff {handoff.id} ({handoff.run_kind}, round {handoff.round_number}):"
        )
        for item in items[:12]:
            ids = ", ".join(item.execution_ids[:8])
            lines.append(f"  [{item.kind}] {item.text[:240]} (cites {ids})")
    return lines

def render_findings_lines(state: Any) -> List[str]:
    lines = []
    # Newest first so a bounded view keeps the most recent findings; recall
    # still searches the full retained collector.
    for record in reversed(collect_prior_findings(state)):
        status = str(record.get("evidence_status") or "unverified")
        text = str(record.get("text") or "").replace("\n", " ")
        lines.append(f"- {record.get('id')} [{status}] {text[:300]}")
    return lines


async def build_memory_context_async(
    agent: Any,
    state: Any,
    *,
    instruction: str,
    static_prompt: str,
    tool_schemas_json: str,
    include_approved_plan: bool,
    approved_plan_text: str = "",
    base_dynamic_context: str = "",
) -> MemoryBuildResult:
    spec = build_probe_spec(state, managed_names=managed_names_for(getattr(agent, "sandbox", None)))
    outcome = await probe_kernel(getattr(agent, "sandbox", None), spec)
    mark_run_start_uncertainty(state, outcome)
    fixed = (
        estimate_text_tokens(static_prompt)
        + estimate_text_tokens(tool_schemas_json)
        + estimate_text_tokens("Analysis instruction: " + str(instruction or ""))
        + (estimate_text_tokens(approved_plan_text) if include_approved_plan else 0)
    )
    target = int(getattr(agent, "COMPACT_TARGET_TOKENS", 0) or 0)
    try:
        context_window = int(agent._resolve_context_window())
    except Exception:
        context_window = 200_000
    plan = compute_memory_budget(
        context_window=context_window,
        fixed_tokens=fixed,
        base_dynamic_tokens=(
            estimate_text_tokens(base_dynamic_context) + FRAMING_RESERVE_TOKENS
        ),
        completion_reserve=int(getattr(agent, "_EXECUTOR_COMPLETION_RESERVE", 32_768)),
        post_compaction_target=target or None,
    )
    layers = {
        "kernel": render_kernel_lines(state, outcome),
        "lineage": render_lineage_lines(state),
        "handoff": render_handoff_lines(state),
        "findings": render_findings_lines(state),
    }
    if plan.memory_budget <= 0:
        diagnostic = f"working memory omitted: {plan.reason or 'zero measured budget'}"
        return MemoryBuildResult("", outcome, plan, layers, diagnostic)
    headers = {
        "kernel": "### Kernel state (authoritative; probed at run start)",
        "lineage": "### Lineage (write events, not current state; latest marked)",
        "handoff": "### Supervisor handoff (summary, not evidence)",
        "findings": "### Prior findings (bounded)",
    }
    requests = {
        name: estimate_text_tokens(headers[name] + "\n" + "\n".join(lines)) + 3
        if lines else 0
        for name, lines in layers.items()
    }
    # Reserve separators and rounding before distributing complete sections.
    allocation = allocate_layer_budgets(requests, max(0, plan.memory_budget - 8))
    rendered: Dict[str, List[str]] = {}
    sections = []
    for name in ("kernel", "lineage", "handoff", "findings"):
        content_budget = max(
            0, allocation.budgets.get(name, 0)
            - estimate_text_tokens(headers[name]) - 2,
        )
        lines = layers.get(name) or []
        # Preserve a bounded old-history index when detailed history is trimmed.
        indexes = [line for line in lines if "history index:" in line
                   or "older handoff summarized by id" in line]
        if indexes and estimate_text_tokens("\n".join(lines)) > content_budget:
            index_budget = min(512, content_budget // 4)
            compact_ids, _ = trim_lines_to_tokens(indexes, index_budget)
            kept, _ = trim_lines_to_tokens(
                [line for line in lines if line not in indexes],
                max(0, content_budget - estimate_text_tokens("\n".join(compact_ids)) - 2),
            )
            kept.extend(compact_ids)
        else:
            kept, _ = trim_lines_to_tokens(lines, content_budget)
        rendered[name] = kept
        if kept:
            sections.append(headers[name] + "\n" + "\n".join(kept))
    block = "\n\n".join(sections)
    if not block:
        header = "### Kernel state (compact fallback)"
        compact_budget = max(0, plan.memory_budget - estimate_text_tokens(header) - 2)
        compact, _ = trim_lines_to_tokens(layers["kernel"], compact_budget)
        block = header + "\n" + "\n".join(compact) if compact else ""
    # Final accounting uses the assembled text, including all separators.
    if estimate_text_tokens(block) > plan.memory_budget:
        kept, _ = trim_lines_to_tokens(block.splitlines(), plan.memory_budget)
        block = "\n".join(kept)
    if not block:
        return MemoryBuildResult(
            "", outcome, plan, layers,
            f"working memory omitted: compact text exceeds budget ({plan.memory_budget})",
        )
    return MemoryBuildResult(block, outcome, plan, rendered, "")


def tool_schema_text(tools: Any) -> str:
    try:
        return json.dumps(tools or [], sort_keys=True, default=str)
    except Exception:
        return "[]"
