"""Pure mandate policy: citations, host triggers, and authority classification."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from backend.models.schemas import AnalysisState, ResearchMandate

MANDATE_GATES = (
    "plan_review", "plan_revision", "annotation", "direction",
    "round_acceptance", "integration",
)
_RED_LINE_RE = re.compile(r"\[red_line:([^\]\s]+)\]")
_OBJECTIVE_RE = re.compile(r"\[objective(?::([^\]\s]+))?\]")


def prompt_mandate_lines(mandate: ResearchMandate) -> str:
    lines = [
        "You are the co-PI; the user is the PI and retains final authority.",
        f"Mandate objective id: {mandate.objective_id}",
        f"Mandate objective: {mandate.objective or '(not specified)'}",
        f"Autonomy: {mandate.autonomy}",
    ]
    if mandate.constraints:
        lines.append("Constraints:")
        lines.extend(f"- {item}" for item in mandate.constraints)
    if mandate.red_lines:
        lines.append("Red lines (cite by id):")
        lines.extend(f"- [{line.id}] {line.text}" for line in mandate.red_lines)
    if mandate.reserved_decisions:
        lines.append(
            "Reserved decisions (always ask the PI): "
            + ", ".join(mandate.reserved_decisions)
        )
    lines.append(
        "To request authority, put [red_line:<id>] or "
        "[objective:<objective_id>] in why_asking. Authority questions never timeout."
    )
    return "\n".join(lines)


def scan_citations(
    mandate: ResearchMandate, why_asking: str,
) -> Dict[str, Any]:
    text = str(why_asking or "")
    known = {line.id for line in mandate.red_lines}
    cited = []
    for match in _RED_LINE_RE.finditer(text):
        value = match.group(1)
        if value in known and value not in cited:
            cited.append(value)
    objective_id: Optional[str] = None
    for match in _OBJECTIVE_RE.finditer(text):
        value = match.group(1)
        if value is None or value == mandate.objective_id:
            objective_id = mandate.objective_id
            break
    unknown_authority_reference = bool(
        list(_RED_LINE_RE.finditer(text))
        or [m for m in _OBJECTIVE_RE.finditer(text)
            if m.group(1) is not None and m.group(1) != mandate.objective_id]
    ) and not cited and objective_id is None
    return {
        "cited_red_lines": cited,
        "cited_objective_id": objective_id,
        "unknown_authority_reference": unknown_authority_reference,
    }


def classify_escalation(
    mandate: ResearchMandate,
    why_asking: str,
    proposed_category: Optional[str] = None,
) -> Dict[str, Any]:
    citations = scan_citations(mandate, why_asking)
    authority = bool(
        citations["cited_red_lines"] or citations["cited_objective_id"]
        or proposed_category == "authority"
    )
    category = "authority" if authority else "judgement"
    return {"category": category, **citations}


def annotation_risk_details(state: AnalysisState) -> List[str]:
    ann = getattr(state, "annotation_state", None)
    if ann is None:
        return ["annotation_state is absent (partition digest unavailable)"]
    details: List[str] = []
    lows = [
        cluster.cluster_id
        for cluster in (getattr(ann, "cluster_annotations", None) or [])
        if str(getattr(cluster, "confidence", "")).lower() == "low"
    ]
    if lows:
        details.append(
            "low-confidence labels not raised by validation: "
            + ", ".join(str(item) for item in lows[:20])
        )
    status = str(getattr(ann, "validation_status", "") or "")
    if status in {"failed", "partial"}:
        details.append(f"annotation validation status={status}")
    source = getattr(ann, "annotation_source", None)
    digest = source.get("partition_digest") if isinstance(source, dict) else None
    if not isinstance(digest, str) or not digest:
        details.append("annotation_source.partition_digest is missing")
    return details


def sample_count_conflict_details(state: AnalysisState) -> List[str]:
    return [
        (
            f"{record.group_name or record.group_id or 'ungrouped'} "
            f"{record.section}/{record.data_type}: detected "
            f"{record.detected_count} vs declared {record.declared_count}"
        )
        for record in (getattr(state, "detected_sample_counts", None) or [])
        if bool(getattr(record, "conflicts", False))
    ]


def evaluate_predecision_triggers(
    state: AnalysisState,
    gate: str,
    mandate: ResearchMandate,
) -> Optional[Dict[str, Any]]:
    """Return one trigger with precedence, or None.

    The chosen ``code`` follows ``reserved -> annotation risk -> sample count``,
    while ``all_details`` includes every trigger that matched so the host
    question explains the complete reason it was withheld.
    """
    if gate not in MANDATE_GATES:
        return None
    details: List[str] = []
    reserved = gate in set(mandate.reserved_decisions or [])
    if reserved:
        details.append(f"reserved decision: {gate}")
    annotation_risk: List[str] = []
    if gate == "annotation":
        annotation_risk = annotation_risk_details(state)
        details.extend(annotation_risk)
    sample = sample_count_conflict_details(state)
    details.extend(f"sample-count conflict: {item}" for item in sample)
    code = (
        "reserved_decision" if reserved
        else "annotation_risk" if annotation_risk
        else "sample_count_conflict" if sample
        else None
    )
    if code is None:
        return None
    return {
        "code": code,
        "detail": "; ".join(details)[:1800],
        "all_details": details,
    }


def early_stop_detail(
    *,
    gate: str,
    action: Dict[str, Any],
    selected_keys: set,
    completed_keys: set,
    active_batch_incomplete: bool,
    active_batch_has_unattempted: bool,
) -> Optional[str]:
    kind = str((action or {}).get("action", ""))
    is_stop = (gate == "round_acceptance" and kind == "stop")
    is_finalize = (gate == "integration" and kind == "finalize")
    is_empty_direction = (
        gate == "direction"
        and kind == "select"
        and not (action.get("selections") or [])
    )
    if not (is_stop or is_finalize or is_empty_direction):
        return None
    missing = sorted(set(selected_keys) - set(completed_keys))
    if missing or active_batch_incomplete or active_batch_has_unattempted:
        pieces = []
        if missing:
            pieces.append("unfinished selected directions: " + ", ".join(missing[:20]))
        if active_batch_incomplete:
            pieces.append("the active direction batch is incomplete")
        if active_batch_has_unattempted:
            pieces.append("the active batch still has unattempted directions")
        return "; ".join(pieces)[:1800]
    return None
