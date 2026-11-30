"""Pure mandate policy: citations, host triggers, and authority classification."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional

from backend.models.schemas import AnalysisState, ResearchMandate

MANDATE_GATES = (
    "plan_review", "plan_revision", "annotation", "direction",
    "round_acceptance", "integration",
)
_RED_LINE_RE = re.compile(r"\[\s*red_line\s*:\s*([^\]\s]+)\s*\]")
_OBJECTIVE_RE = re.compile(r"\[\s*objective(?:\s*:\s*([^\]\s]+))?\s*\]")

# Only enumerated, understood reasons can be eligible for a policy timer.
# Individual gate owners still enforce their own category and action rules.
_SOFT_REASONS = {
    "sample_count_conflict", "annotation_low_confidence", "conclusion_readiness_incomplete",
    "execution_cycle_budget_exhausted", "run_budget_exhausted", "execution_readiness",
    "wall_clock_budget_exhausted", "direction_round_budget_exhausted",
}

# Known quality limitations are disclosed instead of presented as a user
# authorization hold.  With the explicit unattended opt-in (B5b) disabled they
# keep the gate mode's existing manual/timer rule; with it enabled they block
# that automatic handling.  Anything not enumerated here (unknown trigger,
# reserved decision, authority reference, recovery uncertainty) stays human.
QUALITY_REASON_CODES = frozenset({
    "annotation_validation_failed",
    "annotation_partition_unverified",
    "core_claim_contradiction",
    "conclusion_readiness_assessment_failed",
})


def _reason(code: str, detail: str) -> Dict[str, Any]:
    return {
        "code": code,
        "detail": str(detail),
        "requires_human": code not in _SOFT_REASONS and code not in QUALITY_REASON_CODES,
        "quality": code in QUALITY_REASON_CODES,
    }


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
        "[objective:<objective_id>] in why_asking, or set cited_red_lines and cited_objective_id on the question. Authority questions never timeout."
    )
    return "\n".join(lines)


def scan_citations(
    mandate: ResearchMandate, why_asking: Any,
) -> Dict[str, Any]:
    question = why_asking
    get = question.get if isinstance(question, dict) else lambda k, d=None: getattr(question, k, d)
    text = question if isinstance(question, str) else str(get("why_asking") or "")
    structured = get("cited_red_lines") or []
    objective = get("cited_objective_id")
    known = {line.id for line in mandate.red_lines}
    cited = []
    unknown_ids: List[str] = []
    for value in [*structured, *_RED_LINE_RE.findall(text)]:
        value = str(value).strip()
        if value in known:
            if value not in cited:
                cited.append(value)
        elif value not in unknown_ids:
            unknown_ids.append(value)
    objective_id: Optional[str] = None
    objectives = [objective.strip()] if isinstance(objective, str) and objective.strip() else []
    for value in [*objectives, *(match.group(1) for match in _OBJECTIVE_RE.finditer(text))]:
        if value is None or value == mandate.objective_id:
            objective_id = mandate.objective_id
            continue
        marker = f"objective:{value}"
        if marker not in unknown_ids:
            unknown_ids.append(marker)
    unknown_authority_reference = bool(unknown_ids)
    return {
        "cited_red_lines": cited,
        "cited_objective_id": objective_id,
        "unknown_authority_reference": unknown_authority_reference,
        "unknown_authority_ids": unknown_ids,
    }


def classify_escalation(
    mandate: ResearchMandate,
    why_asking: Any,
    proposed_category: Optional[str] = None,
) -> Dict[str, Any]:
    citations = scan_citations(mandate, why_asking)
    authority = bool(
        citations["cited_red_lines"] or citations["cited_objective_id"]
        or proposed_category == "authority"
    )
    category = "authority" if authority else "judgement"
    return {"category": category, **citations}


def _annotation_risk_reasons(state: AnalysisState) -> List[Dict[str, Any]]:
    ann = getattr(state, "annotation_state", None)
    if ann is None:
        return [_reason(
            "annotation_partition_unverified",
            "annotation_state is absent (partition digest unavailable)",
        )]
    reasons: List[Dict[str, Any]] = []
    lows = [
        cluster.cluster_id
        for cluster in (getattr(ann, "cluster_annotations", None) or [])
        if str(getattr(cluster, "confidence", "")).lower() == "low"
    ]
    if lows:
        reasons.append(_reason(
            "annotation_low_confidence",
            "low-confidence labels not raised by validation: "
            + ", ".join(str(item) for item in lows[:20])
            + (f" (first 20 of {len(lows)} clusters)" if len(lows) > 20 else ""),
        ))
    status = str(getattr(ann, "validation_status", "") or "")
    if status in {"failed", "partial"}:
        reasons.append(_reason(
            "annotation_validation_failed",
            f"annotation validation status={status}",
        ))
    source = getattr(ann, "annotation_source", None)
    digest = source.get("partition_digest") if isinstance(source, dict) else None
    if not isinstance(digest, str) or not digest:
        reasons.append(_reason(
            "annotation_partition_unverified",
            "annotation_source.partition_digest is missing",
        ))
    return reasons


def annotation_risk_details(state: AnalysisState) -> List[str]:
    return [item["detail"] for item in _annotation_risk_reasons(state)]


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


def _signature(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sample_conflict_signature(state: AnalysisState) -> str:
    file_fields = {"id", "filename", "file_path", "group_id", "sample_number", "section", "data_type"}
    files = [{k: getattr(f, k, None) for k in file_fields} for f in state.data_files]
    groups = [[g.id, g.sample_count] for g in state.treatment_groups]
    conflicts = [
        dict(vars(rec)) for rec in state.detected_sample_counts if rec.conflicts
    ]
    return _signature([sorted(rows, key=_signature) for rows in (files, groups, conflicts)])


def _annotation_signature(state: AnalysisState) -> Optional[str]:
    annotation = state.annotation_state
    if annotation is None:
        return None
    source = annotation.annotation_source or {}
    partition = source.get("partition_digest") if isinstance(source, dict) else None
    if not isinstance(partition, str) or not partition.strip():
        return None
    low_clusters = sorted({
        c.cluster_id for c in annotation.cluster_annotations if str(c.confidence).lower() == "low"
    })
    return _signature([partition, low_clusters, annotation.validation_status])


def presented_acknowledgements(trigger: Any) -> Dict[str, str]:
    return {
        item["code"]: item["acknowledgement_digest"]
        for item in (trigger or {}).get("reasons") or []
        if isinstance(item, dict) and item.get("code") in {"annotation_low_confidence", "sample_count_conflict"}
        and isinstance(item.get("acknowledgement_digest"), str)
    }


def applied_acknowledgements(state, gate, answer) -> None:
    """Bind the host's presented input identity to a committed human decision."""
    if answer.get("actor") != "user" or answer.get("hard_wait_confirmed") is not True:
        return
    from .gate_decisions import gate_context
    from .lineage_visibility import current_lineage_id

    context = gate_context(state, gate)
    instance = answer.get("instance_id")
    revision = answer.get("presentation_revision")
    if (not instance or instance != context.get("instance_id")
            or answer.get("session_id") != str(state.id)
            or answer.get("lineage_id") != current_lineage_id(state)):
        return
    decision = next((r for r in reversed(state.gate_decision_records) if r.id == answer.get("decision_id")), None)
    if (decision is None or decision.actor != "user" or decision.gate != gate
            or decision.gate_instance_id != instance or decision.reversed_by
            or decision.lineage_id != current_lineage_id(state)):
        return
    action = (answer.get("action") or {}).get("action") or decision.action.get("action")
    if action not in {"approve", "confirm", "continue", "select", "finalize"}:
        return
    if decision.action.get("applied") is False or (answer.get("result") or {}).get("applied") is False:
        return
    row_id = answer.get("escalation_id") or decision.escalation_id
    if row_id:
        row = next((r for r in state.escalations if r.id == row_id), None)
        if (row is None or row.gate != gate or row.gate_instance_id != instance
                or row.question_revision != row.acknowledgement_question_revision
                or answer.get("question_revision") != row.question_revision
                or decision.escalation_id and decision.escalation_id != row.id):
            return
        digests = row.presented_acknowledgements
    else:
        if not revision or revision != context.get("presentation_revision"):
            return
        digests = presented_acknowledgements({"reasons": context.get("trigger_reasons")})
    if digests:
        decision.acknowledgement_digests = dict(digests)


def observe_annotation_gate(state: AnalysisState, context: dict, trigger: Any) -> None:
    """One host-policy evaluation per presented nonlegacy annotation gate."""
    instance = context.get("instance_id")
    if not instance or context.get("annotation_metrics_instance") == instance:
        return
    metrics = state.annotation_gate_metrics
    evaluated = int(metrics.get("evaluated", 0)) + 1
    codes = {r["code"] for r in (trigger or {}).get("reasons") or []}
    triggered = int(metrics.get("triggered", 0)) + int(any(c.startswith("annotation_") for c in codes))
    low = int(metrics.get("low_confidence_triggered", 0)) + int("annotation_low_confidence" in codes)
    state.annotation_gate_metrics = {
        "evaluated": evaluated, "triggered": triggered, "trigger_rate": triggered / evaluated,
        "low_confidence_triggered": low, "low_confidence_trigger_rate": low / evaluated,
    }
    context["annotation_metrics_instance"] = instance


def _evaluate_trigger_reasons(
    state: AnalysisState,
    gate: str,
    mandate: ResearchMandate,
    *,
    persist: bool = True,
) -> List[Dict[str, Any]]:
    """Collect every simultaneously matched trigger as typed reason dicts."""
    if gate not in MANDATE_GATES:
        return []
    reasons: List[Dict[str, Any]] = []
    reserved_names = set(mandate.reserved_decisions or [])
    # "reserved plan_review" covers the initial review and every revision
    # (plan_revision); "reserved plan_revision" covers revisions only.
    reserved_name = (
        gate
        if gate in reserved_names
        else (
            "plan_review"
            if gate == "plan_revision" and "plan_review" in reserved_names
            else None
        )
    )
    if reserved_name is not None:
        reasons.append(_reason("reserved_decision", f"reserved decision: {reserved_name}"))
    if gate == "annotation":
        reasons.extend(_annotation_risk_reasons(state))
    for item in sample_count_conflict_details(state):
        reasons.append(_reason("sample_count_conflict", f"sample-count conflict: {item}"))
    from .lineage_visibility import current_lineage_id

    lineage = current_lineage_id(state)
    acknowledged = {
        (code, digest) for record in getattr(state, "gate_decision_records", [])
        if record.actor == "user" and record.lineage_id == lineage and not record.reversed_by
        for code, digest in record.acknowledgement_digests.items()
    }
    signatures = {}
    for reason in reasons:
        code = reason["code"]
        if code == "sample_count_conflict" and code not in signatures:
            signatures[code] = _sample_conflict_signature(state)
        elif code == "annotation_low_confidence" and code not in signatures:
            signatures[code] = _annotation_signature(state)
        if signatures.get(code):
            reason["acknowledgement_digest"] = signatures[code]
    reasons = [r for r in reasons if (r["code"], r.get("acknowledgement_digest")) not in acknowledged]
    readiness = None
    readiness_checked = False
    readiness_failure = ""
    if gate in {"round_acceptance", "integration"}:
        try:
            from .conclusion_readiness import (
                current_round_readiness,
                readiness_applicable,
            )
            from .lineage_visibility import current_lineage_id

            if gate == "round_acceptance":
                checked = current_round_readiness(state)
                if checked is not None:
                    _result, readiness = checked
                    readiness_checked = True
            else:
                lineage = current_lineage_id(state)
                integration_result = next(
                    (
                        item for item in reversed(
                            getattr(state, "round_results", None) or []
                        )
                        if str(getattr(item, "phase", "") or "") == "integration"
                        and str(getattr(item, "lineage_id", "main") or "main")
                        == lineage
                        and int(getattr(item, "round_number", 0) or 0)
                        == int(getattr(state, "current_round", 0) or 0)
                    ),
                    None,
                )
                if (
                    integration_result is not None
                    and readiness_applicable(integration_result)
                ):
                    from .conclusion_readiness import (
                        assess_conclusion_readiness,
                    )
                    from ..workflow.synthesis_parts.support import (
                        _build_directions_with_results_for_correlation,
                    )

                    sources = _build_directions_with_results_for_correlation(
                        state,
                    )
                    recomputed = assess_conclusion_readiness(
                        state, integration_result, direction_sources=sources,
                    )
                    saved = getattr(
                        integration_result, "conclusion_readiness", None,
                    )
                    readiness = (
                        saved
                        if saved is not None
                        and str(saved.fingerprint)
                        == str(recomputed.fingerprint)
                        else recomputed
                    )
                    readiness_checked = True
        except Exception as exc:
            readiness_checked = True
            readiness_failure = (
                f"assessment_unavailable:{type(exc).__name__}:{exc}"
            )
    if readiness_failure:
        reasons.append(_reason(
            "conclusion_readiness_assessment_failed",
            ("conclusion readiness could not be assessed: " + readiness_failure)[:1500],
        ))
    if readiness_checked and readiness is not None and not readiness.ready:
        reasons.append(_reason(
            "conclusion_readiness_assessment_failed"
            if any(str(item).startswith("assessment_unavailable:") for item in readiness.missing)
            else "conclusion_readiness_incomplete",
            "conclusion readiness is incomplete: "
            + "; ".join(list(readiness.missing)[:20])
            + f" [scope={readiness.scope}; "
            f"targets={', '.join(readiness.target_claim_ids[:20])}; "
            f"fingerprint={readiness.fingerprint}]",
        ))
    contradiction_records = []
    contradiction_failure = ""
    if gate == "round_acceptance":
        try:
            from .ledger_triggers import find_core_claim_contradictions
            from .lineage_visibility import current_lineage_id

            lineage = current_lineage_id(state)
            result = next(
                (
                    item for item in reversed(
                        getattr(state, "round_results", None) or []
                    )
                    if int(getattr(item, "round_number", 0) or 0)
                    == int(getattr(state, "current_round", 0) or 0)
                    and str(getattr(item, "lineage_id", "main") or "main")
                    == lineage
                ),
                None,
            )
            if result is not None:
                contradiction_records = find_core_claim_contradictions(
                    state, persist=persist,
                    round_number=int(getattr(result, "round_number", 0) or 0),
                    lineage_id=lineage,
                    direction_key=str(getattr(result, "direction_key", "") or ""),
                    target_claim_ids=list(getattr(result, "claim_ids", None) or []),
                )
        except Exception as exc:
            contradiction_records = []
            contradiction_failure = (
                "core claim contradiction assessment could not be performed: "
                f"assessment_unavailable:{type(exc).__name__}:{exc}"
            )
    if contradiction_failure:
        # A recheck failure is treated like a contradiction (fail closed).
        reasons.append(_reason(
            "core_claim_contradiction", contradiction_failure[:1500],
        ))
    for record in contradiction_records:
        reasons.append(_reason(
            "core_claim_contradiction",
            "core claim contradiction: "
            f"{record.claim_id} ({', '.join(record.evidence_link_ids[:4])}); "
            "technical source diagnostics: "
            + ", ".join(
                f"stored={stored}, resolved={resolved}, note={note or 'none'}"
                for stored, resolved, note in zip(
                    record.stored_source_valid,
                    record.resolved_source_validity,
                    record.validation_notes,
                )
            )[:1200],
        ))
    return reasons


def evaluate_predecision_triggers(
    state: AnalysisState,
    gate: str,
    mandate: ResearchMandate,
) -> Optional[Dict[str, Any]]:
    """Return one trigger with precedence, or None.

    The chosen ``code`` follows ``reserved -> annotation risk -> sample count``,
    while ``all_details`` includes every trigger that matched so the host
    question explains the complete reason it was withheld. ``reasons`` carries
    every matched trigger as typed ``{code, detail, requires_human, quality}``
    dicts.
    """
    reasons = _evaluate_trigger_reasons(state, gate, mandate)
    if not reasons:
        return None
    details = [item["detail"] for item in reasons]
    codes = [item["code"] for item in reasons]
    code = (
        "reserved_decision" if "reserved_decision" in codes
        else "annotation_risk" if any(code.startswith("annotation_") for code in codes)
        else "sample_count_conflict" if "sample_count_conflict" in codes
        else "conclusion_not_ready" if any(code.startswith("conclusion_readiness_") for code in codes)
        else "core_claim_contradiction" if "core_claim_contradiction" in codes
        else None
    )
    if code is None:
        return None
    return {
        "code": code,
        "detail": "; ".join(details)[:1800],
        "all_details": details,
        "reasons": reasons,
    }


def _projection_reason_key(row: Any) -> Optional[tuple]:
    """Identity of one question whose reasons may be reused in one projection.

    Only the exact open escalation row or the exact rowless native gate may be
    reused.  Two open rows are different questions even on the same gate; a
    question revision or presentation revision change is a new request and
    therefore re-evaluates.
    """
    if isinstance(row, dict):
        gate = str(row.get("gate") or "")
        instance = str(row.get("instance_id") or "")
        if not gate or not instance:
            return None
        return (
            "native", gate, instance,
            row.get("presentation_revision"), row.get("question_revision"),
        )
    if (
        getattr(row, "status", None) == "open"
        and str(getattr(row, "id", "") or "")
    ):
        return (
            "escalation", str(row.id),
            int(getattr(row, "question_revision", 0) or 0),
        )
    return None


def blocking_reasons(
    state: AnalysisState,
    row: Any,
    *,
    cache: Optional[Dict[tuple, List[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """Return every reason for this question or native presentation, including old rows.

    ``cache`` is a per-projection memo owned by one read (for example
    ``AnalysisState.to_api_dict``).  It is never stored on the state or reused
    across requests.  Expiry consumption, recovery and every different question
    call without it and therefore re-verify.
    """
    if row is None:
        return []
    cache_key = _projection_reason_key(row) if cache is not None else None
    if cache_key is not None and cache_key in cache:
        return [dict(item) for item in cache[cache_key]]
    native = isinstance(row, dict)
    get = row.get if native else lambda key, default=None: getattr(row, key, default)
    gate = get("gate") or ""
    if native:
        context = row
    else:
        context = (getattr(state, "pending_gate_context", None) or {}).get(gate, {})
        if (not get("gate_instance_id") or context.get("instance_id") != get("gate_instance_id")
                or context.get("escalation_id") not in (None, "", get("id"))):
            context = {}
    reasons = []
    mandate = get("mandate_snapshot") or context.get("mandate_snapshot")
    if isinstance(mandate, dict):
        try:
            if not ResearchMandate.has_complete_snapshot(mandate):
                raise ValueError("incomplete mandate snapshot")
            mandate = ResearchMandate.model_validate(mandate)
        except ValueError:
            reasons.append(_reason("missing_mandate_policy", "The captured mandate could not be read."))
            mandate = None
    if not mandate and not reasons and (get("mode") or context.get("mode")) in {"tiered", "manual"}:
        reasons.append(_reason("missing_mandate_policy", "The captured mandate is unavailable."))
    mandate = mandate or getattr(state, "research_mandate", None) or ResearchMandate()
    # Older rows did not persist the full trigger set. Reassess only the current
    # question, never combine an archived row with evidence from a later round.
    current = get("status", "open") in {"open", "queued", "timed_out"} and (
        get("round_number") in (None, 0, getattr(state, "current_round", None))
    )
    if current and gate in MANDATE_GATES:
        reasons.extend(_evaluate_trigger_reasons(state, gate, mandate, persist=False))
    if gate in mandate.reserved_decisions or (gate == "plan_revision" and "plan_review" in mandate.reserved_decisions):
        if not any(r["code"] == "reserved_decision" for r in reasons):
            reasons.append(_reason("reserved_decision", f"Reserved decision: {gate}"))
    summary = get("result_summary") or {}
    forced = context.get("forced_hard_trigger") or {}
    sources = [context, summary, forced] if isinstance(forced, dict) else [context, summary]
    for source in sources:
        for item in source.get("trigger_reasons") or source.get("reasons") or []:
            if isinstance(item, dict) and item.get("code"):
                reasons.append(_reason(str(item["code"]), str(item.get("detail") or item["code"])))
    triggers = [(get("hard_trigger"), summary.get("trigger_detail"))]
    for source in sources:
        triggers.append((source.get("trigger_code") or source.get("trigger") or source.get("code"),
                         source.get("trigger_detail") or source.get("detail")))
    if context.get("hard_wait_reason") not in (None, "", "judgement", "hard", "authority"):
        triggers.append((context["hard_wait_reason"], context.get("trigger_detail")))
    if context.get("recovery_requires_user"):
        triggers.append(("recovery_requires_user", "A restored decision requires confirmation."))
    for code, detail in triggers:
        if not isinstance(code, str) or not code:
            continue
        if code == "annotation_risk" and any(r["code"].startswith("annotation_") for r in reasons):
            continue
        if code == "conclusion_not_ready":
            if any(r["code"].startswith("conclusion_readiness_") for r in reasons):
                continue
            code = ("conclusion_readiness_assessment_failed" if "assessment_unavailable" in str(detail)
                    else "conclusion_readiness_incomplete")
        if not any(r["code"] == code for r in reasons):
            reasons.append(_reason(code, str(detail or code)))
    question = get("question")
    citations = scan_citations(mandate, question)
    stored = scan_citations(mandate, {"cited_red_lines": get("cited_red_lines"), "cited_objective_id": get("cited_objective_id")})
    red_lines = list(dict.fromkeys([*stored["cited_red_lines"], *citations["cited_red_lines"]]))
    objective = stored["cited_objective_id"] or citations["cited_objective_id"]
    authority = [f"[red_line:{item}]" for item in red_lines]
    if objective:
        authority.append(f"[objective:{objective}]")
    if (authority or get("category") == "authority" or summary.get("proposed_category") == "authority"
            or context.get("hard_wait_reason") == "authority"):
        reasons.append(_reason("authority_reference", ", ".join(authority) or "PI authorization requested."))
    for unknown in dict.fromkeys([*(get("unknown_authority_ids") or []), *stored["unknown_authority_ids"], *citations["unknown_authority_ids"]]):
        reasons.append(_reason("unknown_authority_reference", f"Unknown authority reference: {unknown}"))
    if get("category") == "hard" and not (get("hard_trigger") or any(code for code, _detail in triggers)):
        reasons.append(_reason("unknown_hard_trigger", "The original hard trigger is unavailable."))
    if context.get("timing_source") in {"offline_expired", "unverifiable"}:
        reasons.append(_reason("recovery_requires_user", "The saved presentation clock cannot be resumed."))
    reasons = list({(r["code"], r["detail"]): r for r in reasons}.values())
    if cache_key is not None:
        cache[cache_key] = [dict(item) for item in reasons]
    return reasons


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
