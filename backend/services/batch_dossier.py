"""Bounded batch dossier assembly for mandatory PI review."""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional

from backend.models.plan_text import plan_text, derive_overview
from backend.services.execution_status import round_execution_status
from backend.services.review_history import bounded_review_projection

BATCH_DOSSIER_MAX_CHARS = 60_000
MAX_CURRENT_RECEIPTS = 40
MAX_PRIOR_RECEIPTS = 10
MAX_FINDINGS = 30
MAX_FIGURES = 20
MAX_TABLES = 20


def _excerpt(value: Any, limit: int, *, from_end: bool = False) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    if from_end:
        return "..." + text[-(limit - 3):]
    return text[: limit - 3] + "..."


def _same_lineage(state: Any, record: Any) -> bool:
    from backend.services.lineage_visibility import record_visible_for_state

    return record_visible_for_state(record, state)


def _review_status(value: Any) -> str:
    status = getattr(value, "review_status", "")
    return str(getattr(status, "value", status) or "")


def _mandate_projection(mandate: Any) -> Dict[str, Any]:
    """The complete captured policy inputs the review decision must obey."""
    if mandate is None:
        return {}
    cohort = getattr(mandate, "cohort_authorization", None)
    return {
        "version": int(getattr(mandate, "version", 0) or 0),
        "objective_id": str(getattr(mandate, "objective_id", "") or ""),
        "objective": _excerpt(getattr(mandate, "objective", ""), 2_000),
        "constraints": [
            _excerpt(item, 1_000)
            for item in (getattr(mandate, "constraints", None) or [])[:40]
        ],
        "red_lines": [
            {
                "id": str(getattr(item, "id", "") or ""),
                "text": _excerpt(getattr(item, "text", ""), 1_000),
            }
            for item in (getattr(mandate, "red_lines", None) or [])[:40]
        ],
        "reserved_decisions": [
            str(item)
            for item in (getattr(mandate, "reserved_decisions", None) or [])[:20]
        ],
        "autonomy": str(getattr(mandate, "autonomy", "") or ""),
        "soft_escalation_timeout_seconds": getattr(
            mandate, "soft_escalation_timeout_seconds", -1,
        ),
        "cohort_authorization": (
            {
                "allowed_excluded_samples": list(
                    getattr(cohort, "allowed_excluded_samples", None) or []
                )[:100],
                "allowed_excluded_groups": list(
                    getattr(cohort, "allowed_excluded_groups", None) or []
                )[:100],
                "allowed_regroupings": list(
                    getattr(cohort, "allowed_regroupings", None) or []
                )[:100],
            }
            if cohort is not None else None
        ),
    }


def _claim_projection(state: Any, scope: str) -> List[Dict[str, Any]]:
    try:
        from backend.services.claim_ledger import (
            claim_prompt_projection,
            scope_for_state,
        )

        return claim_prompt_projection(
            state,
            scope=scope or scope_for_state(state),
            limit=40,
            include_lifecycles=("active",),
        )
    except Exception:
        return []


def _literature_reference_projection(state: Any) -> List[Dict[str, Any]]:
    from backend.services.lineage_visibility import record_visible_for_state

    values = []
    for reference in getattr(state, "literature_references", None) or []:
        if not record_visible_for_state(reference, state):
            continue
        values.append({
            "reference_id": str(reference.id),
            "pmid": str(reference.pmid or ""),
            "title": _excerpt(reference.title, 300),
            "year": str(reference.year or ""),
            "source_kind": str(reference.source_kind),
            "source_id": str(reference.source_id),
        })
    return values[-40:]


def _consultation_projection(
    state: Any, *, review_id: str,
) -> List[Dict[str, Any]]:
    from backend.services.literature_ledger import (
        consultation_projection,
        consultation_rows,
    )

    rows = [
        row for row in consultation_rows(state)
        if not review_id or str(row.review_id) == str(review_id)
    ]
    return consultation_projection(state, rows[:2])


def _score_projection(state: Any) -> List[Dict[str, Any]]:
    from backend.services.lineage_visibility import record_visible_for_state

    return [
        {
            "score_id": str(score.id),
            "score_name": str(score.score_name),
            "method": str(score.method),
            "execution_id": str(score.execution_id or ""),
            "execution_binding_status": str(score.execution_binding_status),
            "is_current": bool(score.is_current),
            "round_number": int(score.round_number or 0),
        }
        for score in (getattr(state, "score_definitions", None) or [])
        if record_visible_for_state(score, state)
    ][-20:]


def _rewritten_proposal_projection(state: Any) -> List[Dict[str, Any]]:
    """Rewrite audits from durable records, never from pending review state.

    Lineage visibility is the durable scope: a plan revision may advance the
    round, and the next review must still be able to see (without auto
    restoring) the proposal the user replaced.
    """
    from backend.services.lineage_visibility import record_visible_for_state

    values = []
    for record in getattr(state, "batch_reviews", None) or []:
        if str(getattr(record, "origin", "") or "") != "proposal_rewrite":
            continue
        if not record_visible_for_state(record, state):
            continue
        values.append({
            "id": str(getattr(record, "id", "") or ""),
            "dispatch_id": str(getattr(record, "dispatch_id", "") or ""),
            "round_number": int(getattr(record, "round_number", 0) or 0),
            "plan_id": str(getattr(record, "plan_id", "") or ""),
            "proposal_revision": int(
                getattr(record, "proposal_revision", 0) or 0
            ),
            "actor": str(getattr(record, "actor", "") or ""),
            "rewrite_reason": _excerpt(
                getattr(record, "rewrite_reason", ""), 1_000,
            ),
            "control_action": str(
                getattr(record, "control_action", "") or ""
            ),
            "continuation": getattr(record, "continuation", None),
            "requested_changes": _excerpt(
                getattr(record, "requested_changes", None), 2_000,
            ),
            "reasoning": _excerpt(getattr(record, "reasoning", ""), 2_000),
            "proposed_claims": list(
                getattr(record, "proposed_claims", None) or []
            )[:40],
            "claim_relations": list(
                getattr(record, "claim_relations", None) or []
            )[:100],
            "created_at": getattr(record, "created_at", None),
        })
    return values[-8:]


def _receipt(state: Any, execution: Any, *, current_plan_id: str) -> Dict[str, Any]:
    plan_id = str(getattr(execution, "plan_id", "") or "")
    return {
        "execution_id": str(getattr(execution, "id", "") or ""),
        "status": str(getattr(execution, "execution_status", "") or "unknown"),
        "purpose": str(getattr(execution, "execution_purpose", "") or ""),
        "code": _excerpt(getattr(execution, "code", ""), 1_500),
        "output": _excerpt(getattr(execution, "output", ""), 1_000, from_end=True),
        "error": _excerpt(getattr(execution, "error", ""), 1_000, from_end=True),
        "plan_id": plan_id,
        "dispatch_id": str(getattr(execution, "dispatch_id", "") or ""),
        "plan_binding_status": str(
            getattr(execution, "plan_binding_status", "") or ""
        ),
        "from_previous_version": bool(
            current_plan_id and plan_id and plan_id != current_plan_id
        ),
        "has_error": bool(getattr(execution, "error", None)),
        "design_observations": [
            item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item)
            for item in (getattr(execution, "design_observations", None) or [])
        ],
    }


def _finding_projection(records: Iterable[Any]) -> List[Dict[str, Any]]:
    result = []
    for record in records or []:
        if not isinstance(record, dict):
            continue
        result.append({
            "id": str(record.get("id") or "")[:240],
            "text": _excerpt(record.get("text"), 1_500),
            "plan_id": str(record.get("plan_id") or ""),
            "evidence_status": str(record.get("evidence_status") or "unverified"),
            "semantic_status": str(record.get("semantic_status") or "unverified"),
            "evidence_execution_ids": [
                str(value) for value in
                (record.get("evidence_execution_ids") or [])[:40]
            ],
            "claimed_evidence_execution_ids": [
                str(value) for value in
                (record.get("claimed_evidence_execution_ids")
                 or record.get("candidate_evidence_execution_ids") or [])[:40]
            ],
        })
    return result


def _figure(state: Any, figure: Any, *, dispatch_id: str) -> Dict[str, Any]:
    return {
        "id": str(getattr(figure, "id", "") or ""),
        "name": str(getattr(figure, "name", "") or ""),
        "figure_type": str(getattr(figure, "figure_type", "") or ""),
        "description": _excerpt(getattr(figure, "description", ""), 1_000),
        "plan_id": str(getattr(figure, "plan_id", "") or ""),
        "dispatch_id": str(getattr(figure, "dispatch_id", "") or ""),
        "source_execution_id": str(
            getattr(figure, "source_execution_id", "") or ""
        ),
        "review_status": _review_status(figure),
        "pi_feedback": _excerpt(getattr(figure, "pi_feedback", ""), 1_500),
        "interpretation": _excerpt(getattr(figure, "interpretation", ""), 1_500),
        "review_unavailable": bool(getattr(figure, "review_unavailable", False)),
        "layout_violations": list(getattr(figure, "layout_violations", None) or [])[:8],
        "unresolved_must_fix": list(
            getattr(figure, "unresolved_must_fix", None) or []
        )[:8],
        "from_previous_dispatch": bool(
            dispatch_id
            and str(getattr(figure, "dispatch_id", "") or "") != dispatch_id
        ),
    }


def _table(table: Any, *, dispatch_id: str) -> Dict[str, Any]:
    return {
        "id": str(getattr(table, "id", "") or ""),
        "name": str(getattr(table, "name", "") or ""),
        "description": _excerpt(getattr(table, "description", ""), 1_000),
        "columns": [str(value) for value in (getattr(table, "columns", None) or [])][:60],
        "total_rows": int(getattr(table, "total_rows", 0) or 0),
        "review_status": _review_status(table),
        "pi_feedback": _excerpt(getattr(table, "pi_feedback", ""), 1_500),
        "plan_id": str(getattr(table, "plan_id", "") or ""),
        "dispatch_id": str(getattr(table, "dispatch_id", "") or ""),
        "source_execution_id": str(
            getattr(table, "source_execution_id", "") or ""
        ),
        "from_previous_dispatch": bool(
            dispatch_id
            and str(getattr(table, "dispatch_id", "") or "") != dispatch_id
        ),
    }


def _fit_dossier(payload: Dict[str, Any], max_chars: int) -> Dict[str, Any]:
    """Bound one dossier by section, never by slicing serialized JSON."""
    omitted: Dict[str, List[str]] = {}

    def size() -> int:
        return len(json.dumps(payload, ensure_ascii=False, default=str))

    def mark(kind: str, value: Any) -> None:
        text = str(value or "")[:240]
        if text and text not in omitted.setdefault(kind, []):
            omitted[kind].append(text)

    def refresh() -> None:
        if omitted:
            payload["omitted"] = omitted
        else:
            payload.pop("omitted", None)

    # Prior context yields first, then non-current artifacts, then current
    # receipts.  Every removed ID remains addressable via inspect.
    for key, kind, id_key in (
        ("prior_batch_receipts", "execution", "execution_id"),
        ("prior_findings", "finding", None),
        ("prior_batch_reviews", "review", "id"),
    ):
        values = payload.get(key) or []
        while size() > max_chars and values:
            removed = values.pop(0)
            mark(
                kind,
                removed.get(id_key) if isinstance(removed, dict) and id_key else removed,
            )
            refresh()
    for key, kind, id_key in (
        ("rewritten_proposals", "review", "id"),
        ("claims", "claim", "id"),
        ("literature_references", "reference", "reference_id"),
        ("score_definitions", "score", "score_id"),
    ):
        values = payload.get(key) or []
        while size() > max_chars and values:
            removed = values.pop(0)
            mark(
                kind,
                removed.get(id_key) if isinstance(removed, dict) and id_key else removed,
            )
            refresh()
    for collection, kind, id_key in (
        ("tables", "table", "id"),
        ("figures", "figure", "id"),
    ):
        values = payload.get(collection) or []
        index = len(values) - 1
        while size() > max_chars and index >= 0:
            item = values[index]
            if isinstance(item, dict) and not item.get("from_previous_dispatch"):
                index -= 1
                continue
            removed = values.pop(index)
            mark(kind, removed.get("id") if isinstance(removed, dict) else removed)
            refresh()
            index -= 1
    finding_records = payload.get("finding_records") or []
    while size() > max_chars and finding_records:
        removed = finding_records.pop()
        mark("finding", removed.get("id") if isinstance(removed, dict) else removed)
        for execution_id in removed.get("claimed_evidence_execution_ids") or []:
            mark("execution", execution_id)
        refresh()
    omitted_findings = payload.get("finding_records_omitted") or []
    while size() > max_chars and omitted_findings:
        removed = omitted_findings.pop()
        mark("finding", removed.get("id") if isinstance(removed, dict) else removed)
        refresh()
    if not omitted_findings:
        payload.pop("finding_records_omitted", None)
    receipts = payload.get("execution_receipts") or []
    for receipt in receipts:
        if size() <= max_chars:
            break
        if isinstance(receipt, dict) and receipt.get("code"):
            receipt["code"] = _excerpt(receipt.get("code"), 300)
            receipt["code_omitted"] = True
    while size() > max_chars and receipts:
        removed = receipts.pop(0)
        mark(
            "execution",
            removed.get("execution_id") if isinstance(removed, dict) else removed,
        )
        refresh()
    if size() > max_chars:
        payload["plan_document"] = _excerpt(payload.get("plan_document"), 4_000)
        payload["summary"] = _excerpt(payload.get("summary"), 1_500)
        payload["error"] = _excerpt(payload.get("error"), 1_500, from_end=True)
        refresh()
    if size() > max_chars:
        compact = {
            kind: [str(value)[:120] for value in values[:256]]
            for kind, values in omitted.items()
        }
        payload["omitted"] = compact
    return payload


def build_batch_dossier(
    analysis_state: Any,
    result: Dict[str, Any],
    *,
    plan: Any,
    dispatch: Any,
    batch_id: str,
    direction: str = "",
    summary: str = "",
    readiness: Optional[Dict[str, Any]] = None,
    design_change: Optional[Dict[str, Any]] = None,
    work_done: Optional[List[Dict[str, Any]]] = None,
    mandate: Any = None,
    review_id: str = "",
) -> Dict[str, Any]:
    """Assemble the one bounded review dossier for a completed batch."""
    round_number = int(getattr(analysis_state, "current_round", 0) or 0)
    plan_id = str(getattr(plan, "id", "") or "")
    lineage = str(getattr(analysis_state, "restore_branch_id", None) or "main")
    dispatch_id = str(getattr(dispatch, "dispatch_id", "") or "") if dispatch else ""
    receipts = [
        receipt for receipt in (getattr(analysis_state, "code_history", None) or [])
        if int(getattr(receipt, "round_number", -1) or -1) == round_number
        and _same_lineage(analysis_state, receipt)
    ]
    current_receipts = [
        receipt for receipt in receipts
        if dispatch_id and str(getattr(receipt, "dispatch_id", "") or "") == dispatch_id
    ]
    if not current_receipts:
        current_receipts = [
            receipt for receipt in receipts
            if str(getattr(receipt, "plan_id", "") or "") == plan_id
            and not getattr(receipt, "dispatch_id", None)
        ]
    current_ids = {str(getattr(item, "id", "") or "") for item in current_receipts}
    prior_receipts = [
        receipt for receipt in receipts
        if str(getattr(receipt, "id", "") or "") not in current_ids
    ]
    current_receipts = current_receipts[-MAX_CURRENT_RECEIPTS:]
    prior_receipts = prior_receipts[-MAX_PRIOR_RECEIPTS:]
    all_selected = {str(getattr(item, "id", "") or "") for item in current_receipts}

    figures = [
        item for item in (getattr(analysis_state, "publication_figures", None) or [])
        if int(getattr(item, "round_number", -1) or -1) == round_number
        and _same_lineage(analysis_state, item)
    ]
    figures.sort(key=lambda item: 0 if (
        dispatch_id and str(getattr(item, "dispatch_id", "") or "") == dispatch_id
    ) else 1)
    tables = [
        item for item in (getattr(analysis_state, "publication_tables", None) or [])
        if int(getattr(item, "round_number", -1) or -1) == round_number
        and _same_lineage(analysis_state, item)
    ]
    tables.sort(key=lambda item: 0 if (
        dispatch_id and str(getattr(item, "dispatch_id", "") or "") == dispatch_id
    ) else 1)

    prior_findings: List[str] = []
    for step in reversed(getattr(analysis_state, "analysis_log", None) or []):
        if int(getattr(step, "round_number", 0) or 0) != round_number:
            continue
        step_lineage = getattr(step, "lineage_id", None)
        if step_lineage is not None and not _same_lineage(analysis_state, step):
            continue
        if str(getattr(step, "step_type", "") or "") != "report_findings":
            continue
        for item in getattr(step, "findings", None) or []:
            text = str(item).strip()
            if text and text not in prior_findings:
                prior_findings.append(text)
        if len(prior_findings) >= 20:
            break

    handoffs = list(getattr(analysis_state.analysis_journal, "handoffs", None) or [])
    # The dossier may only show the dispatch's own committed handoff.  An
    # unrelated earlier handoff would be a wider citation set than the one the
    # Supervisor actually produced for this attempt.
    handoff = next(
        (
            record for record in reversed(handoffs)
            if dispatch_id and str(getattr(record, "dispatch_id", "") or "") == dispatch_id
        ),
        None,
    )
    design_observations = []
    for receipt in current_receipts + prior_receipts:
        for observation in getattr(receipt, "design_observations", None) or []:
            design_observations.append(
                observation.model_dump(mode="json")
                if hasattr(observation, "model_dump") else dict(observation)
            )

    from backend.services.execution_cycles import (
        additional_cycles_limit,
        additional_cycles_used,
    )

    budget_scope = str(
        getattr(dispatch, "budget_scope", "") or f"r{round_number}:stage1"
    )
    all_finding_records = _finding_projection(result.get("finding_records"))
    dossier = {
        "batch_id": batch_id,
        "dispatch_id": dispatch_id,
        "round_number": round_number,
        "budget_scope": budget_scope,
        "stage": str(getattr(dispatch, "stage", "") or getattr(plan, "stage", "") or ""),
        "plan_id": plan_id,
        "plan_version": plan_id,
        "direction": str(direction or ""),
        "plan_document": plan_text(plan, max_chars=24_000),
        "plan_overview": derive_overview(plan_text(plan))[:400],
        "cohort_declaration_id": str(
            getattr(plan, "cohort_declaration_id", "") or ""
        ),
        "status": str(result.get("status") or "unknown"),
        "summary": _excerpt(summary or result.get("summary") or "", 6_000),
        "error": _excerpt(result.get("error") or "", 4_000),
        "findings": [_excerpt(item, 2_000) for item in (result.get("findings") or [])[:MAX_FINDINGS]],
        "finding_records": all_finding_records[:MAX_FINDINGS],
        "finding_records_omitted": all_finding_records[MAX_FINDINGS:],
        "figures": [_figure(analysis_state, item, dispatch_id=dispatch_id) for item in figures[:MAX_FIGURES]],
        "tables": [_table(item, dispatch_id=dispatch_id) for item in tables[:MAX_TABLES]],
        "execution_receipts": [
            _receipt(analysis_state, item, current_plan_id=plan_id)
            for item in current_receipts
        ],
        "prior_batch_receipts": [
            _receipt(analysis_state, item, current_plan_id=plan_id)
            for item in prior_receipts
        ],
        "prior_findings": prior_findings[:12],
        "prior_batch_reviews": bounded_review_projection(
            analysis_state, lineage_id=lineage, limit=4,
        ),
        "budget": {
            "scope": budget_scope,
            "used": additional_cycles_used(
                analysis_state, budget_scope=budget_scope,
            ),
            "limit": additional_cycles_limit(
                analysis_state, budget_scope=budget_scope, mandate=mandate,
            ),
        },
        "projected_round_status": round_execution_status(
            analysis_state, result.get("status"),
        ),
        "readiness": dict(readiness or {}),
        "agent_suggestions": [
            _excerpt(item, 1_000)
            for item in (result.get("agent_suggestions") or [])[:20]
        ],
        "work_done": list(work_done or [])[:40],
        "handoff": (
            {
                "id": str(getattr(handoff, "id", "") or ""),
                "dispatch_id": getattr(handoff, "dispatch_id", None),
                "items": [
                    item.model_dump(mode="json")
                    if hasattr(item, "model_dump") else dict(item)
                    for item in getattr(handoff, "items", None) or []
                ],
                "sort": "summary_never_evidence",
            }
            if handoff is not None else None
        ),
        "design_change": dict(design_change or {
            "trigger": False,
            "unmeasurable": [],
            "changes": [],
        }),
        "design_observations": design_observations[:60],
        "mandate": _mandate_projection(mandate),
        "claims": _claim_projection(analysis_state, ""),
        "literature_references": _literature_reference_projection(analysis_state),
        "literature_consultations": _consultation_projection(
            analysis_state, review_id=review_id,
        ),
        "score_definitions": _score_projection(analysis_state),
        "rewritten_proposals": _rewritten_proposal_projection(
            analysis_state,
        ),
    }
    omitted: Dict[str, List[str]] = {}
    for finding in all_finding_records[MAX_FINDINGS:]:
        finding_id = str((finding or {}).get("id") or "")
        if finding_id:
            omitted.setdefault("finding", []).append(finding_id)
    for receipt in receipts:
        receipt_id = str(getattr(receipt, "id", "") or "")
        if receipt_id and receipt_id not in all_selected:
            omitted.setdefault("execution", []).append(receipt_id)
    for figure in figures[MAX_FIGURES:]:
        omitted.setdefault("figure", []).append(str(getattr(figure, "id", "") or ""))
    for table in tables[MAX_TABLES:]:
        omitted.setdefault("table", []).append(str(getattr(table, "id", "") or ""))
    if omitted:
        dossier["omitted"] = omitted
    return _fit_dossier(dossier, BATCH_DOSSIER_MAX_CHARS)
