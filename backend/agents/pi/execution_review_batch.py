"""Bounded evidence, inspection and action normalization for batch review."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

BATCH_DOSSIER_MAX_CHARS = 60_000
INSPECTION_MAX_CHARS = 60_000
MAX_INSPECTION_IDS = 8
MAX_INSPECTION_FIGURE_IDS = 4
MAX_INSPECTION_FIGURES_PER_REVIEW = 8


from backend.services.deliverable_coverage import approved_deliverables, normalize_coverage


def bounded_review_excerpt(value: Any, limit: int, *, from_end: bool = False) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    if from_end:
        return "..." + text[-(limit - 3):]
    return text[: limit - 3] + "..."


def _lineage(state: Any) -> str:
    return str(getattr(state, "restore_branch_id", None) or "main")


def _same_lineage(state: Any, record: Any) -> bool:
    from backend.services.lineage_visibility import record_visible_for_state

    return record_visible_for_state(record, state)


def _batch_receipts(batch: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        item for item in [
            *(batch.get("execution_receipts") or []),
            *(batch.get("prior_batch_receipts") or []),
        ]
        if isinstance(item, dict)
    ]


def _cached_finding(
    state: Any, batch: Dict[str, Any], requested: str,
) -> Optional[Dict[str, Any]]:
    from backend.workflow.helpers import cache_hit

    dispatch_id = str(
        batch.get("dispatch_id") or batch.get("batch_id") or ""
    )
    candidates = []
    if dispatch_id:
        candidates.append(
            cache_hit(state, f"bioinformatics_dispatch:{dispatch_id}")
        )
    cache = getattr(state, "current_round_cache", None)
    if cache is not None:
        candidates.extend(
            value for value in (cache.results or {}).values()
            if isinstance(value, dict)
        )
    for payload in candidates:
        if not isinstance(payload, dict):
            continue
        for record in payload.get("finding_records") or []:
            if (
                isinstance(record, dict)
                and str(record.get("id") or "") == requested
            ):
                return record
    return None


def _claim_inspection_item(
    record: Dict[str, Any], requested: str, omitted: bool,
) -> Dict[str, Any]:
    return {
        "id": requested,
        "kind": "claim",
        "text": bounded_review_excerpt(record.get("text"), 4_000),
        "scope": str(record.get("scope") or ""),
        "status": str(record.get("status") or ""),
        "core": bool(record.get("core", False)),
        "lifecycle": str(record.get("lifecycle") or ""),
        "evidence_kinds": list(record.get("evidence_kinds") or [])[:20],
        "was_omitted_from_dossier": omitted,
    }


def _score_inspection_item(
    record: Dict[str, Any], requested: str, omitted: bool,
) -> Dict[str, Any]:
    return {
        "id": requested,
        "kind": "score",
        "score_name": str(record.get("score_name") or ""),
        "method": str(record.get("method") or ""),
        "execution_id": str(record.get("execution_id") or ""),
        "execution_binding_status": str(
            record.get("execution_binding_status") or ""
        ),
        "is_current": bool(record.get("is_current", False)),
        "round_number": int(record.get("round_number") or 0),
        "was_omitted_from_dossier": omitted,
    }


def _reference_inspection_item(
    record: Dict[str, Any], requested: str, omitted: bool,
) -> Dict[str, Any]:
    return {
        "id": requested,
        "kind": "literature_reference",
        "pmid": str(record.get("pmid") or ""),
        "title": bounded_review_excerpt(record.get("title"), 4_000),
        "year": str(record.get("year") or ""),
        "source_kind": str(record.get("source_kind") or ""),
        "source_id": str(record.get("source_id") or ""),
        "was_omitted_from_dossier": omitted,
    }


def collect_inspection_evidence(
    state: Any,
    batch: Dict[str, Any],
    requested_ids: Any,
    previous: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Resolve current, prior-batch and omitted IDs; unknown IDs are not_found."""
    if isinstance(requested_ids, str):
        values = [requested_ids]
    elif isinstance(requested_ids, (list, tuple, set)):
        values = list(requested_ids)
    else:
        values = []
    normalized: List[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in normalized:
            normalized.append(text)
        if len(normalized) >= MAX_INSPECTION_IDS:
            break
    evidence = [dict(item) for item in (previous or []) if isinstance(item, dict)]
    seen = {str(item.get("id") or "") for item in evidence}

    receipts = {
        str(receipt.get("execution_id") or ""): receipt
        for receipt in _batch_receipts(batch)
    }
    findings = {
        str(record.get("id") or ""): record
        for record in [
            *(batch.get("finding_records") or []),
            *(batch.get("finding_records_omitted") or []),
        ]
        if isinstance(record, dict)
    }
    figures = {
        str(item.get("id") or ""): item
        for item in [
            *(batch.get("figures") or []),
            *((batch.get("artifact_inventory") or {}).get("figures") or []),
        ]
        if isinstance(item, dict)
    }
    tables = {
        str(item.get("id") or ""): item
        for item in (batch.get("tables") or [])
        if isinstance(item, dict)
    }
    claims = {
        str(item.get("id") or ""): item
        for item in (batch.get("claims") or [])
        if isinstance(item, dict)
    }
    scores = {
        str(item.get("score_id") or ""): item
        for item in (batch.get("score_definitions") or [])
        if isinstance(item, dict)
    }
    references = {
        str(item.get("reference_id") or ""): item
        for item in (batch.get("literature_references") or [])
        if isinstance(item, dict)
    }
    omitted = batch.get("omitted") if isinstance(batch.get("omitted"), dict) else {}
    omitted_ids = {
        str(value)
        for values in omitted.values() for value in (values or [])
    }

    for requested in normalized:
        if requested in seen:
            continue
        item: Dict[str, Any]
        if requested in receipts:
            receipt = receipts[requested]
            item = {
                "id": requested,
                "kind": "execution",
                "status": str(receipt.get("execution_status") or receipt.get("status") or ""),
                "code": bounded_review_excerpt(receipt.get("code"), 8_000),
                "output": bounded_review_excerpt(receipt.get("output"), 8_000, from_end=True),
                "error": bounded_review_excerpt(receipt.get("error"), 4_000, from_end=True),
                "plan_id": str(receipt.get("plan_id") or ""),
                "dispatch_id": str(receipt.get("dispatch_id") or ""),
                "was_omitted_from_dossier": requested in omitted_ids,
            }
            description = str(receipt.get("description") or "")
            if description:
                item["description"] = bounded_review_excerpt(description, 1_000)
        elif requested in findings:
            finding = findings[requested]
            item = {
                "id": requested,
                "kind": "finding",
                "text": bounded_review_excerpt(finding.get("text"), 4_000),
                "evidence_status": str(finding.get("evidence_status") or "unverified"),
                "semantic_status": str(finding.get("semantic_status") or "unverified"),
                "evidence_execution_ids": list(
                    finding.get("evidence_execution_ids") or []
                )[:40],
                "claimed_evidence_execution_ids": list(
                    finding.get("claimed_evidence_execution_ids") or []
                )[:40],
                "was_omitted_from_dossier": requested in omitted_ids,
            }
        elif requested in figures:
            figure = figures[requested]
            item = {
                "id": requested,
                "kind": "figure",
                "name": str(figure.get("name") or ""),
                "description": bounded_review_excerpt(figure.get("description"), 4_000),
                "interpretation": bounded_review_excerpt(figure.get("interpretation"), 4_000),
                "review_status": str(figure.get("review_status") or ""),
                "pi_feedback": bounded_review_excerpt(figure.get("pi_feedback"), 4_000),
                "layout_violations": list(figure.get("layout_violations") or [])[:20],
                "was_omitted_from_dossier": requested in omitted_ids,
            }
        elif requested in tables:
            table = tables[requested]
            item = {
                "id": requested,
                "kind": "table",
                "name": str(table.get("name") or ""),
                "description": bounded_review_excerpt(table.get("description"), 4_000),
                "columns": list(table.get("columns") or [])[:80],
                "preview": list(table.get("preview_data") or [])[:8],
                "was_omitted_from_dossier": requested in omitted_ids,
            }
        elif requested in claims:
            item = _claim_inspection_item(
                claims[requested], requested, requested in omitted_ids,
            )
        elif requested in scores:
            item = _score_inspection_item(
                scores[requested], requested, requested in omitted_ids,
            )
        elif requested in references:
            item = _reference_inspection_item(
                references[requested], requested, requested in omitted_ids,
            )
        else:
            # A previously omitted id may still be persisted on the live state.
            from backend.services.claim_ledger import claim_visible_for_state
            from backend.services.lineage_visibility import record_visible_for_state

            persisted_finding = _cached_finding(state, batch, requested)
            persisted = next(
                (
                    execution for execution in (getattr(state, "code_history", None) or [])
                    if str(getattr(execution, "id", "") or "") == requested
                    and _same_lineage(state, execution)
                ),
                None,
            )
            persisted_claim = next(
                (
                    claim for claim in (getattr(state, "claims", None) or [])
                    if str(getattr(claim, "id", "") or "") == requested
                    and claim_visible_for_state(claim, state)
                ),
                None,
            )
            persisted_score = next(
                (
                    score for score in (getattr(state, "score_definitions", None) or [])
                    if str(getattr(score, "id", "") or "") == requested
                    and record_visible_for_state(score, state)
                ),
                None,
            )
            persisted_reference = next(
                (
                    reference
                    for reference in (getattr(state, "literature_references", None) or [])
                    if str(getattr(reference, "id", "") or "") == requested
                    and record_visible_for_state(reference, state)
                ),
                None,
            )
            if persisted_finding is not None:
                item = {
                    "id": requested,
                    "kind": "finding",
                    "text": bounded_review_excerpt(
                        persisted_finding.get("text"), 4_000,
                    ),
                    "evidence_status": str(
                        persisted_finding.get("evidence_status") or "unverified"
                    ),
                    "semantic_status": str(
                        persisted_finding.get("semantic_status") or "unverified"
                    ),
                    "evidence_execution_ids": list(
                        persisted_finding.get("evidence_execution_ids") or []
                    )[:40],
                    "claimed_evidence_execution_ids": list(
                        persisted_finding.get("claimed_evidence_execution_ids")
                        or []
                    )[:40],
                    "was_omitted_from_dossier": requested in omitted_ids,
                }
            elif persisted is not None:
                item = {
                    "id": requested,
                    "kind": "execution",
                    "status": str(getattr(persisted, "execution_status", "") or ""),
                    "code": bounded_review_excerpt(getattr(persisted, "code", ""), 8_000),
                    "output": bounded_review_excerpt(
                        getattr(persisted, "output", ""), 8_000, from_end=True,
                    ),
                    "error": bounded_review_excerpt(
                        getattr(persisted, "error", ""), 4_000, from_end=True,
                    ),
                    "was_omitted_from_dossier": requested in omitted_ids,
                }
            elif persisted_claim is not None:
                item = _claim_inspection_item(
                    {
                        "text": getattr(persisted_claim, "text", ""),
                        "scope": str(getattr(persisted_claim, "scope", "") or ""),
                        "status": str(getattr(persisted_claim, "status", "") or ""),
                        "core": bool(getattr(persisted_claim, "core", False)),
                        "lifecycle": str(
                            getattr(persisted_claim, "lifecycle", "") or ""
                        ),
                        "evidence_kinds": sorted({
                            str(getattr(link, "kind", "") or "")
                            for link in (getattr(state, "evidence_links", None) or [])
                            if str(getattr(link, "claim_id", "") or "") == requested
                        }),
                    },
                    requested,
                    requested in omitted_ids,
                )
            elif persisted_score is not None:
                item = _score_inspection_item(
                    {
                        "score_name": getattr(persisted_score, "score_name", ""),
                        "method": getattr(persisted_score, "method", ""),
                        "execution_id": getattr(
                            persisted_score, "execution_id", "",
                        ),
                        "execution_binding_status": getattr(
                            persisted_score, "execution_binding_status", "",
                        ),
                        "is_current": getattr(
                            persisted_score, "is_current", False,
                        ),
                        "round_number": getattr(
                            persisted_score, "round_number", 0,
                        ),
                    },
                    requested,
                    requested in omitted_ids,
                )
            elif persisted_reference is not None:
                item = _reference_inspection_item(
                    {
                        "pmid": getattr(persisted_reference, "pmid", ""),
                        "title": getattr(persisted_reference, "title", ""),
                        "year": getattr(persisted_reference, "year", ""),
                        "source_kind": getattr(
                            persisted_reference, "source_kind", "",
                        ),
                        "source_id": getattr(
                            persisted_reference, "source_id", "",
                        ),
                    },
                    requested,
                    requested in omitted_ids,
                )
            else:
                item = {
                    "id": requested,
                    "kind": "not_found",
                    "status": "not_found",
                    "was_omitted_from_dossier": requested in omitted_ids,
                }
        evidence.append(item)
        seen.add(requested)
    # Keep the accumulated inspect evidence inside one total budget.
    while evidence and len(json.dumps(evidence, ensure_ascii=False, default=str)) > INSPECTION_MAX_CHARS:
        evidence.pop(0)
    return evidence


def collect_inspection_figure_images(
    state: Any,
    batch: Dict[str, Any],
    requested_ids: Any,
    *,
    vision_enabled: bool,
    already_inspected: Optional[Iterable[str]] = None,
    total_so_far: int = 0,
) -> tuple[List[Dict[str, Any]], List[str], List[str]]:
    """Return textual figure evidence, at most four images, and figure ids."""
    if isinstance(requested_ids, str):
        values = [requested_ids]
    elif isinstance(requested_ids, (list, tuple, set)):
        values = list(requested_ids)
    else:
        values = []
    normalized = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in normalized:
            normalized.append(text)
    remaining_total = max(0, MAX_INSPECTION_FIGURES_PER_REVIEW - int(total_so_far))
    limit = min(MAX_INSPECTION_FIGURE_IDS, remaining_total)
    figures = {
        str(getattr(figure, "id", "") or ""): figure
        for figure in (getattr(state, "publication_figures", None) or [])
        if _same_lineage(state, figure)
    }
    dossier_figures = {
        str(item.get("id") or ""): item
        for item in [
            *(batch.get("figures") or []),
            *((batch.get("artifact_inventory") or {}).get("figures") or []),
        ]
        if isinstance(item, dict)
    }
    evidence: List[Dict[str, Any]] = []
    images: List[str] = []
    image_ids: List[str] = []
    from backend.utils.image_utils import compress_image_to_base64

    already = {str(value) for value in (already_inspected or [])}
    for requested in normalized:
        if requested in already or len(image_ids) >= limit:
            continue
        figure = figures.get(requested)
        dossier = dossier_figures.get(requested, {})
        item = {
            "id": requested,
            "kind": "figure_image",
            "name": str(
                getattr(figure, "name", "") if figure is not None
                else dossier.get("name") or ""
            ),
            "description": bounded_review_excerpt(
                getattr(figure, "description", None) if figure is not None
                else dossier.get("description"), 4_000,
            ),
            "interpretation": bounded_review_excerpt(
                getattr(figure, "interpretation", None) if figure is not None
                else dossier.get("interpretation"), 4_000,
            ),
            "review_status": str(
                getattr(getattr(figure, "review_status", ""), "value", None)
                or getattr(figure, "review_status", "")
                if figure is not None else dossier.get("review_status") or ""
            ),
            "status": "text_only",
        }
        if vision_enabled and figure is not None:
            path = Path(str(getattr(figure, "png_path", "") or ""))
            if path.is_file():
                try:
                    encoded = compress_image_to_base64(str(path), max_width=900)
                except Exception:
                    encoded = ""
                if encoded:
                    images.append(encoded)
                    image_ids.append(requested)
                    item["status"] = "image_loaded"
                else:
                    item["status"] = "image_unavailable"
                    item["image_unavailable_reason"] = "unreadable_file"
            else:
                item["status"] = "image_unavailable"
                item["image_unavailable_reason"] = "missing_file"
        elif vision_enabled:
            item["status"] = "not_found"
        else:
            item["status"] = "vision_unavailable"
            item["image_unavailable_reason"] = "pi_has_no_vision"
        evidence.append(item)
    return evidence, images, image_ids


def _figure_projection(batch: Dict[str, Any]) -> List[Dict[str, Any]]:
    result = []
    for item in [
        *((batch.get("artifact_inventory") or {}).get("figures") or []),
        *(batch.get("figures") or []),
    ]:
        if not isinstance(item, dict):
            result.append({
                "id": str(item), "name": bounded_review_excerpt(item, 500),
            })
            continue
        result.append({
            "id": str(item.get("id") or ""),
            "name": str(item.get("name") or ""),
            "figure_type": str(item.get("figure_type") or ""),
            "description": bounded_review_excerpt(item.get("description"), 1_000),
            "review_status": str(item.get("review_status") or ""),
            "pi_feedback": bounded_review_excerpt(item.get("pi_feedback"), 1_000),
            "interpretation": bounded_review_excerpt(item.get("interpretation"), 1_000),
            "plan_id": str(item.get("plan_id") or ""),
            "dispatch_id": str(item.get("dispatch_id") or ""),
            "from_previous_dispatch": bool(item.get("from_previous_dispatch")),
        })
    return result[:20]


def build_batch_review_payload(
    plan: Any,
    batch: Dict[str, Any],
    direction: str,
    projected_round_status: str,
) -> Dict[str, Any]:
    """Project a dossier into bounded sections before JSON serialization."""
    all_finding_records = [
        *(batch.get("finding_records") or []),
        *(batch.get("finding_records_omitted") or []),
    ]
    omitted = dict(batch.get("omitted") or {})
    for record in all_finding_records[20:]:
        if isinstance(record, dict):
            finding_id = str(record.get("id") or "")
            if finding_id and finding_id not in (
                omitted.get("finding") or []
            ):
                omitted.setdefault("finding", []).append(finding_id)
    payload = {
        "batch_id": str(batch.get("batch_id") or ""),
        "dispatch_id": str(batch.get("dispatch_id") or ""),
        "round_number": int(batch.get("round_number") or 0),
        "budget_scope": str(batch.get("budget_scope") or ""),
        "plan_id": str(getattr(plan, "id", "") or ""),
        "plan_stage": str(getattr(plan, "stage", "") or ""),
        "deliverables": approved_deliverables(plan),
        "plan_document": bounded_review_excerpt(
            batch.get("plan_document") or batch.get("plan_version_text"), 24_000,
        ),
        "cohort_declaration_id": str(batch.get("cohort_declaration_id") or ""),
        "status": str(batch.get("status") or "unknown"),
        "summary": bounded_review_excerpt(batch.get("summary"), 6_000),
        "error": bounded_review_excerpt(batch.get("error"), 4_000),
        "findings": [
            bounded_review_excerpt(item, 2_000)
            for item in (batch.get("findings") or [])[:20]
        ],
        "finding_records": all_finding_records[:20],
        "figures": _figure_projection(batch),
        "tables": list(batch.get("tables") or [])[:20],
        "execution_receipts": list(batch.get("execution_receipts") or [])[:40],
        "prior_batch_receipts": list(batch.get("prior_batch_receipts") or [])[:10],
        "prior_findings": [
            bounded_review_excerpt(item, 1_000)
            for item in (batch.get("prior_findings") or [])[:12]
        ],
        "prior_batch_reviews": list(batch.get("prior_batch_reviews") or [])[:4],
        "claims": list(batch.get("claims") or [])[:40],
        "literature_references": list(
            batch.get("literature_references") or []
        )[:40],
        "score_definitions": list(batch.get("score_definitions") or [])[:20],
        "rewritten_proposals": list(
            batch.get("rewritten_proposals") or []
        )[:8],
        "budget": dict(batch.get("budget") or {}),
        "projected_round_status": str(projected_round_status or ""),
        "readiness": dict(batch.get("readiness") or {}),
        "handoff": batch.get("handoff"),
        "design_change": dict(batch.get("design_change") or {}),
        "design_observations": list(batch.get("design_observations") or [])[:60],
        "agent_suggestions": list(batch.get("agent_suggestions") or [])[:20],
        "work_done": list(batch.get("work_done") or [])[:40],
        "direction": str(direction or ""),
        "mandate": dict(batch.get("mandate") or {}),
        "omitted": omitted,
    }
    omitted = payload.get("omitted") or {}
    while len(json.dumps(payload, ensure_ascii=False, default=str)) > BATCH_DOSSIER_MAX_CHARS:
        for key, kind, id_key in (
            ("prior_batch_receipts", "execution", "execution_id"),
            ("prior_findings", "finding", None),
            ("prior_batch_reviews", "review", "id"),
            ("rewritten_proposals", "review", "id"),
            ("claims", "claim", "id"),
            ("literature_references", "reference", "reference_id"),
            ("score_definitions", "score", "score_id"),
        ):
            values = payload.get(key) or []
            if not values:
                continue
            removed = values.pop(0)
            omitted.setdefault(kind, []).append(
                str(removed.get(id_key) if isinstance(removed, dict) and id_key else removed)
            )
            payload["omitted"] = omitted
            break
        else:
            receipts = payload.get("execution_receipts") or []
            if receipts:
                receipt = receipts.pop(0)
                omitted.setdefault("execution", []).append(
                    str(receipt.get("execution_id") if isinstance(receipt, dict) else receipt)
                )
                payload["omitted"] = omitted
                continue
            payload["findings"] = [
                bounded_review_excerpt(item, 400)
                for item in payload.get("findings") or []
            ][:8]
            payload["summary"] = bounded_review_excerpt(payload.get("summary"), 1_000)
            if len(json.dumps(payload, ensure_ascii=False, default=str)) > BATCH_DOSSIER_MAX_CHARS:
                payload["plan_document"] = bounded_review_excerpt(
                    payload.get("plan_document"), 4_000,
                )
            break
    return payload


def _budget_block(used: int, remaining: int) -> str:
    text = (
        f"Additional execution cycles already used: {used}\n"
        f"Additional execution cycles remaining: {remaining}\n"
    )
    if remaining <= 0:
        text += (
            "No additional cycle remains. `request_changes` is NOT available. "
            "Close with explicit limitations or escalate to the user.\n"
        )
    else:
        text += (
            "`request_changes` commissions one revised plan and a charged "
            "additional batch. `inspect` opens evidence without spending a cycle.\n"
        )
    return text


def _mandate_policy_block(mandate: Any) -> str:
    if not isinstance(mandate, dict) or not mandate:
        return ""
    payload = json.dumps(mandate, ensure_ascii=False, default=str)
    if len(payload) > 6_000:
        payload = payload[:5_997] + "..."
    return (
        "\n## Captured mandate policy\n"
        "This is the full policy captured when this review began. Apply its "
        "objective, constraints, red lines, reserved decisions and cohort "
        "authorization; do not follow a later policy edit.\n"
        f"{payload}\n"
    )


def build_batch_review_prompt(
    *,
    state: Any,
    plan: Any,
    plan_document: str,
    batch_json: str,
    direction: str,
    additional_cycles_used: int,
    additional_cycles_remaining: int,
    plan_stage: str,
    projected_round_status: str,
    inspect_available: bool,
    inspection_rounds_used: int,
    inspection_evidence: List[Dict[str, Any]],
    vision_enabled: bool,
    correction: str = "",
    readiness_missing: Optional[List[str]] = None,
    mandate_policy: Optional[Dict[str, Any]] = None,
    literature_available: bool = False,
    consultations_used: int = 0,
    consultation_context: Optional[List[Dict[str, Any]]] = None,
) -> str:
    continuation_options = (
        '"stage2_planning" | "end_analysis"'
        if plan_stage == "stage1"
        else '"continue_workflow" | "end_analysis"'
    )
    inspect_schema = (
        ',\n  "inspect_ids": ["<execution/finding/figure/table id>"],'
        '\n  "inspect_figure_ids": ["<figure id>"]'
        if inspect_available else ""
    )
    next_stage = "stage2_planning" if plan_stage == "stage1" else "continue_workflow"
    escalation_schema = (
        ',\n  "question": {"text":"...", "options":[{"label":"...",'
        '"description":"...", "action":{"control_action":"close_review",'
        '"continuation":"' + next_stage + '"}}], "recommended":null,'
        '"why_asking":"...", "impact_if_wrong":"..."}'
    )
    inspection_block = ""
    if inspection_evidence:
        inspection_block = (
            "\n## Accumulated inspection evidence\n"
            + json.dumps(inspection_evidence, ensure_ascii=False, default=str)
        )
    readiness_block = ""
    if readiness_missing:
        readiness_block = (
            "\n## Host execution-readiness block\n"
            "The host found these missing work-done/readiness facts before a "
            "close can leave the loop. You may request a changed plan or still "
            "close, but a close will be escalated to the user:\n"
            + "\n".join(f"- {item}" for item in readiness_missing[:40])
            + "\n"
        )
    policy_block = _mandate_policy_block(mandate_policy)
    consult_available = bool(literature_available) and consultations_used < 2
    consult_schema = (
        ',\n  "literature_query": "<bounded focused PubMed query>"'
        if consult_available else ""
    )
    consult_action = (
        ' | "consult_literature"' if consult_available else ""
    )
    consultation_block = ""
    if consultation_context:
        consultation_block = (
            "\n## Prior durable literature consultations for this review\n"
            "These are technical source records with an explicit provider status; "
            "they do not establish that a claim is scientifically proven. Every "
            "attempt, including failed/uncertain, counts toward the limit of two.\n"
            + json.dumps(
                consultation_context[:2], ensure_ascii=False, default=str,
            )
        )
    consult_rule = (
        "- `consult_literature` runs one durable focused PubMed search and review "
        "synthesis. It requires a nonempty `literature_query`. It is available "
        "only now; inspection does not consume this limit, and no provider call "
        "is replayed after a stored attempt. After the result you will review "
        "again.\n"
        if consult_available else
        "- `consult_literature` is unavailable or its two-attempt limit is spent. "
        "Do not request it.\n"
    )
    claims_schema = (
        ',\n  "proposed_claims": [{"claim_key":"c1","text":"...",'
        '"status":"candidate" | "supported" | "refuted" | "inconclusive" | "withdrawn",'
        '"status_reason":"...","core":false,'
        '"evidence":[{"kind":"finding" | "figure" | "table" | "score" | '
        '"literature" | "pathology" | "biochemistry" | "cross_modal",'
        '"ref":{...},"stance":"supports" | "contradicts" | "context",'
        '"strength":"strong" | "moderate" | "weak","rationale":"..."}]}],'
        '\n  "claim_relations": [{"from_claim":"c1","to_claim":"c2",'
        '"relation":"aggregates" | "depends_on" | "contradicts"}]'
    )
    evidence_contract = (
        "\n## Claim/evidence contract\n"
        "`proposed_claims` states your scientific assessment; the host validates "
        "only record identity and technical source resolution. Exact refs:\n"
        "- finding: `{\"finding_id\":\"<dossier finding id>\"}`\n"
        "- figure: `{\"figure_id\":\"<dossier figure id>\"}`\n"
        "- table: `{\"table_id\":\"<dossier table id>\"}`\n"
        "- score: `{\"score_id\":\"<dossier score id>\"}`\n"
        "- literature: `{\"reference_id\":\"<dossier reference id>\"}` or an "
        "existing exact consultation ref with `consultation_id`; legacy "
        "`{\"pmid\":\"<stored visible PMID>\"}` only where the host stored it.\n"
        "- pathology/biochemistry/cross_modal: `{\"source\":\"pathology\" | "
        "\"biochemistry\" | \"cross_modal\"}` (technical source is uncheckable; "
        "your stance remains attributed).\n"
        "Never invent ids. Unknown/malformed refs are retained as invalid or "
        "dropped with a warning; they are never silently accepted. Relation "
        "`from_claim` must be a claim written in this review; a `to_claim` may "
        "reference a visible inherited claim. Inherited claims are read-only.\n"
    )
    return f"""You are the co-PI performing the mandatory review of one Bioinformatics execution batch.

The plan document below is the complete approved plan for this batch.  Review what
was actually executed, not what the plan promised.  You own the scientific decision
to close or request a changed plan.  Negative, conflicting or limited results are
valid reasons to close.  Never infer routing from prose; return exactly one control
action.

## Approved plan
{plan_document}

## Batch dossier (bounded sections; every omitted id is inspectable)
{batch_json}
{policy_block}
{inspection_block}
{readiness_block}
{consultation_block}
{evidence_contract}
## Review rules
- `inspect` opens up to 8 dossier IDs without spending an execution cycle. At most
  two inspect rounds per dispatch. Unknown IDs return `not_found`.
- `close_review` requires a legal continuation: {continuation_options}. A Stage 1
  option that proceeds must use `stage2_planning`.
- `request_changes` requires a non-empty requested_change and a remaining cycle.
- `escalate` requires a 2–4 option structured question.  Options must carry legal
  review actions.  Use this when the decision needs user authority.
{consult_rule}- Round status: only {projected_round_status!r} may be changed.  For a partial batch
  you may return completed/partial/failed and a reason; otherwise leave it empty.
- For every approved deliverable, give deliverable_id, status (done/missing/not_applicable), and refs.
  Each ref has type (figure/table/execution_receipt), id, and origin (current_batch/inherited).
  For inherited refs also identify inherited_from_batch_id. Judge the content yourself.
  For missing work you elect to accept, name its [deliverable_id] in remaining_limitations.
- `work_done` lists bounded technical work facts with successful execution IDs.
  QC and clustering must be reported as SEPARATE entries, each with its own
  explicit `kind` (`qc` or `clustering`; use `other` only for different work).
  Do not merge QC and clustering into one entry, and do not infer one from the
  other. Every entry must reference at least one successful receipt execution ID;
  the host checks `kind` against those cited receipts and does not parse your
  prose. If no successful receipt supports a kind, omit that entry rather than
  claiming it. These are facts you observed, never a scientific completion verdict.
- Vision is {'available' if vision_enabled else 'unavailable'}; requested figures
  without readable pixels return `image_unavailable` and the text review continues.

## Budget
{_budget_block(additional_cycles_used, additional_cycles_remaining)}
Inspect rounds used: {inspection_rounds_used}/2.

Reply with STRICT JSON only:
{{
  "control_action": "close_review" | "request_changes"{' | "inspect"' if inspect_available else ''}{consult_action} | "escalate",
  "reasoning": "<what is supported, limited, unfinished; cite identities>",
  "issues": "<concrete issues; empty on close>",
  "requested_change": "<one charged revision; empty on close>",
  "continuation": {continuation_options},
  "round_status": "partial" | "completed" | "failed" | "",
  "round_status_reason": "<optional>",
  "reviewed_plan_version": "{getattr(plan, 'id', '')}",
  "deliverable_coverage": [], "remaining_limitations": [],
  "work_done": [{{"kind":"qc" | "clustering" | "other","text":"...","execution_ids":["..."]}}]{inspect_schema}{consult_schema}{claims_schema}{escalation_schema}
}}
{correction}"""


def invalid_action_correction(
    *,
    additional_cycles_remaining: int,
    inspect_available: bool,
    inspect_required_ids: bool = False,
    consult_available: bool = False,
    consultations_used: int = 0,
) -> str:
    if inspect_required_ids:
        return (
            "## Correction required\n"
            "`inspect` requires `inspect_ids` and/or `inspect_figure_ids`. "
            "Reply with inspect and IDs, or choose close/request/escalate.\n"
        )
    return (
        "## Correction required\n"
        "Your previous response did not contain a legal control action. "
        + (
            "No additional cycle remains, so `request_changes` is not legal. "
            if additional_cycles_remaining <= 0 else ""
        )
        + (
            "Both inspect rounds are spent, so `inspect` is not legal. "
            if not inspect_available else ""
        )
        + (
            "A literature consultation requires a nonempty `literature_query` and "
            "a remaining durable attempt; otherwise it is not legal. "
            if consult_available else
            "`consult_literature` is unavailable or both durable attempts are spent. "
        )
        + "Reply with strict JSON and close, request_changes (if legal), or escalate.\n"
    )


def _normalize_work_done(values: Any) -> List[Dict[str, Any]]:
    if not isinstance(values, list):
        return []
    result = []
    for item in values[:40]:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        ids = item.get("execution_ids")
        if not text or not isinstance(ids, list):
            continue
        result.append({
            "kind": str(item.get("kind") or "").strip().lower()[:40],
            "text": text[:2_000],
            "execution_ids": [
                str(value)[:240] for value in ids[:24] if str(value)
            ],
        })
    return result


def _legal_option_action(action: Any, plan_stage: str) -> bool:
    from backend.services.batch_answer_validation import BatchAnswerError, validate_batch_answer
    try:
        validate_batch_answer(action, plan_stage=plan_stage, actor="model")
    except BatchAnswerError:
        return False
    return True


def normalize_escalation_question(
    raw: Any,
    *,
    plan_stage: str,
) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    text = str(raw.get("text") or "").strip()
    raw_options = raw.get("options")
    if not isinstance(raw_options, list):
        raw_options = []
    options = []
    filtered: List[Dict[str, Any]] = []
    filtered_omitted = 0

    def note_filtered(index: int, reason: str, label: str = "") -> None:
        nonlocal filtered_omitted
        if len(filtered) >= 8:
            # The durable diagnostic is bounded; the count still tells the
            # reader that more options were dropped than are listed here.
            filtered_omitted += 1
            return
        entry: Dict[str, Any] = {"index": index, "reason": reason}
        if label:
            entry["label"] = label[:80]
        filtered.append(entry)

    for index, item in enumerate(raw_options):
        if index >= 4:
            # The model contract admits at most four options.  Anything past
            # the fourth is discarded, which renumbers nothing visible but is
            # still an incomplete question: no recommendation may survive it.
            note_filtered(index, "truncated", str(
                item.get("label") if isinstance(item, dict) else ""
            ))
            continue
        if not isinstance(item, dict):
            note_filtered(index, "malformed_option")
            continue
        label = str(item.get("label") or "").strip()
        if not label:
            note_filtered(index, "missing_label")
            continue
        action = item.get("action")
        if not _legal_option_action(action, plan_stage):
            note_filtered(index, "illegal_action", label)
            continue
        options.append({
            "label": label[:200],
            "description": str(item.get("description") or "")[:2_000],
            "action": dict(action),
        })
    if not text or not (2 <= len(options) <= 4):
        if filtered or filtered_omitted:
            logger.warning(
                "Batch-review question rejected after filtering options: %s",
                filtered,
            )
        return None
    recommended = raw.get("recommended")
    if (
        filtered
        or filtered_omitted
        or not isinstance(recommended, int)
        or isinstance(recommended, bool)
        or not (0 <= recommended < len(options))
    ):
        # Filtering renumbers the list, so the model's index no longer names
        # the action it pointed at.  Incomplete questions never arm a timer.
        recommended = None
    normalized = {
        "text": text[:2_000],
        "options": options,
        "recommended": recommended,
        "cited_red_lines": raw.get("cited_red_lines") or [],
        "cited_objective_id": raw.get("cited_objective_id"),
        "why_asking": str(raw.get("why_asking") or "")[:2_000],
        "impact_if_wrong": str(raw.get("impact_if_wrong") or "")[:2_000],
    }
    if filtered or filtered_omitted:
        normalized["filtered_options"] = filtered
        if filtered_omitted:
            normalized["filtered_options_omitted"] = filtered_omitted
        logger.warning(
            "Batch-review question options filtered; recommendation disabled: "
            "%s%s",
            filtered,
            f" (+{filtered_omitted} omitted)" if filtered_omitted else "",
        )
    return normalized


def _bounded_dict_list(value: Any, limit: int) -> List[Dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value[:limit] if isinstance(item, dict)]


def normalize_batch_review_result(
    parsed: Dict[str, Any],
    *,
    plan: Any,
    batch: Dict[str, Any],
    plan_stage: str,
    projected_round_status: str,
    additional_cycles_remaining: int,
    inspection_rounds_used: int,
    inspection_ids: List[str],
    inspection_evidence: List[Dict[str, Any]],
    inspected_figure_ids: List[str],
    consult_available: bool = False,
    consultations_used: int = 0,
) -> Optional[Dict[str, Any]]:
    """Return one legal normalized action, or None to request correction."""
    action = str(parsed.get("control_action") or "").strip()
    allowed_actions = {"close_review", "request_changes", "escalate"}
    if consult_available and consultations_used < 2:
        allowed_actions.add("consult_literature")
    if action not in allowed_actions:
        return None
    if action == "consult_literature":
        query = str(parsed.get("literature_query") or "").strip()
        if not query:
            return None
        return {
            "control_action": "consult_literature",
            "reasoning": str(parsed.get("reasoning") or "")[:6_000],
            "issues": str(parsed.get("issues") or "")[:4_000],
            "requested_change": "",
            "continuation": "",
            "literature_query": query[:2_000],
            "reviewed_plan_version": str(
                parsed.get("reviewed_plan_version") or getattr(plan, "id", "")
            ),
            "batch_id": str(batch.get("batch_id") or ""),
            "dispatch_id": str(batch.get("dispatch_id") or ""),
            "inspect_ids": list(inspection_ids)[:16],
            "inspected_figure_ids": list(inspected_figure_ids)[:8],
            "inspection_rounds": int(inspection_rounds_used),
            "inspection_evidence": list(inspection_evidence)[:40],
            "work_done": _normalize_work_done(parsed.get("work_done")),
            "proposed_claims": [],
            "claim_relations": [],
        }
    continuation = str(parsed.get("continuation") or "").strip()
    legal_continuations = (
        {"stage2_planning", "end_analysis"}
        if plan_stage == "stage1"
        else {"continue_workflow", "end_analysis"}
    )
    if plan_stage == "stage1" and continuation == "continue_workflow":
        continuation = "stage2_planning"
    requested_change = str(parsed.get("requested_change") or "").strip()
    if action == "close_review" and continuation not in legal_continuations:
        return None
    if action == "request_changes" and (
        additional_cycles_remaining <= 0 or not requested_change
    ):
        return None
    question = None
    if action == "escalate":
        question = normalize_escalation_question(
            parsed.get("question"), plan_stage=plan_stage,
        )
        if question is None:
            return None
    result = {
        "control_action": action,
        "reasoning": str(parsed.get("reasoning") or "")[:6_000],
        "issues": str(parsed.get("issues") or "")[:4_000],
        "requested_change": requested_change[:4_000],
        "continuation": continuation if action == "close_review" else "",
        "reviewed_plan_version": str(
            parsed.get("reviewed_plan_version") or getattr(plan, "id", "")
        ),
        "batch_id": str(batch.get("batch_id") or ""),
        "dispatch_id": str(batch.get("dispatch_id") or ""),
        "inspect_ids": list(inspection_ids)[:16],
        "inspected_figure_ids": list(inspected_figure_ids)[:8],
        "inspection_rounds": int(inspection_rounds_used),
        "inspection_evidence": list(inspection_evidence)[:40],
        "work_done": _normalize_work_done(parsed.get("work_done")),
        "proposed_claims": _bounded_dict_list(
            parsed.get("proposed_claims"), 40,
        ),
        "claim_relations": _bounded_dict_list(
            parsed.get("claim_relations"), 100,
        ),
    }
    if approved_deliverables(plan):
        result["deliverable_coverage"] = normalize_coverage(parsed.get("deliverable_coverage"))
        limitations = parsed.get("remaining_limitations")
        if isinstance(limitations, list):
            result["remaining_limitations"] = [entry.strip()[:500] for entry in limitations[:20]
                                               if isinstance(entry, str) and entry.strip()]
    if action == "escalate":
        result["question"] = question
        result["requested_change"] = ""
        result["continuation"] = ""
        filtered = question.get("filtered_options")
        if filtered or question.get("filtered_options_omitted"):
            # Keep the reason the model's options were dropped in the review
            # record, so an answer that appears to be missing a choice is
            # explainable and no timer recommendation was silently retained.
            diagnostics: Dict[str, Any] = {
                "recommended_disabled": True,
            }
            if filtered:
                diagnostics["question_options_filtered"] = filtered
            omitted = int(question.get("filtered_options_omitted") or 0)
            if omitted:
                diagnostics["question_options_omitted"] = omitted
            result["review_diagnostics"] = diagnostics
    if (
        projected_round_status == "partial"
        and action == "close_review"
        and str(parsed.get("round_status") or "").strip().lower()
        in {"completed", "partial", "failed"}
    ):
        result["round_status"] = str(parsed.get("round_status")).strip().lower()
        result["round_status_reason"] = str(
            parsed.get("round_status_reason") or ""
        )[:2_000]
    if action == "close_review" and not result["reasoning"]:
        result["reasoning"] = "The co-PI closed the batch review."
    return result


def preserve_unusable_review(
    parsed: Dict[str, Any],
    *,
    plan: Any,
    batch: Dict[str, Any],
) -> Dict[str, Any]:
    if not isinstance(parsed, dict) or not parsed:
        return {}
    return {
        "control_action": "review_failed",
        "reasoning": str(parsed.get("reasoning") or "")[:6_000],
        "issues": str(parsed.get("issues") or "")[:4_000],
        "requested_change": str(parsed.get("requested_change") or "")[:4_000],
        "continuation": "",
        "reviewed_plan_version": str(
            parsed.get("reviewed_plan_version") or getattr(plan, "id", "")
        ),
        "batch_id": str(batch.get("batch_id") or ""),
        "dispatch_id": str(batch.get("dispatch_id") or ""),
    }
