"""Durable claim/evidence ledger.

The host validates record identity, technical source resolution and visibility.
Scientific status/stance/strength/rationale remain model/user assessments with
explicit attribution.  This owner never promotes a claim from `source_valid`.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from backend.models.schema_parts.ledger import (
    Claim,
    ClaimRelation,
    EvidenceLink,
)
from backend.services.execution_evidence import execution_is_current_receipt
from backend.services.lineage_visibility import (
    current_lineage_id,
    inherited_round_keys,
    record_lineage,
    record_visible_for_state,
)
from backend.services.score_provenance import (
    score_definition_by_id,
    validate_score_execution,
)

MAX_CLAIMS = 40
MAX_LINKS = 200
MAX_RELATIONS = 100
MAX_TEXT = 4000
MAX_RATIONALE = 2000
MAX_REF_VALUE = 240
CLAIM_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
CLAIM_STATUSES = {
    "candidate", "supported", "refuted", "inconclusive", "withdrawn",
}
EVIDENCE_KINDS = {
    "finding", "figure", "table", "score", "literature",
    "pathology", "biochemistry", "cross_modal",
}
ASSESSED_BY = {"co_pi", "reviewer", "user"}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _text(value: Any, limit: int = MAX_TEXT) -> str:
    return str(value or "").strip()[:limit]


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        .encode("utf-8")
    ).hexdigest()[:24]


def _claim_id(source_kind: str, source_id: str, key: str) -> str:
    return f"claim_{_digest([source_kind, source_id, key])}"


def _link_id(claim_id: str, kind: str, ref: Dict[str, str], assessed_in: str) -> str:
    return f"evlink_{_digest([claim_id, kind, ref, assessed_in])}"


def _canonical_ref(kind: str, ref: Any) -> Optional[Dict[str, str]]:
    if not isinstance(ref, dict):
        return None
    allowed = {
        "finding": {"finding_id"},
        "figure": {"figure_id"},
        "table": {"table_id"},
        "score": {"score_id"},
        "literature": {"reference_id", "consultation_id", "pmid"},
        "pathology": {"source"},
        "biochemistry": {"source"},
        "cross_modal": {"source"},
    }.get(kind)
    if allowed is None or not set(ref).issubset(allowed):
        return None
    normalized = {
        str(key): str(value or "").strip()[:MAX_REF_VALUE]
        for key, value in ref.items()
        if str(value or "").strip()
    }
    if kind in {"finding", "figure", "table", "score"}:
        required = next(iter(allowed))
        if not normalized.get(required):
            return None
    if kind in {"pathology", "biochemistry", "cross_modal"}:
        if normalized.get("source") != kind:
            return None
    if kind == "literature":
        if not (
            normalized.get("reference_id")
            or normalized.get("consultation_id")
            or normalized.get("pmid")
        ):
            return None
    return normalized


@dataclass(frozen=True)
class LedgerContext:
    lineage_id: str
    round_number: int
    stage: str
    scope: str
    dispatch_ids: List[str]
    finding_records: List[Dict[str, Any]]
    assessment_by: str
    assessed_in: str
    source_kind: str
    source_id: str
    lifecycle: str = "active"
    source_result_identity_key: str = ""
    review_id: str = ""
    review_attempt_id: str = ""
    proposal_revision: int = 0


@dataclass(frozen=True)
class LedgerWriteResult:
    claim_ids: List[str] = field(default_factory=list)
    claim_key_to_id: Dict[str, str] = field(default_factory=dict)
    relation_count: int = 0
    warnings: List[str] = field(default_factory=list)


def claim_visible_for_state(claim: Any, state: Any) -> bool:
    try:
        round_number = int(getattr(claim, "created_round", -1))
    except (TypeError, ValueError, OverflowError):
        return False
    if round_number < 0:
        return False
    lineage = record_lineage(claim)
    if lineage == current_lineage_id(state):
        return True
    return record_visible_for_state(claim, state)


def visible_claims(
    state: Any,
    *,
    scope: Optional[str] = None,
    include_lifecycles: Iterable[str] = ("active",),
) -> List[Claim]:
    lifecycles = set(include_lifecycles)
    return [
        claim
        for claim in (getattr(state, "claims", None) or [])
        if (not scope or str(claim.scope or "") == str(scope))
        and str(claim.lifecycle or "active") in lifecycles
        and claim_visible_for_state(claim, state)
    ]


def claim_prompt_projection(
    state: Any,
    *,
    scope: Optional[str] = None,
    limit: int = MAX_CLAIMS,
    include_lifecycles: Iterable[str] = ("active", "provisional"),
) -> List[Dict[str, Any]]:
    result = []
    for claim in visible_claims(
        state, scope=scope, include_lifecycles=include_lifecycles,
    )[-limit:]:
        valid_links = [
            link for link in (getattr(state, "evidence_links", None) or [])
            if str(link.claim_id or "") == str(claim.id)
        ]
        result.append({
            "id": str(claim.id),
            "text": _text(claim.text, 1200),
            "scope": str(claim.scope),
            "status": str(claim.status),
            "core": bool(claim.core),
            "lifecycle": str(claim.lifecycle),
            "direction_key": claim.direction_key,
            "created_round": int(claim.created_round),
            "evidence_kinds": sorted({str(link.kind) for link in valid_links}),
        })
    return result


def _visible_round_results(state: Any) -> List[Any]:
    return [
        result for result in (getattr(state, "round_results", None) or [])
        if record_visible_for_state(result, state)
    ]


def _visible_step(state: Any, step: Any) -> bool:
    """Exact step visibility, never nearest-log or blanket branch scope."""
    from backend.services.execution_cycles import dispatch_records

    dispatch_id = str(getattr(step, "dispatch_id", None) or "")
    if dispatch_id:
        return any(
            str(record.dispatch_id) == dispatch_id
            and record_visible_for_state(record, state)
            for record in dispatch_records(state)
        )
    plan_id = str(getattr(step, "plan_id", None) or "")
    if plan_id:
        visible_plans = {
            str(getattr(plan, "id", "") or "")
            for plan in [
                getattr(state, "current_plan", None),
                *(getattr(state, "plan_versions", None) or []),
            ]
            if plan is not None and record_visible_for_state(plan, state)
        }
        return plan_id in visible_plans
    # Legacy identity-less steps are readable only on the historical main
    # lineage and only for a round the current branch actually has.
    if current_lineage_id(state) != "main":
        return False
    visible_rounds = {
        int(getattr(result, "round_number", 0) or 0)
        for result in _visible_round_results(state)
    }
    return int(getattr(step, "round_number", -1) or -1) in visible_rounds


def _finding_index(
    state: Any, context: LedgerContext,
) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    for record in context.finding_records or []:
        if isinstance(record, dict) and str(record.get("id") or ""):
            records[str(record["id"])] = record
    for result in _visible_round_results(state):
        for record in getattr(result, "bioinformatics_finding_records", None) or []:
            if isinstance(record, dict) and str(record.get("id") or ""):
                records.setdefault(str(record["id"]), record)
    for step in getattr(state, "analysis_log", None) or []:
        if not _visible_step(state, step):
            continue
        for record in getattr(step, "finding_records", None) or []:
            if isinstance(record, dict) and str(record.get("id") or ""):
                records.setdefault(str(record["id"]), record)
    return records


def _receipt_index(state: Any) -> Dict[str, Any]:
    return {
        str(getattr(receipt, "id", "") or ""): receipt
        for receipt in (getattr(state, "code_history", None) or [])
    }


def _artifact_index(state: Any, field_name: str) -> Dict[str, Any]:
    return {
        str(getattr(record, "id", "") or ""): record
        for record in (getattr(state, field_name, None) or [])
        if record_visible_for_state(record, state)
    }


def _literature_index(state: Any) -> Dict[str, Any]:
    return {
        str(getattr(ref, "id", "") or ""): ref
        for ref in (getattr(state, "literature_references", None) or [])
        if record_visible_for_state(ref, state)
    }


def _consultation_index(state: Any) -> Dict[str, Any]:
    return {
        str(getattr(row, "id", "") or ""): row
        for row in (getattr(state, "literature_consultations", None) or [])
        if record_visible_for_state(row, state)
    }


def _direction_pmid_index(state: Any) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    store = getattr(state, "direction_literature_in_progress", None) or {}
    if not isinstance(store, dict):
        return result
    current = current_lineage_id(state)
    current_rounds = {
        int(getattr(item, "round_number", 0) or 0)
        for item in (getattr(state, "round_results", None) or [])
        if record_lineage(item) == current
    }
    current_rounds.add(int(getattr(state, "current_round", 0) or 0))
    inherited = inherited_round_keys(state)
    for gate_id, payload in store.items():
        if not isinstance(payload, dict):
            continue
        round_number = int(payload.get("round_number", 0) or 0)
        checkpoint_lineage = str(payload.get("lineage_id") or "").strip()
        if checkpoint_lineage:
            allowed = (
                checkpoint_lineage == current
                and round_number in current_rounds
            ) or (checkpoint_lineage, round_number) in inherited
        else:
            # Legacy checkpoint without source lineage: readable only on the
            # historical main lineage, never as a branch/sibling source.
            allowed = current == "main" and round_number in current_rounds
        if not allowed:
            continue
        for item in payload.get("article_inventory") or []:
            if not isinstance(item, dict):
                continue
            pmid = str(item.get("pmid") or "")
            if pmid:
                result.setdefault(pmid, dict(item))
    return result


def _check_finding(
    state: Any, record: Dict[str, Any], context: LedgerContext,
) -> Tuple[bool, str]:
    if str(record.get("evidence_status") or "") != "verified":
        return False, "finding_unverified"
    execution_ids = [
        str(value) for value in (record.get("evidence_execution_ids") or [])
        if str(value)
    ]
    if not execution_ids:
        return False, "finding_no_receipts"
    receipts = _receipt_index(state)
    for execution_id in execution_ids:
        receipt = receipts.get(execution_id)
        if receipt is None:
            return False, "finding_receipt_missing"
        kwargs = {
            "round_number": int(record.get("round_number", context.round_number) or 0),
            "lineage_id": str(
                record.get("lineage_id")
                or record.get("inherited_from_lineage_id")
                or context.lineage_id
            ),
        }
        if record.get("plan_id"):
            kwargs["plan_id"] = str(record["plan_id"])
        if record.get("analysis_generation"):
            kwargs["analysis_generation"] = int(record["analysis_generation"])
        if record.get("cohort_generation"):
            kwargs["cohort_generation"] = int(record["cohort_generation"])
        if record.get("cohort_digest"):
            kwargs["cohort_digest"] = str(record["cohort_digest"])
        if not execution_is_current_receipt(receipt, **kwargs):
            return False, "finding_receipt_not_current"
    return True, ""


def _record_source_lineage(record: Any) -> str:
    inherited = str(getattr(record, "inherited_from_lineage_id", None) or "")
    return inherited or record_lineage(record)


def _check_artifact(
    state: Any, record: Any, *,
    plan_field: str = "plan_id",
) -> Tuple[bool, str]:
    source_id = str(getattr(record, "source_execution_id", None) or "")
    if not source_id:
        return False, "legacy_sourceless_artifact"
    receipt = _receipt_index(state).get(source_id)
    if receipt is None:
        return False, "artifact_receipt_missing"
    kwargs = {
        "round_number": int(getattr(record, "round_number", 0) or 0),
        "lineage_id": _record_source_lineage(record),
    }
    plan_id = str(getattr(record, plan_field, None) or "")
    if plan_id:
        kwargs["plan_id"] = plan_id
    for field_name in ("analysis_generation", "cohort_generation"):
        value = int(getattr(record, field_name, 0) or 0)
        if value:
            kwargs[field_name] = value
    digest = str(getattr(record, "cohort_digest", None) or "")
    if digest:
        kwargs["cohort_digest"] = digest
    if not execution_is_current_receipt(receipt, **kwargs):
        return False, "artifact_receipt_not_current"
    return True, ""


def _check_literature(
    state: Any, ref: Dict[str, str], context: LedgerContext,
) -> Tuple[bool, str]:
    reference_id = str(ref.get("reference_id") or "")
    consultation_id = str(ref.get("consultation_id") or "")
    pmid = str(ref.get("pmid") or "")
    references = _literature_index(state)
    consultations = _consultation_index(state)
    if consultation_id:
        row = consultations.get(consultation_id)
        if row is None:
            return False, "consultation_missing"
        if context.review_id:
            if (
                str(row.review_id or "") != str(context.review_id)
                or str(row.review_attempt_id or "")
                != str(context.review_attempt_id or "")
                or int(row.proposal_revision or 0)
                > int(context.proposal_revision or 0)
            ):
                return False, "consultation_out_of_scope"
        elif str(row.dispatch_id or "") and (
            str(row.dispatch_id) not in context.dispatch_ids
            and not record_visible_for_state(row, state)
        ):
            return False, "consultation_out_of_scope"
        if reference_id:
            if reference_id not in set(row.reference_ids or []):
                return False, "consultation_reference_missing"
            if reference_id not in references:
                return False, "reference_missing"
            return True, ""
        if str(row.status or "") in {"completed", "partial"} and row.reference_ids:
            return True, ""
        return False, "consultation_no_evidence"
    if reference_id:
        reference = references.get(reference_id)
        if reference is None:
            return False, "reference_missing"
        return True, ""
    if pmid:
        if pmid in _direction_pmid_index(state):
            return True, ""
        # A stored stable PMID reference is also exact.
        if any(str(getattr(item, "pmid", "") or "") == pmid for item in references.values()):
            return True, ""
        for report in getattr(state, "literature_reports", None) or []:
            if getattr(report, "lineage_id", None) is None:
                continue
            if not record_visible_for_state(report, state):
                continue
            if any(
                str(item.get("pmid") or "") == pmid
                for item in (report.references or [])
                if isinstance(item, dict)
            ):
                return True, ""
        return False, "legacy_unscoped"
    return False, "literature_ref_invalid"


def resolve_evidence(
    state: Any,
    kind: str,
    ref: dict,
    *,
    context: LedgerContext,
) -> Tuple[Optional[bool], Dict[str, str], str]:
    kind = str(kind or "")
    if kind not in EVIDENCE_KINDS:
        return None, {}, "unknown_kind"
    normalized = _canonical_ref(kind, ref)
    if normalized is None:
        return None, {}, "malformed_ref"
    if kind in {"pathology", "biochemistry", "cross_modal"}:
        return None, normalized, "uncheckable_kind"
    if kind == "finding":
        record = _finding_index(state, context).get(normalized["finding_id"])
        if record is None:
            return False, normalized, "finding_missing"
        valid, note = _check_finding(state, record, context)
        return valid, normalized, note
    if kind in {"figure", "table"}:
        field_name = "publication_figures" if kind == "figure" else "publication_tables"
        record = _artifact_index(state, field_name).get(normalized[f"{kind}_id"])
        if record is None:
            return False, normalized, f"{kind}_missing"
        valid, note = _check_artifact(state, record)
        return valid, normalized, note
    if kind == "score":
        score = score_definition_by_id(state, normalized["score_id"])
        if score is None or not record_visible_for_state(score, state):
            return False, normalized, "score_missing"
        valid, note, _receipt = validate_score_execution(state, score)
        return bool(valid), normalized, note
    if kind == "literature":
        valid, note = _check_literature(state, normalized, context)
        return bool(valid), normalized, note
    return None, normalized, "uncheckable_kind"


def scope_for_state(state: Any, stage: str = "") -> str:
    phase = str(getattr(getattr(state, "analysis_phase", None), "value", None)
                or getattr(state, "analysis_phase", "") or "")
    if phase == "integration":
        return "integration"
    plan = getattr(state, "current_plan", None)
    plan_stage = str(stage or getattr(plan, "stage", "") or "")
    if phase == "exploration" and plan_stage == "stage1":
        return "annotation"
    return "direction"


def _visible_dispatch_ids(state: Any, round_number: int) -> List[str]:
    from backend.services.execution_cycles import dispatch_records

    return [
        str(record.dispatch_id)
        for record in dispatch_records(state, round_number=round_number)
        if record_visible_for_state(record, state)
    ][:40]


def _merge_dispatch_ids(claim: Claim, dispatch_ids: Iterable[str]) -> None:
    merged = list(claim.dispatch_ids or [])
    for dispatch_id in dispatch_ids or []:
        value = str(dispatch_id or "")
        if value and value not in merged:
            merged.append(value)
    claim.dispatch_ids = merged[:40]


def _claim_text(proposal: Dict[str, Any]) -> str:
    return _text(proposal.get("text"), MAX_TEXT)


def _evidence_entries(proposal: Dict[str, Any]) -> List[Dict[str, Any]]:
    values = proposal.get("evidence")
    return [dict(item) for item in values[:MAX_LINKS] if isinstance(item, dict)] if isinstance(values, list) else []


def _link_from_entry(
    state: Any,
    context: LedgerContext,
    claim: Claim,
    entry: Dict[str, Any],
) -> Tuple[Optional[EvidenceLink], str]:
    kind = str(entry.get("kind") or "")
    stance = str(entry.get("stance") or "")
    strength = str(entry.get("strength") or "")
    if stance not in {"supports", "contradicts", "context"}:
        return None, "evidence_stance_invalid"
    if strength not in {"strong", "moderate", "weak"}:
        return None, "evidence_strength_invalid"
    valid, ref, note = resolve_evidence(
        state, kind, entry.get("ref"), context=context,
    )
    if note == "malformed_ref":
        return None, note
    if note == "unknown_kind":
        return None, note
    assessed_in = str(context.assessed_in or "")
    link = EvidenceLink(
        id=_link_id(str(claim.id), kind, ref, assessed_in),
        claim_id=str(claim.id),
        kind=kind,
        ref=ref,
        source_valid=valid,
        validation_note=note,
        stance=stance,
        strength=strength,
        assessed_by=context.assessment_by if context.assessment_by in ASSESSED_BY else "co_pi",
        assessed_in=assessed_in or None,
        rationale=_text(entry.get("rationale"), MAX_RATIONALE),
        lineage_id=str(claim.lineage_id or context.lineage_id),
    )
    return link, note


def _apply_links(
    state: Any,
    context: LedgerContext,
    claim: Claim,
    proposal: Dict[str, Any],
    warnings: List[str],
) -> None:
    existing = {
        str(link.id): link for link in (getattr(state, "evidence_links", None) or [])
    }
    for entry in _evidence_entries(proposal):
        link, note = _link_from_entry(state, context, claim, entry)
        if link is None:
            warnings.append(f"evidence_dropped:{note}")
            continue
        existing[link.id] = link
    state.evidence_links = list(existing.values())


def _apply_proposals(
    state: Any,
    proposals: Any,
    relations: Any,
    *,
    context: LedgerContext,
) -> LedgerWriteResult:
    warnings: List[str] = []
    claims_by_id = {
        str(claim.id): claim for claim in (getattr(state, "claims", None) or [])
    }
    key_to_id: Dict[str, str] = {}
    written_ids: List[str] = []
    if not isinstance(proposals, list):
        proposals = []
    for raw in proposals[:MAX_CLAIMS]:
        if not isinstance(raw, dict):
            continue
        existing_id = str(raw.get("claim_id") or "")
        key = str(raw.get("claim_key") or "")
        if existing_id and key:
            warnings.append("claim_identity_ambiguous")
            continue
        text = _claim_text(raw)
        status = str(raw.get("status") or "candidate")
        if status not in CLAIM_STATUSES:
            warnings.append("claim_status_invalid")
            continue
        if existing_id:
            claim = claims_by_id.get(existing_id)
            if claim is None or not claim_visible_for_state(claim, state):
                warnings.append("claim_id_not_visible")
                continue
            if record_lineage(claim) != current_lineage_id(state):
                warnings.append("inherited_claim_read_only")
                continue
            if (
                str(claim.lifecycle or "active") != str(context.lifecycle)
                and not (
                    str(claim.lifecycle or "") == "provisional"
                    and str(context.lifecycle) == "provisional"
                )
            ):
                warnings.append("claim_lifecycle_read_only")
                continue
            if text and text != _text(claim.text, MAX_TEXT):
                warnings.append("claim_text_immutable")
                continue
            _merge_dispatch_ids(claim, context.dispatch_ids)
            if isinstance(raw.get("core"), bool):
                claim.core = raw["core"]
            claim.status = status
            claim.status_reason = _text(raw.get("status_reason"), 2000)
            claim.last_assessed_by = (
                context.assessment_by
                if context.assessment_by in ASSESSED_BY else "co_pi"
            )
            claim.last_assessed_in = context.assessed_in
            claim.updated_at = _utcnow()
        else:
            if not key or not CLAIM_KEY_RE.match(key) or not text:
                warnings.append("claim_key_or_text_invalid")
                continue
            claim_id = _claim_id(context.source_kind, context.source_id, key)
            claim = claims_by_id.get(claim_id)
            if claim is None:
                claim = Claim(
                    id=claim_id,
                    text=text,
                    scope=context.scope,
                    core=bool(raw.get("core", False)),
                    direction_key=(
                        str(getattr(state, "current_round_direction", "") or "")
                        or None
                        if context.scope == "direction" else None
                    ),
                    status=status,
                    status_reason=_text(raw.get("status_reason"), 2000),
                    created_round=context.round_number,
                    dispatch_ids=list(context.dispatch_ids),
                    lineage_id=context.lineage_id,
                    stage=context.stage,
                    source_kind=(
                        context.source_kind
                        if context.source_kind in {"batch_review", "synthesis"}
                        else "synthesis"
                    ),
                    source_id=context.source_id,
                    source_claim_key=key,
                    source_result_identity_key=context.source_result_identity_key,
                    lifecycle=context.lifecycle,
                    last_assessed_by=(
                        context.assessment_by
                        if context.assessment_by in ASSESSED_BY else "co_pi"
                    ),
                    last_assessed_in=context.assessed_in,
                )
                claims_by_id[claim.id] = claim
            else:
                if record_lineage(claim) != current_lineage_id(state):
                    warnings.append("inherited_claim_read_only")
                    continue
                if (
                    str(claim.lifecycle or "active") != str(context.lifecycle)
                    and not (
                        str(claim.lifecycle or "") == "provisional"
                        and str(context.lifecycle) == "provisional"
                    )
                ):
                    warnings.append("claim_lifecycle_read_only")
                    continue
                if claim.text != text:
                    warnings.append("claim_text_immutable")
                    continue
                _merge_dispatch_ids(claim, context.dispatch_ids)
                if isinstance(raw.get("core"), bool):
                    claim.core = raw["core"]
                claim.status = status
                claim.status_reason = _text(raw.get("status_reason"), 2000)
                claim.last_assessed_by = (
                    context.assessment_by
                    if context.assessment_by in ASSESSED_BY else "co_pi"
                )
                claim.last_assessed_in = context.assessed_in
                claim.updated_at = _utcnow()
            key_to_id[key] = claim.id
        written_ids.append(claim.id)
        _apply_links(state, context, claim, raw, warnings)
    state.claims = list(claims_by_id.values())

    relation_count = 0
    current_lineage = current_lineage_id(state)
    existing_relations = {
        (str(item.from_claim), str(item.to_claim), str(item.relation))
        for item in (getattr(state, "claim_relations", None) or [])
    }
    for raw in (relations if isinstance(relations, list) else [])[:MAX_RELATIONS]:
        if not isinstance(raw, dict):
            continue
        from_key = str(raw.get("from_claim") or "")
        to_key = str(raw.get("to_claim") or "")
        relation = str(raw.get("relation") or "")
        from_id = key_to_id.get(from_key, from_key)
        to_id = key_to_id.get(to_key, to_key)
        from_claim = claims_by_id.get(from_id)
        to_claim = claims_by_id.get(to_id)
        if (
            relation not in {"aggregates", "depends_on", "contradicts"}
            or from_claim is None
            or to_claim is None
            or not claim_visible_for_state(from_claim, state)
            or not claim_visible_for_state(to_claim, state)
        ):
            warnings.append("claim_relation_unresolved")
            continue
        if record_lineage(from_claim) != current_lineage:
            warnings.append("claim_relation_inherited_source")
            continue
        key = (from_id, to_id, relation)
        if key in existing_relations:
            continue
        existing_relations.add(key)
        state.claim_relations = [
            *(getattr(state, "claim_relations", None) or []),
            ClaimRelation(
                from_claim=from_id, to_claim=to_id, relation=relation,
            ),
        ]
        relation_count += 1
    return LedgerWriteResult(
        claim_ids=written_ids,
        claim_key_to_id=key_to_id,
        relation_count=relation_count,
        warnings=warnings[:80],
    )


def _context_for_review(state: Any, pending: Any) -> LedgerContext:
    plan = getattr(state, "current_plan", None)
    stage = str(getattr(plan, "stage", "") or "")
    lineage = current_lineage_id(state)
    round_number = int(getattr(pending, "round_number", 0) or 0)
    dispatch_id = str(getattr(pending, "dispatch_id", "") or "")
    batch = getattr(pending, "batch", None) or {}
    finding_records = [
        *(batch.get("finding_records") or []),
        *(batch.get("finding_records_omitted") or []),
    ]
    return LedgerContext(
        lineage_id=lineage,
        round_number=round_number,
        stage=stage,
        scope=scope_for_state(state, stage),
        dispatch_ids=[dispatch_id] if dispatch_id else [],
        finding_records=finding_records,
        assessment_by="co_pi",
        assessed_in=dispatch_id,
        source_kind="batch_review",
        source_id=dispatch_id,
        review_id=str(getattr(pending, "review_id", "") or ""),
        review_attempt_id=str(getattr(pending, "batch_id", "") or ""),
        proposal_revision=int(getattr(pending, "proposal_revision", 0) or 0),
    )


def apply_review_claims(
    state: Any,
    pending: Any,
    review: Dict[str, Any],
    *,
    review_action_id: str,
) -> LedgerWriteResult:
    """Write a review's claims only when that exact proposal was accepted.

    ``claim.status`` is the co-PI's scientific assessment, never a user
    acceptance receipt.  A proposal that a user/timer answer or a later model
    revision replaced must stay audit-only.
    """
    revision = int(getattr(pending, "proposal_revision", 0) or 0)
    accepted = int(getattr(pending, "accepted_proposal_revision", -1))
    rewritten = int(getattr(pending, "rewritten_proposal_revision", -1))
    if accepted != revision or rewritten == revision:
        return LedgerWriteResult(warnings=["proposal_not_accepted"])
    context = _context_for_review(state, pending)
    context = LedgerContext(
        **{**context.__dict__, "assessed_in": str(review_action_id),
           "source_id": str(review_action_id)}
    )
    return _apply_proposals(
        state,
        pending.proposed_claims,
        pending.claim_relations,
        context=context,
    )


def apply_synthesis_claims(
    state: Any,
    proposed_claims: Any,
    proposed_relations: Any,
    *,
    round_result: Any,
    lineage_id: str,
    round_number: int,
    stage: str,
    scope: str,
    source_id: str,
    lifecycle: str = "active",
    source_result_identity_key: str = "",
) -> LedgerWriteResult:
    dispatch_ids = _visible_dispatch_ids(state, round_number)
    context = LedgerContext(
        lineage_id=str(lineage_id or "main"),
        round_number=int(round_number or 0),
        stage=str(stage or ""),
        scope=scope,
        dispatch_ids=dispatch_ids,
        finding_records=[],
        assessment_by="co_pi",
        assessed_in=source_id,
        source_kind="synthesis",
        source_id=source_id,
        lifecycle=lifecycle,
        source_result_identity_key=source_result_identity_key,
    )
    return _apply_proposals(
        state, proposed_claims, proposed_relations, context=context,
    )


def mark_provisional_claims_superseded(
    state: Any,
    *,
    round_number: int,
    lineage_id: str,
    provisional_result_identity_keys: Iterable[str],
) -> int:
    keys = {str(value) for value in provisional_result_identity_keys if str(value)}
    if not keys:
        return 0
    count = 0
    for claim in getattr(state, "claims", None) or []:
        if (
            str(claim.lifecycle or "") == "provisional"
            and str(claim.source_kind or "") == "synthesis"
            and str(claim.source_result_identity_key or "") in keys
            and int(claim.created_round or 0) == int(round_number)
            and str(claim.lineage_id or "main") == str(lineage_id or "main")
        ):
            claim.lifecycle = "superseded"
            claim.updated_at = _utcnow()
            count += 1
    return count


def resolve_chapter_claim_ids(
    chapter: Any,
    *,
    key_map: Dict[str, str],
    valid_ids: Iterable[str],
) -> List[str]:
    valid = {str(value) for value in valid_ids if str(value)}
    warnings: List[str] = []
    if chapter is None:
        return warnings
    for block in getattr(chapter, "blocks", None) or []:
        resolved = []
        for value in getattr(block, "claim_ids", None) or []:
            claim_id = key_map.get(str(value), str(value))
            if claim_id in valid:
                resolved.append(claim_id)
            else:
                warnings.append("claim_reference_unavailable")
        block.claim_ids = resolved
    resolved = []
    for value in getattr(chapter, "conclusion_claim_ids", None) or []:
        claim_id = key_map.get(str(value), str(value))
        if claim_id in valid:
            resolved.append(claim_id)
        else:
            warnings.append("claim_reference_unavailable")
    chapter.conclusion_claim_ids = resolved
    if warnings:
        note = "An unavailable claim reference in the PI chapter was omitted."
        notes = list(getattr(chapter, "assembly_notes", None) or [])
        if note not in notes:
            notes.append(note)
            chapter.assembly_notes = notes
    return warnings
