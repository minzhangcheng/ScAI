"""Stable literature references and durable review consultations.

Reference identity is host-owned and deterministic.  This module does not
decide whether a paper supports a scientific claim; it only records which
exact stored source a claim cited and whether that source exists in the exact
visible scope.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

from backend.models.schema_parts.ledger import (
    LiteratureConsultation,
    LiteratureReference,
)
from backend.services.lineage_visibility import (
    current_lineage_id,
    record_visible_for_state,
)

MAX_QUERY = 2000
MAX_SUMMARY = 6000
MAX_ERROR = 1000
MAX_ARTICLES = 8
URL_TRAILING = ".,;:)]}\"'"
TITLE_WS_RE = re.compile(r"\s+")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def normalize_pmid(value: Any) -> str:
    text = str(value or "").strip()
    match = re.fullmatch(r"(?:PMID\s*:?\s*)?(\d{1,32})", text, flags=re.I)
    return match.group(1) if match else ""


def canonical_url(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = text.split("#", 1)[0].rstrip(URL_TRAILING)
    try:
        parts = urlsplit(text)
    except ValueError:
        return ""
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        return ""
    return urlunsplit((
        parts.scheme.lower(),
        parts.netloc.lower(),
        parts.path,
        parts.query,
        "",
    ))


def normalize_title(value: Any) -> str:
    return TITLE_WS_RE.sub(" ", str(value or "")).strip().lower()


def reference_identity(
    *,
    pmid: Any = "",
    url: Any = "",
    title: Any = "",
) -> Optional[Tuple[str, str]]:
    normalized_pmid = normalize_pmid(pmid)
    if normalized_pmid:
        return "pmid", f"pmid:{normalized_pmid}"
    normalized_url = canonical_url(url)
    if normalized_url:
        return "url", f"url:{normalized_url}"
    normalized_title = normalize_title(title)
    if normalized_title:
        return "title", f"title:{normalized_title}"
    return None


def reference_id(
    source_kind: str,
    source_id: str,
    identity_kind: str,
    identity: str,
) -> str:
    prefix = {
        "direction_search": "direction",
        "literature_report": "report",
        "consultation": "consultation",
    }.get(str(source_kind), str(source_kind))
    return "litref_" + _digest(
        f"{prefix}|{source_id}|{identity}"
    )


def _article_authors(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item)[:200] for item in value[:40] if str(item).strip()]
    text = str(value or "").strip()
    if not text:
        return []
    return [part.strip()[:200] for part in text.split(",") if part.strip()][:40]


def _make_reference(
    *,
    source_kind: str,
    source_id: str,
    item: Dict[str, Any],
    lineage_id: str,
    round_number: int,
    direction_id: Optional[str] = None,
) -> Optional[LiteratureReference]:
    identity = reference_identity(
        pmid=item.get("pmid") or item.get("pubmed_id"),
        url=item.get("url"),
        title=item.get("title"),
    )
    if identity is None:
        return None
    identity_kind, identity_value = identity
    return LiteratureReference(
        id=reference_id(source_kind, source_id, identity_kind, identity_value),
        source_kind=source_kind,
        source_id=str(source_id),
        identity_kind=identity_kind,
        pmid=normalize_pmid(item.get("pmid") or item.get("pubmed_id")),
        title=str(item.get("title") or "")[:1000],
        url=str(item.get("url") or "")[:1000],
        year=(str(item.get("year"))[:16] if item.get("year") else None),
        authors=_article_authors(item.get("authors")),
        journal=str(item.get("journal") or "")[:500],
        abstract=str(item.get("abstract") or "")[:6000],
        direction_id=direction_id,
        round_number=int(round_number or 0),
        lineage_id=str(lineage_id or "main"),
    )


def _reference_index(state: Any) -> Dict[str, LiteratureReference]:
    return {
        str(ref.id): ref
        for ref in (getattr(state, "literature_references", None) or [])
    }


def _store_reference(state: Any, reference: LiteratureReference) -> str:
    index = _reference_index(state)
    existing = index.get(reference.id)
    if existing is not None:
        # Keep the first durable record; later copies in one report may fill
        # missing bibliographic fields but never change identity or scope.
        for field_name in ("year", "journal", "abstract", "url", "title"):
            if not getattr(existing, field_name) and getattr(reference, field_name):
                setattr(existing, field_name, getattr(reference, field_name))
        if not existing.authors and reference.authors:
            existing.authors = list(reference.authors)
        return existing.id
    references = getattr(state, "literature_references", None)
    if references is None:
        references = []
        state.literature_references = references
    references.append(reference)
    return reference.id


def sync_report_references(
    state: Any,
    report: Any,
    *,
    stamp_scope: bool = True,
) -> List[str]:
    """Register stable ids for one report's references.

    ``stamp_scope`` is true only at the boundary that creates/updates a report
    owned by the current state.  Legacy unscoped reports remain unscoped.
    """
    if state is None or report is None:
        return []
    if stamp_scope or report.lineage_id is not None:
        if report.lineage_id is None:
            report.lineage_id = current_lineage_id(state)
        if int(report.round_number or 0) == 0:
            report.round_number = int(getattr(state, "current_round", 0) or 0)
    if report.lineage_id is None:
        return []
    ids: List[str] = []
    normalized: List[Dict[str, str]] = []
    for item in getattr(report, "references", None) or []:
        if not isinstance(item, dict):
            continue
        reference = _make_reference(
            source_kind="literature_report",
            source_id=str(report.id),
            item=item,
            lineage_id=str(report.lineage_id),
            round_number=int(report.round_number or 0),
        )
        if reference is None:
            normalized.append(dict(item))
            continue
        _store_reference(state, reference)
        updated = dict(item)
        updated["reference_id"] = reference.id
        normalized.append(updated)
        ids.append(reference.id)
    report.references = normalized
    return ids


def sync_direction_references(
    state: Any,
    gate_id: str,
    checkpoint: Any,
    *,
    lineage_id: Optional[str] = None,
) -> List[str]:
    """Register reference ids inside one exact direction-search checkpoint.

    ``lineage_id`` is the checkpoint's own source lineage. A legacy checkpoint
    without that provenance is not relabeled as the active branch.
    """
    if state is None or checkpoint is None or not str(gate_id or ""):
        return []
    lineage = str(
        lineage_id
        or getattr(checkpoint, "lineage_id", None)
        or ""
    ).strip()
    if not lineage:
        return []
    round_number = int(getattr(checkpoint, "round_number", 0) or 0)
    ids: List[str] = []
    for item in getattr(checkpoint, "article_inventory", None) or []:
        identity = reference_identity(
            pmid=item.pmid, url=item.url, title=item.title,
        )
        if identity is None:
            continue
        identity_kind, identity_value = identity
        ref_id = reference_id(
            "direction_search", str(gate_id), identity_kind, identity_value,
        )
        _store_reference(
            state,
            LiteratureReference(
                id=ref_id,
                source_kind="direction_search",
                source_id=str(gate_id),
                identity_kind=identity_kind,
                pmid=normalize_pmid(item.pmid),
                title=str(item.title or "")[:1000],
                url=str(item.url or "")[:1000],
                year=(str(item.year)[:16] if item.year else None),
                authors=_article_authors(item.authors),
                journal=str(item.journal or "")[:500],
                abstract=str(item.abstract or "")[:6000],
                direction_id=str(gate_id),
                round_number=round_number,
                lineage_id=lineage,
            ),
        )
        item.reference_id = ref_id
        ids.append(ref_id)
    return ids


def visible_reference(state: Any, reference_id: str) -> Optional[LiteratureReference]:
    target = str(reference_id or "")
    if not target:
        return None
    for reference in getattr(state, "literature_references", None) or []:
        if str(reference.id) != target:
            continue
        if record_visible_for_state(reference, state):
            return reference
        return None
    return None


def consultation_rows(
    state: Any,
    *,
    review_attempt_id: Optional[str] = None,
) -> List[LiteratureConsultation]:
    rows = []
    for row in getattr(state, "literature_consultations", None) or []:
        if not record_visible_for_state(row, state):
            continue
        if review_attempt_id and str(row.review_attempt_id) != str(review_attempt_id):
            continue
        rows.append(row)
    return sorted(rows, key=lambda row: (int(row.attempt_index), str(row.id)))


def next_attempt_index(state: Any, review_attempt_id: str) -> int:
    return 1 + max(
        (
            int(row.attempt_index)
            for row in getattr(state, "literature_consultations", None) or []
            if str(row.review_attempt_id) == str(review_attempt_id)
        ),
        default=0,
    )


def consultation_id(review_attempt_id: str, attempt_index: int) -> str:
    return "litconsult_" + _digest(
        f"{review_attempt_id}|{int(attempt_index)}"
    )


def allocate_consultation(
    state: Any,
    *,
    review_id: str,
    review_attempt_id: str,
    dispatch_id: str,
    plan_id: str,
    round_number: int,
    stage: str,
    lineage_id: str,
    proposal_revision: int,
    query: str,
) -> Tuple[Optional[LiteratureConsultation], str]:
    """Allocate the next durable attempt, or return the existing row.

    The caller force-saves a newly allocated ``pending`` row before any
    provider call.  A pre-existing row is never a provider permission.
    """
    query = str(query or "").strip()[:MAX_QUERY]
    if not query:
        return None, "empty_query"
    existing = consultation_rows(state, review_attempt_id=review_attempt_id)
    if len(existing) >= 2:
        return None, "consultation_limit"
    matching = [
        row for row in existing
        if int(row.proposal_revision) == int(proposal_revision or 0)
    ]
    if matching:
        return matching[-1], "existing"
    index = next_attempt_index(state, review_attempt_id)
    row = LiteratureConsultation(
        id=consultation_id(review_attempt_id, index),
        review_id=str(review_id),
        review_attempt_id=str(review_attempt_id),
        dispatch_id=str(dispatch_id),
        plan_id=str(plan_id),
        round_number=int(round_number or 0),
        stage=str(stage or ""),
        lineage_id=str(lineage_id or "main"),
        attempt_index=index,
        proposal_revision=int(proposal_revision or 0),
        query=query,
        status="pending",
    )
    rows = getattr(state, "literature_consultations", None)
    if rows is None:
        rows = []
        state.literature_consultations = rows
    rows.append(row)
    return row, "allocated"


def _consultation_articles(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    values = result.get("references")
    if not isinstance(values, list):
        return []
    return [dict(item) for item in values[:MAX_ARTICLES] if isinstance(item, dict)]


def register_consultation_references(
    state: Any,
    row: LiteratureConsultation,
    articles: Iterable[Dict[str, Any]],
) -> List[str]:
    ids: List[str] = []
    for item in list(articles)[:MAX_ARTICLES]:
        reference = _make_reference(
            source_kind="consultation",
            source_id=str(row.id),
            item=item,
            lineage_id=str(row.lineage_id),
            round_number=int(row.round_number or 0),
        )
        if reference is None:
            continue
        _store_reference(state, reference)
        ids.append(reference.id)
    return ids


def finish_consultation(
    state: Any,
    row: LiteratureConsultation,
    result: Dict[str, Any],
) -> LiteratureConsultation:
    if str(getattr(row, "status", "")) != "pending":
        return row
    status = str(result.get("status") or "failed")
    if status not in {"completed", "partial", "failed", "uncertain", "cancelled"}:
        status = "failed"
    row.status = status
    row.summary = str(result.get("summary") or result.get("report") or "")[:MAX_SUMMARY]
    row.error = str(result.get("error") or "")[:MAX_ERROR]
    row.search_mode = str(result.get("search_mode") or "pubmed")[:80]
    if status in {"completed", "partial"}:
        row.reference_ids = register_consultation_references(
            state, row, _consultation_articles(result),
        )
    else:
        # A failed provider may still return partial references; retain them
        # only when explicitly supplied and technically well-formed.
        row.reference_ids = register_consultation_references(
            state, row, _consultation_articles(result),
        )
    row.finished_at = _utcnow()
    return row


def settle_pending_consultation(
    state: Any,
    row: LiteratureConsultation,
    *,
    cancelled: bool,
    note: str,
) -> LiteratureConsultation:
    if row.status != "pending":
        return row
    row.status = "cancelled" if cancelled else "uncertain"
    row.error = str(note or "")[:MAX_ERROR]
    row.finished_at = _utcnow()
    return row


def consultation_projection(
    state: Any,
    rows: Optional[Iterable[LiteratureConsultation]] = None,
) -> List[Dict[str, Any]]:
    values = list(rows if rows is not None else consultation_rows(state))
    references = _reference_index(state)
    projected = []
    for row in values:
        refs = []
        for ref_id in list(row.reference_ids or [])[:MAX_ARTICLES]:
            ref = references.get(str(ref_id))
            if ref is None:
                continue
            refs.append({
                "reference_id": ref.id,
                "pmid": ref.pmid,
                "title": ref.title[:300],
                "url": ref.url,
                "year": ref.year or "",
                "journal": ref.journal[:200],
            })
        projected.append({
            "consultation_id": row.id,
            "attempt_index": int(row.attempt_index),
            "proposal_revision": int(row.proposal_revision),
            "query": row.query[:1000],
            "status": row.status,
            "summary": row.summary[:3000],
            "error": row.error[:600],
            "references": refs,
        })
    return projected


def consultation_available(workflow: Any, state: Any) -> bool:
    agent = getattr(workflow, "literature_agent", None)
    if agent is None:
        return False
    if str(getattr(agent, "literature_mode", "") or "") == "disabled":
        return False
    try:
        provider = getattr(agent, "_provider", None)
        if provider is not None:
            model = provider.get_model("literature")
        else:
            model = agent.model
    except Exception:
        return False
    return bool(str(model or "").strip())
