"""Shared claim citations and appendix rendering.

The appendix exposes technical source resolution and the explicit attribution of
scientific assessments.  It never presents a stored ``source_valid`` value as
scientific proof.
"""
from __future__ import annotations

import html
import re
from typing import Any, Dict, Iterable, List, Tuple

CLAIM_MARKER_RE = re.compile(r"\[claim:([^\]\s]{1,240})\]")


def _visible(record: Any, state: Any) -> bool:
    from backend.services.lineage_visibility import record_visible_for_state

    return record_visible_for_state(record, state)


def _reference_index(state: Any) -> Dict[str, Any]:
    return {
        str(reference.id): reference
        for reference in (getattr(state, "literature_references", None) or [])
        if _visible(reference, state)
    }


def claim_projection(state: Any, lineage_id: str) -> Dict[str, Any]:
    """Visible claims/links/relations for a report target lineage."""
    from backend.services.lineage_visibility import current_lineage_id

    target = str(lineage_id or "main")
    active_lineage = current_lineage_id(state)
    claims = [
        claim for claim in (getattr(state, "claims", None) or [])
        if (
            str(getattr(claim, "lineage_id", "main") or "main") == target
            or (
                target == active_lineage
                and _visible(claim, state)
            )
        )
    ]
    claim_ids = {str(claim.id) for claim in claims}
    links = [
        link for link in (getattr(state, "evidence_links", None) or [])
        if str(link.claim_id) in claim_ids
    ]
    relations = [
        relation for relation in (getattr(state, "claim_relations", None) or [])
        if str(relation.from_claim) in claim_ids
        and str(relation.to_claim) in claim_ids
    ]
    return {
        "lineage_id": str(lineage_id or "main"),
        "claims": claims,
        "evidence_links": links,
        "claim_relations": relations,
    }


def report_target_lineage(state: Any) -> str:
    """The exact lineage this report state was built for."""
    sandbox = getattr(state, "sandbox_state", None) or {}
    target = str(
        sandbox.get("_report_target_lineage_id")
        or getattr(state, "restore_branch_id", None)
        or "main"
    )
    return target or "main"


def sanitize_claim_markers(
    text: Any, valid_ids: Iterable[str],
) -> Tuple[str, List[str], List[str]]:
    """Remove unknown claim markers; keep exact valid ids."""
    valid = {str(value) for value in valid_ids if str(value)}
    kept: List[str] = []
    warnings: List[str] = []

    def _replace(match: re.Match) -> str:
        claim_id = match.group(1)
        if claim_id in valid:
            if claim_id not in kept:
                kept.append(claim_id)
            return match.group(0)
        warning = f"claim_marker_unavailable:{claim_id}"
        if warning not in warnings:
            warnings.append(warning)
        return ""

    cleaned = CLAIM_MARKER_RE.sub(_replace, str(text or ""))
    if warnings:
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned, kept, warnings


def render_claim_citations_html(ids: Iterable[str]) -> str:
    values = [str(value) for value in ids if str(value)]
    if not values:
        return ""
    anchors = " ".join(
        f'<a class="claim-citation" href="#claim-{html.escape(value)}">'
        f"[claim:{html.escape(value)}]</a>"
        for value in values
    )
    return f'<span class="claim-citations">Claims: {anchors}</span>'


def link_report_claim_markers(rendered_html: str, report: Dict[str, Any]) -> str:
    """Link validated prose markers to the exact report's retained appendix."""
    claims = ((report.get("appendix") or {}).get("claims") or {}).get("claims") or []
    valid = {
        html.escape(str(claim.get("id") or ""))
        for claim in claims
        if claim.get("lifecycle", "active") in {"active", "provisional"}
    }

    def replace(match: re.Match) -> str:
        escaped_id = match.group(1)
        if escaped_id not in valid:
            return match.group(0)
        return f'<a class="claim-citation" href="#claim-{escaped_id}">{match.group(0)}</a>'

    return CLAIM_MARKER_RE.sub(replace, rendered_html)


def _evidence_projection(
    link: Any,
    references: Dict[str, Any],
    state: Any,
    claim: Any,
) -> Dict[str, Any]:
    ref = dict(getattr(link, "ref", None) or {})
    resolved = getattr(link, "source_valid", None)
    try:
        from backend.services.claim_ledger import LedgerContext, resolve_evidence

        context = LedgerContext(
            lineage_id=str(getattr(claim, "lineage_id", "main") or "main"),
            round_number=int(getattr(claim, "created_round", 0) or 0),
            stage=str(getattr(claim, "stage", "") or ""),
            scope=str(getattr(claim, "scope", "annotation") or "annotation"),
            dispatch_ids=list(getattr(claim, "dispatch_ids", None) or []),
            finding_records=[],
            assessment_by=str(
                getattr(link, "assessed_by", "co_pi") or "co_pi"
            ),
            assessed_in=str(getattr(link, "assessed_in", "") or ""),
            source_kind=str(getattr(claim, "source_kind", "synthesis") or "synthesis"),
            source_id=str(getattr(claim, "source_id", "") or ""),
        )
        resolved, _ref, _note = resolve_evidence(
            state, str(getattr(link, "kind", "") or ""), ref, context=context,
        )
    except Exception:
        resolved = None
    return {
        "id": str(getattr(link, "id", "") or ""),
        "claim_id": str(getattr(link, "claim_id", "") or ""),
        "kind": str(getattr(link, "kind", "") or ""),
        "ref": ref,
        "source_valid": getattr(link, "source_valid", None),
        "resolved_source_validity": resolved,
        "validation_note": str(getattr(link, "validation_note", "") or ""),
        "stance": str(getattr(link, "stance", "") or ""),
        "strength": str(getattr(link, "strength", "") or ""),
        "assessed_by": str(getattr(link, "assessed_by", "") or ""),
        "assessed_in": str(getattr(link, "assessed_in", "") or ""),
        "rationale": str(getattr(link, "rationale", "") or ""),
    }


def build_claim_appendix_data(state: Any, lineage_id: str) -> Dict[str, Any]:
    from backend.services.lineage_visibility import current_lineage_id

    target = str(lineage_id or "main")
    resolution_state = state
    if current_lineage_id(state) != target:
        try:
            resolution_state = state.model_copy(deep=False)
            resolution_state.restore_branch_id = target
            # Exact unfinished-record bindings belong to the active restore,
            # not to a historical report selected from that restore.
            resolution_state.inherited_record_bindings = []
        except Exception:
            resolution_state = state
    projection = claim_projection(state, lineage_id)
    references = _reference_index(resolution_state)
    consultations = [
        row for row in (
            getattr(resolution_state, "literature_consultations", None) or []
        )
        if _visible(row, resolution_state)
    ]
    links_by_claim: Dict[str, List[Dict[str, Any]]] = {}
    for link in projection["evidence_links"]:
        claim = next(
            (item for item in projection["claims"]
             if str(item.id) == str(link.claim_id)),
            None,
        )
        links_by_claim.setdefault(str(link.claim_id), []).append(
            _evidence_projection(link, references, resolution_state, claim)
        )
    claims = []
    for claim in projection["claims"]:
        claims.append({
            "id": str(claim.id),
            "text": str(claim.text),
            "scope": str(claim.scope),
            "status": str(claim.status),
            "status_reason": str(claim.status_reason or ""),
            "core": bool(claim.core),
            "lifecycle": str(claim.lifecycle),
            "created_round": int(claim.created_round or 0),
            "lineage_id": str(claim.lineage_id or "main"),
            "stage": str(claim.stage or ""),
            "last_assessed_by": str(claim.last_assessed_by or "co_pi"),
            "last_assessed_in": str(claim.last_assessed_in or ""),
            "evidence": links_by_claim.get(str(claim.id), []),
        })
    consultation_rows = [
        {
            "id": str(row.id),
            "review_attempt_id": str(row.review_attempt_id),
            "dispatch_id": str(row.dispatch_id),
            "query": str(row.query),
            "status": str(row.status),
            "summary": str(row.summary or ""),
            "error": str(row.error or ""),
            "reference_ids": list(row.reference_ids or []),
        }
        for row in consultations
    ]
    return {
        "lineage_id": str(lineage_id or "main"),
        "claims": claims,
        "claim_relations": [
            {
                "from_claim": str(item.from_claim),
                "to_claim": str(item.to_claim),
                "relation": str(item.relation),
            }
            for item in projection["claim_relations"]
        ],
        "literature_consultations": consultation_rows,
    }


def build_claim_appendix_html(data: Dict[str, Any]) -> str:
    claims = data.get("claims") if isinstance(data, dict) else None
    if not claims:
        return ""
    parts = [
        '<section class="claim-appendix" id="claim-appendix">',
        "<h2>Claim and Evidence Ledger</h2>",
        "<p>Source validity below is technical record resolution only; it is "
        "not a scientific acceptance or a truth verdict. Status, stance, "
        "strength and rationale are attributed assessments.</p>",
    ]
    for claim in claims:
        parts.append(
            f'<article class="claim-entry" id="claim-{html.escape(str(claim.get("id") or ""))}">'
        )
        parts.append(
            f'<h3>{html.escape(str(claim.get("id") or ""))}</h3>'
            f'<p>{html.escape(str(claim.get("text") or ""))}</p>'
            f'<p>Status: {html.escape(str(claim.get("status") or ""))}; '
            f'lifecycle: {html.escape(str(claim.get("lifecycle") or ""))}; '
            f'scope: {html.escape(str(claim.get("scope") or ""))}; '
            f'round: {html.escape(str(claim.get("created_round") or ""))}; '
            f'lineage: {html.escape(str(claim.get("lineage_id") or ""))}; '
            f'assessed by {html.escape(str(claim.get("last_assessed_by") or ""))} '
            f'in {html.escape(str(claim.get("last_assessed_in") or ""))}.</p>'
        )
        if claim.get("status_reason"):
            parts.append(
                f'<p>Status reason: {html.escape(str(claim["status_reason"]))}</p>'
            )
        for evidence in claim.get("evidence") or []:
            parts.append(
                '<div class="claim-evidence">'
                f'<p>Evidence: {html.escape(str(evidence.get("kind") or ""))} '
                f'{html.escape(str(evidence.get("ref") or {}))}</p>'
                f'<p>Stored source_valid: {html.escape(str(evidence.get("source_valid")))}; '
                f'resolved at read time: {html.escape(str(evidence.get("resolved_source_validity")))}; '
                f'note: {html.escape(str(evidence.get("validation_note") or ""))}.</p>'
                f'<p>Stance: {html.escape(str(evidence.get("stance") or ""))}; '
                f'strength: {html.escape(str(evidence.get("strength") or ""))}; '
                f'assessed by {html.escape(str(evidence.get("assessed_by") or ""))} '
                f'in {html.escape(str(evidence.get("assessed_in") or ""))}.</p>'
                + (
                    f'<p>Rationale: {html.escape(str(evidence.get("rationale")))}</p>'
                    if evidence.get("rationale") else ""
                )
                + "</div>"
            )
        parts.append("</article>")
    relations = data.get("claim_relations") or []
    if relations:
        parts.append("<h3>Claim relations</h3><ul>")
        for relation in relations:
            parts.append(
                "<li>"
                f'{html.escape(str(relation.get("from_claim") or ""))} '
                f'{html.escape(str(relation.get("relation") or ""))} '
                f'{html.escape(str(relation.get("to_claim") or ""))}'
                "</li>"
            )
        parts.append("</ul>")
    consultations = data.get("literature_consultations") or []
    if consultations:
        parts.append("<h3>Literature consultations</h3><ul>")
        for row in consultations:
            parts.append(
                "<li>"
                f'{html.escape(str(row.get("id") or ""))}: '
                f'{html.escape(str(row.get("status") or ""))}; '
                f'query: {html.escape(str(row.get("query") or ""))}'
                + (
                    f'; error: {html.escape(str(row.get("error")))}'
                    if row.get("error") else ""
                )
                + "</li>"
            )
        parts.append("</ul>")
    parts.append("</section>")
    return "\n".join(parts)
