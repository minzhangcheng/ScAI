"""Deterministic analysis-quality disclosures shared by every report surface."""
from __future__ import annotations

import html as html_module
from typing import Any, Dict, Iterable, List, Optional

from backend.services.annotation_history import annotation_states
from backend.utils.formatting import normalize_text_list


_SUPPORTED_EVIDENCE_SCHEMA_VERSIONS = {1}
_ROUND_STATUSES = {"completed", "partial", "failed", "skipped"}
_EVIDENCE_STATUSES = {"substantive", "empty", "failed"}
_MISSING = object()


def _value(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _texts(values: Iterable[Any] | None, *, limit: int = 20) -> List[str]:
    return normalize_text_list(values, limit=limit)


def _integer(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _round_disclosures(state: Any) -> tuple[List[Dict[str, Any]], List[str], List[str]]:
    rounds: List[Dict[str, Any]] = []
    blocking: List[str] = []
    cautions: List[str] = []
    ordered = sorted(
        list(_value(state, "round_results", []) or []),
        key=lambda item: _integer(_value(item, "round_number", 0)),
    )
    for result in ordered:
        evidence_schema_version = _value(
            result, "evidence_schema_version", None
        )
        legacy_evidence_schema = evidence_schema_version is None
        current_evidence_schema = (
            isinstance(evidence_schema_version, int)
            and not isinstance(evidence_schema_version, bool)
            and evidence_schema_version in _SUPPORTED_EVIDENCE_SCHEMA_VERSIONS
        )
        number = _integer(_value(result, "round_number", 0))
        raw_status = _value(result, "round_status", _MISSING)
        raw_evidence = _value(result, "evidence_status", _MISSING)
        status = (
            "completed" if legacy_evidence_schema and raw_status is _MISSING
            else str("" if raw_status is _MISSING else raw_status or "").lower()
        )
        evidence = (
            "empty" if legacy_evidence_schema and raw_evidence is _MISSING
            else str("" if raw_evidence is _MISSING else raw_evidence or "").lower()
        )
        coverage = _value(result, "direction_coverage_eligible", None)
        raw_phase = _value(result, "phase", "exploration") or "exploration"
        phase = str(getattr(raw_phase, "value", raw_phase)).lower()
        verified = _value(result, "bioinformatics_evidence_verified", None)
        notes = _texts(_value(result, "evidence_notes", []))
        pathology_coverage: List[Dict[str, Any]] = []
        for raw_coverage in list(
            _value(result, "pathology_coverage", []) or []
        )[:100]:
            expected_tiles = _value(raw_coverage, "expected_tiles", None)
            valid_tiles = _value(raw_coverage, "valid_tiles", None)
            pathology_coverage.append({
                "image_id": str(_value(raw_coverage, "image_id", "") or ""),
                "image_type": str(_value(raw_coverage, "image_type", "") or ""),
                "status": str(_value(raw_coverage, "status", "error") or "error"),
                "expected_tiles": (
                    _integer(expected_tiles) if expected_tiles is not None else None
                ),
                "valid_tiles": (
                    _integer(valid_tiles) if valid_tiles is not None else None
                ),
                "coverage_ratio": _value(raw_coverage, "coverage_ratio", None),
                "invalid_batch_count": len(
                    list(_value(raw_coverage, "invalid_batches", []) or [])
                ),
                "error": str(_value(raw_coverage, "error", "") or "")[:1000],
            })
        entry = {
            "round_number": number,
            "phase": phase,
            "direction": str(_value(result, "direction", "") or ""),
            "round_status": status,
            "evidence_status": evidence,
            "evidence_schema_version": evidence_schema_version,
            "direction_coverage_eligible": coverage,
            "bioinformatics_evidence_verified": verified,
            "bioinformatics_evidence_linked_count": _value(
                result, "bioinformatics_evidence_linked_count", None
            ),
            "bioinformatics_evidence_total_count": _value(
                result, "bioinformatics_evidence_total_count", None
            ),
            "evidence_execution_ids": _texts(
                _value(result, "evidence_execution_ids", []), limit=100
            ),
            "evidence_notes": notes,
            "pathology_coverage": pathology_coverage,
        }
        rounds.append(entry)
        label = f"Round {number}"
        if not legacy_evidence_schema and not current_evidence_schema:
            blocking.append(
                f"{label} uses unsupported evidence schema version "
                f"{evidence_schema_version!r}."
            )
        if current_evidence_schema:
            if status not in _ROUND_STATUSES:
                blocking.append(f"{label} has unsupported round status {status!r}.")
            elif status in {"failed", "skipped"}:
                blocking.append(f"{label} ended with status {status}.")
            elif status == "partial":
                cautions.append(f"{label} completed only partially.")
            if evidence not in _EVIDENCE_STATUSES:
                blocking.append(
                    f"{label} has unsupported evidence status {evidence!r}."
                )
            elif evidence in {"failed", "empty"}:
                cautions.append(f"{label} has {evidence} evidence status.")
        if current_evidence_schema and phase != "integration":
            if coverage is False:
                cautions.append(f"{label} is not eligible for direction coverage.")
            elif coverage is None:
                cautions.append(
                    f"{label} has no verifiable direction-coverage verdict."
                )
            elif coverage is not True:
                blocking.append(
                    f"{label} has malformed direction-coverage value {coverage!r}."
                )
        if current_evidence_schema and phase != "integration":
            if verified is False:
                cautions.append(
                    f"{label} has bioinformatics findings that are not linked to "
                    "a current successful execution receipt."
                )
            elif verified is None:
                cautions.append(
                    f"{label} has no recorded bioinformatics execution-linkage verdict."
                )
            elif verified is not True:
                blocking.append(
                    f"{label} has malformed bioinformatics evidence value {verified!r}."
                )
        elif legacy_evidence_schema:
            cautions.append(
                f"{label} predates explicit execution-derived evidence verdicts."
            )
        for coverage_entry in pathology_coverage:
            expected_tiles = coverage_entry["expected_tiles"]
            valid_tiles = coverage_entry["valid_tiles"]
            image_label = (
                coverage_entry["image_type"]
                or coverage_entry["image_id"]
                or "pathology image"
            )
            if (
                isinstance(expected_tiles, int)
                and isinstance(valid_tiles, int)
                and valid_tiles < expected_tiles
            ):
                ratio = (100.0 * valid_tiles / expected_tiles) if expected_tiles else 0.0
                cautions.append(
                    f"{label} pathology coverage for {image_label} was "
                    f"{valid_tiles}/{expected_tiles} validated tiles "
                    f"({ratio:.1f}%); omitted tiles were not assessed."
                )
            elif coverage_entry["status"] in {"error", "failed", "skipped"}:
                cautions.append(
                    f"{label} pathology coverage for {image_label} ended with "
                    f"status {coverage_entry['status']}."
                )
        cautions.extend(f"{label}: {note}" for note in notes)
    return rounds, blocking, cautions


def _annotation_disclosure(state: Any) -> tuple[Dict[str, Any], List[str], List[str]]:
    record = _value(state, "annotation_record", None)
    annotation_state = _value(state, "annotation_state", None)
    partitions = [
        ann for ann in annotation_states(state)
        if _value(ann, "cluster_annotations", None)
    ]
    if partitions:
        clusters = [
            cluster
            for ann in partitions
            for cluster in (_value(ann, "cluster_annotations", None) or [])
        ]
        latest = partitions[-1]
    else:
        source = record or annotation_state
        clusters = list(_value(source, "clusters", None) or [])
        if not clusters:
            clusters = list(_value(source, "cluster_annotations", []) or [])
        latest = annotation_state

    if record is not None:
        confirmation_status = (
            "auto_confirmed" if bool(_value(record, "auto_confirmed", False))
            else "user_confirmed"
        )
    elif partitions and all(bool(_value(ann, "confirmed", False)) for ann in partitions):
        confirmation_status = "confirmed_without_record"
    elif clusters and partitions:
        confirmation_status = "pending"
    elif clusters and bool(_value(annotation_state, "confirmed", False)):
        confirmation_status = "confirmed_without_record"
    elif clusters:
        confirmation_status = "pending"
    else:
        confirmation_status = "not_applicable"

    validation_status = str(
        _value(record, "validation_status", None)
        or _value(latest, "validation_status", None)
        or "not_run"
    )
    validation_summary = str(
        _value(record, "validation_summary", None)
        or _value(latest, "validation_summary", None)
        or ""
    )
    validation_text_summary = str(
        _value(record, "validation_text_summary", None)
        or _value(latest, "validation_text_summary", None)
        or ""
    )

    cluster_entries: List[Dict[str, Any]] = []
    known_total = 0
    known_clusters = 0
    for cluster in clusters:
        raw_count = int(_value(cluster, "n_cells", 0) or 0)
        known = bool(_value(cluster, "n_cells_known", False))
        source_name = str(_value(cluster, "n_cells_source", "unknown") or "unknown")
        if raw_count > 0 and not known:
            # Backward-compatible interpretation for old persisted positive
            # counts. Zero remains unknown because it was the historical default.
            known = True
            source_name = "legacy_record"
        if known:
            known_clusters += 1
            known_total += raw_count
        cluster_entries.append({
            "cluster_id": str(_value(cluster, "cluster_id", "") or ""),
            "final_cell_type": str(
                _value(cluster, "final_cell_type", None)
                or _value(cluster, "user_override", None)
                or _value(cluster, "cell_type", "")
                or ""
            ),
            "n_cells": raw_count if known else None,
            "n_cells_known": known,
            "n_cells_source": source_name if known else "unknown",
        })

    annotation = {
        "confirmation": {
            "status": confirmation_status,
            "auto_confirmed": confirmation_status == "auto_confirmed",
        },
        "validation": {
            "status": validation_status,
            "summary": validation_summary,
            "text_summary": validation_text_summary,
        },
        "cell_counts": {
            "known_clusters": known_clusters,
            "unknown_clusters": len(cluster_entries) - known_clusters,
            "known_cell_total": known_total,
            "clusters": cluster_entries,
        },
    }
    blocking: List[str] = []
    cautions: List[str] = []
    if confirmation_status == "pending":
        blocking.append("Cell-type annotation has not been confirmed.")
    elif confirmation_status == "confirmed_without_record":
        cautions.append("Cell-type annotation is confirmed but lacks an immutable record.")
    if clusters and validation_status in {"failed", "partial"}:
        cautions.append(f"Annotation validation ended with status {validation_status}.")
    elif clusters and validation_status in {"not_run", "unknown"}:
        cautions.append(f"Annotation validation status is {validation_status}.")
    if cluster_entries and known_clusters < len(cluster_entries):
        cautions.append(
            f"Cell counts are unknown for {len(cluster_entries) - known_clusters} "
            "annotation cluster(s)."
        )
    return annotation, blocking, cautions


def build_quality_disclosures(state: Any) -> Dict[str, Any]:
    """Build a stable, non-LLM quality record from retained workflow evidence."""
    rounds, round_blocking, round_cautions = _round_disclosures(state)
    annotation, annotation_blocking, annotation_cautions = _annotation_disclosure(state)
    blocking = _texts(round_blocking + annotation_blocking, limit=100)
    cautions = _texts(round_cautions + annotation_cautions, limit=100)
    status = "incomplete" if blocking else ("qualified" if cautions else "complete")
    return {
        "schema_version": 1,
        "status": status,
        "rounds": rounds,
        "annotation": annotation,
        "blocking_issues": blocking,
        "cautions": cautions,
    }


def quality_requires_partial(quality: Dict[str, Any] | None) -> bool:
    return str((quality or {}).get("status") or "") == "incomplete"


def build_report_partial_fields(
    *,
    degraded_fallback: bool = False,
    unreported_figures: Iterable[Any] | None = None,
    figureless_sections: Iterable[Any] | None = None,
    missing_sections: Iterable[Any] | None = None,
    approved_partial: bool = False,
    quality_disclosures: Dict[str, Any] | None = None,
) -> tuple[str, str, Optional[str], List[str]]:
    """Return one canonical status/current-step/reason tuple for every writer."""
    unreported = _texts(unreported_figures, limit=100)
    figureless = _texts(figureless_sections, limit=100)
    missing = _texts(missing_sections, limit=100)
    reasons: List[str] = []
    details: List[str] = []
    if degraded_fallback:
        reasons.append("degraded_fallback")
        details.append("Degraded fallback report")
    # A planned chapter that never made it into the body is a larger gap than a
    # chapter that made it without a figure, so it is named first. Naming is all
    # this does: the report is written, published and downloadable either way.
    if missing:
        reasons.append("section_coverage")
        section_text = "planned sections absent from the report: " + ", ".join(missing)
        details.append(
            section_text if details else "Complete with " + section_text
        )
    if figureless or unreported:
        reasons.append("figure_coverage")
        if unreported and not figureless:
            coverage_text = "unreported figures: " + ", ".join(unreported)
            details.append(
                coverage_text
                if details else "Complete with " + coverage_text
            )
        else:
            coverage: List[str] = []
            if figureless:
                coverage.append("figureless sections: " + ", ".join(figureless))
            if unreported:
                coverage.append("unreported figures: " + ", ".join(unreported))
            coverage_text = "figure coverage gaps: " + "; ".join(coverage)
            details.append(
                coverage_text
                if details else "Complete with " + coverage_text
            )
    if approved_partial:
        reasons.append("approved_partial")
        details.append("partial report approved" if details else "Partial report approved")
    if quality_requires_partial(quality_disclosures):
        reasons.append("analysis_quality")
        details.append(
            "unresolved analysis-quality gaps"
            if details else "Complete with unresolved analysis-quality gaps"
        )
    if not reasons:
        return "completed", "Complete", None, []
    # Keep the first reason as the backward-compatible primary while the list is
    # the complete contract consumed by JSON, WebSocket, completion text and HTML.
    return "partial", "; ".join(details), reasons[0], reasons


def render_report_status_line_html(report: Dict[str, Any] | None) -> str:
    """Compatibility hook for the retired report-level status banner.

    Report status and qualification data remain machine-readable and continue to
    inform the ordinary Limitations prose. They are no longer repeated as a
    prominent deterministic HTML block.
    """
    return ""


def render_report_limitations_html(report: Dict[str, Any] | None) -> str:
    """Compatibility hook for the retired detailed qualification block.

    The underlying partial reasons and quality disclosures remain in report data
    for API, persistence, regeneration, and audit consumers.
    """
    return ""


def render_figure_reservation_notice_html(notice: Any) -> str:
    """Render one persisted reservation without relying on LLM-authored prose."""
    if not isinstance(notice, dict) or not notice:
        return ""
    summary = " ".join(str(notice.get("summary") or "").split()).strip()
    details = _texts(notice.get("details"), limit=12)
    if not summary and not details:
        return ""
    body = "".join(f"<li>{html_module.escape(item)}</li>" for item in details)
    detail_html = f"<ul>{body}</ul>" if body else ""
    return (
        '<div class="figure-reservation-notice" role="note">'
        f"<strong>{html_module.escape(summary or 'PI accepted this figure with reservations.')}</strong>"
        f"{detail_html}</div>"
    )


def render_technical_review_notice_html(report: Dict[str, Any] | None) -> str:
    """Render explicit technical-review and retained-reservation observations.

    This presentation notice deliberately reads retained report metadata rather
    than scientific cautions or the generic report status.  Missing/legacy
    availability fields remain unknown and therefore produce no notice.
    """
    if not isinstance(report, dict):
        return ""

    observations: List[str] = []
    seen_figures: set[str] = set()
    figure_records: List[Any] = list(report.get("figures") or [])
    for section in report.get("sections") or []:
        if isinstance(section, dict):
            figure_records.extend(section.get("figures") or [])

    for figure in figure_records:
        if not isinstance(figure, dict):
            continue
        # Workspace-only/legacy figures have no publication review contract.
        if figure.get("is_publication") is False:
            continue
        identity = str(
            figure.get("id")
            or figure.get("logical_figure_id")
            or figure.get("filename")
            or figure.get("png_path")
            or figure.get("name")
            or "figure"
        )
        if identity in seen_figures:
            continue
        seen_figures.add(identity)
        review_status = str(figure.get("review_status") or "").lower()
        review_unavailable = figure.get("review_unavailable") is True
        reservation = figure.get("reservation_notice")
        if isinstance(reservation, dict) and reservation:
            label = str(
                figure.get("filename")
                or figure.get("name")
                or "selected publication figure"
            ).strip()[:160]
            summary = " ".join(str(reservation.get("summary") or "").split())
            observations.append(
                f"Figure review for {label}: "
                f"{summary or 'PI accepted this figure with reservations.'}"
            )
        if review_unavailable or review_status == "pending":
            label = str(
                figure.get("filename")
                or figure.get("name")
                or "selected publication figure"
            ).strip()[:160]
            if review_unavailable:
                observations.append(f"Visual review unavailable for {label}.")
            else:
                observations.append(f"Visual review is pending for {label}.")

    graphic = report.get("graphic_abstract")
    if not isinstance(graphic, dict):
        graphic = report.get("graphic_abstract_metadata")
    if isinstance(graphic, dict):
        if graphic.get("review_available") is False:
            observations.append("Graphic abstract visual review was unavailable.")
        if graphic.get("selection_available") is False:
            observations.append("Graphic abstract candidate selection was unavailable.")

    if not observations:
        return ""
    rendered = []
    for observation in observations[:8]:
        rendered.append(f"<li>{html_module.escape(observation)}</li>")
    if len(observations) > 8:
        rendered.append(
            "<li>Additional technical review observations: "
            f"{len(observations) - 8}.</li>"
        )
    return (
        '<div class="technical-review-notice" role="note">'
        "<strong>Technical review observations:</strong>"
        "<ul>"
        + "".join(rendered)
        + "</ul><p>Report generation continued; these notices disclose technical "
        "review state and retained figure reservations only.</p></div>"
    )


def render_artifact_drift_notice_html(artifact):
    """Disclose recorded data changes without rewriting the saved caption."""
    from .artifacts import data_drift_warning
    from html import escape
    provenance = getattr(artifact, "expression_provenance", None) or {}
    notices = list(dict.fromkeys(str(provenance[k]) for k in (
        "cohort_change_warning", "representation_change_warning"
    ) if provenance.get(k)))
    legacy_notice = data_drift_warning(artifact)
    if legacy_notice and legacy_notice not in notices:
        notices.append(legacy_notice)
    return "".join(f'<p class="artifact-drift-notice" role="note">{escape(n)}</p>' for n in notices)
