"""Integrated Report publication and Markdown boundary helpers."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Iterable, Sequence

from backend.models.schemas import IntegratedReportFigureRef


_ATX_HEADING_RE = re.compile(
    r"^ {0,3}(#{1,6})(?:[ \t]+|$)(.*?)(?:[ \t]+#+[ \t]*)?$"
)
_SETEXT_UNDERLINE_RE = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
_FENCE_RE = re.compile(r"^\s*(```+|~~~+)")
_METHOD_TITLES = {
    "methods",
    "methods summary",
    "methodology",
    "computational methods",
    "analysis methods",
    "materials and methods",
    "experimental methods",
    "experimental procedures",
}
_INTERNAL_DECLARATION_TITLES = {
    "authoritative declarations",
    "figure type declarations",
    "approved primary tables",
    "pi figure dispositions and reservations",
    "figure inventory",
    "figure inventories",
}
_DECLARATION_TITLES = {
    "declarations and metadata",
    "declarations",
    "metadata",
}
_LIMITATION_TITLES = {
    "limitations",
    "reporting limitations",
    "study limitations",
}


def integrated_report_catalog_fingerprint(
    refs: Sequence[IntegratedReportFigureRef],
) -> str:
    """Hash the ordered render identity, not mutable labels or descriptions."""
    payload = [
        [ref.number, ref.figure_id, ref.render_sha256, ref.pdf_sha256]
        for ref in refs
    ]
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def integrated_report_source_fingerprint(state: object, lineage_id: str) -> str:
    """Identify report inputs without coupling retries to state-sync versions."""

    def value(item: object, name: str, default=None):
        if isinstance(item, dict):
            return item.get(name, default)
        return getattr(item, name, default)

    def scalar(item: object):
        raw = getattr(item, "value", item)
        if hasattr(raw, "isoformat"):
            return raw.isoformat()
        return raw

    target = str(lineage_id or "main")
    round_results = []
    for result in value(state, "round_results", []) or []:
        if str(value(result, "lineage_id", None) or "main") != target:
            continue
        round_results.append([
            value(result, "result_identity_key", ""),
            value(result, "round_number", 0),
            scalar(value(result, "timestamp", None)),
        ])

    figures = []
    for figure in value(state, "publication_figures", []) or []:
        if str(value(figure, "lineage_id", None) or "main") != target:
            continue
        figures.append([
            str(value(figure, "id", "")),
            str(value(figure, "render_sha256", "") or ""),
            str(value(figure, "pdf_sha256", "") or ""),
            str(value(figure, "name", "") or ""),
            str(value(figure, "description", "") or ""),
            str(value(figure, "figure_type", "") or ""),
            bool(value(figure, "is_current", True)),
            bool(value(figure, "is_published_head", False)),
            scalar(value(figure, "review_status", "pending")),
            scalar(value(figure, "invalidated_at", None)),
            int(value(figure, "revision_count", 0) or 0),
            int(value(figure, "round_number", 0) or 0),
            bool(value(figure, "diagnostic", False)),
        ])

    tables = []
    for table in value(state, "publication_tables", []) or []:
        if str(value(table, "lineage_id", None) or "main") != target:
            continue
        tables.append([
            str(value(table, "id", "")),
            str(value(table, "csv_sha256", "") or ""),
            str(value(table, "name", "") or ""),
            str(value(table, "description", "") or ""),
            bool(value(table, "is_current", True)),
            scalar(value(table, "review_status", "pending")),
        ])

    legacy = []
    for artifact in value(state, "legacy_artifacts", []) or []:
        if str(value(artifact, "lineage_id", None) or "main") != target:
            continue
        legacy.append([
            str(value(artifact, "id", "")),
            str(value(artifact, "render_sha256", "") or ""),
        ])

    revision_notes = []
    for task in value(state, "figure_revision_tasks", []) or []:
        task_lineage = value(task, "lineage_id", None)
        if task_lineage is not None and str(task_lineage or "main") != target:
            continue
        revision_notes.append([
            str(value(task, "id", "")),
            str(value(task, "current_figure_id", "") or ""),
            str(value(task, "selected_figure_id", "") or ""),
            str(value(task, "status", "") or ""),
            str(value(task, "pi_report_note", "") or ""),
        ])
    from backend.services.review_history import bounded_review_projection

    reviews = bounded_review_projection(
        state, lineage_id=target, limit=64,
    )
    from backend.services.lineage_visibility import record_visible_for_state

    current = str(value(state, "restore_branch_id", None) or "main")

    def _material_scope(lineage: str, record: object) -> bool:
        if lineage == target:
            return True
        return bool(
            target == current and record_visible_for_state(record, state)
        )

    claims = []
    for claim in value(state, "claims", []) or []:
        lineage = str(value(claim, "lineage_id", "main") or "main")
        if not _material_scope(lineage, claim):
            continue
        claims.append([
            str(value(claim, "id", "")),
            str(value(claim, "text", "")),
            str(value(claim, "scope", "")),
            str(value(claim, "status", "")),
            str(value(claim, "status_reason", "") or ""),
            str(value(claim, "lifecycle", "") or ""),
            int(value(claim, "created_round", 0) or 0),
            lineage,
            str(value(claim, "stage", "") or ""),
            list(value(claim, "dispatch_ids", []) or []),
            bool(value(claim, "core", False)),
            str(value(claim, "last_assessed_by", "") or ""),
            str(value(claim, "last_assessed_in", "") or ""),
        ])
    claim_ids = {item[0] for item in claims}
    evidence = []
    for link in value(state, "evidence_links", []) or []:
        if str(value(link, "claim_id", "")) not in claim_ids:
            continue
        evidence.append([
            str(value(link, "claim_id", "")),
            str(value(link, "kind", "")),
            dict(value(link, "ref", {}) or {}),
            value(link, "source_valid", None),
            str(value(link, "stance", "")),
            str(value(link, "strength", "")),
            str(value(link, "assessed_by", "")),
            str(value(link, "assessed_in", "") or ""),
            str(value(link, "rationale", "") or ""),
            str(value(link, "validation_note", "") or ""),
        ])
    relations = [
        [
            str(value(item, "from_claim", "")),
            str(value(item, "to_claim", "")),
            str(value(item, "relation", "")),
        ]
        for item in (value(state, "claim_relations", []) or [])
        if str(value(item, "from_claim", "")) in claim_ids
        and str(value(item, "to_claim", "")) in claim_ids
    ]
    consultations = [
        [
            str(value(row, "id", "")),
            str(value(row, "review_attempt_id", "")),
            str(value(row, "dispatch_id", "")),
            str(value(row, "query", "")),
            str(value(row, "status", "")),
            str(value(row, "summary", "") or ""),
            list(value(row, "reference_ids", []) or []),
            str(value(row, "error", "") or ""),
        ]
        for row in (value(state, "literature_consultations", []) or [])
        if _material_scope(
            str(value(row, "lineage_id", "main") or "main"), row,
        )
    ]
    references = [
        [
            str(value(ref, "id", "")),
            str(value(ref, "identity_kind", "")),
            str(value(ref, "pmid", "") or ""),
            str(value(ref, "title", "") or ""),
            str(value(ref, "url", "") or ""),
            str(value(ref, "source_kind", "")),
            str(value(ref, "source_id", "")),
            int(value(ref, "round_number", 0) or 0),
            str(value(ref, "lineage_id", "main") or "main"),
        ]
        for ref in (value(state, "literature_references", []) or [])
        if _material_scope(
            str(value(ref, "lineage_id", "main") or "main"), ref,
        )
    ]
    literature_reports = [
        [
            str(value(report, "id", "")),
            str(value(report, "topic", "")),
            str(value(report, "lineage_id", "") or ""),
            int(value(report, "round_number", 0) or 0),
            [
                str((item or {}).get("reference_id") or "")
                for item in (value(report, "references", []) or [])
                if isinstance(item, dict)
            ],
        ]
        for report in (value(state, "literature_reports", []) or [])
        if (
            (
                str(value(report, "lineage_id", None) or "main") == target
                if value(report, "lineage_id", None) is not None
                else target == "main"
            )
            or _material_scope(
                str(value(report, "lineage_id", None) or "main"), report,
            )
        )
    ]

    from backend.services.independent_review import report_material

    coverage = [
        value(row, "deliverable_coverage", {}) for row in value(state, "batch_reviews", []) or []
        if value(row, "deliverable_coverage", {}) and _material_scope(str(value(row, "lineage_id", "main")), row)
    ]

    payload = {
        "lineage_id": target,
        "phase4": report_material(state, target),
        "current_round": int(value(state, "current_round", 0) or 0),
        "integration_cycle": int(value(state, "integration_cycle", 0) or 0),
        "round_results": round_results,
        "publication_figures": sorted(figures, key=lambda item: str(item[0])),
        "publication_tables": sorted(tables, key=lambda item: str(item[0])),
        "legacy_artifacts": sorted(legacy, key=lambda item: str(item[0])),
        "figure_revision_tasks": sorted(
            revision_notes, key=lambda item: str(item[0]),
        ),
        "batch_reviews": reviews,
        **({"deliverable_coverage": coverage} if coverage else {}),
        "claims": sorted(claims, key=lambda item: item[0]),
        "evidence_links": sorted(evidence, key=lambda item: item[0]),
        "claim_relations": sorted(relations),
        "literature_consultations": sorted(
            consultations, key=lambda item: item[0],
        ),
        "literature_references": sorted(references, key=lambda item: item[0]),
        "literature_reports": sorted(
            literature_reports, key=lambda item: item[0],
        ),
    }
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _normalized_heading(value: str) -> str:
    value = re.sub(r"[*_`]+", "", value).strip().lower()
    # Section numbers are heading syntax, not part of the section's name.
    value = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", value)
    return re.sub(r"\s+", " ", value)


def _heading_at(lines: Sequence[str], index: int) -> tuple[int, str, int] | None:
    """Return ``(level, title, consumed_lines)`` for one Markdown heading."""
    match = _ATX_HEADING_RE.match(lines[index])
    if match:
        return len(match.group(1)), _normalized_heading(match.group(2)), 1
    if index + 1 >= len(lines) or not lines[index].strip():
        return None
    underline = _SETEXT_UNDERLINE_RE.match(lines[index + 1])
    if not underline:
        return None
    level = 1 if underline.group(1).startswith("=") else 2
    return level, _normalized_heading(lines[index]), 2


def _strip_forbidden_sections(markdown: str) -> str:
    """Remove forbidden structural sections without matching fenced examples.

    Model-authored declarations and inventories are not authoritative. Canonical
    PI reservations remain available with their figures and in structured state.
    """
    lines = markdown.splitlines()
    out: list[str] = []
    skip_level: int | None = None
    in_fence = False
    fence_marker = ""

    index = 0
    while index < len(lines):
        line = lines[index]
        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""

        heading = None if in_fence else _heading_at(lines, index)
        consumed = heading[2] if heading else 1
        if heading:
            level, title, _ = heading
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is None and (
                title in _METHOD_TITLES
                or title in _INTERNAL_DECLARATION_TITLES
                or title in _DECLARATION_TITLES
                or title in _LIMITATION_TITLES
            ):
                skip_level = level
                index += consumed
                continue

        if skip_level is None:
            out.append(line)
            if consumed == 2 and heading:
                out.append(lines[index + 1])
        index += consumed

    return "\n".join(out).strip()


def _normalize_figure_links_chunk(markdown: str, valid_numbers: set[int]) -> str:
    """Repair only figure citations; never ask an LLM to rewrite the report."""
    placeholders: dict[str, str] = {}

    def stash(value: str) -> str:
        token = f"\x00SCAI_FIGURE_{len(placeholders)}\x00"
        placeholders[token] = value
        return token

    def closing_delimiter(
        text: str, start: int, opener: str, closer: str,
    ) -> int | None:
        depth = 0
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth == 0:
                    return index
        return None

    def protect_markdown_nodes(text: str) -> str:
        """Protect Markdown nodes while canonicalizing figure-link labels."""
        out: list[str] = []
        index = 0
        figure_label = re.compile(r"\s*Figure\s+(\d+)\s*", re.IGNORECASE)
        while index < len(text):
            if text[index] == "`":
                run_end = index
                while run_end < len(text) and text[run_end] == "`":
                    run_end += 1
                marker = text[index:run_end]
                closing = text.find(marker, run_end)
                if closing >= 0:
                    end = closing + len(marker)
                    out.append(stash(text[index:end]))
                    index = end
                    continue

            image = text.startswith("![", index)
            if image or text[index] == "[":
                bracket = index + 1 if image else index
                label_end = closing_delimiter(text, bracket, "[", "]")
                if label_end is not None:
                    cursor = label_end + 1
                    while cursor < len(text) and text[cursor] in " \t":
                        cursor += 1
                    node_end = label_end + 1
                    has_target = False
                    if cursor < len(text) and text[cursor] == "(":
                        destination_end = closing_delimiter(text, cursor, "(", ")")
                        if destination_end is not None:
                            node_end = destination_end + 1
                            has_target = True
                    elif cursor < len(text) and text[cursor] == "[":
                        reference_end = closing_delimiter(text, cursor, "[", "]")
                        if reference_end is not None:
                            node_end = reference_end + 1
                            has_target = True

                    label = text[bracket + 1:label_end]
                    match = figure_label.fullmatch(label)
                    is_definition = cursor < len(text) and text[cursor] == ":"
                    if match and not image and not is_definition:
                        number = int(match.group(1))
                        replacement = (
                            f"[Figure {number}](#figure-{number})"
                            if number in valid_numbers else ""
                        )
                        out.append(stash(replacement))
                        index = node_end if has_target else label_end + 1
                        continue
                    out.append(stash(text[index:node_end]))
                    index = node_end
                    continue

            out.append(text[index])
            index += 1
        return "".join(out)

    text = protect_markdown_nodes(markdown)

    def figure_range(match: re.Match[str]) -> str:
        start, end = int(match.group(1)), int(match.group(2))
        if end < start or end - start > 50:
            return ""
        numbers = [number for number in range(start, end + 1) if number in valid_numbers]
        if not numbers:
            return ""
        links = [f"[Figure {number}](#figure-{number})" for number in numbers]
        if len(links) == 1:
            return stash(links[0])
        return stash(", ".join(links[:-1]) + f", and {links[-1]}")

    text = re.sub(
        r"\bFigures?\s+(\d+)\s*[\u2013\u2014-]\s*(\d+)\b",
        figure_range,
        text,
        flags=re.IGNORECASE,
    )

    def multi_figures(match: re.Match[str]) -> str:
        raw = match.group(1)
        numbers = [int(value) for value in re.findall(r"\d+", raw)]
        numbers = [number for number in numbers if number in valid_numbers]
        if not numbers:
            return ""
        links = [f"[Figure {number}](#figure-{number})" for number in numbers]
        if len(links) == 1:
            return stash(links[0])
        return stash(", ".join(links[:-1]) + f", and {links[-1]}")

    text = re.sub(
        r"\bFigures\s+(\d+(?:\s*,\s*\d+)*(?:\s*,?\s+and\s+\d+))\b",
        multi_figures,
        text,
        flags=re.IGNORECASE,
    )

    def single_figure(match: re.Match[str]) -> str:
        number = int(match.group(1))
        if number not in valid_numbers:
            return ""
        return stash(f"[Figure {number}](#figure-{number})")

    text = re.sub(r"\bFigure\s+(\d+)\b", single_figure, text, flags=re.IGNORECASE)
    for token, value in placeholders.items():
        text = text.replace(token, value)

    # Citation removal must not leave visibly damaged punctuation.
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"[ \t]+([,.;:])", r"\1", text)
    text = re.sub(r",\s*,+", ",", text)
    return text


def _normalize_figure_links(markdown: str, valid_numbers: set[int]) -> str:
    """Normalize prose chunks while leaving fenced examples byte-for-byte."""
    chunks: list[tuple[bool, list[str]]] = []
    current: list[str] = []
    in_fence = False
    fence_marker = ""
    current_is_fence = False
    for line in markdown.splitlines(keepends=True):
        fence = _FENCE_RE.match(line)
        if fence and not in_fence:
            if current:
                chunks.append((current_is_fence, current))
            current = [line]
            current_is_fence = True
            in_fence = True
            fence_marker = fence.group(1)[0]
            continue
        current.append(line)
        if fence and in_fence and fence.group(1)[0] == fence_marker:
            chunks.append((True, current))
            current = []
            current_is_fence = False
            in_fence = False
            fence_marker = ""
    if current:
        chunks.append((current_is_fence, current))
    return "".join(
        "".join(lines)
        if is_fence
        else _normalize_figure_links_chunk("".join(lines), valid_numbers)
        for is_fence, lines in chunks
    )


def sanitize_integrated_report(
    markdown: str,
    figure_refs: Sequence[IntegratedReportFigureRef],
    reporting_limitations: Iterable[str] = (),
    *, deliverables: str = "",
) -> str:
    """Apply the Integrated Report structural and citation-only contract."""
    text = _strip_forbidden_sections(markdown or "")
    text = _normalize_figure_links(text, {ref.number for ref in figure_refs})
    # Keep reporting_limitations in the persisted publication contract, not in
    # the reader-facing narrative.
    if deliverables and not text.rstrip().endswith(deliverables):
        text = text.rstrip() + "\n\n" + deliverables
    return text.strip()
