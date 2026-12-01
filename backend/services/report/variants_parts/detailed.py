"""Detailed-report segments and the combined detailed report.

Moved verbatim out of backend/services/report/variants.py.
"""
import os
import hashlib
import html as html_module
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

from backend.utils.report_html import markdown_to_html, _build_figure_description_map
from backend.utils.report_math import embed_report_math
from backend.utils.image_utils import compress_image_to_base64
from backend.services.report.artifacts import (
    artifact_stems,
    eligible_artifacts,
    excluded_artifact_stems,
)
from backend.services.report.figure_discovery import (
    discover_figures_in_workspace,
    ensure_legacy_artifact_inventory,
    prepare_discovered_figures,
)
from backend.models.schemas import AnalysisState
from .figure_records import resolved_record_figure_candidates
from ..round_chapters import report_artifact_names

logger = __import__('logging').getLogger(__name__)


def _render_saved_chapter(state, chapter, *, decision_review=False):
    """Use the same saved blocks, captions and ordering as the final report."""
    from backend.config import get_session_workspace
    from backend.services.report.artifacts import figure_reservation_notice
    from backend.services.report.quality import render_figure_reservation_notice_html, render_artifact_drift_notice_html

    workspace = get_session_workspace(state.id)
    artifact_ids = {a.artifact_id for a in chapter.artifacts}
    figure_records = {f.id: f for f in state.publication_figures}
    if decision_review:
        from ..artifacts import resolve_archival_render, publication_figure_provenance_error
        from ..decision_reviews import decision_artifact_notice

        figures = {}
        for aid in artifact_ids:
            record = figure_records.get(aid)
            if record is not None and not publication_figure_provenance_error(state, record):
                path = resolve_archival_render(record, workspace)
                if path is not None:
                    figures[aid] = path
        tables = [t for t in state.publication_tables if t.id in artifact_ids]
        names = {aid: aid for aid in figures}
        names.update({t.id: t.id for t in tables})
        table_records = {t.id: t for t in tables}
        keys = {aid: aid for aid in figures}
    else:
        candidates = resolved_record_figure_candidates(
            state.publication_figures, workspace, state=state, artifact_ids=artifact_ids,
        ) if artifact_ids else []
        figures = {c["artifact_id"]: Path(c["path"]) for c in candidates}
        tables = eligible_artifacts(state.publication_tables, state=state)
        table_names = [{"filename": Path(t.csv_path).name, "table_id": t.id} for t in tables]
        names = report_artifact_names(state, figures, table_names, artifact_ids=artifact_ids)
        table_records = {Path(t.csv_path).name: t for t in tables}
        keys = {c["artifact_id"]: c.get("record_stem") or c["name"] for c in candidates}
    notices = {
        names[aid]: figure_reservation_notice(record)
        for aid, record in figure_records.items() if aid in names
    }
    drift_notices = {
        names[aid]: render_artifact_drift_notice_html(record)
        for aid, record in figure_records.items() if aid in names
    }
    def render(kind, name, caption):
        escaped_caption = html_module.escape(caption)
        if kind == "FIGURE":
            path = figures.get(name)
            try:
                image = compress_image_to_base64(path, max_width=1000, quality=82)
            except Exception:
                return f'<p>Recorded figure unavailable: {html_module.escape(name)}. {escaped_caption}</p>'
            return (
                f'<div class="figure-item" data-figure-key="{html_module.escape(keys[name], quote=True)}">'
                f'<img src="{image}" /><p class="caption">{escaped_caption}</p>'
                + render_figure_reservation_notice_html(notices.get(name, {}))
                + drift_notices.get(name, "") + '</div>'
            )
        table = table_records.get(name)
        if table is None:
            return f'<p>Recorded table unavailable: {html_module.escape(name)}. {escaped_caption}</p>'
        columns = table.columns
        headers = ''.join(f'<th>{html_module.escape(str(c))}</th>' for c in columns)
        rows = ''.join(
            '<tr>' + ''.join(f'<td>{html_module.escape(str(row.get(c, "")))}</td>' for c in columns) + '</tr>'
            for row in table.preview_data[:10]
        )
        return f'<p>{escaped_caption}</p><table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>'

    artifacts = {a.artifact_id: a for a in chapter.artifacts}
    try:
        from ..claim_section import (
            claim_projection, render_claim_citations_html,
            report_target_lineage,
        )

        valid_claim_ids = {
            str(item.id)
            for item in claim_projection(
                state, report_target_lineage(state),
            ).get("claims", [])
        }
    except Exception:
        render_claim_citations_html = None
        valid_claim_ids = set()

    def claim_citations(ids):
        if render_claim_citations_html is None:
            return ""
        return render_claim_citations_html(
            [value for value in (ids or []) if str(value) in valid_claim_ids]
        )

    parts = [f'<h3>{html_module.escape(chapter.title)}</h3>']
    parts.extend(f'<p>{html_module.escape(note)}</p>' for note in chapter.assembly_notes)
    for block in chapter.blocks:
        parts.append(markdown_to_html(block.text))
        citation = claim_citations(getattr(block, "claim_ids", None))
        if citation:
            parts.append(citation)
        for aid in block.artifact_ids:
            artifact = artifacts.get(aid)
            if artifact is None:
                continue
            if decision_review:
                record = figure_records.get(aid) or table_records.get(aid)
                if record is not None:
                    parts.append(decision_artifact_notice(
                        record, [*state.publication_figures, *state.publication_tables],
                    ))
            name = names.get(aid)
            if name is None:
                parts.append('<p>Recorded artifact unavailable: '
                             + html_module.escape(f'{artifact.filename}. {artifact.caption}') + '</p>')
            else:
                parts.append(render(artifact.kind.upper(), name, artifact.caption))
    if chapter.conclusions:
        parts.append('<h3>Round Conclusions</h3>' + markdown_to_html(chapter.conclusions))
        citation = claim_citations(getattr(chapter, "conclusion_claim_ids", None))
        if citation:
            parts.append(citation)
    return '\n'.join(parts)


def _record_value(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)


def _matching_round_record(records, round_number: int):
    for record in reversed(list(records or [])):
        if int(_record_value(record, "round_number", 0) or 0) == round_number:
            return record
    return None


def _technical_evidence_observations_html(
    state: "AnalysisState",
    round_result: Any,
) -> str:
    """Render non-blocking technical evidence facts for one completed round."""
    round_number = int(_record_value(round_result, "round_number", 0) or 0)
    verified = _record_value(
        round_result, "bioinformatics_evidence_verified", None
    )
    if verified is True:
        linkage_label = (
            "all structured findings have current successful execution receipts"
        )
    elif verified is False:
        linkage_label = (
            "one or more findings lack a current successful execution receipt"
        )
    else:
        linkage_label = (
            "unknown — execution linkage was not recorded for this historical round"
        )
    linked_count = _record_value(
        round_result, "bioinformatics_evidence_linked_count", None
    )
    total_count = _record_value(
        round_result, "bioinformatics_evidence_total_count", None
    )
    if (
        isinstance(linked_count, int)
        and not isinstance(linked_count, bool)
        and isinstance(total_count, int)
        and not isinstance(total_count, bool)
    ):
        linked_text = f"{linked_count}/{total_count}"
        if total_count == 0:
            linkage_label = "unknown — no structured findings to check"
            linked_text += " (no findings to check)"
    elif verified is None:
        linked_text = "unknown (not recorded for this historical round)"
    else:
        linked_text = "count not recorded"
    execution_ids = list(
        _record_value(round_result, "evidence_execution_ids", []) or []
    )
    notes = [
        str(value).strip()
        for value in (_record_value(round_result, "evidence_notes", []) or [])
        if str(value).strip()
    ]

    foundation_note = ""
    if state is not None:
        try:
            from backend.services.report.quality import (
                foundation_disclosure_caution,
                foundation_disclosure_inventory,
            )

            inventory = foundation_disclosure_inventory(state)
            decided_round = int(
                (
                    getattr(inventory, "foundation_disclosure", None)
                    or {}
                ).get("decided_round", 0)
                or 0
            )
            if round_number >= 2 or (
                round_number == 1 and decided_round == 1
            ):
                foundation_note = foundation_disclosure_caution(state)
        except Exception:
            foundation_note = ""

    parts = [
        '<div class="segment-section evidence-observations">',
        '<h3>Technical Evidence Observations</h3>',
        (
            '<p>These are technical execution and linkage observations for PI '
            'review. They do not accept or reject the scientific conclusions '
            'and do not block this report.</p>'
        ),
        '<ul>',
        (
            '<li><strong>Execution linkage:</strong> '
            f'{html_module.escape(linkage_label)}</li>'
        ),
        (
            '<li><strong>Linked findings:</strong> '
            f'{html_module.escape(linked_text)}</li>'
        ),
        (
            '<li><strong>Confirmed execution receipts:</strong> '
            f'{len(execution_ids)}</li>'
        ),
    ]
    if foundation_note:
        parts.append(
            '<li><strong>Foundation disclosure:</strong> '
            f'{html_module.escape(foundation_note)}</li>'
        )
    for note in notes[:20]:
        parts.append(
            '<li><strong>Evidence note:</strong> '
            f'{html_module.escape(note)}</li>'
        )
    parts.extend(['</ul>', '</div>'])
    return "\n".join(parts)


def _completed_round_result(state: "AnalysisState", round_number: int):
    return _matching_round_record(getattr(state, "round_results", []), round_number)


def _with_historical_evidence_observations(
    state: "AnalysisState",
    segment: Any,
) -> str:
    """Add current evidence disclosure when combining older stored segments."""
    content = str(_record_value(segment, "content_html", "") or "")
    if not content or 'class="segment-section evidence-observations"' in content:
        return content
    phase = str(_record_value(segment, "phase", "") or "")
    if phase == "pre_annotation":
        return content
    round_number = int(_record_value(segment, "round_number", 0) or 0)
    round_result = _completed_round_result(state, round_number)
    if round_result is None:
        return content
    observation = _technical_evidence_observations_html(state, round_result)
    timestamp_end = content.find("</p>")
    if timestamp_end >= 0:
        insert_at = timestamp_end + len("</p>")
        return content[:insert_at] + "\n" + observation + content[insert_at:]
    return observation + "\n" + content


def generate_detailed_report_segment_html(
    state: "AnalysisState",
    phase: str,
    title: str,
    graph_state: Optional[Dict[str, Any]] = None,
    round_result=None,
    *,
    decision_review: bool = False,
) -> str:
    """Generate one segment of the incremental detailed report as HTML.

    Args:
        state: Current AnalysisState
        phase: "pre_annotation" or "exploration_complete" or "supplementary_*"
        title: Human-readable segment title
        graph_state: Current LangGraph WorkflowState (for in-progress results)
        round_result: Completed RoundResult (for post-round segments)

    Returns:
        HTML string for this segment
    """
    parts = []
    parts.append(f'<div class="report-segment" id="{phase}">')
    parts.append(f'<h2 class="segment-title">{html_module.escape(title)}</h2>')
    parts.append(f'<p class="segment-timestamp">{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>')

    try:
        exp_summary = state.build_experimental_design_summary()
        if exp_summary:
            parts.append('<div class="segment-section">')
            parts.append('<h3>Experimental Design</h3>')
            parts.append(f'<div class="content">{markdown_to_html(exp_summary)}</div>')
            parts.append('</div>')
    except Exception as e:
        logger.debug(f"Experimental design section failed: {e}")
        pass

    if round_result is not None:
        parts.append(_technical_evidence_observations_html(state, round_result))

    if round_result is not None and getattr(round_result, "report_chapter", None):
        parts.append(_render_saved_chapter(state, round_result.report_chapter, decision_review=decision_review))
        parts.append('</div>')
        return "\n".join(parts)

    # --- Section: Agent Findings (from graph_state if available) ---
    if graph_state:
        for agent_key, agent_label in [
            ("biochemistry_result", "Biochemistry Findings"),
            ("pathology_result", "Pathology Findings"),
            ("bioinformatics_result", "Bioinformatics Findings"),
            ("literature_result", "Literature Research"),
        ]:
            result = graph_state.get(agent_key)
            if result and isinstance(result, dict):
                findings = result.get("findings", [])
                detail = result.get("analysis_detail") or result.get("summary", "")
                if findings or detail:
                    parts.append(f'<div class="segment-section"><h3>{agent_label}</h3>')
                    if findings:
                        parts.append('<ul>')
                        for f in findings:
                            parts.append(f'<li>{html_module.escape(str(f))}</li>')
                        parts.append('</ul>')
                    if detail:
                        parts.append(f'<div class="detail">{markdown_to_html(str(detail)[:3000])}</div>')
                    parts.append('</div>')

    segment_round = int(getattr(state, "current_round", 0) or 0)
    segment_steps = [
        step for step in (state.analysis_log or [])
        if int(getattr(step, "round_number", 0) or 0) in (0, segment_round)
    ]

    # --- Section: Analysis Log Summary ---
    if segment_steps:
        recent_steps = segment_steps[-50:]
        parts.append('<div class="segment-section"><h3>Analysis Steps Executed</h3>')
        parts.append('<table class="steps-table"><thead><tr><th>#</th><th>Step</th><th>Status</th><th>Details</th></tr></thead><tbody>')
        for i, step in enumerate(recent_steps, 1):
            # Derive status from code_error field (AnalysisStep has no status field)
            has_error = bool(step.code_error)
            status_label = "error" if has_error else "completed"
            status_class = "error" if has_error else "success"
            detail_text = ""
            if step.step_type == "search_literature" and step.literature_topic:
                detail_text = html_module.escape(step.literature_topic[:120])
            elif step.code:
                detail_text = html_module.escape(step.code[:100])
            parts.append(f'<tr><td>{i}</td><td>{html_module.escape(step.step_type)}</td>'
                         f'<td class="{status_class}">{html_module.escape(status_label)}</td>'
                         f'<td>{detail_text}</td></tr>')
        parts.append('</tbody></table></div>')

    try:
        from backend.config import get_session_workspace
        workspace_dir = get_session_workspace(state.id)
        if workspace_dir and workspace_dir.exists():
            ensure_legacy_artifact_inventory(state, workspace_dir)
            fig_desc_map = _build_figure_description_map(segment_steps)
            eligible_figures = eligible_artifacts(
                state.publication_figures, state=state
            )
            excluded_stems = excluded_artifact_stems(
                state.publication_figures,
                eligible_figures,
                invalidated_stems=state.invalidated_artifact_stems,
            )
            round_step_stems = {
                Path(fname).stem
                for step in segment_steps
                for fname in (step.saved_figure_filenames or [])
            }
            eligible_round_stems = artifact_stems(
                fig for fig in eligible_figures
                if int(getattr(fig, "round_number", 0) or 0) in (0, segment_round)
            )
            allowed_stems = round_step_stems | eligible_round_stems
            # Start from record-owned bytes so a reviewed figure remains
            # reportable after its original path moved or was overwritten.
            discovered = resolved_record_figure_candidates(
                state.publication_figures,
                workspace_dir,
                report_only=True,
                round_numbers={0, segment_round},
                state=state,
            )
            discovered.extend(prepare_discovered_figures(
                discover_figures_in_workspace(workspace_dir),
                state.publication_figures,
                invalidated_stems=state.invalidated_artifact_stems,
                report_only=True,
                allow_unregistered_diagnostics=False,
                registry_version=state.artifact_registry_version,
                legacy_artifacts=state.legacy_artifacts,
                state=state,
            ))
            if discovered:
                rendered_blocks = []
                rendered_keys = set()
                for fig_info in discovered:
                    try:
                        file_stem = fig_info.get("name", "")
                        figure_key = fig_info.get("record_stem") or file_stem
                        if (
                            figure_key in rendered_keys
                            or figure_key in excluded_stems
                            or figure_key not in allowed_stems
                        ):
                            continue
                        fig_path = fig_info.get("path", "")
                        if not fig_path:
                            continue
                        b64 = compress_image_to_base64(fig_path, max_width=1000, quality=82)
                        caption = (
                            fig_info.get("description")
                            or fig_desc_map.get(
                                figure_key, figure_key.replace("_", " ").title()
                            )
                        )
                        key = html_module.escape(str(figure_key), quote=True)
                        rendered_blocks.append(
                            f'<div class="figure-item" data-figure-key="{key}"><img src="{b64}" />'
                            f'<p class="caption">{html_module.escape(str(caption))}</p></div>'
                        )
                        rendered_keys.add(figure_key)
                    except Exception as e:
                        logger.debug(f"Figure embedding failed for {fig_info.get('name', '?')}: {e}")
                if rendered_blocks:
                    parts.append('<div class="segment-section"><h3>Generated Figures</h3>')
                    parts.append('<div class="figure-gallery">')
                    parts.extend(rendered_blocks)
                    parts.append('</div></div>')
    except Exception as e:
        logger.warning(f"Figure section generation failed: {e}")

    # --- Section: Round Result (if provided) ---
    if round_result:
        parts.append('<div class="segment-section"><h3>PI Synthesis</h3>')
        if hasattr(round_result, 'pi_summary') and round_result.pi_summary:
            parts.append(f'<div class="content">{markdown_to_html(round_result.pi_summary)}</div>')
        if hasattr(round_result, 'conflicts') and round_result.conflicts:
            parts.append('<h4>Identified Conflicts</h4><ul>')
            for c in round_result.conflicts:
                parts.append(f'<li>{html_module.escape(c.get("description", str(c)))}</li>')
            parts.append('</ul>')
        if hasattr(round_result, 'next_steps') and round_result.next_steps:
            parts.append('<h4>Recommended Next Steps</h4><ul>')
            for s in round_result.next_steps:
                parts.append(f'<li>{html_module.escape(str(s))}</li>')
            parts.append('</ul>')
        parts.append('</div>')

    # --- Section: Exploration Report (if available) ---
    if phase == "exploration_complete" and state.exploration_report:
        er = state.exploration_report
        parts.append('<div class="segment-section"><h3>Exploration Report Summary</h3>')
        if er.cluster_overview:
            parts.append(f'<p><strong>Cluster Overview:</strong> {html_module.escape(er.cluster_overview)}</p>')
        if er.data_quality_warnings:
            parts.append('<h4>Data Quality Warnings</h4><ul>')
            for w in er.data_quality_warnings:
                parts.append(f'<li class="warning">{html_module.escape(w)}</li>')
            parts.append('</ul>')
        if er.pi_direction_assessment:
            parts.append(f'<h4>PI Direction Assessment</h4>'
                         f'<div class="content">{markdown_to_html(er.pi_direction_assessment)}</div>')
        parts.append('</div>')

    parts.append('</div>')  # Close report-segment
    return "\n".join(parts)

def _deduplicate_detailed_figure_blocks(html: str) -> str:
    """Keep the first occurrence of each keyed detailed-report figure block."""
    seen_figure_keys: set[str] = set()
    starts = re.compile(r'<div class="figure-item" data-figure-key="([^"]+)">')
    div_tags = re.compile(r"<div\b[^>]*>|</div>", re.I)
    parts, cursor = [], 0
    for match in starts.finditer(html):
        if match.start() < cursor:
            continue
        depth, end = 1, None
        for tag in div_tags.finditer(html, match.end()):
            depth += -1 if tag.group().lower() == "</div>" else 1
            if depth == 0:
                end = tag.end()
                break
        if end is None:
            continue
        key = html_module.unescape(match.group(1))
        # Frozen bytes identify the embedded image even when old chapters used
        # filenames and galleries used stems. Same-name revisions remain distinct.
        source = re.search(r'<img\b[^>]*\bsrc="([^"]+)"', html[match.end():end])
        if source:
            key = "render:" + hashlib.sha256(source.group(1).encode()).hexdigest()
        parts.append(html[cursor:match.start()])
        if key not in seen_figure_keys:
            parts.append(html[match.start():end])
            seen_figure_keys.add(key)
        cursor = end
    parts.append(html[cursor:])
    return "".join(parts)

def render_detailed_report_document(
    state, *, segment=None, supplements=(), document_title=None, deduplicate_figures=True,
) -> str:
    """Wrap retained HTML in a standalone document without regenerating findings."""
    segments = [segment, *supplements] if segment is not None else state.detailed_report_segments
    title = document_title or (
        f"Round {segment.round_number} Analysis Report"
        if segment is not None else "Detailed Analysis Report"
    )
    segments_html = "\n<hr class='segment-divider'>\n".join(
        content
        for seg in segments
        if (content := (seg.content_html if segment is not None
                        else _with_historical_evidence_observations(state, seg)))
    )
    # A figure can be visible at several workflow gates. Keep its first segment
    # occurrence so the combined report does not repeat the same image gallery.
    if deduplicate_figures:
        segments_html = _deduplicate_detailed_figure_blocks(segments_html)
    # Stored chapter HTML is immutable; later provenance notices are appended
    # independently so downloading a frozen chapter still discloses data changes.
    from ..quality import render_artifact_drift_notice_html
    segment_ids = {item.id for item in segments}
    referenced_ids = {
        a.artifact_id for r in state.round_results
        if r.report_segment_id in segment_ids and r.report_chapter
        for a in r.report_chapter.artifacts
    }
    updates = []
    for artifact in [*state.publication_figures, *state.publication_tables]:
        if artifact.id not in referenced_ids:
            continue
        notice = render_artifact_drift_notice_html(artifact)
        if notice and notice not in segments_html:
            updates.append(f'<h4>{html_module.escape(artifact.name)}</h4>' + notice)
    if updates:
        segments_html += '<section><h3>Updated Artifact Disclosures</h3>' + "".join(updates) + '</section>'

    toc_items = "".join(
        f'<li><a href="#{seg.phase}">{html_module.escape(seg.title)}'
        f' (Round {seg.round_number})</a></li>'
        for seg in segments
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{title} - {html_module.escape(state.name)}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 1200px; margin: 0 auto; padding: 2rem; background: #f8fafc; color: #1e293b; }}
.report-header {{ background: linear-gradient(135deg, #6366f1, #8b5cf6); color: white; padding: 2rem; border-radius: 1rem; margin-bottom: 2rem; }}
.report-header h1 {{ margin: 0 0 0.5rem; font-size: 1.5rem; }}
.toc {{ background: white; padding: 1.5rem; border-radius: 0.75rem; margin-bottom: 2rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.toc h2 {{ margin-top: 0; font-size: 1.1rem; }}
.toc ul {{ padding-left: 1.5rem; }}
.toc li {{ margin: 0.3rem 0; }}
.toc a {{ color: #6366f1; text-decoration: none; }}
.report-segment {{ background: white; padding: 2rem; border-radius: 0.75rem; margin-bottom: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.segment-title {{ color: #6366f1; margin-top: 0; }}
.segment-timestamp {{ color: #94a3b8; font-size: 0.85rem; }}
.segment-section {{ margin: 1.5rem 0; padding: 1rem; background: #f1f5f9; border-radius: 0.5rem; }}
.segment-section h3 {{ color: #334155; margin-top: 0; font-size: 1rem; }}
.segment-section h4 {{ color: #475569; font-size: 0.9rem; }}
.steps-table {{ width: 100%; max-width: 100%; border-collapse: collapse; font-size: 0.85rem; display: block; overflow-x: auto; }}
.steps-table th, .steps-table td {{ padding: 0.4rem 0.6rem; border-bottom: 1px solid #e2e8f0; text-align: left; }}
.steps-table th {{ background: #e2e8f0; }}
.success {{ color: #16a34a; }}
.error {{ color: #dc2626; }}
.warning {{ color: #d97706; }}
.figure-gallery {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(700px, 1fr)); gap: 28px; }}
.figure-item {{ border: 1px solid #e2e8f0; border-radius: 0.5rem; overflow: hidden; }}
.figure-item img {{ width: 100%; height: auto; display: block; }}
.caption {{ padding: 0.75rem 1rem; font-size: 0.88rem; color: #334155; line-height: 1.5; background: #f8fafc; }}
.segment-divider {{ border: none; border-top: 2px dashed #cbd5e1; margin: 2rem 0; }}
.detail {{ font-size: 0.9rem; color: #475569; }}
.content {{ line-height: 1.6; }}
</style>
</head>
<body>
<div class="report-header">
  <h1>{title}</h1>
  <p>{html_module.escape(state.name)} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
</div>
<div class="toc">
  <h2>Table of Contents</h2>
  <ul>{toc_items}</ul>
</div>
{segments_html}
</body>
</html>"""

    return embed_report_math(html)


def generate_combined_detailed_report_html(state: "AnalysisState") -> str:
    """Generate and save the combined HTML from retained report segments."""
    from backend.config import get_session_reports
    reports_dir = Path(get_session_reports(state.id))
    reports_dir.mkdir(parents=True, exist_ok=True)
    html = render_detailed_report_document(state)

    output_path = reports_dir / "detailed_report.html"
    tmp_path = output_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(html)
    os.replace(str(tmp_path), str(output_path))

    state.detailed_report_html_path = str(output_path)
    logger.info(f"Combined detailed report saved to: {output_path}")
    return str(output_path)
