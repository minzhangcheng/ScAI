# Per-file report assets: html, figures, tables, arbitrary files.
# Moved verbatim out of backend/routes/reports.py.
"""Report routes: exploration-report, annotation-report, detailed-report, report/*, 
publication-figures, publication-tables, figure/{id}/pdf, figure/{id}/png, integrated-report.

Extracted from backend/main.py to decouple report generation and serving route handlers.
"""
import json
import logging
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import Depends, HTTPException, Request

from backend.models.schemas import AnalysisState

from backend.utils.files import (
    STATIC_HTML_CSP,
    safe_filename,
    secure_file_response,
    validate_path_within,
    validate_session_id,
)
from backend.utils.auth import require_session_ownership
from backend.services.report.output_generation import ReportGenerationError
from backend.services.report.paths import (
    resolve_published_report_dir,
    resolve_report_target_lineage,
)

logger = logging.getLogger(__name__)

_REPORT_ASSET_DIRS = {"figure": "figures", "table": "tables"}
_REPORT_ASSET_SUFFIXES = {
    "figure": frozenset({".png", ".jpg", ".jpeg", ".pdf"}),
    "table": frozenset({".csv"}),
}
_RASTER_FIGURE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})


from .core import (
    _branch_query,
    router,
    set_report_branch_header,
)


def _report_asset_parent(report_dir: Path, kind: str) -> Path:
    # Verify the containing directory against the selected report too.
    return validate_path_within(report_dir / _REPORT_ASSET_DIRS[kind], report_dir)


def _resolve_report_asset_path(report_dir: Path, kind: str, filename: str) -> Path:
    parent = _report_asset_parent(report_dir, kind)
    return validate_path_within(parent / safe_filename(filename), parent)


def _eligible_report_asset_filenames(report_dir: Path, kind: str) -> list[str]:
    """Enumerate the filenames that the corresponding download route can deliver."""
    try:
        parent = _report_asset_parent(report_dir, kind)
        entries = list(parent.iterdir())
    except (HTTPException, OSError, RuntimeError):
        return []

    names = []
    for entry in entries:
        if entry.name.startswith(".") or entry.suffix.lower() not in _REPORT_ASSET_SUFFIXES[kind]:
            continue
        try:
            if validate_path_within(entry, parent).is_file():
                names.append(entry.name)
        except (HTTPException, OSError, RuntimeError):
            continue
    return sorted(names)


@router.get("/{session_id}/report/html")
async def get_report_html(session_id: str, request: Request, branch_id: Optional[str] = None):
    """Get the HTML report for preview"""
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    await require_session_ownership(session_id=session_id, user_id=user_id)
    target_lineage_id = resolve_report_target_lineage(branch_id)
    branch_id_resolved = None if target_lineage_id == "main" else target_lineage_id
    report_dir = resolve_published_report_dir(session_id, branch_id_resolved)
    html_path = report_dir / "report.html"

    if not html_path.is_file():
        raise HTTPException(status_code=404, detail="HTML report not found")

    # Raw generated HTML is never rendered inline.  The application shows a
    # static, script-free preview from preview JSON; this endpoint remains the
    # attachment/download surface and carries a sandbox CSP for defence in depth.
    response = secure_file_response(
        html_path,
        filename="report.html",
        media_type="text/html",
        csp=STATIC_HTML_CSP,
    )
    set_report_branch_header(response, target_lineage_id)
    return response

@router.get("/{session_id}/report/preview")
async def preview_report(
    session_id: str,
    request: Request,
    branch_id: Optional[str] = None,
    resources_only: bool = False,
):
    """Get report preview data, or only the verified asset inventory.

    ``resources_only`` is the lightweight contract used alongside a selected
    legacy HTML document.  It does not require ``report.html`` or
    ``report.json`` to exist, so an inventory is still available for a report
    tree that has neither.
    """
    validate_session_id(session_id)
    user_id = getattr(request.state, "user_id", "")
    state = await require_session_ownership(session_id=session_id, user_id=user_id)
    target_lineage_id = resolve_report_target_lineage(branch_id)
    if resources_only and branch_id is None:
        # Legacy HTML views resolve an omitted branch to the session's active
        # lineage.  The companion inventory must follow that same lineage; an
        # unknown active lineage falls back to main exactly like those views.
        target_lineage_id = resolve_report_target_lineage(
            getattr(state, "restore_branch_id", None),
        )
    branch_id_resolved = None if target_lineage_id == "main" else target_lineage_id

    if resources_only:
        try:
            report_dir = resolve_published_report_dir(session_id, branch_id_resolved)
        except (ReportGenerationError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=404, detail="Report resources not found",
            ) from exc
        return {
            "session_id": session_id,
            "branch_id": target_lineage_id,
            "figures": _eligible_report_asset_filenames(report_dir, "figure"),
            "tables": _eligible_report_asset_filenames(report_dir, "table"),
        }

    report_dir = resolve_published_report_dir(session_id, branch_id_resolved)
    branch_query = _branch_query(branch_id_resolved)

    if not report_dir.exists():
        raise HTTPException(status_code=404, detail="Report not found")

    # Load report metadata
    report_json_path = report_dir / "report.json"
    html_path = report_dir / "report.html"

    report_data = None
    if report_json_path.is_file():
        with open(report_json_path, "r", encoding="utf-8") as f:
            report_data = json.load(f)

    html_content = None
    if html_path.is_file():
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()

    # Get the same figure/table files the per-file handlers can deliver.
    figure_names = _eligible_report_asset_filenames(report_dir, "figure")
    figure_name_set = set(figure_names)
    figures = []
    for name in figure_names:
        if Path(name).suffix.lower() not in _RASTER_FIGURE_SUFFIXES:
            continue
        pdf_name = f"{Path(name).stem}.pdf"
        figures.append({
            "name": Path(name).stem,
            "png_url": (
                f"/api/session/{session_id}/report/figure/"
                f"{quote(name, safe='')}{branch_query}"
            ),
            "pdf_url": (
                f"/api/session/{session_id}/report/figure/"
                f"{quote(pdf_name, safe='')}{branch_query}"
                if pdf_name in figure_name_set else None
            ),
        })

    tables = [
        {
            "name": Path(name).stem,
            "csv_url": (
                f"/api/session/{session_id}/report/table/"
                f"{quote(name, safe='')}{branch_query}"
            ),
        }
        for name in _eligible_report_asset_filenames(report_dir, "table")
    ]

    return {
        "session_id": session_id,
        "branch_id": target_lineage_id,
        "html_url": f"/api/session/{session_id}/report/html{branch_query}",
        "download_url": f"/api/session/{session_id}/report/download-full{branch_query}",
        "report": report_data,
        "html_content": html_content,
        "figures": figures,
        "tables": tables,
        "has_html": html_path.is_file()
    }

@router.get("/{session_id}/report/figure/{filename}")
async def get_report_figure(
    session_id: str,
    filename: str,
    branch_id: Optional[str] = None,
    state: AnalysisState = Depends(require_session_ownership),
):
    """Get a specific figure from the report"""
    target_lineage_id = resolve_report_target_lineage(branch_id)
    branch_id_resolved = None if target_lineage_id == "main" else target_lineage_id
    report_dir = resolve_published_report_dir(session_id, branch_id_resolved)
    figure_path = _resolve_report_asset_path(report_dir, "figure", filename)

    if not figure_path.is_file():
        raise HTTPException(status_code=404, detail="Figure not found")

    # Determine media type based on extension
    ext = figure_path.suffix.lower()
    media_types = {
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.pdf': 'application/pdf'
    }
    media_type = media_types.get(ext, 'application/octet-stream')

    return secure_file_response(
        figure_path,
        filename=filename,
        media_type=media_type,
        allow_inline=ext in ('.png', '.jpg', '.jpeg'),
    )

@router.get("/{session_id}/report/figures/{filename}")
async def get_report_figure_alt(
    session_id: str,
    filename: str,
    branch_id: Optional[str] = None,
    state: AnalysisState = Depends(require_session_ownership),
):
    """Get a specific figure from the report (alternative path for HTML relative URLs)"""
    return await get_report_figure(session_id, filename, branch_id=branch_id, state=state)

@router.get("/{session_id}/report/table/{filename}")
async def get_report_table(
    session_id: str,
    filename: str,
    branch_id: Optional[str] = None,
    state: AnalysisState = Depends(require_session_ownership),
):
    """Get a specific table from the report"""
    target_lineage_id = resolve_report_target_lineage(branch_id)
    branch_id_resolved = None if target_lineage_id == "main" else target_lineage_id
    report_dir = resolve_published_report_dir(session_id, branch_id_resolved)
    table_path = _resolve_report_asset_path(report_dir, "table", filename)

    if not table_path.is_file():
        raise HTTPException(status_code=404, detail="Table not found")

    return secure_file_response(
        table_path,
        filename=filename,
        media_type="text/csv",
    )

@router.get("/{session_id}/report/tables/{filename}")
async def get_report_table_alt(
    session_id: str,
    filename: str,
    branch_id: Optional[str] = None,
    state: AnalysisState = Depends(require_session_ownership),
):
    """Get a specific table from the report (alternative path for HTML relative URLs)"""
    return await get_report_table(session_id, filename, branch_id=branch_id, state=state)

def _resolve_report_file(report_dir: Path, filename: str) -> Path:
    """Resolve a report file path, preserving subdirectories while blocking traversal."""
    file_path = report_dir / filename
    return validate_path_within(file_path, report_dir)

@router.get("/{session_id}/report/{filename:path}")
async def get_report_file(
    session_id: str,
    filename: str,
    branch_id: Optional[str] = None,
    state: AnalysisState = Depends(require_session_ownership),
):
    """Catch-all: serve any file from the report directory (notebook, sub-reports, etc.)"""
    validate_session_id(session_id)
    target_lineage_id = resolve_report_target_lineage(branch_id)
    branch_id_resolved = None if target_lineage_id == "main" else target_lineage_id
    report_dir = resolve_published_report_dir(session_id, branch_id_resolved)
    file_path = _resolve_report_file(report_dir, filename)

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    ext = file_path.suffix.lower()
    media_types = {
        '.html': 'text/html', '.ipynb': 'application/json',
        '.json': 'application/json', '.pdf': 'application/pdf',
        '.md': 'text/markdown; charset=utf-8',
        '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
        '.csv': 'text/csv',
    }
    return secure_file_response(
        file_path,
        filename=filename,
        media_type=media_types.get(ext, 'application/octet-stream'),
        allow_inline=ext in ('.png', '.jpg', '.jpeg'),
        csp=STATIC_HTML_CSP if ext in ('.html', '.htm', '.xhtml') else None,
    )
