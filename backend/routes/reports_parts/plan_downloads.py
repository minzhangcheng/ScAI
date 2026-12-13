"""Recorded analysis-plan Markdown downloads (single file and zip bundle)."""
import io
import zipfile
from typing import Optional

from fastapi import Depends, HTTPException, Response

from backend.models.schemas import AnalysisState
from backend.services import plan_book
from backend.services.report.paths import resolve_report_target_lineage
from backend.utils.auth import require_session_ownership
from backend.utils.files import (
    content_disposition_header, slugify_session_name, validate_session_id,
)

from .core import router


@router.get("/{session_id}/plans/{filename}")
async def download_plan_file(
    session_id: str,
    filename: str,
    branch_id: Optional[str] = None,
    state: AnalysisState = Depends(require_session_ownership),
) -> Response:
    """Download one recorded analysis-plan Markdown file for the selected lineage."""
    validate_session_id(session_id)
    lineage_id = resolve_report_target_lineage(branch_id)
    for plan_file in plan_book.plan_files(state, lineage_id=lineage_id):
        if plan_file.name == filename:
            return Response(
                content=plan_file.text.encode("utf-8"),
                media_type="text/markdown; charset=utf-8",
                headers={
                    "Content-Disposition": content_disposition_header(filename),
                    "X-Content-Type-Options": "nosniff",
                },
            )
    raise HTTPException(status_code=404, detail="Plan file not found")


@router.post("/{session_id}/plans/download")
async def download_all_plans(
    session_id: str,
    branch_id: Optional[str] = None,
    state: AnalysisState = Depends(require_session_ownership),
) -> Response:
    """Download every recorded analysis-plan Markdown file as a zip for the selected lineage."""
    validate_session_id(session_id)
    lineage_id = resolve_report_target_lineage(branch_id)
    plan_files = plan_book.plan_files(state, lineage_id=lineage_id)
    if not plan_files:
        raise HTTPException(status_code=404, detail="No analysis plans recorded")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for plan_file in plan_files:
            archive.writestr(f"plans/{plan_file.name}", plan_file.text.encode("utf-8"))
    filename = f"{slugify_session_name(state.name) if state.name else session_id}_plans.zip"
    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": content_disposition_header(filename),
            "X-Content-Type-Options": "nosniff",
        },
    )
