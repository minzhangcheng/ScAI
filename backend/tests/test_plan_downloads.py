"""Plan Markdown downloads: single-file and zip routes, scoped to a lineage."""
import io
import zipfile

import pytest
from fastapi import HTTPException

from backend.models.schemas import AnalysisState
from backend.routes.reports_parts.plan_downloads import download_all_plans, download_plan_file
from backend.services import plan_book
from backend.utils.files import slugify_session_name


def _state():
    state = AnalysisState(user_id="owner", name="My Study")
    main_plan = plan_book.create_plan_doc(
        state, round_number=1, stage="stage1", markdown="# Main\n\n## Steps\n1. QC")
    plan_book.approve(main_plan, by=["pi"])
    branch_plan = plan_book.create_plan_doc(
        state, round_number=2, stage="stage2", markdown="# Branch\n\n## Steps\n1. DE")
    plan_book.approve(branch_plan, by=["pi"])
    branch_plan.lineage_id = "branch-b"
    return state


@pytest.mark.asyncio
async def test_plan_download_routes_follow_branch():
    state = _state()
    single = await download_plan_file(state.id, "r01-stage1.md", state=state)
    assert single.media_type == "text/markdown; charset=utf-8"
    assert single.headers["content-disposition"] == 'attachment; filename="r01-stage1.md"'
    assert single.headers["x-content-type-options"] == "nosniff"
    assert "# Main" in single.body.decode("utf-8")

    archive = await download_all_plans(state.id, branch_id="branch-b", state=state)
    assert archive.media_type == "application/zip"
    assert archive.headers["content-disposition"] == (
        f'attachment; filename="{slugify_session_name("My Study")}_plans.zip"')
    with zipfile.ZipFile(io.BytesIO(archive.body)) as zf:
        assert zf.namelist() == ["plans/r02-stage2.md", "plans/analysis-record.md"]


@pytest.mark.asyncio
async def test_plan_routes_validate_session_id():
    state = _state()
    for call in (download_plan_file("../x", "r01-stage1.md", state=state),
                 download_all_plans("../x", state=state)):
        with pytest.raises(HTTPException) as error:
            await call
        assert error.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,filename",
    [
        ("traversal", "../session.json"),
        ("index", "index.md"),
        ("other_lineage", "r02-stage2.md"),
        ("no_suffix", "r01-stage1"),
        ("no_plans", "r01-stage1.md"),
    ],
)
async def test_plan_download_rejects_unknown_names(case, filename):
    state = _state()
    if case == "no_plans":
        state.plan_docs = []
    with pytest.raises(HTTPException) as error:
        await download_plan_file(state.id, filename, state=state)
    assert error.value.status_code == 404
    if case == "no_plans":
        with pytest.raises(HTTPException) as archive_error:
            await download_all_plans(state.id, state=state)
        assert archive_error.value.status_code == 404
