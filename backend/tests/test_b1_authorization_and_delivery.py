"""Strict route authorization and safe file/HTML delivery (B1)."""
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import unquote

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from backend.agents.supervisor.report_presentation import render_chart_text
from backend.middleware import auth as auth_middleware
from backend.middleware.auth import AuthMiddleware
from backend.routes import files as files_routes
from backend.utils import agent_llm
from backend.utils.auth import create_access_token, require_session_ownership


@pytest.fixture
def active_client(monkeypatch):
    user = SimpleNamespace(id="owner", status="active", role="user")
    monkeypatch.setattr(auth_middleware, "get_db", AsyncMock(return_value=SimpleNamespace(
        get_user_by_id=AsyncMock(return_value=user),
        is_admin_initialized=AsyncMock(return_value=True),
    )))
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    return TestClient(app)


def _auth_headers(user_id: str = "owner") -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(user_id, user_id)}"}


@pytest.mark.parametrize("path", [
    "/api/file",
    "/api/download",
    "/api/session/s/report/html",
    "/api/session/s/report/preview",
    "/api/session/s/report/figure/plot.png",
    "/api/session/s/report/figures/plot.png",
    "/api/session/s/report/table/results.csv",
    "/api/session/s/report/tables/results.csv",
    "/api/session/s/detailed-report/html",
    "/api/session/s/exploration-report/html",
    "/api/session/s/annotation-report/html",
    "/api/session/s/integration-report/html",
    "/api/session/s/stage-review-report/r1/html",
    "/api/session/s/round-report/segment/html",
    "/api/session/s/figure/fid/png",
    "/api/session/s/integrated-report/generation/figure/1",
])
def test_anonymous_file_and_report_family_requests_are_401(active_client, path):
    response = active_client.get(path)
    assert response.status_code == 401
    assert response.headers.get("www-authenticate") == "Bearer"


def test_exact_export_token_route_still_reaches_the_route_layer(active_client):
    app = active_client.app

    @app.get("/api/session/{session_id}/export/download")
    async def export_download(session_id: str):
        return {"session_id": session_id}

    response = active_client.get("/api/session/s/export/download?token=one-shot")
    assert response.status_code == 200
    assert response.json() == {"session_id": "s"}


def test_export_download_subpaths_are_not_exempt(active_client):
    response = active_client.get("/api/session/s/export/download/extra")
    assert response.status_code == 401


def test_session_ownership_requires_auth_and_hides_other_owners(monkeypatch):
    from backend.services import session_store

    state = SimpleNamespace(user_id="owner")
    monkeypatch.setattr(session_store, "ensure_session_loaded", AsyncMock(return_value=state))

    async def load_user(user_id: str):
        return SimpleNamespace(id=user_id, status="active", role="user")

    monkeypatch.setattr(auth_middleware, "get_db", AsyncMock(return_value=SimpleNamespace(
        get_user_by_id=AsyncMock(side_effect=load_user),
        is_admin_initialized=AsyncMock(return_value=True),
    )))
    app = FastAPI()
    app.add_middleware(AuthMiddleware)

    @app.get("/api/session/{session_id}/probe")
    async def probe(session_id: str, request: Request):
        await require_session_ownership(
            session_id=session_id,
            user_id=getattr(request.state, "user_id", ""),
        )
        return {"ok": True}

    client = TestClient(app)
    assert client.get("/api/session/s/probe").status_code == 401
    assert client.get("/api/session/s/probe", headers=_auth_headers("other")).status_code == 404
    assert client.get("/api/session/s/probe", headers=_auth_headers("owner")).status_code == 200


@pytest.mark.parametrize("status_value", ["pending", "deleting"])
def test_pending_and_deleting_accounts_get_403(monkeypatch, status_value):
    user = SimpleNamespace(id="owner", status=status_value, role="user")
    monkeypatch.setattr(auth_middleware, "get_db", AsyncMock(return_value=SimpleNamespace(
        get_user_by_id=AsyncMock(return_value=user),
        is_admin_initialized=AsyncMock(return_value=True),
    )))
    app = FastAPI()
    app.add_middleware(AuthMiddleware)

    @app.get("/api/session/{session_id}/report/html")
    async def report_html(session_id: str):
        return {"unreachable": True}

    response = TestClient(app).get(
        "/api/session/s/report/html", headers=_auth_headers(),
    )
    assert response.status_code == 403


@pytest.fixture
def file_client(tmp_path, monkeypatch):
    from backend.services import session_store

    user = SimpleNamespace(id="owner", status="active", role="user")
    state = SimpleNamespace(user_id="owner", restore_branch_id=None)
    session_root = tmp_path / "sessions" / "s1"
    (session_root / "uploads").mkdir(parents=True)
    monkeypatch.setattr(auth_middleware, "get_db", AsyncMock(return_value=SimpleNamespace(
        get_user_by_id=AsyncMock(return_value=user),
        is_admin_initialized=AsyncMock(return_value=True),
    )))
    monkeypatch.setattr(files_routes, "get_db", auth_middleware.get_db)
    # Exercise the real path-ownership helper; only the session loader behind
    # its ownership dependency is replaced with this synthetic owned session.
    monkeypatch.setattr(agent_llm, "get_session_dir", lambda session_id: (
        session_root if session_id == "s1" else tmp_path / "sessions" / session_id
    ))
    monkeypatch.setattr(files_routes, "get_session_dir", lambda session_id: (
        session_root if session_id == "s1" else tmp_path / "sessions" / session_id
    ))
    monkeypatch.setattr(
        session_store, "ensure_session_loaded", AsyncMock(return_value=state),
    )
    monkeypatch.setattr(files_routes, "_ALLOWED_DIRS", [tmp_path.resolve()])
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(files_routes.router)
    return TestClient(app), session_root


def test_html_file_is_an_attachment_with_nosniff(file_client):
    client, root = file_client
    target = root / "report.html"
    target.write_text("<script></script>", encoding="utf-8")

    response = client.get("/api/file", params={"path": str(target)}, headers=_auth_headers())
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["content-disposition"].startswith("attachment;")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "sandbox" in response.headers["content-security-policy"]


def test_raster_image_may_be_inline_with_explicit_mime(file_client):
    client, root = file_client
    target = root / "plot.png"
    target.write_bytes(b"\x89PNG\r\n\x1a\n")

    response = client.get("/api/file", params={"path": str(target)}, headers=_auth_headers())
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["content-disposition"].startswith("inline;")
    assert response.headers["x-content-type-options"] == "nosniff"


def test_svg_is_never_served_inline(file_client):
    client, root = file_client
    target = root / "plot.svg"
    target.write_text("<svg onload=''/>", encoding="utf-8")

    response = client.get("/api/file", params={"path": str(target)}, headers=_auth_headers())
    assert response.status_code == 200
    assert response.headers["content-disposition"].startswith("attachment;")
    assert response.headers["x-content-type-options"] == "nosniff"


def test_file_paths_are_scoped_to_the_requesting_owner(file_client):
    client, root = file_client
    target = root / "plot.png"
    target.write_bytes(b"\x89PNG\r\n\x1a\n")

    response = client.get(
        "/api/file", params={"path": str(target)}, headers=_auth_headers("other"),
    )
    assert response.status_code == 404


def test_native_file_delivery_ticket_is_one_shot_attachment(file_client):
    client, root = file_client
    target = root / "uploads" / "matrix.h5ad"
    target.write_bytes(b"h5ad-bytes")

    minted = client.get(
        "/api/session/s1/file-delivery/ticket",
        params={"path": str(target)},
        headers=_auth_headers(),
    )
    assert minted.status_code == 200, minted.text
    payload = minted.json()
    assert payload["filename"] == "matrix.h5ad"
    assert payload["download_url"].startswith(
        "/api/session/s1/file-delivery/download?token="
    )

    # A native <a download> navigation carries no Authorization header; the
    # short-lived one-shot ticket is the only authorization on this request.
    delivered = client.get(payload["download_url"])
    assert delivered.status_code == 200, delivered.text
    assert delivered.content == b"h5ad-bytes"
    assert delivered.headers["content-disposition"].startswith("attachment;")
    assert delivered.headers["content-type"] == "application/octet-stream"
    assert delivered.headers["x-content-type-options"] == "nosniff"
    assert delivered.headers["cache-control"] == "no-store"

    consumed = client.get(payload["download_url"])
    assert consumed.status_code == 404
    # One-shot delivery never removes the source file.
    assert target.read_bytes() == b"h5ad-bytes"


@pytest.mark.parametrize("change", ["user-disabled", "file-replaced", "session-transferred"])
def test_native_file_delivery_checks_current_resource_and_owner(file_client, monkeypatch, change):
    from backend.services import session_store

    client, root = file_client
    path = root / "uploads" / "样本.csv"
    path.write_text("a,b")
    url = client.get(
        "/api/session/s1/file-delivery/ticket", params={"path": str(path)}, headers=_auth_headers(),
    ).json()["download_url"]
    if change == "user-disabled":
        monkeypatch.setattr(files_routes, "get_db", AsyncMock(return_value=SimpleNamespace(
            get_user_by_id=AsyncMock(return_value=SimpleNamespace(status="deleting")),
        )))
    elif change == "session-transferred":
        monkeypatch.setattr(session_store, "ensure_session_loaded", AsyncMock(
            return_value=SimpleNamespace(user_id="successor"),
        ))
    else:
        replacement = path.with_suffix(".new")
        replacement.write_text("c,d")
        replacement.replace(path)
    assert client.get(url).status_code == 404


def test_native_file_delivery_ticket_requires_auth_and_exact_scope(file_client):
    client, root = file_client
    target = root / "uploads" / "matrix.h5ad"
    target.write_bytes(b"h5ad-bytes")
    ticket_url = "/api/session/s1/file-delivery/ticket"

    assert client.get(ticket_url, params={"path": str(target)}).status_code == 401
    assert client.get(
        ticket_url,
        params={"path": str(target)},
        headers=_auth_headers("other"),
    ).status_code == 404

    outside = root.parent.parent / "outside.txt"
    outside.write_bytes(b"outside")
    assert client.get(
        ticket_url,
        params={"path": str(outside)},
        headers=_auth_headers(),
    ).status_code == 403

    minted = client.get(
        ticket_url, params={"path": str(target)}, headers=_auth_headers(),
    )
    token = minted.json()["download_url"].split("token=", 1)[1]
    assert client.get(
        f"/api/session/s2/file-delivery/download?token={token}",
    ).status_code == 404


def test_chart_text_escapes_plain_text_and_preserves_controlled_markup():
    assert render_chart_text("<b>plain</b>", trusted_html=False) == (
        "&lt;b&gt;plain&lt;/b&gt;"
    )
    assert render_chart_text("<em>controlled</em>", trusted_html=True) == (
        "<em>controlled</em>"
    )


def test_report_html_is_downloaded_not_rendered_inline(tmp_path, monkeypatch):
    from backend.routes.reports_parts import assets

    user = SimpleNamespace(id="owner", status="active", role="user")
    monkeypatch.setattr(auth_middleware, "get_db", AsyncMock(return_value=SimpleNamespace(
        get_user_by_id=AsyncMock(return_value=user),
        is_admin_initialized=AsyncMock(return_value=True),
    )))
    monkeypatch.setattr(assets, "require_session_ownership", AsyncMock(return_value=None))
    monkeypatch.setattr(assets, "resolve_report_target_lineage", lambda _branch: "main")
    monkeypatch.setattr(assets, "resolve_published_report_dir", lambda *_args: tmp_path)
    (tmp_path / "report.html").write_text("<html><script></script></html>", encoding="utf-8")

    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(assets.router)
    client = TestClient(app)

    assert client.get("/api/session/s/report/html").status_code == 401
    response = client.get("/api/session/s/report/html", headers=_auth_headers())
    assert response.status_code == 200
    assert response.headers["content-disposition"].startswith("attachment;")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "sandbox" in response.headers["content-security-policy"]


def test_report_resources_only_returns_verified_inventory_without_report_files(
    tmp_path, monkeypatch,
):
    from backend.routes.reports_parts import assets

    user = SimpleNamespace(id="owner", status="active", role="user")
    monkeypatch.setattr(auth_middleware, "get_db", AsyncMock(return_value=SimpleNamespace(
        get_user_by_id=AsyncMock(return_value=user),
        is_admin_initialized=AsyncMock(return_value=True),
    )))
    monkeypatch.setattr(
        assets,
        "require_session_ownership",
        AsyncMock(return_value=SimpleNamespace(restore_branch_id="restore-a")),
    )
    monkeypatch.setattr(
        assets, "resolve_report_target_lineage", lambda branch: branch or "main",
    )
    monkeypatch.setattr(
        assets, "resolve_published_report_dir",
        lambda _session_id, branch: tmp_path / (branch or "main"),
    )
    selected = tmp_path / "restore-a"
    (selected / "figures").mkdir(parents=True)
    (selected / "figures" / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (selected / "figures" / "scan.jpg").write_bytes(b"\xff\xd8\xff")
    (selected / "figures" / "plot.pdf").write_bytes(b"%PDF-1.4")
    (selected / "figures" / "only.pdf").write_bytes(b"%PDF-1.4")
    (selected / "figures" / "notes.svg").write_text("<svg/>", encoding="utf-8")
    (selected / "tables").mkdir()
    (selected / "tables" / "results.csv").write_text("a,b\n", encoding="utf-8")
    (tmp_path / "main" / "figures").mkdir(parents=True)
    (tmp_path / "main" / "figures" / "main-only.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(assets.router)
    # The figure route's dependency was captured when its router was built.
    app.dependency_overrides[require_session_ownership] = lambda: SimpleNamespace()
    response = TestClient(app).get(
        "/api/session/s/report/preview",
        params={"resources_only": "1", "branch_id": "restore-a"},
        headers=_auth_headers(),
    )

    assert response.status_code == 200
    assert response.json() == {
        "session_id": "s",
        "branch_id": "restore-a",
        "figures": ["only.pdf", "plot.pdf", "plot.png", "scan.jpg"],
        "tables": ["results.csv"],
    }
    # Deliberately no report.html/report.json exist in this tree.

    # A PDF-only inventory entry resolves through the same figure handler
    # (the plural route is the one the preview builds for a relative path).
    pdf = TestClient(app).get(
        "/api/session/s/report/figures/only.pdf",
        params={"branch_id": "restore-a"},
        headers=_auth_headers(),
    )
    assert pdf.status_code == 200
    assert pdf.headers["content-type"].startswith("application/pdf")

    # An omitted branch follows the same active lineage as a legacy HTML view.
    active = TestClient(app).get(
        "/api/session/s/report/preview",
        params={"resources_only": "1"},
        headers=_auth_headers(),
    )
    assert active.json()["branch_id"] == "restore-a"
    assert "main-only.png" not in active.json()["figures"]

    # An explicit main request reads main, not the session's active restore
    # branch, and an explicit unknown branch never falls back to either.
    main = TestClient(app).get(
        "/api/session/s/report/preview",
        params={"resources_only": "1", "branch_id": "main"},
        headers=_auth_headers(),
    )
    assert main.json() == {
        "session_id": "s",
        "branch_id": "main",
        "figures": ["main-only.png"],
        "tables": [],
    }
    other = TestClient(app).get(
        "/api/session/s/report/preview",
        params={"resources_only": "1", "branch_id": "restore-b"},
        headers=_auth_headers(),
    )
    assert other.json() == {
        "session_id": "s",
        "branch_id": "restore-b",
        "figures": [],
        "tables": [],
    }


def test_legacy_report_html_names_the_lineage_it_actually_served(
    tmp_path, monkeypatch,
):
    from backend.routes.reports_parts import html_views

    user = SimpleNamespace(id="owner", status="active", role="user")
    monkeypatch.setattr(auth_middleware, "get_db", AsyncMock(return_value=SimpleNamespace(
        get_user_by_id=AsyncMock(return_value=user),
        is_admin_initialized=AsyncMock(return_value=True),
    )))
    lineage = "restore-β 100%"
    report_path = tmp_path / "exploration_report.html"
    report_path.write_text("<html><body>Exploration</body></html>", encoding="utf-8")
    monkeypatch.setattr(
        html_views,
        "require_session_ownership",
        AsyncMock(return_value=SimpleNamespace(
            restore_branch_id=lineage,
            exploration_report_html_path=str(report_path),
        )),
    )
    monkeypatch.setattr(html_views, "get_session_dir", lambda _session_id: tmp_path)

    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(html_views.router)
    response = TestClient(app).get(
        "/api/session/s/exploration-report/html", headers=_auth_headers(),
    )

    assert response.status_code == 200
    # Exactly one lineage header, percent-encoded UTF-8 including a literal %.
    assert response.headers.get_list("x-report-branch-id") == ["restore-%CE%B2%20100%25"]
    assert "x-report-branch" not in response.headers
    assert unquote(response.headers["x-report-branch-id"]) == lineage
