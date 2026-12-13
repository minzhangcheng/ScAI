from __future__ import annotations

from types import SimpleNamespace

import pytest
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from backend.middleware import auth as auth_middleware


def _install_user(monkeypatch, *, status: str):
    async def authenticate(_token):
        return f"{status}-user"

    async def get_user_by_id(_user_id):
        return SimpleNamespace(id=f"{status}-user", status=status, role="user")

    async def get_db():
        return SimpleNamespace(get_user_by_id=get_user_by_id)

    monkeypatch.setattr(auth_middleware, "authenticate_token", authenticate)
    monkeypatch.setattr(auth_middleware, "get_db", get_db)


def _request(path: str, *, method: str = "GET") -> Request:
    return Request({
        "type": "http",
        "method": method,
        "path": path,
        "headers": [(b"authorization", b"Bearer existing-jwt")],
        "query_string": b"",
        "scheme": "http",
        "server": ("test", 80),
        "client": ("test", 1),
        "state": {},
    })


async def _call_next(_request):
    return PlainTextResponse("ok")


@pytest.mark.asyncio
@pytest.mark.parametrize("status,path,method,code,body", [
    ("pending", "/api/v1/test", "GET", 403, b"Account is pending approval"),
    ("pending", "/api/auth/logout", "POST", 200, None),
    ("deleting", "/api/session/existing-session", "GET", 403, b"Account deletion is in progress."),
    ("deleting", "/api/auth/logout", "POST", 200, None),
])
async def test_restricted_status_revokes_jwt_but_allows_logout(monkeypatch, status, path, method, code, body):
    _install_user(monkeypatch, status=status)
    middleware = auth_middleware.AuthMiddleware(_call_next)
    response = await middleware.dispatch(_request(path, method=method), _call_next)
    assert response.status_code == code
    if body is not None:
        assert body in response.body
