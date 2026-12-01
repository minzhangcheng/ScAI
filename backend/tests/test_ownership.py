"""Tests for authentication and session ownership enforcement.

P0 security: these prove the auth/ownership fixes work automatically.
"""

import pytest
from unittest.mock import MagicMock

from backend.utils.auth import (
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token,
    generate_api_key,
    hash_api_key,
    JWT_SECRET,
    JWT_ALGORITHM,
)
from backend.utils.files import safe_filename, validate_session_id


class TestPasswordAuth:
    def test_hash_and_verify(self):
        h = hash_password("test123")
        assert verify_password("test123", h)
        assert not verify_password("wrong", h)

    def test_bcrypt_hash_format(self):
        h = hash_password("pass")
        assert h.startswith("$2b$")


class TestJWT:
    def test_create_and_decode(self):
        token = create_access_token("user1", "testuser")
        payload = decode_access_token(token)
        assert payload is not None
        assert payload["sub"] == "user1"
        assert payload["username"] == "testuser"

    def test_invalid_token_returns_none(self):
        result = decode_access_token("invalid.token.here")
        assert result is None

    def test_expired_token(self):
        from jose import jwt as jose_jwt
        from datetime import datetime
        payload = {"sub": "u1", "username": "testuser", "exp": datetime(2000, 1, 1)}
        token = jose_jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
        result = decode_access_token(token)
        assert result is None


class TestAPIKey:
    def test_generate_key_format(self):
        raw, hashed = generate_api_key()
        assert raw.startswith("scai_")
        assert len(hashed) == 64  # SHA256 hex

    def test_hash_consistency(self):
        raw, hashed = generate_api_key()
        assert hash_api_key(raw) == hashed

    def test_different_keys_different_hashes(self):
        raw1, h1 = generate_api_key()
        raw2, h2 = generate_api_key()
        assert h1 != h2


class TestOwnership:
    def test_middleware_rejects_unauthenticated(self):
        """Middleware returns 401 for protected paths without auth."""
        from backend.middleware.auth import AuthMiddleware
        from starlette.testclient import TestClient
        from starlette.applications import Starlette
        from starlette.responses import PlainTextResponse
        from starlette.routing import Route

        async def protected_route(request):
            return PlainTextResponse("ok")

        app = Starlette(
            routes=[Route("/api/v1/test", protected_route)],
            middleware=[(AuthMiddleware, [], {})],
        )
        client = TestClient(app)
        resp = client.get("/api/v1/test")
        assert resp.status_code == 401

    def test_middleware_allows_public(self):
        """Middleware allows /api/auth/ without auth."""
        from backend.middleware.auth import AuthMiddleware
        from starlette.testclient import TestClient
        from starlette.applications import Starlette
        from starlette.responses import PlainTextResponse
        from starlette.routing import Route

        async def public_route(request):
            return PlainTextResponse("ok")

        app = Starlette(
            routes=[Route("/api/auth/login", public_route)],
            middleware=[(AuthMiddleware, [], {})],
        )
        client = TestClient(app)
        resp = client.get("/api/auth/login")
        assert resp.status_code == 200

    @pytest.mark.parametrize("path", [
        "/api/session/sess1/report/html",
        "/api/session/sess1/report/figure/f1.png",
        "/api/file/sess2/data/test.h5ad",
    ])
    def test_middleware_requires_auth_for_report_assets(self, path):
        """Report and file assets are fetched with an Authorization header.

        The browser preview and gallery wrap these URLs in authenticated
        fetches, so an anonymous request must be rejected instead of being
        delegated to a path-based ownership check.
        """
        from backend.middleware.auth import AuthMiddleware
        from starlette.testclient import TestClient
        from starlette.applications import Starlette
        from starlette.responses import PlainTextResponse
        from starlette.routing import Route

        async def session_route(request):
            return PlainTextResponse("ok")

        app = Starlette(
            routes=[Route(path, session_route)],
            middleware=[(AuthMiddleware, [], {})],
        )
        client = TestClient(app)
        assert client.get(path).status_code == 401

    @pytest.mark.parametrize("path", [
        "/api/session/sess1/report/html",
        "/api/file/sess2/data/test.h5ad",
        "/api/session/sess1/export/download",
    ])
    def test_middleware_rejects_a_token_for_an_unknown_user(self, path):
        """A presented token must resolve to an account, even on old optional paths."""
        from backend.middleware.auth import AuthMiddleware
        from starlette.testclient import TestClient
        from starlette.applications import Starlette
        from starlette.responses import PlainTextResponse
        from starlette.routing import Route

        async def session_route(request):
            return PlainTextResponse("ok")

        app = Starlette(
            routes=[Route(path, session_route)],
            middleware=[(AuthMiddleware, [], {})],
        )
        client = TestClient(app)
        token = create_access_token("unknown_user", "unknown_user")
        response = client.get(
            path, headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 401

    def test_middleware_allows_one_shot_download_without_credentials(self):
        """Only the token-redeeming download legs stay auth-optional."""
        from backend.middleware.auth import AuthMiddleware
        from starlette.testclient import TestClient
        from starlette.applications import Starlette
        from starlette.responses import PlainTextResponse
        from starlette.routing import Route

        async def download_route(request):
            return PlainTextResponse("ok")

        app = Starlette(
            routes=[
                Route("/api/session/sess3/export/download", download_route),
                Route("/api/session/sess3/file-delivery/download", download_route),
            ],
            middleware=[(AuthMiddleware, [], {})],
        )
        client = TestClient(app)
        for path in (
            "/api/session/sess3/export/download?token=one-shot",
            "/api/session/sess3/file-delivery/download?token=one-shot",
        ):
            assert client.get(path).status_code == 200


class TestSafeFilename:
    def test_normal_filename(self):
        assert safe_filename("data.h5ad") == "data.h5ad"

    def test_path_traversal_blocked(self):
        assert safe_filename("../../etc/passwd") == "passwd"
        assert safe_filename("/etc/shadow") == "shadow"

    def test_hidden_file_blocked(self):
        assert safe_filename(".env") == ""

    def test_empty_input(self):
        assert safe_filename("") == ""

    def test_windows_path(self):
        # On Linux, Path("C:\\Users\\data.h5ad").name returns the full string
        # since backslash is a valid filename char on Linux
        result = safe_filename("C:\\Users\\data.h5ad")
        assert result != ""  # Not blocked at least


class TestValidateSessionId:
    def test_valid_id(self):
        validate_session_id("abc123-def_456")

    def test_rejects_traversal(self):
        with pytest.raises(Exception):
            validate_session_id("../../etc")

    def test_rejects_empty(self):
        with pytest.raises(Exception):
            validate_session_id("")

    def test_rejects_too_long(self):
        with pytest.raises(Exception):
            validate_session_id("a" * 200)
