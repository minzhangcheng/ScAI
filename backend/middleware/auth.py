"""Authentication middleware for ScAI backend.

Enforces JWT/API-Key authentication and role/status-based access control.

Access rules:
- admin role: only /api/admin/*, /api/auth/profile/*, /api/auth/me, /api/auth/logout,
  /api/config, /api/user/
- pending/deleting status: all protected access blocked except /api/auth/logout
- readonly status: non-GET blocked except
  /api/auth/logout, /api/auth/profile/password, /api/auth/profile/username,
  and explicit POST report bundle downloads

All protected paths require authentication; user is loaded from DB per request.
"""
import time

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.models.user import USER_STATUS_DELETING, USER_STATUS_PENDING
from backend.utils.auth import authenticate_token, get_db

# Paths that do NOT require authentication
PUBLIC_PREFIXES = (
    "/api/auth/login",
    "/api/auth/register",
    "/api/auth/setup",
    "/docs",
    "/openapi",
    "/redoc",
)

# Paths that DO require authentication (prefix-matched)
PROTECTED_PREFIXES = (
    "/api/session/",
    "/api/v1/",
    # Leaf endpoints with no sub-paths — matched without a trailing slash so the
    # exact route path (/api/file, /api/download) is recognized, not just /api/file/*.
    "/api/file",
    "/api/download",
    "/api/auth/",
    "/api/admin/",
    "/api/user/",
)

# Exact public paths
PUBLIC_EXACT = {"/", "/api", "/api/health"}

# Additional protected exact paths
PROTECTED_EXACT = {"/api/sessions"}

# Exact session tails that may delegate authentication to the route layer.
# Two narrow native-download exchanges remain:
#   * one-shot session export redemption: the unguessable token minted by
#     /export/prepare stands in for the header exactly once;
#   * one-shot single-file delivery: the token minted by the authenticated,
#     ownership-checked /file-delivery/ticket route names exactly one file for
#     one short-lived native browser download.
# Both are exact terminal suffixes -- sub-paths and lookalikes are not exempt.
SESSION_AUTH_OPTIONAL_SUFFIXES = (
    "/export/download",
    "/file-delivery/download",
)

# These POST routes only package existing results in temporary storage. They
# retain route-level session ownership checks and do not grant session writes.
READONLY_REPORT_DOWNLOAD_SUFFIXES = frozenset({
    "report/download-all-figures",
    "report/download-all-tables",
    "report/download-reproducibility",
    "report/download-full",
})


def _is_readonly_report_download(path: str, method: str) -> bool:
    if method != "POST" or not path.startswith("/api/session/"):
        return False
    session_id, _, tail = path[len("/api/session/"):].partition("/")
    return (
        session_id not in ("", ".", "..")
        and tail in READONLY_REPORT_DOWNLOAD_SUFFIXES
    )


# Cache for admin_initialized check (avoids DB query on every config request)
_admin_initialized_cache: dict = {"value": None, "expires": 0}
_ADMIN_INITIALIZED_CACHE_TTL = 60  # seconds


def _set_admin_cache(value: bool) -> None:
    """Set the admin-initialized cache to a known state with a long expiry."""
    _admin_initialized_cache["value"] = value
    _admin_initialized_cache["expires"] = time.time() + 3600


def invalidate_admin_initialized_cache() -> None:
    """Reset the admin-initialized cache to force a fresh DB query."""
    _admin_initialized_cache["value"] = None
    _admin_initialized_cache["expires"] = 0


def _is_auth_optional(path: str) -> bool:
    """Check if a path is auth-optional (auth delegated to route layer).

    Suffix matching is anchored to the path segment immediately after
    /api/session/{session_id} — so /export only matches at that position,
    not as a substring elsewhere in the URL.
    """
    path = path.partition("?")[0].partition("#")[0]
    prefix = "/api/session/"
    if not path.startswith(prefix):
        return False
    session_id, slash, tail = path[len(prefix):].partition("/")
    return bool(
        slash and session_id not in {"", ".", ".."}
        and "/" + tail in SESSION_AUTH_OPTIONAL_SUFFIXES
    )


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path

        if path in PUBLIC_EXACT:
            return await call_next(request)

        for prefix in PUBLIC_PREFIXES:
            if path.startswith(prefix):
                return await call_next(request)

        # Config endpoints: allow unauthenticated access only before admin is initialized
        if path.startswith("/api/config"):
            if await self._admin_initialized():
                # After admin setup, config requires authentication
                needs_auth = True
            else:
                # Before admin setup, config is public (first-time configuration)
                request.state.user_id = None
                return await call_next(request)
        else:
            needs_auth = path in PROTECTED_EXACT
            if not needs_auth:
                for prefix in PROTECTED_PREFIXES:
                    if path.startswith(prefix):
                        needs_auth = True
                        break

        if not needs_auth:
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        user_id = None

        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            user_id = await authenticate_token(token)

        if not user_id:
            # Check if path is auth-optional - delegate auth to route layer via require_session_ownership
            if not auth_header and _is_auth_optional(path):
                # No auth token provided, but path is auth-optional - let route handle auth
                request.state.user_id = None
                return await call_next(request)
            return JSONResponse(
                status_code=401,
                content={"detail": "Not authenticated"},
                headers={"WWW-Authenticate": "Bearer"},
            )

        # Load full user record from DB per request
        db = await get_db()
        user = await db.get_user_by_id(user_id)

        if user is None:
            return JSONResponse(
                status_code=401,
                content={"detail": "User not found"},
                headers={"WWW-Authenticate": "Bearer"},
            )

        # Pending accounts have no active access, and deleting is the durable
        # immediate-revocation boundary while physical cleanup remains retryable.
        # Logout stays reachable so clients can discard an already-issued JWT.
        if user.status in (USER_STATUS_PENDING, USER_STATUS_DELETING):
            if path == "/api/auth/logout":
                request.state.user_id = user_id
                return await call_next(request)
            detail = (
                "Account deletion is in progress."
                if user.status == USER_STATUS_DELETING
                else "Account is pending approval"
            )
            return JSONResponse(
                status_code=403,
                content={"detail": detail},
            )

        # Admin role: full access (management paths + analysis paths).
        # Session ownership is still enforced at the route layer via
        # require_session_ownership, so admins only see their own sessions.

        # Readonly status: allow credentials/logout and explicit result downloads.
        if user.status == "readonly":
            if request.method != "GET":
                if (
                    path not in ("/api/auth/logout", "/api/auth/profile/password", "/api/auth/profile/username")
                    and not _is_readonly_report_download(path, request.method)
                ):
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Readonly account cannot perform write operations"},
                    )

        # Attach user_id to request state for downstream use
        request.state.user_id = user_id

        return await call_next(request)

    @staticmethod
    async def _admin_initialized() -> bool:
        """Check if admin has been initialized, with short-lived cache."""
        global _admin_initialized_cache
        now = time.time()
        if _admin_initialized_cache["value"] is not None and now < _admin_initialized_cache["expires"]:
            return _admin_initialized_cache["value"]
        db = await get_db()
        result = await db.is_admin_initialized()
        _admin_initialized_cache["value"] = result
        _admin_initialized_cache["expires"] = now + _ADMIN_INITIALIZED_CACHE_TTL
        return result
