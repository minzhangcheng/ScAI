"""Setup routes: initial admin initialization."""
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, EmailStr
from typing import Optional

from backend.middleware.auth import invalidate_admin_initialized_cache
from backend.utils.auth import get_db, hash_password
from backend.models.user import UsernameStr, PasswordStr

router = APIRouter(prefix="/api/auth/setup", tags=["setup"])


class SetupStatusResponse(BaseModel):
    initialized: bool


class SetupAdminRequest(BaseModel):
    username: UsernameStr
    password: PasswordStr
    email: Optional[EmailStr] = None


class SetupAdminResponse(BaseModel):
    message: str


@router.get("/status", response_model=SetupStatusResponse)
async def get_status():
    """Check if admin has been initialized."""
    db = await get_db()
    meta = await db.get_meta("admin_initialized")
    return SetupStatusResponse(initialized=(meta == "1"))


@router.post("/admin", response_model=SetupAdminResponse, status_code=status.HTTP_201_CREATED)
async def setup_admin(req: SetupAdminRequest):
    """Create the admin account with a custom username and mark admin as initialized."""
    db = await get_db()
    if await db.is_admin_initialized():
        raise HTTPException(status.HTTP_409_CONFLICT, "Admin already initialized")

    # Hash outside the write transaction. The database rechecks the flag under lock.
    outcome = await db.initialize_admin(
        username=req.username, password_hash=hash_password(req.password), email=req.email,
    )
    invalidate_admin_initialized_cache()
    if outcome == "created":
        return SetupAdminResponse(message="Admin account created successfully")
    detail = {
        "already_initialized": "Admin already initialized",
        "repaired_legacy": "Admin already initialized",
        "username_taken": "Username already taken",
        "email_taken": "Email already registered",
    }[outcome]
    raise HTTPException(status.HTTP_409_CONFLICT, detail)
