"""A forced session transition requires a positive disk-write receipt."""
from collections.abc import Awaitable


async def require_session_write(write: Awaitable[bool]) -> bool:
    if await write is not True:
        raise RuntimeError("Forced session write was not acknowledged")
    return True
