"""Read a question's timer state from the V1 status response."""
from datetime import datetime


def blocking_timer_armed(blocking) -> bool:
    """A past deadline is still armed until the server consumes or revokes it."""
    if not isinstance(blocking, dict) or blocking.get("requires_human"):
        return False
    if "timeout_source" in blocking:
        if blocking["timeout_source"] not in ("round_wait", "soft", "unattended"):
            return False
    elif blocking.get("hard_wait") is not False or blocking.get("requires_confirmation"):
        # Older servers expose only ordinary, unambiguous soft deadlines.
        return False

    deadline = blocking.get("deadline_at")
    if not isinstance(deadline, str):
        return False
    timestamp = deadline.strip()
    if "T" not in timestamp and " " not in timestamp:
        return False
    try:
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True
