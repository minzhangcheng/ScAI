"""Custom exception types for the ScAI SDK."""
from typing import Optional


class ScaiError(Exception):
    """Base error for all ScAI SDK exceptions."""


class AuthError(ScaiError):
    """Raised when authentication fails (invalid JWT or API key)."""


class FileIntegrityError(ScaiError):
    """Raised when a file's SHA256 checksum doesn't match the expected value."""

    def __init__(self, filename: str, expected: str = "", actual: str = ""):
        self.filename = filename
        self.expected = expected
        self.actual = actual
        msg = f"File integrity check failed for {filename}"
        if expected:
            msg += f": expected {expected[:16]}..., got {actual[:16]}..."
        super().__init__(msg)


class UploadError(ScaiError):
    """Raised when a file upload fails."""
    pass


class JobFailed(ScaiError):
    """Raised when a job ends in 'failed' status, or in either stopped form.

    ``status`` and ``blocking`` are keyword-only and optional so existing
    ``JobFailed(job_id, error)`` callers keep working.
    """

    def __init__(self, job_id: str, error: str = "unknown", *,
                 status: Optional[dict] = None, blocking: Optional[dict] = None):
        self.job_id = job_id
        self.error = error
        self.status = status
        self.blocking = blocking if blocking is not None else (status or {}).get("blocking")
        super().__init__(f"Job {job_id} failed: {error}")


def _blocked_reason(status: dict, blocking: Optional[dict]) -> str:
    for key in ("error", "paused_reason", "termination_reason"):
        value = status.get(key)
        if value:
            return str(value)
    if isinstance(blocking, dict):
        if blocking.get("timer_unavailable") == "no_consumer":
            return ("No workflow is running to apply the timer. Open the session in the ScAI "
                    "web interface and use Resume Analysis if offered, then wait again.")
        if blocking.get("timer_unavailable") == "cleanup_pending":
            return ("The server is still retrying to close the prior workflow before this timer "
                    "can run. Wait again; contact the administrator if this persists.")
        for reason in blocking.get("reasons") or []:
            if isinstance(reason, dict):
                detail = reason.get("detail") or reason.get("code")
                if detail:
                    return str(detail)
        text = blocking.get("question_text")
        if text:
            return str(text)
    state = str(status.get("run_state") or status.get("status") or "unknown")
    if state == "cleanup_pending":
        return ("The server is still retrying to close the prior workflow. Wait again; "
                "contact the administrator if this persists.")
    return state


class JobBlocked(ScaiError):
    """Base for ``Job.wait()`` ending at a blocking state.

    Carries the job id, the full status response, the published blocking
    question (when the server provides one), and a human-readable reason.
    """

    _state_label = "is blocked"

    def __init__(self, job_id: str, status: dict, *,
                 blocking: Optional[dict] = None, reason: Optional[str] = None):
        self.job_id = job_id
        self.status = status
        self.blocking = blocking if blocking is not None else status.get("blocking")
        self.run_state = status.get("run_state") or status.get("status")
        self.reason = reason or _blocked_reason(status, self.blocking)
        super().__init__(f"Job {job_id} {self._state_label}: {self.reason}")


class JobNeedsDecision(JobBlocked):
    """Raised for a published question requiring a decision or workflow recovery."""

    _state_label = "needs a decision"


class JobPaused(JobBlocked):
    """Raised by default when a job is paused."""

    _state_label = "is paused"


class JobCleanupPending(JobBlocked):
    """Raised by default while the server is still closing the prior workflow.

    The server retries that cleanup itself; the SDK neither resumes nor
    resubmits. ``blocking`` may be ``None`` for an already accepted receipt.
    """

    _state_label = "is waiting for cleanup"


class ImportFailed(ScaiError):
    """Raised when a session import job ends in 'failed' state."""

    def __init__(self, import_id: str, error: str = "unknown"):
        self.import_id = import_id
        self.error = error
        super().__init__(f"Import {import_id} failed: {error}")