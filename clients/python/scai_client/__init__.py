"""ScAI Python SDK — submit batch analyses via the v1 API.

Usage:
    from scai_client import Client

    client = Client(base_url="http://localhost:3000", api_key="scai_xxx")

    # Submit and wait:
    job = client.submit("config.json")
    job.wait(timeout=3600)
    job.download_export("results.tar.gz")

    # By default wait() polls a question with an armed server timer until the
    # server adjudicates it; a manual question raises JobNeedsDecision. While
    # the server is retrying cleanup of the prior workflow it raises
    # JobCleanupPending; wait again later, it never resumes or resubmits.
    # Interactive loops can opt in to receiving any blocking status, including
    # a timed question, then let a person inspect the published options and
    # explicitly confirm a hard wait before calling answer_question(); never
    # choose or confirm for them.
    status = job.wait(timeout=3600, return_on_block=True)
    if status["run_state"] == "needs_decision":
        question = status["blocking"]
        print(question["question_text"])
        for index, option in enumerate(question["options"]):
            print(index, option["label"])

    # List existing sessions and their status:
    for s in client.list_sessions():
        print(s["id"], s["status"], s.get("current_round"))

    # Import a previously exported archive:
    session_id = client.import_session("session-export.tar.gz")

    # Export an existing session by id:
    path = client.export_session("<session_id>")
    job = client.get_job(session_id)
"""
from .client import Client, login
from .job import Job
from .errors import (
    AuthError,
    FileIntegrityError,
    ImportFailed,
    JobBlocked,
    JobCleanupPending,
    JobFailed,
    JobNeedsDecision,
    JobPaused,
    ScaiError,
    UploadError,
)

__all__ = [
    "Client",
    "Job",
    "login",
    "AuthError",
    "FileIntegrityError",
    "ImportFailed",
    "JobBlocked",
    "JobCleanupPending",
    "JobFailed",
    "JobNeedsDecision",
    "JobPaused",
    "ScaiError",
    "UploadError",
]
# The client follows the application release version rather than maintaining
# an independent release line.
__version__ = "0.68.13"
