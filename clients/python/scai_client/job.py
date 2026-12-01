"""Job object for polling analysis status and downloading results."""
import hashlib
import json
import time
from pathlib import Path
from typing import Optional

import httpx

from . import endpoints
from .errors import (
    AuthError,
    JobCleanupPending,
    JobFailed,
    JobNeedsDecision,
    JobPaused,
    ScaiError,
)
from .wait_policy import blocking_timer_armed


class Job:
    """Represents an analysis job on the ScAI server.

    Usage:
        job = client.submit("config.json")
        job.wait(timeout=3600)
        job.download_export("results.zip")

    Interactive callers that answer questions in a loop can pass
    ``return_on_block=True`` to receive a blocking status instead of the typed
    :class:`JobNeedsDecision` / :class:`JobPaused` error.
    """

    def __init__(self, client: httpx.Client, job_id: str):
        self._client = client
        self.job_id = job_id

    def _check_auth(self, response: httpx.Response) -> None:
        """Raise AuthError on 401 responses."""
        if response.status_code == 401:
            raise AuthError("Authentication failed (401)")

    def status(self) -> dict:
        """Get current job status and metadata."""
        r = self._client.get(endpoints.analysis(self.job_id))
        self._check_auth(r)
        r.raise_for_status()
        result = r.json()
        result.setdefault("run_state", result.get("status"))
        return result

    def _poll_status(self) -> dict:
        status = self.status()
        if status.get("prepare_presentation"):
            response = self._client.post(endpoints.prepare_presentation(self.job_id))
            self._check_auth(response)
            response.raise_for_status()
            if (response.json().get("data") or {}).get("prepared"):
                return self.status()
        return status

    def current_question(self) -> Optional[dict]:
        """Read a snapshot of the published question, including its answer revisions."""
        return self._poll_status().get("blocking")

    def answer_question(
        self, question: dict, option_index: Optional[int] = None, *,
        client_request_id: Optional[str] = None, hard_wait_confirmed: bool = False,
        text: Optional[str] = None, annotations: Optional[list] = None,
        confirmation_token: Optional[str] = None,
    ) -> dict:
        """Submit the displayed option or text. Retry with the same question and arguments.

        Select the option by its displayed index and set
        ``hard_wait_confirmed=True`` only after a person has inspected this
        question and explicitly acknowledged the decision.  Do not answer a
        hard wait automatically.
        """
        if question.get("session_id") != self.job_id:
            raise ScaiError("The displayed question belongs to another session")
        ids = question.get("ids") or {}
        row = ids.get("escalation_id")
        if confirmation_token and (not row or option_index is not None or not text):
            raise ScaiError("Confirm the displayed text proposal with its original text")
        options = question.get("options") or []
        if option_index is None:
            if not row or not text or not text.strip():
                raise ScaiError("Select a published option or provide a text answer")
            option = {}
        elif type(option_index) != int or not 0 <= option_index < len(options):
            raise ScaiError("Invalid question option")
        else:
            option = options[option_index]
        route = option.get("answer_endpoint") or question.get("answer_endpoint")
        if question.get("requires_confirmation", question.get("hard_wait")) and not hard_wait_confirmed:
            raise ScaiError("Confirm the displayed hard wait before answering")
        if row:
            if not ids.get("question_revision") or route != endpoints.escalation_answer(self.job_id, row):
                raise ScaiError("Invalid escalation answer target")
            body = {"expected_question_revision": ids["question_revision"],
                    "expected_gate_instance_id": ids.get("gate_instance_id")}
            if option_index is None:
                body["text"] = text if confirmation_token else text.strip()
                if confirmation_token:
                    body["confirmation_token"] = confirmation_token
            else:
                body["option_index"] = option.get("answer_body", {}).get("option_index", option_index)
        else:
            if (route not in endpoints.native_answers(self.job_id) or not ids.get("gate_instance_id")
                    or ids.get("presentation_revision") is None):
                raise ScaiError("Invalid native answer target")
            body = dict(option.get("answer_body") or {})
            if text is not None and route.endswith("/plan-review") and body.get("action") == "modify":
                body["user_input"] = text
            elif text is not None and route.endswith("/human-input"):
                body["message"] = text
            elif text is not None:
                raise ScaiError("This option does not accept text")
            if annotations is not None:
                if not route.endswith("/confirm-annotations"):
                    raise ScaiError("This option does not accept annotation edits")
                body["annotations"] = annotations
            body["gate_instance_id"] = ids["gate_instance_id"]
        body.update(origin="user", presentation_revision=ids.get("presentation_revision"),
                    hard_wait_confirmed=hard_wait_confirmed)
        identity = json.dumps([route, body], sort_keys=True, separators=(",", ":")).encode()
        body["client_request_id"] = client_request_id or hashlib.sha256(identity).hexdigest()
        response = self._client.post(route, json=body)
        self._check_auth(response)
        response.raise_for_status()
        return response.json()

    def confirm_question(self, question: dict, proposal: dict, *, hard_wait_confirmed: bool = False,
                         client_request_id: Optional[str] = None) -> dict:
        """Confirm the action returned in data.proposal without interpreting the text again."""
        scope = proposal.get("scope") or {}
        ids = question.get("ids") or {}
        if (not proposal.get("token") or not proposal.get("text") or scope.get("session_id") != self.job_id
                or any(scope.get(key) != ids.get(key) for key in (
                    "escalation_id", "gate_instance_id", "question_revision", "presentation_revision",
                ))):
            raise ScaiError("The proposal does not match this question")
        return self.answer_question(question, text=proposal["text"], confirmation_token=proposal["token"],
                                    client_request_id=client_request_id, hard_wait_confirmed=hard_wait_confirmed)

    def wait(self, interval: int = 60, timeout: Optional[int] = None, *,
             return_on_block: bool = False) -> dict:
        """Poll until the job is completed.

        By default only a completed job returns normally. A ``needs_decision``
        question with an armed server timer is polled until the server
        consumes or reclassifies it, including after its deadline: expiry is
        the server's decision, not the client's. A manual question — or one
        whose armed timer was revoked on a later poll — raises
        :class:`JobNeedsDecision`. An explicit pause raises
        :class:`JobPaused`. A ``cleanup_pending`` projection — the server is
        retrying a failed attempt to close the prior workflow, with no ``blocking``
        question or one marked ``timer_unavailable=cleanup_pending`` — raises
        :class:`JobCleanupPending`; the server retries that cleanup itself and
        the client neither resumes nor resubmits. These errors carry
        ``job_id``, the full status response, the blocking question
        (``blocking``, when published), and a human-readable ``reason``.

        A block is armed when ``blocking.timeout_source`` is explicitly
        ``round_wait``, ``soft`` or ``unattended`` and ``blocking.deadline_at``
        is usable. ``requires_confirmation`` is independent of the clock.
        Older servers omit ``timeout_source``; only an explicitly
        ``hard_wait=False`` question with a usable deadline and no
        human/confirmation hold is inferred to be timed, so old B5b hard
        prompts still require a person. An explicit ``None`` or unknown source
        is always manual.

        ``timeout`` always applies while polling an armed timer; it is not
        bypassed because the client is waiting for server adjudication.

        Both representations of a stop — a raw ``stopped`` status and the
        legacy ``paused`` status whose ``run_state`` is ``stopped`` — raise
        :class:`JobFailed` even when ``return_on_block=True``.

        Args:
            interval: Seconds between status checks
            timeout: Maximum seconds to wait (None = unlimited)
            return_on_block: Return the current status for any blocking state
                (a manual or timed question, a pause, or cleanup pending)
                instead of raising or continuing to poll. Failed and stopped
                jobs still raise.

        Returns:
            Final status dict (completed, or a blocking status when opted in)

        Raises:
            JobFailed: If the job fails or is stopped
            JobNeedsDecision: If the job waits for a manual decision or workflow recovery and
                ``return_on_block`` is False
            JobPaused: If the job is paused and ``return_on_block`` is False
            JobCleanupPending: If the server is retrying cleanup of the prior
                workflow and ``return_on_block`` is False
            AuthError: If authentication fails
            TimeoutError: If timeout is exceeded, including while an armed
                timer is still polling
        """
        expires_at = None if timeout is None else time.monotonic() + timeout
        while True:
            s = self._poll_status()
            st = s.get("status", "unknown")
            run_state = s.get("run_state") or st
            # Failed and stopped are authoritative in either projection, even
            # when the other one still looks completed or paused.
            if st in {"failed", "stopped"} or run_state in {"failed", "stopped"}:
                # Name the authoritative terminal state, not a projection that
                # still says "paused" or "completed".
                terminal = "failed" if "failed" in {st, run_state} else "stopped"
                raise JobFailed(
                    self.job_id,
                    s.get("error")
                    or s.get("termination_reason")
                    or s.get("paused_reason")
                    or terminal,
                    status=s,
                    blocking=s.get("blocking"),
                )
            # A blocking projection is never reported as a normal completion.
            if run_state == "needs_decision":
                if return_on_block:
                    return s
                blocking = s.get("blocking")
                if isinstance(blocking, dict) and blocking.get("timer_unavailable") == "cleanup_pending":
                    raise JobCleanupPending(self.job_id, s, blocking=blocking)
                if not blocking_timer_armed(blocking):
                    raise JobNeedsDecision(self.job_id, s, blocking=blocking)
            elif run_state == "paused":
                if return_on_block:
                    return s
                raise JobPaused(self.job_id, s, blocking=s.get("blocking"))
            elif run_state == "cleanup_pending":
                if return_on_block:
                    return s
                raise JobCleanupPending(self.job_id, s, blocking=s.get("blocking"))
            # Only the status itself counts as completion; a derived projection
            # alone must not turn another durable state into success.
            elif st == "completed":
                return s
            delay = interval
            if expires_at is not None:
                remaining = expires_at - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Job {self.job_id} did not complete within {timeout}s")
                delay = min(delay, remaining)
            time.sleep(delay)

    def artifacts(self) -> list:
        """List available artifacts."""
        return self.status().get("artifacts", [])

    def download_artifact(self, name: str, dest: str | Path) -> Path:
        """Download a single artifact by name."""
        dest = Path(dest)
        r = self._client.get(
            endpoints.analysis_artifact(self.job_id, name),
            follow_redirects=True,
        )
        self._check_auth(r)
        r.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        return dest

    def download_export(self, dest: str | Path) -> Path:
        """Download the V1 job output ZIP.

        The server returns the first ``*.zip`` at the top of the session
        workspace when one exists, and otherwise builds a ZIP of the session
        directory. Neither is the portable-session contract — use
        ``Client.export_session`` for session transfer.
        """
        dest = Path(dest)
        with self._client.stream(
            "GET", endpoints.analysis_export(self.job_id), follow_redirects=True
        ) as r:
            self._check_auth(r)
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        return dest

    def delete(self) -> dict:
        """Delete the job (only allowed for non-running jobs)."""
        r = self._client.delete(endpoints.analysis(self.job_id))
        self._check_auth(r)
        r.raise_for_status()
        return r.json()
