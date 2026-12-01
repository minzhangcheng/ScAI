"""Unit tests for scai_client — uses httpx mock transport."""
import json
import pytest
import httpx
from pathlib import Path
from unittest.mock import patch, MagicMock
from urllib.parse import quote

from scai_client import Client, Job
from scai_client.errors import (
    AuthError,
    FileIntegrityError,
    JobBlocked,
    JobCleanupPending,
    JobFailed,
    JobNeedsDecision,
    JobPaused,
)


def test_top_level_exports_auth_and_scai_errors():
    """AuthError and ScaiError must be importable from top-level package."""
    from scai_client import AuthError, ScaiError

    assert issubclass(AuthError, ScaiError)


def test_top_level_exports_typed_blocking_errors():
    from scai_client import (
        JobBlocked,
        JobCleanupPending,
        JobNeedsDecision,
        JobPaused,
    )
    from scai_client.errors import JobBlocked as ErrorsJobBlocked

    assert JobBlocked is ErrorsJobBlocked
    assert issubclass(JobNeedsDecision, JobBlocked)
    assert issubclass(JobPaused, JobBlocked)
    assert issubclass(JobCleanupPending, JobBlocked)


def test_client_init_without_credentials_raises_auth_error():
    """Client() with neither api_key nor jwt must raise AuthError (not bare Exception)."""
    from scai_client import Client, AuthError

    with pytest.raises(AuthError):
        Client(base_url="http://localhost:8000")


def test_client_init():
    """Client should accept base_url and api_key."""
    c = Client(base_url="http://localhost:8000", api_key="scai_test")
    assert c.base_url == "http://localhost:8000"
    c.close()


def test_client_context_manager():
    """Client should work as a context manager."""
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        assert c.base_url == "http://localhost:8000"


def test_job_status():
    """Job.status() should return the parsed JSON."""
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        # Mock the HTTP call
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"job_id": "test-job-id", "status": "pending"}
        mock_resp.raise_for_status = MagicMock()

        with patch.object(c._http, "get", return_value=mock_resp):
            s = job.status()
            assert s["status"] == "pending"


def test_job_wait_completed():
    """Job.wait() should return when status is completed."""
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()

        # First call returns running, second returns completed
        mock_resp.json.side_effect = [
            {"status": "running"},
            {"status": "completed"},
        ]

        with patch.object(c._http, "get", return_value=mock_resp):
            with patch("time.sleep"):  # Don't actually sleep
                s = job.wait(interval=1)
                assert s["status"] == "completed"


def test_job_wait_failed():
    """Job.wait() should raise JobFailed when status is failed."""
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"status": "failed", "error": "OOM"}

        with patch.object(c._http, "get", return_value=mock_resp):
            with pytest.raises(JobFailed):
                job.wait(interval=1)


def test_import_quotes_unicode_basename_once_including_literal_percent(tmp_path):
    """X-Filename is the original basename encoded exactly once with safe=''."""
    name = "报告 100% done.tar.gz"
    archive = tmp_path / name
    archive.write_bytes(b"synthetic-archive")
    expected = quote(name, safe="")

    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {"session_id": "session-1"}
        with patch.object(c._http, "post", return_value=response) as post:
            assert c.import_session(archive) == "session-1"

    sent = post.call_args.kwargs["headers"]["X-Filename"]
    assert sent == expected
    assert "%25" in sent
    assert "%2525" not in sent
    # Body transport is unchanged: the raw file handle stays the request body.
    assert post.call_args.kwargs["content"] is not None


def test_job_wait_stopped_raises_job_failed():
    """A durable stopped job must not poll forever when timeout is omitted."""
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "status": "stopped",
            "error": "User terminated analysis",
        }

        with patch.object(c._http, "get", return_value=mock_resp):
            with patch("time.sleep", side_effect=AssertionError("must not poll")):
                with pytest.raises(JobFailed):
                    job.wait(interval=1)


def _status_response(payload, status_code=200):
    response = MagicMock()
    response.status_code = status_code
    response.raise_for_status = MagicMock()
    response.json.return_value = payload
    return response


def test_job_wait_needs_decision_raises_typed_error_with_full_status():
    blocking = {
        "ids": {"question_revision": 3},
        "question_text": "Which direction?",
        "reasons": [{"code": "reserved_decision",
                     "detail": "direction is reserved",
                     "requires_human": True}],
        "hard_wait": True,
    }
    payload = {
        "status": "waiting_input",
        "run_state": "needs_decision",
        "blocking": blocking,
    }
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response(payload)):
            with pytest.raises(JobNeedsDecision) as caught:
                job.wait(interval=1, timeout=0)

    error = caught.value
    assert isinstance(error, JobBlocked)
    assert error.job_id == "test-job-id"
    assert error.status is payload and error.status["run_state"] == "needs_decision"
    assert error.blocking is blocking
    assert error.run_state == "needs_decision"
    assert error.reason == "direction is reserved"
    assert "test-job-id" in str(error) and "direction is reserved" in str(error)


def test_job_wait_paused_raises_typed_error_with_reason():
    payload = {"status": "paused", "run_state": "paused",
               "paused_reason": "operator paused this run"}
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response(payload)):
            with pytest.raises(JobPaused) as caught:
                job.wait(interval=1, timeout=0)

    error = caught.value
    assert isinstance(error, JobBlocked)
    assert error.job_id == "test-job-id"
    assert error.status is payload
    assert error.blocking is None
    assert error.run_state == "paused"
    assert error.reason == "operator paused this run"
    assert "is paused" in str(error)


def test_job_wait_return_on_block_returns_the_blocking_status():
    decision = {"status": "waiting_input", "run_state": "needs_decision",
                "blocking": {"question_text": "Which direction?"}}
    paused = {"status": "paused", "run_state": "paused"}
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with pytest.raises(TypeError):
            job.wait(1, 0, True)  # return_on_block is keyword-only
        with patch.object(c._http, "get", return_value=_status_response(decision)):
            assert job.wait(interval=1, timeout=0, return_on_block=True) is decision
        with patch.object(c._http, "get", return_value=_status_response(paused)):
            assert job.wait(interval=1, timeout=0, return_on_block=True) is paused


@pytest.mark.parametrize("payload,expected_error", [
    ({"status": "stopped", "run_state": "stopped",
      "termination_reason": "user stopped"}, "user stopped"),
    # Immediate Stop is durable but projects as paused + run_state stopped.
    ({"status": "paused", "run_state": "stopped"}, "stopped"),
    ({"status": "paused", "run_state": "stopped",
      "error": "User terminated analysis"}, "User terminated analysis"),
])
def test_job_wait_treats_both_stop_forms_as_failure_even_when_opted_in(
    payload, expected_error,
):
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response(payload)):
            for kwargs in ({}, {"return_on_block": True}):
                with pytest.raises(JobFailed) as caught:
                    job.wait(interval=1, timeout=0, **kwargs)
                assert caught.value.job_id == "test-job-id"
                assert caught.value.status is payload
                assert caught.value.error == expected_error


def test_job_wait_still_raises_failed_when_opted_in():
    payload = {"status": "failed", "run_state": "failed", "error": "OOM"}
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response(payload)):
            with pytest.raises(JobFailed):
                job.wait(interval=1, timeout=0, return_on_block=True)


def test_job_wait_preserves_auth_timeout_and_network_errors():
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response({}, status_code=401)):
            with pytest.raises(AuthError):
                job.wait(interval=1, timeout=0)
        with patch.object(c._http, "get",
                          return_value=_status_response({"status": "running"})):
            with patch("time.sleep", side_effect=AssertionError("must not poll")):
                with pytest.raises(TimeoutError):
                    job.wait(interval=1, timeout=0)
        with patch.object(c._http, "get",
                          side_effect=httpx.ConnectError("network down")):
            with pytest.raises(httpx.ConnectError):
                job.wait(interval=1, timeout=0)


def _timed_blocking(**over):
    blocking = {
        "ids": {"question_revision": 1},
        "question_text": "Run the timed question?",
        "requires_human": False,
        "requires_confirmation": False,
        "hard_wait": False,
        "timeout_source": "soft",
        "deadline_at": "2000-01-01T00:00:00+00:00",
    }
    blocking.update(over)
    return blocking


def _decision_with(blocking):
    return {
        "status": "waiting_input",
        "run_state": "needs_decision",
        "blocking": blocking,
    }


def _status_sequence(statuses):
    remaining = list(statuses)

    def get(_url):
        return _status_response(remaining.pop(0))

    return get


def test_job_wait_polls_an_expired_armed_timer_until_the_server_consumes_it():
    timed = _decision_with(_timed_blocking())
    completed = {"status": "completed", "run_state": "completed"}
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", side_effect=_status_sequence([timed, completed])):
            with patch("time.sleep") as sleep:
                assert job.wait(interval=1, timeout=10) is completed
                sleep.assert_called_once_with(1)


def test_job_wait_polls_an_explicit_timer_even_when_confirmation_is_required():
    timed = _decision_with(
        _timed_blocking(timeout_source="unattended", requires_confirmation=True)
    )
    completed = {"status": "completed", "run_state": "completed"}
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", side_effect=_status_sequence([timed, completed])):
            with patch("time.sleep"):
                assert job.wait(interval=1, timeout=10) is completed


@pytest.mark.parametrize("manual", [
    {"timeout_source": None, "deadline_at": None},
    {"timeout_source": "unknown"},
    {"timeout_source": None, "requires_human": True},
    {"deadline_at": None},
])
def test_job_wait_raises_when_an_armed_timer_turns_manual_or_is_revoked(manual):
    manual_blocking = _timed_blocking(**manual)
    statuses = [
        _decision_with(_timed_blocking()),
        _decision_with(manual_blocking),
    ]
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", side_effect=_status_sequence(statuses)):
            with patch("time.sleep") as sleep:
                with pytest.raises(JobNeedsDecision) as caught:
                    job.wait(interval=1, timeout=10)

    assert sleep.call_count == 1
    assert caught.value.status is statuses[1]
    assert caught.value.blocking is manual_blocking


def test_job_wait_distinguishes_a_timer_waiting_for_workflow_recovery():
    blocking = _timed_blocking(timeout_source=None, deadline_at=None, timer_unavailable="no_consumer")
    payload = _decision_with(blocking)
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response(payload)):
            with pytest.raises(JobNeedsDecision) as caught:
                job.wait(timeout=0)
    assert caught.value.blocking["timer_unavailable"] == "no_consumer"
    assert "ScAI web interface" in caught.value.reason
    assert "Resume Analysis" in caught.value.reason
    assert "wait again" in caught.value.reason


def test_job_wait_applies_the_caller_timeout_while_a_timer_is_armed():
    timed = _decision_with(_timed_blocking())
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", side_effect=_status_sequence([timed, timed])):
            with patch("time.sleep", side_effect=AssertionError("must not sleep")):
                with pytest.raises(TimeoutError):
                    job.wait(interval=1, timeout=0)


def test_job_wait_return_on_block_returns_a_timed_question_immediately():
    timed = _decision_with(_timed_blocking())
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", side_effect=_status_sequence([timed])):
            with patch("time.sleep", side_effect=AssertionError("must not sleep")):
                assert job.wait(interval=1, timeout=0, return_on_block=True) is timed


def test_job_wait_infers_an_old_server_soft_deadline_without_timeout_source():
    blocking = _timed_blocking()
    blocking.pop("timeout_source")
    completed = {"status": "completed", "run_state": "completed"}
    statuses = [_decision_with(blocking), completed]
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", side_effect=_status_sequence(statuses)):
            with patch("time.sleep"):
                assert job.wait(interval=1, timeout=10) is completed


@pytest.mark.parametrize("hold", [
    {"requires_confirmation": True},
    {"hard_wait": True},
    {"hard_wait": None},
])
def test_job_wait_leaves_an_old_server_b5b_hard_prompt_to_a_person(hold):
    blocking = _timed_blocking()
    blocking.pop("timeout_source")
    blocking.update(hold)
    status = _decision_with(blocking)
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", side_effect=_status_sequence([status])):
            with patch("time.sleep", side_effect=AssertionError("must not sleep")):
                with pytest.raises(JobNeedsDecision):
                    job.wait(interval=1, timeout=10)


# --- cleanup_pending: the server is still closing the prior workflow ----------

def _cleanup_status(**over):
    status = {"status": "cleanup_pending", "run_state": "cleanup_pending", "blocking": None}
    status.update(over)
    return status


def test_job_wait_cleanup_pending_without_a_question_raises_typed_error():
    payload = _cleanup_status()
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response(payload)):
            with patch("time.sleep", side_effect=AssertionError("must not poll")):
                with pytest.raises(JobCleanupPending) as caught:
                    job.wait(interval=1, timeout=0)

    error = caught.value
    assert isinstance(error, JobBlocked)
    assert error.job_id == "test-job-id"
    assert error.status is payload
    assert error.blocking is None
    assert error.run_state == "cleanup_pending"
    assert "retrying to close the prior workflow" in error.reason
    assert "administrator" in error.reason
    assert "is waiting for cleanup" in str(error)


def test_job_wait_cleanup_pending_returns_status_when_opted_in():
    payload = _cleanup_status()
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response(payload)):
            with patch("time.sleep", side_effect=AssertionError("must not poll")):
                assert job.wait(interval=1, timeout=0, return_on_block=True) is payload


def test_job_wait_does_not_poll_a_timed_question_awaiting_cleanup():
    blocking = _timed_blocking(timer_unavailable="cleanup_pending")
    payload = _decision_with(blocking)
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response(payload)):
            with patch("time.sleep") as sleep:
                with pytest.raises(JobCleanupPending) as caught:
                    job.wait(interval=1, timeout=10)
                sleep.assert_not_called()
                assert job.wait(interval=1, timeout=10, return_on_block=True) is payload

    assert caught.value.blocking is blocking
    assert "retrying to close the prior workflow" in caught.value.reason


@pytest.mark.parametrize("payload", [
    {"status": "failed", "run_state": "cleanup_pending", "error": "OOM"},
    {"status": "stopped", "run_state": "cleanup_pending",
     "termination_reason": "user stopped"},
])
def test_job_wait_terminal_state_keeps_precedence_over_cleanup_pending(payload):
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response(payload)):
            with patch("time.sleep", side_effect=AssertionError("must not poll")):
                with pytest.raises(JobFailed):
                    job.wait(interval=1, timeout=0)


def test_job_wait_explicit_pause_keeps_precedence_over_cleanup_pending():
    blocking = {"timer_unavailable": "cleanup_pending"}
    payload = {"status": "paused", "run_state": "paused",
               "paused_reason": "operator paused this run", "blocking": blocking}
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response(payload)):
            with pytest.raises(JobPaused) as caught:
                job.wait(interval=1, timeout=0)

    assert caught.value.blocking is blocking
    assert caught.value.reason == "operator paused this run"


def test_job_wait_cleanup_pending_never_resumes_or_resubmits():
    """Waiting for cleanup is the server's retry; the client only reads status."""
    payload = _cleanup_status()
    with Client(base_url="http://localhost:8000", api_key="scai_test") as c:
        job = Job(c._http, "test-job-id")
        with patch.object(c._http, "get", return_value=_status_response(payload)) as get:
            with patch.object(c._http, "post") as post:
                with pytest.raises(JobCleanupPending):
                    job.wait(interval=1, timeout=0)

    get.assert_called_once()
    post.assert_not_called()


def test_completed_wait_still_downloads_export(tmp_path):
    """The pre-existing wait-then-download script must keep working."""
    paths = []

    def handler(request):
        paths.append(request.url.path)
        if request.url.path.endswith("/export"):
            return httpx.Response(200, content=b"zip-bytes")
        return httpx.Response(200, json={"status": "completed",
                                         "run_state": "completed"})

    c = Client(base_url="http://test", api_key="scai_test")
    c._http.close()
    c._http = httpx.Client(
        base_url="http://test",
        headers={"Authorization": "Bearer scai_test"},
        transport=httpx.MockTransport(handler),
    )
    with c:
        job = Job(c._http, "job-1")
        assert job.wait(interval=1, timeout=5)["run_state"] == "completed"
        dest = job.download_export(tmp_path / "results.zip")

    assert dest.read_bytes() == b"zip-bytes"
    assert sum(path.endswith("/export") for path in paths) == 1
