"""Unit tests for scai_client — uses httpx mock transport."""
import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from urllib.parse import quote

from scai_client import Client, Job
from scai_client.errors import FileIntegrityError, JobFailed


def test_top_level_exports_auth_and_scai_errors():
    """AuthError and ScaiError must be importable from top-level package."""
    from scai_client import AuthError, ScaiError

    assert issubclass(AuthError, ScaiError)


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
