"""Security contracts for the V1 session export route."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import shutil
import stat
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from fastapi.responses import FileResponse

from backend.models.schemas import AnalysisState
from backend.routes import v1


@pytest.fixture
def v1_export_env(tmp_path, monkeypatch):
    session_id = "v1-export-security"
    session_dir = tmp_path / "session"
    workspace = session_dir / "workspace"
    states = session_dir / "states"
    uploads = session_dir / "uploads"
    reports = session_dir / "reports"
    logs = session_dir / "logs"
    blobs = session_dir / "blobs"
    for directory in (workspace, states, uploads, reports, logs, blobs):
        directory.mkdir(parents=True)

    (workspace / "results.zip").write_bytes(b"workspace-only-zip")
    (uploads / "input.h5ad").write_bytes(b"uploaded-matrix")
    (reports / "report.html").write_bytes(b"<html>report</html>")

    suffix = "X" * 2000
    blob_text = "api_key=sk-fixed-blob\n" + suffix
    digest = hashlib.sha256(blob_text.encode("utf-8")).hexdigest()
    (blobs / f"{digest}.b64").write_text(blob_text, encoding="utf-8")
    orphan_digest = "b" * 64
    (blobs / f"{orphan_digest}.b64").write_text("orphan", encoding="utf-8")

    (session_dir / "session.json").write_text(
        json.dumps({
            "id": session_id,
            "user_id": "owner",
            "name": "portable",
            "custom_prompts": {"pi": f"@scai-blob:{digest}"},
            "agent_server_configs": {
                "pi": {
                    "llm_base_url": "https://session.example/v1",
                    "api_key": "sk-fixed-session",
                },
            },
        }),
        encoding="utf-8",
    )
    (states / "branch.json").write_text(
        json.dumps({
            "agent_server_configs": {
                "pi": {
                    "llm_base_url": "https://fake-user:%s@state.example/v1" % "not-a-real-token-42",
                    "api_key": "sk-fixed-state",
                },
            },
            "note": "kept",
        }),
        encoding="utf-8",
    )
    (states / "checkpoint.bin").write_bytes(b"ordinary-session-state")
    (logs / "usage.jsonl").write_text(
        '{"api_key": "sk-fixed-log", "llm_base_url": "https://log.example/v1", '
        '"message": "ok"}\n'
        "not-json opaque-test-only-secret\n",
        encoding="utf-8",
    )
    (logs / "binary.log").write_bytes(b"\xff\xfe\x00")

    staging = tmp_path / "staging"
    staging.mkdir()
    state = AnalysisState(id=session_id, user_id="owner")
    monkeypatch.setattr(v1, "get_session_dir", lambda _session_id: session_dir)
    monkeypatch.setattr(v1, "UPLOAD_TEMP_DIR", staging, raising=False)
    monkeypatch.setattr(
        v1,
        "require_session_ownership",
        AsyncMock(return_value=state),
    )
    return SimpleNamespace(
        session_id=session_id,
        session_dir=session_dir,
        workspace=workspace,
        states=states,
        uploads=uploads,
        reports=reports,
        logs=logs,
        staging=staging,
        state=state,
        request=SimpleNamespace(state=SimpleNamespace(user_id="owner")),
    )


async def _run_export(env):
    return await v1.export_analysis(env.session_id, env.request)


async def _consume_response(response, *, fail_body: bool = False) -> bytes:
    body = bytearray()

    async def receive():
        return {"type": "http.request"}

    async def send(message):
        if message["type"] == "http.response.body":
            if fail_body:
                raise RuntimeError("stream disconnected")
            body.extend(message.get("body", b""))

    await response(
        {"type": "http", "method": "GET", "headers": [], "extensions": {}},
        receive,
        send,
    )
    return bytes(body)


def _archive_paths(staging: Path) -> set[Path]:
    return {path for path in staging.iterdir() if path.is_file()}


def _patch_midstream_mutation(monkeypatch, target: Path) -> None:
    expected = target.stat()
    original_fstat = os.fstat
    original_read = os.read
    target_fd = None
    mutated = False

    def fstat(fd):
        nonlocal target_fd
        metadata = original_fstat(fd)
        if stat.S_ISREG(metadata.st_mode) and (metadata.st_dev, metadata.st_ino) == (expected.st_dev, expected.st_ino):
            target_fd = fd
        return metadata

    def read(fd, size):
        nonlocal mutated
        block = original_read(fd, size)
        if fd == target_fd and block and not mutated:
            with target.open("ab") as handle:
                handle.write(b"midstream-mutation")
            mutated = True
        return block

    monkeypatch.setattr(os, "fstat", fstat)
    monkeypatch.setattr(os, "read", read)


@pytest.mark.asyncio
async def test_v1_export_builds_actual_session_not_workspace_zip(v1_export_env):
    response = await _run_export(v1_export_env)
    assert isinstance(response, FileResponse)
    archive_path = Path(response.path)
    assert archive_path.parent == v1_export_env.staging
    assert archive_path != v1_export_env.workspace / "results.zip"
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        assert {"workspace/results.zip", "uploads/input.h5ad", "reports/report.html"}.issubset(names)
        assert archive.read("workspace/results.zip") == b"workspace-only-zip"
        assert archive.read("uploads/input.h5ad") == b"uploaded-matrix"
        assert archive.read("reports/report.html") == b"<html>report</html>"

        # Unclassifiable system state and non-JSON logs are omitted, not
        # copied just because the session root is being exported.
        assert "states/checkpoint.bin" not in names
        assert "logs/binary.log" not in names

        session_payload = json.loads(archive.read("session.json"))
        assert session_payload["agent_server_configs"]["pi"]["api_key"] == ""
        assert session_payload["agent_server_configs"]["pi"]["llm_base_url"] == ""

        branch = json.loads(archive.read("states/branch.json"))
        assert branch["agent_server_configs"]["pi"]["api_key"] == ""
        assert branch["agent_server_configs"]["pi"]["llm_base_url"] == ""
        assert branch["note"] == "kept"

        usage_log = archive.read("logs/usage.jsonl")
        assert b"sk-fixed-log" not in usage_log
        assert b"opaque-test-only-secret" not in usage_log

        rendered = b"\n".join(
            archive.read(name)
            for name in names
            if name.endswith((".json", ".jsonl")) or name.startswith("blobs/")
        )
        assert b"sk-fixed-session" not in rendered
        assert b"sk-fixed-state" not in rendered
        assert b"sk-fixed-blob" not in rendered
        assert not any(name.endswith(f"{'b' * 64}.b64") for name in names)
        assert any(name.startswith("blobs/") for name in names)

        manifest = json.loads(archive.read("manifest.json"))
        portable = manifest["portable_state"]
        assert portable["redacted"] is True
        assert portable["recoverable"] is True
        assert portable["omitted_members"] >= 2
        assert portable["unparseable_logs"] == 1
        assert portable["omitted_blobs"] >= 1
    assert await _consume_response(response)
    assert _archive_paths(v1_export_env.staging) == set()


@pytest.mark.asyncio
async def test_v1_export_build_cancellation_drains_worker_before_cleanup(
    v1_export_env, monkeypatch,
):
    entered = threading.Event()
    release = threading.Event()
    original_build = v1.build_secure_zip

    def blocking_build(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=3)
        return original_build(*args, **kwargs)

    monkeypatch.setattr(v1, "build_secure_zip", blocking_build)
    task = asyncio.create_task(_run_export(v1_export_env))
    await asyncio.wait_for(asyncio.to_thread(entered.wait), timeout=1)
    task.cancel()
    await asyncio.wait_for(asyncio.to_thread(lambda: None), timeout=1)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=3)
    assert _archive_paths(v1_export_env.staging) == set()


@pytest.mark.asyncio
async def test_v1_response_streams_the_owned_inode_after_path_rebinding(
    v1_export_env,
):
    response = await _run_export(v1_export_env)
    archive_path = Path(response.path)
    marker = archive_path.with_name(f"{archive_path.name}.scai-export-owner")
    foreign = v1_export_env.staging / "foreign-replacement"
    foreign.write_bytes(b"foreign bytes")
    archive_path.unlink()
    os.link(foreign, archive_path)

    body = await _consume_response(response)
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        assert "workspace/results.zip" in archive.namelist()
    assert archive_path.read_bytes() == b"foreign bytes"
    assert foreign.read_bytes() == b"foreign bytes"
    assert not marker.exists()
    archive_path.unlink()
    foreign.unlink()


@pytest.mark.asyncio
async def test_v1_response_cleanup_survives_repeated_cancellation(
    v1_export_env, monkeypatch,
):
    from backend.services import export_lifecycle as lifecycle

    response = await _run_export(v1_export_env)
    archive_path = Path(response.path)
    marker = archive_path.with_name(f"{archive_path.name}.scai-export-owner")
    body_started = asyncio.Event()
    hold_send = asyncio.Event()
    cleanup_started = threading.Event()
    release_cleanup = threading.Event()
    original_unlink = lifecycle.os.unlink

    def unlink(path, *args, **kwargs):
        if os.fspath(path) == os.fspath(archive_path):
            cleanup_started.set()
            assert release_cleanup.wait(timeout=3)
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(lifecycle.os, "unlink", unlink)

    async def receive():
        return {"type": "http.request"}

    async def send(message):
        if message["type"] == "http.response.body":
            body_started.set()
            await hold_send.wait()

    task = asyncio.create_task(
        response(
            {"type": "http", "method": "GET", "headers": [], "extensions": {}},
            receive,
            send,
        )
    )
    await asyncio.wait_for(body_started.wait(), timeout=1)
    task.cancel()
    await asyncio.wait_for(asyncio.to_thread(cleanup_started.wait), timeout=1)
    task.cancel()
    await asyncio.wait_for(asyncio.to_thread(lambda: None), timeout=1)
    assert not task.done()
    release_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=3)
    assert not archive_path.exists()
    assert not marker.exists()


@pytest.mark.asyncio
async def test_v1_export_rejects_midstream_mutation(v1_export_env, monkeypatch):
    # User scientific content is streamed through the original secure ZIP
    # path; a mutation while it is being read must still abort the archive.
    target = v1_export_env.workspace / "stream.bin"
    target.write_bytes(b"x" * (2 * 1024 * 1024))
    _patch_midstream_mutation(monkeypatch, target)

    with pytest.raises(HTTPException) as exc_info:
        await _run_export(v1_export_env)

    assert exc_info.value.status_code == 409
    assert _archive_paths(v1_export_env.staging) == set()


@pytest.mark.asyncio
async def test_v1_export_rejects_insufficient_disk(v1_export_env, monkeypatch):
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=0, total=0, used=0),
    )

    with pytest.raises(HTTPException) as exc_info:
        await _run_export(v1_export_env)

    assert exc_info.value.status_code == 507
    assert _archive_paths(v1_export_env.staging) == set()
