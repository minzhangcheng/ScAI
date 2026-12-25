"""Runtime save phase timing is owned by one recorder and measured once."""
import asyncio
import contextlib
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.utils.sandbox_parts import runtime_save


@pytest.mark.asyncio
async def test_execute_save_times_digest_once(monkeypatch, tmp_path, caplog):
    session_path = tmp_path / "runtime" / "phase-timing.pkl"
    session_path.parent.mkdir(parents=True)
    staged_path = Path(str(session_path) + ".tmp")
    staged_path.write_bytes(b"staged")
    telemetry = []

    def record_telemetry(**kwargs):
        telemetry.append(kwargs)

    sandbox = SimpleNamespace(
        session_id="phase-timing",
        notebook_state=SimpleNamespace(
            session_path=str(session_path),
            state_dir=str(tmp_path / "states"),
            state_path=str(tmp_path / "states" / "phase-timing.json"),
            runtime_persistence={},
            record_runtime_save_telemetry=record_telemetry,
        ),
        _execute_unlocked=AsyncMock(
            return_value=SimpleNamespace(success=True, output="")
        ),
        _session_restore_failed=False,
        _restore_failed_at_revision=None,
        _restore_failed_globals=None,
        _expected_lifecycle_generation=1,
    )

    def digest_sha(_path):
        time.sleep(0.05)
        return "digest"

    def commit(_staged, _live, _integrity, metadata, **kwargs):
        assert kwargs["staged_digest"] == "digest"
        recorder = kwargs["phase_recorder"]
        if kwargs.get("staged_digest") is None:
            started = time.monotonic()
            time.sleep(0.01)
            recorder.add("staged_digest_hmac", time.monotonic() - started)
        metadata()

    async def durable(operation, **_kwargs):
        return operation()

    bindings = SimpleNamespace(
        asyncio=asyncio,
        logger=logging.getLogger("test-phase-timing"),
        Path=Path,
        GENERATION_PAIR_DIRNAME="generation",
        _integrity_dir=lambda _sid: tmp_path / "integrity",
        _run_durable_host_operation=durable,
        _sha256_file=digest_sha,
        _commit_pkl_transaction=commit,
        _write_pkl_signature=lambda *_args: None,
        paired_generation_sources=lambda _sandbox: {},
    )
    context = SimpleNamespace(
        sandbox=sandbox,
        revision=7,
        pairing=None,
        expected_lifecycle_generation=1,
        lifecycle_file_lock=lambda _sid: contextlib.nullcontext(),
        assert_session_generation_active=lambda *_args, **_kwargs: None,
        record_generation_failure=lambda *_args, **_kwargs: None,
        restore_previous_persistence=lambda: None,
    )
    monkeypatch.setattr(
        "backend.config.get_session_workspace",
        lambda _sid: tmp_path / "workspace",
    )

    with caplog.at_level(logging.INFO):
        assert await runtime_save._execute_save(context, "", bindings=bindings) is True

    assert telemetry, "runtime save telemetry was not published"
    digest_seconds = telemetry[0]["last_save_phases_seconds"][
        "staged_digest_hmac"
    ]
    assert 0.05 <= digest_seconds < 0.1, digest_seconds
    assert sum(
        "Runtime save phase digest started" in record.getMessage()
        for record in caplog.records
    ) == 1
    assert sandbox._save_phase == "done"
