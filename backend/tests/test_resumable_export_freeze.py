"""Behavioral export races and validation of the captured generation."""
import asyncio
import hashlib
import io
import json
import sqlite3
import tarfile
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

# `isolated_data` is @pytest.fixture(autouse=True) over there; importing it
# is what applies it here. pyflakes reports it unused -- deleting it would
# silently remove this module's data isolation, not tidy an import.
from backend.tests.test_plain_persistence_repairs import isolated_data  # noqa: F401


def _committed(monkeypatch):
    from backend.config import get_session_states
    from backend.models.schemas import AnalysisState
    from backend.state import sessions
    from backend.utils.runtime_manifest import build_runtime_manifest, runtime_manifest_path, write_runtime_manifest
    from backend.utils.sandbox import _integrity_dir, _write_pkl_signature

    sid = str(uuid.uuid4())
    state = AnalysisState(id=sid, user_id="owner", name="export", current_round=2,
                          status="paused", state_version=7)
    monkeypatch.setitem(sessions, sid, state)
    root = get_session_states(sid)
    root.mkdir(parents=True, exist_ok=True)
    pkl = root / f"{sid}_session.pkl"
    pkl.write_bytes(b"generation-1")
    _write_pkl_signature(pkl, _integrity_dir(sid))
    digest = hashlib.sha256(pkl.read_bytes()).hexdigest()
    pairing = {"state_version": 7, "checkpoint": None}
    manifest = build_runtime_manifest(
        revision=1, state_revision=1, pkl_digest=digest, saved_names=["x"],
        skipped_names=[], serializer_version="dill-zstd-1", pairing=pairing,
    )
    write_runtime_manifest(runtime_manifest_path(sid), manifest)
    state.runtime_persistence = {
        "committed_revision": 1, "current_revision": 1, "saved_revision": 1,
        "last_attempt_revision": 1, "last_attempt_status": "saved",
        "committed_source": "regular_save", "committed_digest": digest,
        "committed_pairing": pairing,
    }
    return state, pkl


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", [None, "absent", "hmac", "digest", "pairing"])
async def test_cold_export_validates_generation_and_reserves_start(monkeypatch, damage):
    from backend.services import resumable_export as export
    from backend.state import initializing_sessions
    from backend.utils.runtime_manifest import read_runtime_manifest, runtime_manifest_path, write_runtime_manifest
    from backend.utils.sandbox import _integrity_dir, _write_pkl_signature

    state, pkl = _committed(monkeypatch)
    if damage == "absent":
        pkl.unlink()
    elif damage in {"hmac", "digest"}:
        pkl.write_bytes(b"other-generation")
        if damage == "digest":
            _write_pkl_signature(pkl, _integrity_dir(state.id))
    elif damage == "pairing":
        path = runtime_manifest_path(state.id)
        manifest = read_runtime_manifest(path)
        manifest["pairing"]["state_version"] -= 1
        write_runtime_manifest(path, manifest)
    if damage:
        with pytest.raises(export.ResumableExportUnavailable):
            async with export.frozen_resumable_export(state.id, state):
                pytest.fail("invalid cold generation was accepted")
    else:
        async with export.frozen_resumable_export(state.id, state) as descriptor:
            assert state.id in initializing_sessions
            assert descriptor["manifest"]["pkl_sha256"] == hashlib.sha256(pkl.read_bytes()).hexdigest()
    assert state.id not in initializing_sessions


def test_results_only_pack_without_payload_never_copies_a_raw_notebook(
    monkeypatch, tmp_path,
):
    """The states sanitizer must not depend on a state payload being present."""
    from backend.routes.export_import_parts import export_routes as route

    state, pkl = _committed(monkeypatch)
    notebook = pkl.parent / f"{state.id}.ipynb"
    notebook.write_text(json.dumps({
        "cells": [],
        "metadata": {
            "api_key": "synthetic-results-only-secret",
            "title": "results-only",
        },
    }, indent=2), encoding="utf-8")

    path = str(tmp_path / "results-only.tar.gz")
    route._build_session_tar(
        path, state.id, False, state_payload=None, descriptor=None,
    )
    with tarfile.open(path, "r:gz") as archive:
        raw = archive.extractfile(
            f"{state.id}/states/{notebook.name}"
        ).read()
    assert b"synthetic-results-only-secret" not in raw
    assert json.loads(raw)["metadata"]["title"] == "results-only"


def test_changed_notebook_blob_is_checked_against_the_frozen_content(monkeypatch, tmp_path):
    from backend.config import get_session_dir
    from backend.routes.export_import_parts import export_routes
    from backend.services import resumable_export as export

    state, pkl = _committed(monkeypatch)
    content = b"original notebook result"
    digest = hashlib.sha256(content).hexdigest()
    blob_dir = get_session_dir(state.id) / "blobs"
    blob_dir.mkdir(parents=True, exist_ok=True)
    sidecar = blob_dir / f"{digest}.b64"
    sidecar.write_bytes(content)
    (pkl.parent / "result.ipynb").write_text(json.dumps({
        "cells": [], "metadata": {"result": f"@scai-blob:{digest}"}
    }))
    descriptor = export._capture_descriptor(state.id, state)
    path = str(tmp_path / "notebook-without-session-json.tar.gz")
    export_routes._build_session_tar(path, state.id, include_runtime=True, descriptor=descriptor)
    with tarfile.open(path, "r:gz") as archive:
        member = archive.extractfile(f"{state.id}/states/result.ipynb")
        assert json.load(member)["metadata"]["result"] == content.decode()

    payload = state.model_dump(mode="json")
    export_routes._build_session_tar(path, state.id, True, payload, descriptor)
    export.verify_captured_archive(path, state.id, descriptor)
    sidecar.unlink()
    with pytest.raises(export.ResumableExportUnavailable):
        export_routes._build_session_tar(path, state.id, True, payload, descriptor)
        export.verify_captured_archive(path, state.id, descriptor)


@pytest.mark.asyncio
@pytest.mark.parametrize("notebook_layout", ["modern", "legacy", "both"])
async def test_valid_cold_archive_and_missing_required_member(monkeypatch, tmp_path, notebook_layout):
    from backend.config import STATE_DIR
    from backend.routes.export_import_parts import export_routes as route
    from backend.services import resumable_export as export
    from backend.services.export_lifecycle import reserve_export_record, abandon_export_record

    state, pkl = _committed(monkeypatch)
    legacy = STATE_DIR / f"{state.id}.ipynb"
    if notebook_layout in {"legacy", "both"}:
        legacy.parent.mkdir(exist_ok=True, parents=True)
        legacy.write_text('{"stale": true}')
    notebook = legacy if notebook_layout == "legacy" else pkl.parent / f"{state.id}.ipynb"
    # The parsed value of title hides its first occurrence. Export the
    # serialized, scrubbed JSON so earlier raw values cannot travel.
    notebook.write_text(
        '{ "cells": [], "metadata": {"api_key": "synthetic-test-key", '
        '"title": "discarded-fixture-value", "title": "kept"} }'
    )
    info = await reserve_export_record(str(uuid.uuid4()), session_id=state.id,
                                       user_id=state.user_id, state=state, kind="prepared")
    try:
        path, _ = await route._pack_session_archive(
            state.id, state, True, prefix="scai-export-test-", export_info=info,
        )
        descriptor = export._capture_descriptor(state.id, state)
        export.verify_captured_archive(path, state.id, descriptor)
        with tarfile.open(path, "r:gz") as archive:
            archive_name = f"{state.id}/states/{notebook.name}"
            assert archive.getnames().count(archive_name) == 1
            raw = archive.extractfile(archive_name).read()
        assert b"discarded-fixture-value" not in raw
        assert b"synthetic-test-key" not in raw
        assert json.loads(raw)["metadata"]["title"] == "kept"
        assert hashlib.sha256(raw).hexdigest() != descriptor["notebooks"][notebook.name]

        tampered = tmp_path / "changed-notebook.tar.gz"
        with tarfile.open(path, "r:gz") as source, tarfile.open(tampered, "w:gz") as dest:
            for member in source:
                if member.name.endswith(notebook.name):
                    replacement = b"{}"
                    member.size = len(replacement)
                    dest.addfile(member, io.BytesIO(replacement))
                else:
                    dest.addfile(member, source.extractfile(member) if member.isfile() else None)
        with pytest.raises(export.ResumableExportUnavailable):
            export.verify_captured_archive(tampered, state.id, descriptor)
        # Extra and duplicate members both change the captured notebook set,
        # even when their content matches the verified portable notebook.
        for extra_name in ("extra.ipynb", notebook.name):
            extra_tar = tmp_path / f"extra-{extra_name}.tar.gz"
            with tarfile.open(path, "r:gz") as source, tarfile.open(extra_tar, "w:gz") as dest:
                for member in source:
                    dest.addfile(member, source.extractfile(member) if member.isfile() else None)
                entry = tarfile.TarInfo(f"{state.id}/states/{extra_name}")
                entry.size = len(raw)
                dest.addfile(entry, io.BytesIO(raw))
            with pytest.raises(export.ResumableExportUnavailable):
                export.verify_captured_archive(extra_tar, state.id, descriptor)
        broken = tmp_path / "missing-runtime.tar.gz"
        with tarfile.open(path, "r:gz") as source, tarfile.open(broken, "w:gz") as dest:
            for member in source:
                if member.name.endswith(pkl.name):
                    continue
                dest.addfile(member, source.extractfile(member) if member.isfile() else None)
        with pytest.raises(export.ResumableExportUnavailable, match="complete runtime"):
            export.verify_captured_archive(broken, state.id, descriptor)
        # A whitespace-only edit can have identical portable bytes. Check the
        # frozen source identity independently before adding it to an archive.
        from backend.routes.export_import_parts import tar_builders

        notebook.write_bytes(notebook.read_bytes() + b"\n")
        with tarfile.open(fileobj=io.BytesIO(), mode="w") as target:
            with pytest.raises(export.ResumableExportUnavailable, match="frozen runtime notebook"):
                tar_builders._add_states_to_tar(
                    target, state.id, include_runtime=True,
                    descriptor=descriptor, rebuilt_blob_dir=tmp_path / "blobs",
                )
    finally:
        await abandon_export_record(info)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_archive_freeze_blocks_execute_save_and_shutdown_until_worker_drains(monkeypatch, cancel):
    from backend.config import get_session_states, get_session_workspace
    from backend.models.schemas import AnalysisState
    from backend.routes.export_import_parts import export_routes as route
    from backend.services.export_lifecycle import reserve_export_record, abandon_export_record
    from backend.state import sessions, chat_sandboxes
    from backend.utils.sandbox import LocalJupyterSandbox, CodeExecutionResult
    from backend.utils.sandbox_parts import kernel

    sid = str(uuid.uuid4())
    state = AnalysisState(id=sid, user_id="owner", name="race", current_round=2, state_version=7)
    monkeypatch.setitem(sessions, sid, state)
    from backend.services.session_lifecycle import register_new_generation
    register_new_generation(state)
    sb = LocalJupyterSandbox(session_id=sid, state_dir=str(get_session_states(sid)),
                              working_dir=str(get_session_workspace(sid)))
    with sqlite3.connect(get_session_states(sid) / "checkpoints.sqlite") as connection:
        connection.execute("CREATE TABLE checkpoints (thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT)")
    sb.km = MagicMock()
    sb.kc = MagicMock()
    sb._initialized = True
    sb.runtime_revision = 1
    monkeypatch.setitem(chat_sandboxes, sid, sb)
    monkeypatch.setattr(kernel, "_shutdown_kernel_manager", AsyncMock())

    async def kernel_cell(code, **kwargs):
        sb._last_execution_reached_kernel = True
        if "SCAI_ZSTD_DILL_V1" in code:
            Path(str(sb.notebook_state.session_path) + ".tmp").write_bytes(
                f"generation-{sb.runtime_revision}".encode(),
            )
            return CodeExecutionResult(success=True, output=(
                'Session saved: 1 variables\n__SCAI_SAVED_NAMES__:["x"]\n'
                '__SCAI_EXCLUDED_KIND__:[]\n__SCAI_EXCLUDED_VOLATILE__:[]'
            ))
        return CodeExecutionResult(success=True)

    monkeypatch.setattr(sb, "_execute_unlocked", kernel_cell)
    entered, release = threading.Event(), threading.Event()
    build = route._build_session_tar

    def held_build(*args):
        entered.set()
        assert release.wait(5), "test failed to release archive worker"
        build(*args)

    monkeypatch.setattr(route, "_build_session_tar", held_build)
    info = await reserve_export_record(str(uuid.uuid4()), session_id=sid,
                                       user_id=state.user_id, state=state, kind="prepared")
    pack = asyncio.create_task(route._pack_session_archive(
        sid, state, True, prefix="scai-export-test-", export_info=info,
    ))
    queued = []
    try:
        for _ in range(500):
            if entered.is_set() or pack.done():
                break
            await asyncio.sleep(0.01)
        if pack.done():
            await pack
        assert entered.is_set()
        queued = [asyncio.create_task(sb.execute("x += 1")),
                  asyncio.create_task(sb.save_session()),
                  asyncio.create_task(sb.stop(save=False))]
        await asyncio.sleep(0.01)
        assert not any(task.done() for task in queued)
        if cancel:
            pack.cancel()
            await asyncio.sleep(0.01)
            assert not pack.done()
            assert not any(task.done() for task in queued)
        release.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await pack
        else:
            path, _ = await pack
            with tarfile.open(path, "r:gz") as archive:
                assert archive.extractfile(f"{sid}/states/{sid}_session.pkl").read() == b"generation-1"
        await asyncio.gather(*queued)
        assert sb.runtime_revision == 2
        assert sb.notebook_state.session_path.read_bytes() == b"generation-2"
        assert sb.km is None
    finally:
        release.set()
        await asyncio.gather(pack, *queued, return_exceptions=True)
        await abandon_export_record(info)


@pytest.mark.asyncio
async def test_export_refuses_kernel_still_restoring(monkeypatch):
    from backend.services import resumable_export as export
    state, _ = _committed(monkeypatch)
    sandbox = SimpleNamespace(km=object(), _initialized=True, _starting=True,
                              _exec_lock=asyncio.Lock(), _save_session_locked=AsyncMock())
    monkeypatch.setattr(export, "live_sandbox", lambda _: sandbox)
    with pytest.raises(export.ResumableExportUnavailable) as refusal:
        async with export.frozen_resumable_export(state.id, state):
            pytest.fail("an incomplete startup was captured")
    assert refusal.value.reason == "runtime_busy"
    sandbox._save_session_locked.assert_not_awaited()


@pytest.mark.asyncio
async def test_prepared_results_download_restores_the_sanitized_notebook(monkeypatch, tmp_path):
    from backend.config import get_session_states
    from backend.models.schemas import AnalysisState
    from backend.routes.export_import_parts import export_routes, import_impl
    from backend.state import sessions

    state = AnalysisState(id=str(uuid.uuid4()), user_id="owner", name="notebook round trip")
    monkeypatch.setitem(sessions, state.id, state)
    notebook = get_session_states(state.id) / f"{state.id}.ipynb"
    notebook.parent.mkdir(parents=True, exist_ok=True)
    notebook.write_text(json.dumps({
        "cells": [], "metadata": {"api_key": "synthetic-export-value", "title": "round trip"}
    }))
    request = SimpleNamespace(state=SimpleNamespace(user_id=state.user_id))
    ready = await export_routes.export_prepare(state.id, request, include_runtime=False)
    response = await export_routes.export_download(state.id, request, token=ready["export_token"])
    destination = tmp_path / "download.tar.gz"
    with destination.open("wb") as target:
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(event):
            if event["type"] == "http.response.start":
                assert event["status"] == 200
            elif event["type"] == "http.response.body":
                target.write(event["body"])

        await response({"type": "http", "method": "GET", "headers": []}, receive, send)
    assert destination.stat().st_size == ready["size_bytes"]
    restored = await asyncio.to_thread(import_impl._import_tar_gz, str(destination), state.user_id)
    result = get_session_states(restored.id) / f"{restored.id}.ipynb"
    assert restored.id != state.id
    assert json.loads(result.read_bytes())["metadata"] == {"api_key": "", "title": "round trip"}
