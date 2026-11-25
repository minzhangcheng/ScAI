"""§7.3 upload idempotency: durable publish records, crash recovery, refusals.

These tests exercise the *route*, not a helper, because the contract is about
the order of three durable facts (record -> published bytes -> session
receipt) and only the route owns that order.
"""

import asyncio
import hashlib
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from starlette.responses import Response

from backend.models.schemas import AnalysisState, TaskStatus
from backend.routes import upload as upload_routes
from backend.services import upload_records


class ChunkUpload:
    """Minimal UploadFile stand-in with a real ``read`` signature."""

    def __init__(self, filename: str, chunks: list[bytes]):
        self.filename = filename
        self.content_type = "text/csv"
        self.size = sum(len(chunk) for chunk in chunks)
        self._chunks = list(chunks)

    async def read(self, _size=-1):
        if not self._chunks:
            return b""
        return self._chunks.pop(0)


def _configure(monkeypatch, tmp_path, state, *, save=None):
    uploads = tmp_path / "uploads"

    @asynccontextmanager
    async def barrier(_session_id, current):
        assert current is state
        yield

    monkeypatch.setattr(
        upload_routes, "require_session_ownership", AsyncMock(return_value=state),
    )
    monkeypatch.setattr(upload_routes, "_upload_generation_barrier", barrier)
    monkeypatch.setattr(upload_routes, "get_session_uploads", lambda _sid: uploads)
    monkeypatch.setattr(
        upload_routes,
        "_async_save_session_under_lifecycle",
        save or AsyncMock(return_value=True),
    )
    return uploads


def _request():
    return SimpleNamespace(state=SimpleNamespace(user_id="owner"))


async def _upload_data(
    state,
    *,
    payload=b"payload",
    filename="sample.csv",
    client_upload_id=None,
    section="pathology",
    data_type="image",
    group_id=None,
    sample_number=None,
):
    return await upload_routes.upload_data(
        state.id,
        _request(),
        Response(),
        file=ChunkUpload(filename, [payload]),
        section=section,
        data_type=data_type,
        group_id=group_id,
        sample_number=sample_number,
        description=None,
        client_upload_id=client_upload_id,
    )


async def _upload_generic(state, *, payload=b"notes", filename="notes.txt",
                          client_upload_id=None):
    return await upload_routes.upload_generic_file(
        state.id,
        _request(),
        file=ChunkUpload(filename, [payload]),
        client_upload_id=client_upload_id,
    )


def _data_path(uploads: Path, filename="sample.csv") -> Path:
    return uploads / "pathology" / "_ungrouped" / filename


def _round_presentation(state, *, revision=3, instance_id="round-instance"):
    state.pending_gate_context = {
        "round_acceptance": {
            "gate": "round_acceptance",
            "instance_id": instance_id,
            "presentation_revision": revision,
        },
        "_active": {"gate": "round_acceptance", "instance_id": instance_id},
    }


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------
# Replay, conflict and refusal
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retry_after_lost_response_replays_the_original_reference(
    monkeypatch, tmp_path,
):
    state = AnalysisState(id="upload-replay", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)

    first = await _upload_data(state, client_upload_id="draft-1-file-a")
    retry = await _upload_data(state, client_upload_id="draft-1-file-a")

    assert first.data["file_id"] == retry.data["file_id"]
    assert first.data["replayed"] is False
    assert retry.data["replayed"] is True
    assert len(state.data_files) == 1
    assert _data_path(uploads).read_bytes() == b"payload"
    assert len(list(uploads.rglob("*.uploading"))) == 0


@pytest.mark.asyncio
async def test_same_id_with_changed_metadata_conflicts(
    monkeypatch, tmp_path,
):
    state = AnalysisState(id="upload-metadata-conflict", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    await _upload_data(state, client_upload_id="draft-2-file-a", data_type="image")

    with pytest.raises(HTTPException) as raised:
        await _upload_data(
            state,
            client_upload_id="draft-2-file-a",
            data_type="H&E",
            payload=b"other",
        )

    assert raised.value.status_code == 409
    assert len(state.data_files) == 1
    assert _data_path(uploads).read_bytes() == b"payload"


@pytest.mark.asyncio
async def test_competing_id_never_claims_the_name_even_for_identical_bytes(
    monkeypatch, tmp_path,
):
    state = AnalysisState(id="upload-competing", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    winner = await _upload_data(state, client_upload_id="draft-3-file-a")

    for competitor in ("draft-3-file-b", None):
        with pytest.raises(HTTPException) as raised:
            await _upload_data(state, client_upload_id=competitor)
        assert raised.value.status_code == 409

    assert len(state.data_files) == 1
    assert _data_path(uploads).read_bytes() == b"payload"
    replay = await _upload_data(state, client_upload_id="draft-3-file-a")
    assert replay.data["file_id"] == winner.data["file_id"]


# --------------------------------------------------------------------------
# The three crash points
# --------------------------------------------------------------------------


def _crashed_record(uploads, final_path, client_upload_id, *, state_name,
                    payload=b"payload", file_id="crashed-file"):
    """Reproduce exactly what a process killed at one step leaves on disk."""
    return upload_records.write_record(
        uploads,
        client_upload_id,
        {
            "endpoint": upload_records.ENDPOINT_DATA,
            "state": state_name,
            "final_path": str(final_path),
            "staging_path": str(
                upload_records.staging_path(final_path, client_upload_id)
            ),
            "file_id": file_id,
            "metadata": upload_records.data_metadata(
                filename=final_path.name,
                size=len(payload),
                sha256=_digest(payload),
                section="pathology",
                data_type="image",
                group_id=None,
                sample_number=None,
            ),
        },
    )


@pytest.mark.asyncio
async def test_crash_before_publish_resumes_from_the_recorded_staging(
    monkeypatch, tmp_path,
):
    state = AnalysisState(id="upload-crash-1", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    final_path = _data_path(uploads)
    final_path.parent.mkdir(parents=True)
    record = _crashed_record(
        uploads, final_path, "draft-4-file-a",
        state_name=upload_records.STATE_PUBLISHING,
    )
    staging = Path(record["staging_path"])
    staging.write_bytes(b"payload")
    assert not final_path.exists()

    response = await _upload_data(state, client_upload_id="draft-4-file-a")

    assert response.data["file_id"] == record["file_id"]
    assert final_path.read_bytes() == b"payload"
    assert not staging.exists()
    assert len(state.data_files) == 1
    stored = upload_records.read_record(uploads, "draft-4-file-a")
    assert stored["state"] == upload_records.STATE_PUBLISHED


@pytest.mark.asyncio
async def test_crash_after_publish_before_record_update_is_claimed(
    monkeypatch, tmp_path,
):
    state = AnalysisState(id="upload-crash-2", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    final_path = _data_path(uploads)
    final_path.parent.mkdir(parents=True)
    final_path.write_bytes(b"payload")
    _crashed_record(
        uploads, final_path, "draft-5-file-a",
        state_name=upload_records.STATE_PUBLISHING,
    )

    response = await _upload_data(state, client_upload_id="draft-5-file-a")

    assert response.success is True
    assert final_path.read_bytes() == b"payload"
    assert len(state.data_files) == 1
    assert len(list(uploads.rglob("*.uploading"))) == 0


@pytest.mark.asyncio
async def test_crash_after_publish_before_session_receipt_replays_reference(
    monkeypatch, tmp_path,
):
    state = AnalysisState(id="upload-crash-3", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    final_path = _data_path(uploads)
    final_path.parent.mkdir(parents=True)
    final_path.write_bytes(b"payload")
    record = _crashed_record(
        uploads, final_path, "draft-6-file-a",
        state_name=upload_records.STATE_PUBLISHED,
    )
    assert state.data_files == []

    response = await _upload_data(state, client_upload_id="draft-6-file-a")

    assert response.data["file_id"] == record["file_id"]
    assert [item.id for item in state.data_files] == [record["file_id"]]
    assert final_path.read_bytes() == b"payload"
    assert len(list(uploads.rglob("*"))) >= 1


@pytest.mark.asyncio
async def test_a_name_holding_foreign_bytes_is_never_claimed(
    monkeypatch, tmp_path,
):
    state = AnalysisState(id="upload-foreign-bytes", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    final_path = _data_path(uploads)
    final_path.parent.mkdir(parents=True)
    final_path.write_bytes(b"SOMEONE ELSE")
    _crashed_record(
        uploads, final_path, "draft-7-file-a",
        state_name=upload_records.STATE_PUBLISHING,
    )

    with pytest.raises(HTTPException) as raised:
        await _upload_data(state, client_upload_id="draft-7-file-a")

    assert raised.value.status_code == 409
    assert final_path.read_bytes() == b"SOMEONE ELSE"
    assert state.data_files == []


# --------------------------------------------------------------------------
# Two reference classes
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_data_upload_defers_to_the_answer_when_a_round_is_presented(
    monkeypatch, tmp_path,
):
    state = AnalysisState(
        id="upload-presented-round", user_id="owner",
        status=TaskStatus.WAITING_INPUT,
    )
    _round_presentation(state)
    _configure(monkeypatch, tmp_path, state)

    response = await _upload_data(state)

    assert response.data["answer_attachment_required"] is True
    assert len(state.data_files) == 1
    assert state.pending_uploaded_files == []


@pytest.mark.asyncio
async def test_data_upload_without_a_presentation_keeps_the_compat_pending_row(
    monkeypatch, tmp_path,
):
    state = AnalysisState(
        id="upload-supplementary", user_id="owner",
        status=TaskStatus.WAITING_INPUT,
    )
    _configure(monkeypatch, tmp_path, state)

    response = await _upload_data(state)

    assert response.data["answer_attachment_required"] is False
    assert state.pending_uploaded_files == [{
        "type": "pathology",
        "filename": "sample.csv",
        "id": state.data_files[0].id,
    }]


@pytest.mark.asyncio
async def test_generic_upload_is_never_an_input_and_replays_by_stored_name(
    monkeypatch, tmp_path,
):
    state = AnalysisState(
        id="upload-generic", user_id="owner",
        status=TaskStatus.WAITING_INPUT,
    )
    _round_presentation(state)
    uploads = _configure(monkeypatch, tmp_path, state)

    first = await _upload_generic(state, client_upload_id="draft-8-file-a")
    retry = await _upload_generic(state, client_upload_id="draft-8-file-a")

    assert first.data["filename"] == "notes.txt"
    assert retry.data["filename"] == "notes.txt"
    assert retry.data["replayed"] is True
    assert state.data_files == []
    assert state.pending_uploaded_files == []
    assert len(state.generic_upload_receipts) == 1
    assert (uploads / "files" / "notes.txt").read_bytes() == b"notes"


@pytest.mark.asyncio
async def test_generic_upload_with_changed_bytes_under_the_same_id_conflicts(
    monkeypatch, tmp_path,
):
    state = AnalysisState(id="upload-generic-conflict", user_id="owner")
    _configure(monkeypatch, tmp_path, state)
    await _upload_generic(state, client_upload_id="draft-9-file-a")

    with pytest.raises(HTTPException) as raised:
        await _upload_generic(
            state, client_upload_id="draft-9-file-a", payload=b"changed",
        )

    assert raised.value.status_code == 409
    assert len(state.generic_upload_receipts) == 1


# --------------------------------------------------------------------------
# Record naming and legacy callers
# --------------------------------------------------------------------------


def test_record_paths_are_server_derived_and_cannot_escape(tmp_path):
    root = tmp_path / "uploads"
    with pytest.raises(upload_records.UploadRecordError):
        upload_records.normalize_client_upload_id("../../etc/passwd")

    path = upload_records.record_path(root, "draft-1-file-a")
    assert path.parent == upload_records.record_dir(root)
    assert "draft-1-file-a" not in path.name
    assert upload_records.record_path(root, "draft-1-file-a") == path
    assert upload_records.record_path(
        root, "draft-1-file-b",
    ) != path


@pytest.mark.asyncio
async def test_legacy_callers_without_an_id_keep_the_409_and_write_no_record(
    monkeypatch, tmp_path,
):
    state = AnalysisState(id="upload-legacy", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)

    await _upload_data(state)
    with pytest.raises(HTTPException) as raised:
        await _upload_data(state)

    assert raised.value.status_code == 409
    assert len(state.data_files) == 1
    assert not upload_records.record_dir(uploads).exists()


@pytest.mark.asyncio
async def test_chunked_completion_claims_the_name_before_assembling(
    monkeypatch, tmp_path,
):
    """A second chunked id cannot take a name the first one already owns."""
    from backend.utils.upload import ChunkedUploadManager

    session_id = "chunked-claim"
    manager = ChunkedUploadManager(tmp_path / "chunks", chunk_size=4)

    async def ready() -> str:
        upload_id = await manager.init_upload(
            session_id, "counts.bin", 4, 1, "biochemistry",
        )
        result = await manager.save_chunk(
            upload_id, 0, b"data", session_id=session_id,
        )
        assert result["success"] is True
        return upload_id

    state = AnalysisState(id=session_id, user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)
    monkeypatch.setattr("backend.services.upload.upload_manager", manager)
    monkeypatch.setattr(upload_routes, "assert_generation_writable", lambda *_: None)

    first_id = await ready()
    response = await upload_routes.complete_chunked_upload(
        session_id, first_id, _request(), group=None,
    )
    final = uploads / "biochemistry" / "counts.bin"
    assert response.success is True
    assert final.read_bytes() == b"data"
    record = upload_records.read_record(uploads, f"chunk:{first_id}")
    assert record["state"] == upload_records.STATE_PUBLISHED

    second_id = await ready()
    with pytest.raises(HTTPException) as raised:
        await upload_routes.complete_chunked_upload(
            session_id, second_id, _request(), group=None,
        )

    assert raised.value.status_code == 409
    assert final.read_bytes() == b"data"
    assert len(state.data_files) == 1
    assert manager._get_upload_meta_path(second_id).is_file()


@pytest.mark.asyncio
async def test_publish_failure_keeps_the_record_for_the_next_retry(
    monkeypatch, tmp_path,
):
    """A crash between "record written" and "bytes published" is recoverable."""
    state = AnalysisState(id="upload-publish-crash", user_id="owner")
    uploads = _configure(monkeypatch, tmp_path, state)

    async def crash(*_args, **_kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(upload_routes, "_publish_upload_staging", crash)
    with pytest.raises(asyncio.CancelledError):
        await _upload_data(state, client_upload_id="draft-10-file-a")

    record = upload_records.read_record(uploads, "draft-10-file-a")
    assert record is not None
    assert record["state"] == upload_records.STATE_PUBLISHING
    assert not _data_path(uploads).exists()

    monkeypatch.undo()
    _configure(monkeypatch, tmp_path, state)
    response = await _upload_data(state, client_upload_id="draft-10-file-a")
    assert response.success is True
    assert _data_path(uploads).read_bytes() == b"payload"
