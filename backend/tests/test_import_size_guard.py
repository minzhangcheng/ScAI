"""S3: inline import (zip/json) must be size-capped to prevent OOM.

Inline read_capped() was removed when the import route switched to raw
octet-stream streaming. The size cap is now enforced during streaming inside
``import_state``. ``check_inline_import_size`` is still used as the fast-reject
Content-Length pre-check before reading the body.
"""
import io
import uuid
import zipfile

import pytest
from fastapi import HTTPException

from backend.routes.export_import import (
    MAX_INLINE_IMPORT_BYTES,
    check_inline_import_size,
)


def _zip_bytes(entries):
    """Build an ordinary small ZIP from (name, payload) pairs."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, payload in entries:
            zf.writestr(name, payload)
    return buffer.getvalue()


def _import_bindings(allocated_id=None):
    class _Bindings:
        def __init__(self):
            self.allocated = False
            self.cleaned = "not-called"

        def _allocate_import_session_id(self, *_args):
            self.allocated = True
            if allocated_id is None:
                raise AssertionError("must not allocate")
            return allocated_id

        def _cleanup_partial_session(self, session_id):
            self.cleaned = session_id

    return _Bindings()


def test_size_check_passes_under_limit():
    check_inline_import_size(1024, max_bytes=2048)  # no raise


def test_size_check_rejects_over_limit():
    with pytest.raises(HTTPException) as exc:
        check_inline_import_size(4096, max_bytes=2048)
    assert exc.value.status_code == 413


def test_size_check_allows_missing_content_length():
    check_inline_import_size(None, max_bytes=2048)  # no raise — fall through to capped read


def test_max_inline_import_bytes_constant_exposed():
    # Other code (tests, callers) imports this constant; pin that it stays an int >0.
    assert isinstance(MAX_INLINE_IMPORT_BYTES, int) and MAX_INLINE_IMPORT_BYTES > 0


# --- Legacy ZIP: expanded-size guards --------------------------------------


def test_zip_expanded_limits_are_named_constants():
    from backend.routes.export_import_parts import import_zip as zip_import

    assert zip_import.MAX_ZIP_MEMBER_EXPANDED_BYTES == 1024 ** 3
    assert zip_import.MAX_ZIP_AGGREGATE_EXPANDED_BYTES == 4 * 1024 ** 3
    assert zip_import.MAX_ZIP_SESSION_JSON_BYTES == 100 * 1024 * 1024
    assert (
        zip_import.MAX_ZIP_MEMBER_EXPANDED_BYTES
        < zip_import.MAX_ZIP_AGGREGATE_EXPANDED_BYTES
    )


def test_zip_declared_preflight_rejects_before_allocating(monkeypatch):
    """Declared aggregate and state limits are checked before any allocation."""
    from backend.routes.export_import_parts import import_zip as zip_import

    session_id = str(uuid.uuid4())
    payload = _zip_bytes([
        (f"{session_id}/state.json", b"{}"),
        (f"{session_id}/workspace/{session_id}/data.bin", b"abcd"),
    ])

    # Declared total is 2 + 4 = 6; 5 is one byte short.
    monkeypatch.setattr(zip_import, "MAX_ZIP_AGGREGATE_EXPANDED_BYTES", 5)
    bindings = _import_bindings()
    with pytest.raises(HTTPException) as exc:
        zip_import.import_zip(payload, "owner", bindings=bindings)
    assert exc.value.status_code == 413
    assert bindings.allocated is False and bindings.cleaned is None

    # Exactly 6 is allowed; state.json then fails its own tighter limit.
    monkeypatch.setattr(zip_import, "MAX_ZIP_AGGREGATE_EXPANDED_BYTES", 6)
    monkeypatch.setattr(zip_import, "MAX_ZIP_SESSION_JSON_BYTES", 1)
    bindings = _import_bindings()
    with pytest.raises(HTTPException) as exc:
        zip_import.import_zip(payload, "owner", bindings=bindings)
    assert exc.value.status_code == 413
    assert bindings.allocated is False and bindings.cleaned is None


def test_zip_member_read_and_copy_share_exact_boundary(tmp_path):
    from backend.routes.export_import_parts import import_zip as zip_import

    payload = _zip_bytes([("sid/data.bin", b"abcd")])
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        info = zf.getinfo("sid/data.bin")
        budget = zip_import._ZipExpandedBudget(aggregate_limit=1024)
        assert zip_import._read_zip_member(zf, info, budget, max_bytes=4) == b"abcd"
        assert budget.expanded == 4

        budget = zip_import._ZipExpandedBudget(aggregate_limit=1024)
        dest = tmp_path / "exact" / "data.bin"
        zip_import._copy_zip_member(zf, info, dest, budget, max_bytes=4)
        assert dest.read_bytes() == b"abcd" and budget.expanded == 4

        with pytest.raises(HTTPException) as read_exc:
            zip_import._read_zip_member(
                zf, info, zip_import._ZipExpandedBudget(aggregate_limit=1024),
                max_bytes=3,
            )
        over_dest = tmp_path / "over" / "data.bin"
        with pytest.raises(HTTPException) as copy_exc:
            zip_import._copy_zip_member(
                zf, info, over_dest,
                zip_import._ZipExpandedBudget(aggregate_limit=1024), max_bytes=3,
            )
    assert read_exc.value.status_code == copy_exc.value.status_code == 413
    assert not over_dest.parent.exists(), "declared oversize must not allocate"


def test_zip_bounded_copy_checks_actual_bytes_before_writing(tmp_path):
    """A member cannot hide extra inflated bytes behind a small header."""
    from backend.routes.export_import_parts import import_zip as zip_import

    class _LyingInfo:
        filename = "sid/data.bin"
        file_size = 1

    class _Zip:
        def open(self, _info):
            return io.BytesIO(b"abcd")

    budget = zip_import._ZipExpandedBudget(aggregate_limit=1024)
    dest = tmp_path / "actual" / "data.bin"
    with pytest.raises(HTTPException) as exc:
        zip_import._copy_zip_member(
            _Zip(), _LyingInfo(), dest, budget, max_bytes=3,
        )
    assert exc.value.status_code == 413
    assert budget.expanded == 4
    assert dest.read_bytes() == b"", "the over-limit chunk is never written"


def test_zip_aggregate_budget_is_shared_across_members(tmp_path):
    from backend.routes.export_import_parts import import_zip as zip_import

    payload = _zip_bytes([("sid/a.bin", b"abc"), ("sid/b.bin", b"def")])
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        budget = zip_import._ZipExpandedBudget(aggregate_limit=6)
        for name in ("a.bin", "b.bin"):
            zip_import._copy_zip_member(
                zf, zf.getinfo(f"sid/{name}"), tmp_path / "exact" / name,
                budget, max_bytes=1024,
            )
        assert budget.expanded == 6

        budget = zip_import._ZipExpandedBudget(aggregate_limit=5)
        zip_import._copy_zip_member(
            zf, zf.getinfo("sid/a.bin"), tmp_path / "over" / "a.bin",
            budget, max_bytes=1024,
        )
        with pytest.raises(HTTPException) as exc:
            zip_import._copy_zip_member(
                zf, zf.getinfo("sid/b.bin"), tmp_path / "over" / "b.bin",
                budget, max_bytes=1024,
            )
    assert exc.value.status_code == 413
    assert budget.expanded == 6


def test_import_zip_handles_duplicate_member_names_truthfully():
    """Exporter duplicates are collapsed; conflicting duplicates are refused."""
    from backend.routes.export_import_parts import import_zip as zip_import

    session_id = str(uuid.uuid4())
    identical = _zip_bytes([
        (f"{session_id}/state.json", b"{}"),
        (f"{session_id}/state.json", b"{}"),
    ])
    with zipfile.ZipFile(io.BytesIO(identical)) as zf:
        infos = zip_import._unique_zip_member_infos(zf)
    assert list(infos) == [f"{session_id}/state.json"]

    ambiguous = _zip_bytes([
        (f"{session_id}/state.json", b"{}"),
        (f"{session_id}/state.json", b"[]"),
    ])
    bindings = _import_bindings()
    with pytest.raises(HTTPException) as exc:
        zip_import.import_zip(ambiguous, "owner", bindings=bindings)
    assert exc.value.status_code == 400
    assert "ambiguous duplicate" in str(exc.value.detail).lower()
    assert bindings.cleaned is None


def test_import_zip_cleans_up_when_failure_follows_allocation():
    from backend.routes.export_import_parts import import_zip as zip_import

    session_id = str(uuid.uuid4())
    payload = _zip_bytes([(f"{session_id}/state.json", b"\xff")])
    bindings = _import_bindings(allocated_id=session_id)
    with pytest.raises(UnicodeDecodeError):
        zip_import.import_zip(payload, "owner", bindings=bindings)
    assert bindings.cleaned == session_id
