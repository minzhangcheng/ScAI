"""Pytest bootstrap loaded before conftest and test-module imports.

``backend/tests/pytest.ini`` adds this module with ``-p`` so the writable
``SCAI_DATA_DIR`` guard runs before ``backend/config/_config.py`` resolves the
directory at import time. Keeping it outside the ``backend`` package avoids the
package's own import-time config load.
"""

import os
import sys
import tempfile

_DEFAULT_DATA_DIR = "/tmp/scai_test_data"


def _is_writable_data_dir(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".scai_write_probe")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write("ok")
        os.remove(probe)
        return True
    except OSError:
        return False


def _ensure_writable_data_dir() -> None:
    preset = os.environ.get("SCAI_DATA_DIR")
    if preset:
        if _is_writable_data_dir(preset):
            return
        fallback = tempfile.mkdtemp(prefix="scai_test_data_")
        print(
            f"[conftest] SCAI_DATA_DIR={preset!r} is not writable; "
            f"using isolated {fallback}",
            file=sys.stderr,
        )
        os.environ["SCAI_DATA_DIR"] = fallback
        return
    os.environ["SCAI_DATA_DIR"] = _DEFAULT_DATA_DIR
    if not _is_writable_data_dir(_DEFAULT_DATA_DIR):
        os.environ["SCAI_DATA_DIR"] = tempfile.mkdtemp(prefix="scai_test_data_")


_ensure_writable_data_dir()
