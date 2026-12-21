"""Contracts for native-crash traceback logging."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import stat
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_native_crash_writes_python_stacks_to_faulthandler_log(tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    code = f"""
import faulthandler
import resource
import sys

sys.path.insert(0, {str(REPO_ROOT)!r})
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
from pathlib import Path
from backend.utils.faulthandler_log import enable_faulthandler_log

assert enable_faulthandler_log(Path({str(log_dir)!r})) is not None
faulthandler._sigsegv()
"""
    env = os.environ.copy()
    env["SCAI_DATA_DIR"] = str(tmp_path / "data")
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert completed.returncode == -int(signal.SIGSEGV), completed.stderr
    log = log_dir / "faulthandler.log"
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    text = log.read_text(encoding="utf-8")
    assert "Fatal Python error: Segmentation fault" in text
    assert "Current thread" in text


def test_unusable_log_directory_does_not_prevent_startup(tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("occupied", encoding="utf-8")

    sys.path.insert(0, str(REPO_ROOT))
    try:
        from backend.utils.faulthandler_log import enable_faulthandler_log
    finally:
        sys.path.remove(str(REPO_ROOT))

    assert enable_faulthandler_log(blocker) is None
