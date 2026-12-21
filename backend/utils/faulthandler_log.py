"""Persist Python thread stacks when the server dies from a native signal."""

from __future__ import annotations

import faulthandler
import logging
import os
from pathlib import Path
from typing import TextIO

from backend.config import LOG_DIR


logger = logging.getLogger(__name__)
_stream: TextIO | None = None


def enable_faulthandler_log(directory: Path | str | None = None) -> Path | None:
    """Direct faulthandler into ``logs/faulthandler.log`` (default ``/data/logs``).

    The opened stream stays referenced for the process lifetime so the
    faulthandler output remains writable. Startup continues when the log
    cannot be opened; the warning is emitted through the normal logger.
    """
    global _stream
    log_dir = Path(directory) if directory is not None else LOG_DIR
    path = log_dir / "faulthandler.log"
    try:
        log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if _stream is not None:
            faulthandler.disable()
            _stream.close()
            _stream = None
        stream = path.open("a", encoding="utf-8", buffering=1)
        try:
            os.chmod(path, 0o600)
            faulthandler.enable(file=stream, all_threads=True)
        except Exception:
            stream.close()
            raise
        _stream = stream
        return path
    except Exception:
        logger.warning("Failed to enable faulthandler log at %s", path, exc_info=True)
        return None
