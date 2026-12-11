"""Legacy-session detection and run gating.

Sessions created by an older ScAI version predate the text-plan workflow
contract.  They remain viewable, exportable and deletable, but they cannot be
continued or re-run: the run entry points fail closed through
``assert_session_runnable``.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

from backend.models.schemas import AnalysisState
from backend.services.legacy_state_sanitizer import RecoveryBlockedError

# First application version whose sessions support the text-plan workflow.
TEXT_PLAN_MIN_VERSION: Tuple[int, int, int] = (0, 69, 2)

LEGACY_READ_ONLY_MESSAGE = (
    "LEGACY_READ_ONLY: This session was created by an older ScAI version and "
    "can only be viewed, exported or deleted."
)

_VERSION_RE = re.compile(r"^([0-9]+)\.([0-9]+)\.([0-9]+)$")


def parse_version(value: Optional[str]) -> Optional[Tuple[int, int, int]]:
    """Parse a strict ``X.Y.Z`` version string; return None when unparseable."""
    if not isinstance(value, str):
        return None
    match = _VERSION_RE.fullmatch(value)
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def is_legacy_session(state: AnalysisState) -> bool:
    """Whether the session predates the text-plan contract (read-only)."""
    version = (
        getattr(state, "restore_source_scai_version", None)
        or getattr(state, "scai_version", None)
    )
    parsed = parse_version(version)
    return parsed is None or parsed < TEXT_PLAN_MIN_VERSION


class LegacySessionReadOnlyError(RecoveryBlockedError):
    """A legacy session attempted an operation that requires a runnable session."""


def assert_session_runnable(state: AnalysisState) -> None:
    """Fail closed when a legacy session attempts to run, resume or continue."""
    if is_legacy_session(state):
        raise LegacySessionReadOnlyError(LEGACY_READ_ONLY_MESSAGE)
