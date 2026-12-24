"""Shared timestamp parsing and UTC normalization.

Runtime-persistence records and recovered checkpoint pairs compare wall-clock
strings written by earlier builds. Today's records carry an offset; older
records are naive and were written in the process's local zone. Keeping both
interpretations in one module stops the recovery and save-cadence paths from
drifting apart.
"""
from __future__ import annotations

from datetime import datetime, timezone


def as_utc(value: datetime) -> datetime:
    """Interpret a legacy naive timestamp in the local zone, then normalize."""
    if value.tzinfo is None:
        value = value.astimezone()
    return value.astimezone(timezone.utc)


def parse_iso_datetime(raw: object) -> datetime | None:
    """Parse an ISO-8601 timestamp string; unreadable values return None.

    A naive result is returned as-is. Callers comparing instants pass it
    through :func:`as_utc`, or use ``.timestamp()``, which resolves the same
    local zone.
    """
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None
