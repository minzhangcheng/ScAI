"""Serialization of the server-owned HITL gate deadline."""
from __future__ import annotations

from datetime import datetime


def format_gate_deadline(value: object) -> str | None:
    """Return the wire format for a gate deadline, or None when unarmed.

    Clients count down against an ISO-8601 string. Naive and timezone-aware
    datetimes both serialize through ``datetime.isoformat``; a missing or
    otherwise unset deadline publishes as None.
    """
    if isinstance(value, datetime):
        return value.isoformat()
    return None
