"""Pure bounded serialization for cache and review payloads."""
from __future__ import annotations

from typing import Any


def serialize_review_record(value: Any) -> Any:
    """Recursively convert Pydantic/datetime payloads into replayable JSON data."""
    if isinstance(value, dict):
        return {
            str(key): serialize_review_record(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [serialize_review_record(item) for item in value]
    dumper = getattr(value, "model_dump", None)
    if callable(dumper):
        try:
            return serialize_review_record(dumper(mode="json"))
        except Exception:
            try:
                return serialize_review_record(dumper())
            except Exception:
                return None
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
