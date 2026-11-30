"""Bound the Supervisor input without removing review targets or source identities."""
import json
from collections import Counter
from typing import Any


def compact_review_material(payload: dict, limit: int = 60_000) -> str | None:
    def encode(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)

    original = encode(payload)
    if len(original) <= limit:
        return original

    descriptions = {"description", "reasoning", "rationale", "summary", "notes"}
    counts = Counter()

    def collect(value, field=""):
        if isinstance(value, dict):
            for key, item in value.items():
                collect(item, key)
        elif isinstance(value, list):
            for item in value:
                collect(item, field)
        elif field in descriptions and isinstance(value, str) and len(value) > 160:
            counts[value] += 1

    collect(payload)
    references = {value: f"d{i}" for i, (value, count) in enumerate(counts.items()) if count > 1}

    # A shared description may fit in full once duplicate copies are removed.
    for width in (None, 1600, 420, 120):
        shortened = False

        def shorten(text):
            nonlocal shortened
            if width is None or len(text) <= width:
                return text
            shortened = True
            return text[:width // 2] + " […] " + text[-width // 2:]

        def compact(value, field=""):
            if isinstance(value, dict):
                return {key: compact(item, key) for key, item in value.items()}
            if isinstance(value, list):
                return [compact(item, field) for item in value]
            if field in descriptions and isinstance(value, str):
                if value in references:
                    return {"description_ref": references[value]}
                return shorten(value)
            return value

        material = {"material": compact(payload),
                    "description_refs": {ref: shorten(text) for text, ref in references.items()}}
        material["descriptions_shortened"] = shortened
        serialized = encode(material)
        if len(serialized) <= limit:
            return serialized
    return None


def completion_truncated(response: Any) -> bool | None:
    """Report only stop reasons the provider explicitly supplied."""
    def get(value, key):
        return value.get(key) if isinstance(value, dict) else getattr(value, key, None)

    raw = get(response, "raw_response")
    choices = get(raw, "choices") or []
    reason = (get(choices[0], "finish_reason") if choices else None) or get(raw, "stop_reason")
    details = get(response, "incomplete_details") or get(raw, "incomplete_details")
    reason = get(details, "reason") or reason
    if reason in {"length", "max_tokens", "max_output_tokens"}:
        return True
    if reason in {"stop", "end_turn", "stop_sequence", "tool_use"}:
        return False
    if reason is None and (get(response, "status") or get(raw, "status")) == "completed":
        return False
    return None
