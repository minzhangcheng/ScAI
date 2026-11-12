"""Known execution-output warnings surfaced to the agent and Supervisor."""
from __future__ import annotations

import re
from typing import Iterable, List

MAX_WARNINGS = 3
MAX_WARNING_CHARS = 300

_PATTERNS = (
    re.compile(r".*already\s+log[-\s]?transformed.*", re.IGNORECASE),
)


def known_execution_warnings(output: str) -> List[str]:
    found: List[str] = []
    seen = set()
    for line in str(output or "").splitlines():
        for pattern in _PATTERNS:
            if not pattern.search(line):
                continue
            text = " ".join(line.strip().split())[:MAX_WARNING_CHARS]
            if text and text not in seen:
                seen.add(text)
                found.append(text)
            break
        if len(found) >= MAX_WARNINGS:
            break
    return found
