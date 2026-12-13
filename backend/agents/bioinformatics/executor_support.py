"""Small shared helpers for autonomous executor setup."""
from __future__ import annotations

from ...services import plan_runtime


def active_plan_id(state) -> str | None:
    return plan_runtime.execution_plan_id(state)
