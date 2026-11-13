"""Host-owned text-plan access.

The canonical scientific content of an analysis plan is a non-empty text
document.  Markdown is preferred presentation, but headings, numbering, tables
and section order are optional; this module never validates plan prose against a
scientific schema.
"""
from __future__ import annotations

from typing import Any, Optional

DEFAULT_PLAN_PROMPT_MAX_CHARS = 24_000


def plan_body(plan: Any) -> str:
    """Return the canonical text body, stripped."""
    return str(getattr(plan, "body", "") or "").strip()


def is_text_plan(plan: Any) -> bool:
    """Whether ``plan`` carries the canonical non-empty text document."""
    return bool(plan is not None and plan_body(plan))


def plan_has_content(plan: Any) -> bool:
    """Technical presence check; empty model output is never a plan."""
    return bool(plan is not None and plan_body(plan))


def is_approved_text_plan(plan: Any) -> bool:
    """Whether a text plan is approved and readable enough to bind host work."""
    return bool(
        is_text_plan(plan)
        and str(getattr(plan, "status", "") or "") == "approved"
    )


def plan_text(plan: Any, *, max_chars: Optional[int] = None) -> str:
    """Return the readable complete plan for prompts, reports and review."""
    text = plan_body(plan)
    if max_chars is not None and max_chars >= 0 and len(text) > max_chars:
        return text[: max(0, max_chars - 1)].rstrip() + "…"
    return text


def structured_payload_as_text(payload: dict) -> str:
    """Render a tolerated legacy JSON plan payload as one plan document.

    This is the single structured-to-text renderer retained for tolerated JSON
    envelopes and historical report fallbacks.  It is never used for control.
    """
    payload = payload if isinstance(payload, dict) else {}
    lines = ["# Analysis Plan"]
    overview = str(payload.get("overview") or "").strip()
    if overview:
        lines += ["", "## Overview", "", overview]
    raw_steps = payload.get("steps") or []
    if raw_steps:
        lines += ["", "## Steps", ""]
        for index, step in enumerate(raw_steps, start=1):
            if not isinstance(step, dict):
                continue
            step_id = step.get("id", index)
            title = str(step.get("title") or f"Step {step_id}").strip()
            lines.append(f"### Step {step_id}: {title}")
            for label, key in (
                ("Method", "method"),
                ("Input", "input"),
                ("Expected output", "expected_output"),
                ("Rationale", "rationale"),
            ):
                value = str(step.get(key) or "").strip()
                if value:
                    lines.append(f"- **{label}**: {value}")
            requirements = step.get("figure_requirements") or []
            if requirements:
                lines.append("- **Figure requirements**:")
                for requirement in requirements:
                    if isinstance(requirement, dict):
                        figure_type = str(requirement.get("figure_type") or "other")
                        description = str(requirement.get("description") or "")
                        minimum = requirement.get("minimum_count", 1)
                        lines.append(
                            f"  - {figure_type} x{minimum}"
                            + (f": {description}" if description else "")
                        )
                    else:
                        lines.append(f"  - {requirement}")
            if step.get("depends_on"):
                lines.append(
                    "- **Depends on**: "
                    + ", ".join(str(item) for item in step.get("depends_on") or [])
                )
            lines.append("")
    decisions = [
        str(item).strip()
        for item in payload.get("key_decision_points") or []
        if str(item).strip()
    ]
    if decisions:
        lines += ["## Key Decision Points", ""]
        lines.extend(f"- {item}" for item in decisions)
    runtime = str(payload.get("expected_runtime") or "").strip()
    if runtime:
        lines += ["", f"Expected runtime: {runtime}"]
    return "\n".join(lines).strip()


def legacy_plan_text(plan: Any, *, max_chars: Optional[int] = None) -> str:
    """Render a historical structured plan for read-only report/export readers."""
    text = plan_text(plan, max_chars=max_chars)
    if text:
        return text
    if plan is not None:
        dumper = getattr(plan, "model_dump", None)
        if callable(dumper):
            try:
                payload = dumper(mode="json")
            except Exception:
                payload = {}
            if isinstance(payload, dict):
                rendered = structured_payload_as_text(payload)
                if max_chars is not None and len(rendered) > max_chars:
                    return rendered[: max(0, max_chars - 1)].rstrip() + "…"
                return rendered
    return ""


def derive_overview(body: str, *, max_chars: int = 400) -> str:
    """Extract a short human-readable overview for display only."""
    text = str(body or "").strip()
    if not text:
        return ""
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("#").strip()
        if line and not line.startswith(("-", "*", "|", ">", "```")):
            return line[:max_chars]
    return " ".join(text.split())[:max_chars]
