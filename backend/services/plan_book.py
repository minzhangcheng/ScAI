"""Mechanical plan-book operations on living Markdown plan documents (0.69.x).

The host only performs mechanical text operations here; it never judges plan
content. This module is the single writer of ``PlanDoc.markdown``. Rendered
files under ``<session>/plans/`` are projections that are never read back.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Dict, List, Literal, Optional, Sequence, Set, Tuple

from backend.config import get_session_plans
from backend.models.schemas import (
    AnalysisState,
    PlanDoc,
    PlanDocStage,
    PlanRevision,
    PlanStepTick,
)
from backend.utils.files import atomic_write_text

logger = logging.getLogger(__name__)

MAX_PLAN_CHARS = 40_000
MAX_SUMMARY_CHARS = 300
HISTORY_RESULT_CHARS = 120
#: Character budget for the recorded-plan history injected into PI prompts.
PROMPT_HISTORY_BUDGET_CHARS = 6_000
#: Character budget for the recorded-plan history injected into chat context.
CHAT_HISTORY_BUDGET_CHARS = 4_000
#: One-paragraph note explaining how to read the recorded-plan history.
PLAN_HISTORY_NOTE = (
    "Plans recorded in this session, oldest first. Ticked steps were executed "
    "and carry the executor's result line; unticked steps were not run. Treat "
    "this as read-only context."
)
PLAN_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
#: File stems owned by the plan render itself; a plan may never claim them.
RESERVED_PLAN_KEYS = frozenset({"index", "analysis-record"})

_TRUNCATION_NOTE = "_(Plan text truncated by host at 40000 characters.)_"


def is_safe_plan_key(key: str) -> bool:
    """Whether ``key`` may name a plan projection file.

    Safe keys match ``PLAN_KEY_RE`` and never collide with the index or the
    analysis record written next to the plan files.
    """
    return bool(PLAN_KEY_RE.fullmatch(key)) and key not in RESERVED_PLAN_KEYS

#: Steps headers accepted from the LLM: ATX levels 1-3 or bold text. The
#: matched line is rewritten to the canonical ``## Steps`` header.
STEPS_HEADER_RE = re.compile(
    r"^(?:#{1,3}\s+steps|\*\*steps:?\*\*)\s*:?\s*$", re.IGNORECASE
)
#: LLM-authored revision log header that the host always strips.
REVISIONS_HEADER_RE = re.compile(r"^##\s+revisions\s*:?\s*$", re.IGNORECASE)

# A revisions section ends at the next level-1 or level-2 heading (or EOF).
_SECTION_HEADING_RE = re.compile(r"^#{1,2}\s")
# Any ATX heading; the captured hashes give its level for section boundaries.
_ANY_HEADING_RE = re.compile(r"^(?P<hashes>#{1,6})\s")
# Any top-level list item (used to decide where the steps section starts).
_TOP_LEVEL_ITEM_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
# Top-level list item, optionally carrying a checkbox and/or a step number.
_LIST_ITEM_RE = re.compile(
    r"^(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s*)?(?:\d+[.)]\s+)?(?P<title>.*)$"
)
# Canonical step line: ``- [ ] 1. Title``.
_STEP_LINE_RE = re.compile(r"^- \[([ xX])\] (\d+)\. ?(.*)$")


class PlanBookError(ValueError):
    """A plan-book operation that the host refuses for mechanical reasons.

    The message is forwarded verbatim to the LLM, so every raise site must say
    what the caller should do next (for example: re-read the plan, then retry
    with an existing step number).
    """


@dataclass(frozen=True)
class PlanStepView:
    """One parsed step, including every markdown line that belongs to it."""

    number: int
    checked: bool
    title: str
    lines: Tuple[str, ...]


def _as_lines(text: str) -> List[str]:
    """Normalize CRLF/CR newlines and split ``text`` into lines."""
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


_FENCE_OPEN_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)$")
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})[ \t]*$")


@dataclass(frozen=True)
class _FenceBlock:
    """One paired code-fence block, with the indexes of its delimiter lines."""

    open: int
    close: int
    info: str


@dataclass(frozen=True)
class _FenceScan:
    """Fence structure of a line sequence.

    ``fenced`` flags every delimiter and content line, ``blocks`` lists the
    paired blocks, and ``dangling`` holds the indexes of opening delimiters
    that never close.
    """

    fenced: List[bool]
    blocks: List[_FenceBlock]
    dangling: List[int]


def _is_fence_close(line: str, marker: str) -> bool:
    """Whether ``line`` closes a fence opened with ``marker``."""
    match = _FENCE_CLOSE_RE.match(line)
    return (
        match is not None
        and match.group("fence")[0] == marker[0]
        and len(match.group("fence")) >= len(marker)
    )


def _find_fence_close(lines: Sequence[str], start: int, marker: str) -> Optional[int]:
    """Index of the first line at or after ``start`` that closes ``marker``."""
    for index in range(start, len(lines)):
        if _is_fence_close(lines[index], marker):
            return index
    return None


def _scan_fences(lines: Sequence[str]) -> _FenceScan:
    """Scan ``lines`` for code fences, pairing openers with their first closer.

    A delimiter has at most three leading spaces followed by at least three
    backticks or tildes. An opening fence may carry an info string; a backtick
    opener's info string must not contain a backtick. A closing line must use
    the same delimiter character, be no shorter than the opener, and hold only
    whitespace after the delimiter. An opener with no closer is reported as
    dangling and is not treated as fenced; scanning resumes on the next line.
    """
    fenced = [False] * len(lines)
    blocks: List[_FenceBlock] = []
    dangling: List[int] = []
    index = 0
    while index < len(lines):
        match = _FENCE_OPEN_RE.match(lines[index])
        if match is None or (
            match.group("fence")[0] == "`" and "`" in match.group("info")
        ):
            index += 1
            continue
        marker = match.group("fence")
        close = _find_fence_close(lines, index + 1, marker)
        if close is None:
            dangling.append(index)
            index += 1
            continue
        for fenced_index in range(index, close + 1):
            fenced[fenced_index] = True
        blocks.append(
            _FenceBlock(open=index, close=close, info=match.group("info").strip())
        )
        index = close + 1
    return _FenceScan(fenced=fenced, blocks=blocks, dangling=dangling)


def _unwrap_plan_fence(lines: List[str]) -> List[str]:
    """Unwrap a code fence that wraps a whole plan proposal.

    Plan prose may arrive enclosed in one outer fence (optionally tagged
    ``markdown``/``md``). A fence is only unwrapped when no unfenced line looks
    like plan structure (a steps header or a top-level list item), so example
    blocks embedded in a real plan are kept as-is. The first eligible block
    whose content holds plan structure is unwrapped; text after it (typically
    chatter) is dropped and text before it is kept.
    """
    scan = _scan_fences(lines)
    for index, line in enumerate(lines):
        if scan.fenced[index]:
            continue
        if STEPS_HEADER_RE.match(line) or _TOP_LEVEL_ITEM_RE.match(line):
            return lines
    for block in scan.blocks:
        if block.info.strip().lower() not in ("", "markdown", "md"):
            continue
        content = lines[block.open + 1:block.close]
        if any(
            STEPS_HEADER_RE.match(line) or _TOP_LEVEL_ITEM_RE.match(line)
            for line in content
        ):
            return lines[:block.open] + content
    return lines


def _drop_revisions_sections(text: str) -> str:
    """Remove every unfenced ``## Revisions`` section, header included.

    A fenced example of a revisions section is document content, not a section
    to strip, so fence delimiters and their content are skipped.
    """
    lines = text.split("\n")
    fenced = _scan_fences(lines).fenced
    kept: List[str] = []
    index = 0
    while index < len(lines):
        if not fenced[index] and REVISIONS_HEADER_RE.match(lines[index]):
            index += 1
            while index < len(lines) and not (
                not fenced[index] and _SECTION_HEADING_RE.match(lines[index])
            ):
                index += 1
            continue
        kept.append(lines[index])
        index += 1
    return "\n".join(kept)


def _find_steps_header(lines: List[str]) -> Optional[int]:
    """Index of the first unfenced steps header of any supported variant."""
    fenced = _scan_fences(lines).fenced
    for index, line in enumerate(lines):
        if not fenced[index] and STEPS_HEADER_RE.match(line):
            return index
    return None


def _steps_header_level(line: str) -> int:
    """Level of a matched steps header; the bold form counts as level 2.

    ``line`` must already match ``STEPS_HEADER_RE``. ATX headers report their
    ``#`` count; a bold header has no hashes and behaves like ``## Steps``.
    """
    hashes = len(line) - len(line.lstrip("#"))
    return hashes if hashes else 2


def _steps_section_end(lines: List[str], start: int, level: int) -> int:
    """Index of the first unfenced heading that ends the steps section.

    The steps section runs until the next unfenced heading whose level is at
    most ``max(2, level)`` (or EOF), so subheadings deeper than the section
    header stay inside it. The canonical header is ``## Steps``, hence
    canonical documents only end at level-1 or level-2 headings.
    """
    fenced = _scan_fences(lines).fenced
    limit = max(2, level)
    for index in range(start, len(lines)):
        if fenced[index]:
            continue
        heading = _ANY_HEADING_RE.match(lines[index])
        if heading is not None and len(heading.group("hashes")) <= limit:
            return index
    return len(lines)


def _rewrite_step_lines(body: List[str], *, start: int) -> List[str]:
    """Rewrite the lines of a steps section into canonical host form.

    Fenced code lines are opaque: they are kept byte-for-byte and are never
    promoted to steps, so an example block inside a plan cannot change the
    canonical step list or lose its fence indentation.
    """
    fenced = _scan_fences(body).fenced
    rewritten: List[str] = []
    number = start
    seen_item = False
    for index, line in enumerate(body):
        if fenced[index]:
            rewritten.append(line)
            continue
        item = _LIST_ITEM_RE.match(line)
        if item is not None:
            seen_item = True
            title = item.group("title").strip()
            rewritten.append(f"- [ ] {number}. {title}")
            number += 1
            continue
        if not seen_item:
            # Content before the first list item is kept verbatim.
            rewritten.append(line)
            continue
        if not line.strip() or line[:1] in (" ", "\t"):
            # Blank and indented lines already belong to the step above.
            rewritten.append(line)
            continue
        # A bare continuation line is indented so it belongs to its step.
        rewritten.append("  " + line)
    return rewritten


def _strip_truncation_note(text: str) -> Tuple[str, bool]:
    """Remove the host truncation note from the start of ``text``, if present.

    Returns the remaining text and whether a note was found. Stripping first
    keeps the note itself out of the body-cap measurement and stops notes from
    stacking on repeated normalization.
    """
    if not text.startswith(_TRUNCATION_NOTE):
        return text, False
    return text[len(_TRUNCATION_NOTE):].strip("\n"), True


def _drop_dangling_fence_lines(text: str) -> str:
    """Remove opening fence delimiters that never close.

    A dangling opener is usually an artifact: an LLM opened a fence it never
    closed, or the host truncated the document mid-block. Dropping just the
    delimiter leaves its content readable as plan prose and stops it from
    swallowing the host-appended steps header on re-normalization.
    """
    lines = text.split("\n")
    scan = _scan_fences(lines)
    if not scan.dangling:
        return text
    dangling = set(scan.dangling)
    return "\n".join(
        line for index, line in enumerate(lines) if index not in dangling
    )


def _strip_host_wrappers(text: str) -> Tuple[str, bool]:
    """Remove an outer plan fence and a leading truncation note, in any order.

    A fenced echo of a previously truncated plan carries the note *inside* the
    fence, so a single note-then-fence pass would add a second note on
    re-normalization. Peeling until neither wrapper applies keeps the output
    at exactly one truncation note.
    """
    note_was_present = False
    for _ in range(3):
        changed = False
        stripped, found = _strip_truncation_note(text)
        if found:
            text = stripped
            note_was_present = True
            changed = True
        lines = text.split("\n")
        unwrapped = _unwrap_plan_fence(lines)
        if unwrapped is not lines:
            text = "\n".join(unwrapped)
            changed = True
        if not changed:
            break
    return text, note_was_present


def _finalize_plan_markdown(body: str, *, truncated: bool) -> str:
    """Enforce the body cap on assembled Markdown and emit the note once.

    Step rewriting grows list items (``- a`` -> ``- [ ] 1. a``), so the body is
    re-measured after assembly; an input under the cap can still exceed it.
    """
    body = body.rstrip()
    if len(body) > MAX_PLAN_CHARS:
        logger.warning(
            "Normalized plan markdown exceeded %d characters; truncating.",
            MAX_PLAN_CHARS,
        )
        body = body[:MAX_PLAN_CHARS].rstrip()
        truncated = True
    if truncated:
        body = _TRUNCATION_NOTE + "\n\n" + body
    return body.rstrip() + "\n"


def normalize_plan_markdown(text: str, *, start: int = 1) -> str:
    """Return ``text`` as a canonical host-owned plan document.

    The operation is purely mechanical: newlines are normalized, an outer code
    fence, a previous truncation note and any ``## Revisions`` section are
    removed, oversized text is truncated (never rejected), a recognised
    ``## Steps`` header variant is rewritten to that canonical line (or the
    section is inserted), and every top-level list item becomes
    ``- [ ] {n}. {title}`` starting at ``start``. Fenced code blocks are
    opaque: their bytes are preserved and they are never parsed as plan
    structure. The assembled output is re-checked against ``MAX_PLAN_CHARS``
    because step rewriting expands it; when the host appends its own
    ``## Steps`` header the body is truncated first so the header always
    survives intact.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text, note_was_present = _strip_host_wrappers(text)
    text = _drop_dangling_fence_lines(text)

    truncated = note_was_present or len(text) > MAX_PLAN_CHARS
    if len(text) > MAX_PLAN_CHARS:
        logger.warning("Plan markdown exceeded %d characters; truncating.", MAX_PLAN_CHARS)
        text = text[:MAX_PLAN_CHARS]

    text = _drop_revisions_sections(text)
    lines = text.split("\n")
    fenced = _scan_fences(lines).fenced

    header = _find_steps_header(lines)
    if header is not None:
        body_start = header + 1
        header_level = _steps_header_level(lines[header])
        body_end = _steps_section_end(lines, body_start, header_level)
        # Rewrite the matched variant (``# Steps``/``**Steps:**``/...) in place.
        prefix = lines[:header] + ["## Steps"]
        body = lines[body_start:body_end]
        suffix = lines[body_end:]
    else:
        first_item = next(
            (
                index
                for index, line in enumerate(lines)
                if not fenced[index] and _TOP_LEVEL_ITEM_RE.match(line)
            ),
            None,
        )
        if first_item is None:
            # The host appends the steps header itself: budget the body cap for
            # that suffix so truncation can never clip the header into a
            # dangling fragment.
            appended = "\n\n## Steps"
            budget = MAX_PLAN_CHARS - len(appended)
            if len(text) > budget:
                logger.warning(
                    "Plan markdown exceeded %d characters; truncating.",
                    MAX_PLAN_CHARS,
                )
                text = text[:budget].rstrip()
                truncated = True
            result = text.rstrip() + appended + "\n"
            return _finalize_plan_markdown(result, truncated=truncated)
        body_start = first_item
        # The host inserts ``## Steps``, so the implicit section ends exactly
        # where a canonical level-2 section would.
        body_end = _steps_section_end(lines, body_start, 2)
        insertion = ["## Steps"]
        if first_item > 0 and lines[first_item - 1].strip():
            insertion = ["", "## Steps"]
        prefix = lines[:first_item] + insertion
        body = lines[body_start:body_end]
        suffix = lines[body_end:]

    rewritten = _rewrite_step_lines(body, start=start)
    result = "\n".join(prefix + rewritten + suffix)
    return _finalize_plan_markdown(result, truncated=truncated)


def _steps_section(lines: List[str]) -> Optional[Tuple[int, int]]:
    """Return ``(header_index, end_index)`` of the steps section, if any."""
    header = _find_steps_header(lines)
    if header is None:
        return None
    end = _steps_section_end(lines, header + 1, _steps_header_level(lines[header]))
    return header, end


def _step_line_ranges_in(lines: List[str]) -> List[Tuple[int, int]]:
    """Return ``(start, end)`` line ranges (end exclusive) for each step."""
    section = _steps_section(lines)
    if section is None:
        return []
    header, end = section
    fenced = _scan_fences(lines).fenced
    starts = [
        index
        for index in range(header + 1, end)
        if not fenced[index] and _STEP_LINE_RE.match(lines[index])
    ]
    ranges: List[Tuple[int, int]] = []
    for position, step_start in enumerate(starts):
        step_end = starts[position + 1] if position + 1 < len(starts) else end
        while step_end > step_start + 1 and not lines[step_end - 1].strip():
            step_end -= 1
        ranges.append((step_start, step_end))
    return ranges


def parse_steps(markdown: str) -> List[PlanStepView]:
    """Parse the canonical steps of ``markdown`` into ``PlanStepView`` objects."""
    lines = _as_lines(markdown)
    steps: List[PlanStepView] = []
    for step_start, step_end in _step_line_ranges_in(lines):
        match = _STEP_LINE_RE.match(lines[step_start])
        if match is None:  # defensive: ranges only point at step lines
            continue
        steps.append(
            PlanStepView(
                number=int(match.group(2)),
                checked=match.group(1).lower() == "x",
                title=match.group(3).strip(),
                lines=tuple(lines[step_start:step_end]),
            )
        )
    return steps


def markdown_has_steps(text: str) -> bool:
    """Return whether ``text`` normalizes to at least one checklist step.

    Every write path validates a plan/revision proposal with this single
    predicate: prose, a JSON list held as text, and an empty string all
    normalize to zero steps, while any recognized list becomes steps.
    """
    if not str(text or "").strip():
        return False
    return bool(parse_steps(normalize_plan_markdown(text)))


#: Human-readable outcome labels used by result lines.
_OUTCOME_LABELS = {"done": "Done", "partial": "Partial", "failed": "Failed"}

#: Human-readable actor labels used by revision lines.
_ACTOR_LABELS = {"bioinformatics": "Bioinformatics", "pi": "PI", "user": "User"}


def one_line_summary(text: str, max_chars: int) -> str:
    """Collapse ``text`` to one trimmed line, truncating with an ellipsis.

    Every whitespace run (newlines included) becomes a single space, so an LLM
    summary can never inject extra steps or break the step structure. Callers
    outside this module (Chat plans) reuse it with their own length limits.
    """
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


#: Backwards-compatible private alias for older call sites.
_one_line_summary = one_line_summary


def _cells_text(cells: Sequence[int]) -> str:
    """Render cell references as ``cells 12–13, 15`` (runs joined by an en dash)."""
    numbers = sorted(set(cells))
    runs: List[str] = []
    run_start = run_end = numbers[0]
    for number in numbers[1:]:
        if number == run_end + 1:
            run_end = number
            continue
        runs.append(f"{run_start}–{run_end}" if run_end > run_start else str(run_start))
        run_start = run_end = number
    runs.append(f"{run_start}–{run_end}" if run_end > run_start else str(run_start))
    prefix = "cell " if len(numbers) == 1 else "cells "
    return prefix + ", ".join(runs)


def _join_markdown(lines: List[str]) -> str:
    """Join edited step lines back into a document ending in exactly one newline."""
    return "\n".join(lines).rstrip() + "\n"


def _validate_revision_actors(*, proposed_by: str, decided_by: str) -> None:
    """Reject revision actors outside the allowed literals at runtime.

    Type hints are erased at runtime, so an LLM can still pass arbitrary
    strings here; only a ``PlanBookError`` is safe to surface back to it.
    """
    if proposed_by not in _ACTOR_LABELS:
        raise PlanBookError(
            f"Invalid proposed_by {proposed_by!r}; use 'bioinformatics', 'pi' or 'user'."
        )
    if decided_by not in ("pi", "user"):
        raise PlanBookError(f"Invalid decided_by {decided_by!r}; use 'pi' or 'user'.")


def _require_revisable(doc: PlanDoc) -> None:
    """Reject revision operations unless the plan is approved or executing."""
    if doc.status not in ("approved", "executing"):
        raise PlanBookError(
            f"Plan {doc.key} is {doc.status}; only approved or executing plans "
            "can record revisions."
        )


def _revision_line(revision: PlanRevision) -> str:
    """Render one revision as the canonical revisions-section line.

    An empty reason leaves no dangling `` — `` separator: the line then ends
    with the decision and actor text.
    """
    line = (
        f"- Rev {revision.number} · {revision.at:%H:%M} · proposed by "
        f"{_ACTOR_LABELS[revision.proposed_by]}, {revision.decision} by "
        f"{_ACTOR_LABELS[revision.decided_by]}"
    )
    if revision.reason:
        line += f" — {revision.reason}"
    return line


def _with_revision_lines(lines: List[str], new_lines: List[str]) -> List[str]:
    """Return ``lines`` with ``new_lines`` appended at the revisions section end.

    The section ends right before the next unfenced level-1/2 heading (usually
    EOF); a fenced example of a revisions section is never used or edited. A
    document without a revisions section gets one appended before ``new_lines``.
    """
    fenced = _scan_fences(lines).fenced
    header = next(
        (
            index
            for index, line in enumerate(lines)
            if not fenced[index] and REVISIONS_HEADER_RE.match(line)
        ),
        None,
    )
    if header is None:
        kept = list(lines)
        while kept and not kept[-1].strip():
            kept.pop()
        return kept + ["", "## Revisions"] + list(new_lines)

    end = len(lines)
    for index in range(header + 1, len(lines)):
        if not fenced[index] and _SECTION_HEADING_RE.match(lines[index]):
            end = index
            break
    insert_at = end
    while insert_at > header + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1
    return lines[:insert_at] + list(new_lines) + lines[insert_at:]


def _plan_slug(direction: str) -> str:
    """Return the key slug for ``direction`` (``[a-z0-9-]``, at most 32 chars)."""
    slug = re.sub(r"[^a-z0-9]+", "-", direction.lower()).strip("-")
    return slug[:32].strip("-")


def next_plan_key(
    state: AnalysisState,
    *,
    round_number: int,
    stage: PlanDocStage,
    direction: str = "",
) -> str:
    """Return an unused plan key for ``stage`` and ``round_number``.

    ``stage1``/``stage2`` keys carry the round, ``full`` keys carry a slug of
    the direction (``plan`` when the direction has no usable slug), and
    ``chat``/``supp`` keys are numbered independently. An existing base key is
    reused as a prefix and suffixed with ``-2``, ``-3``, and so on.
    """
    if stage in ("stage1", "stage2"):
        base = f"r{round_number:02d}-{stage}"
    elif stage == "full":
        base = f"r{round_number:02d}-{_plan_slug(direction) or 'plan'}"
    else:
        prefix = f"{stage}-"
        count = sum(1 for doc in state.plan_docs if doc.key.startswith(prefix))
        base = f"{stage}-{count + 1:03d}"

    used = {doc.key for doc in state.plan_docs}
    if base not in used:
        return base
    suffix = 2
    while f"{base}-{suffix}" in used:
        suffix += 1
    return f"{base}-{suffix}"


def create_plan_doc(
    state: AnalysisState,
    *,
    round_number: int,
    stage: PlanDocStage,
    markdown: str,
    direction: str = "",
    at: Optional[datetime] = None,
    activate: bool = True,
) -> PlanDoc:
    """Create and store a draft plan document from ``markdown``.

    Ordinary workflow plans become the active plan. Chat documents pass
    ``activate=False``: the workflow's active plan must keep pointing at the
    plan it is executing, and the Chat executor writes its document through an
    explicit plan key instead.
    """
    doc = PlanDoc(
        key=next_plan_key(
            state, round_number=round_number, stage=stage, direction=direction
        ),
        round_number=round_number,
        stage=stage,
        direction=direction,
        lineage_id=state.restore_branch_id or "main",
        markdown=normalize_plan_markdown(markdown),
        created_at=at or datetime.now(),
    )
    state.plan_docs.append(doc)
    if activate:
        state.active_plan_key = doc.key
    return doc


def get_plan_doc(state: AnalysisState, key: str) -> Optional[PlanDoc]:
    """Return the stored document for ``key`` itself (never a copy)."""
    for doc in state.plan_docs:
        if doc.key == key:
            return doc
    return None


def active_plan_doc(state: AnalysisState) -> Optional[PlanDoc]:
    """Return the stored document named by ``state.active_plan_key``."""
    if state.active_plan_key is None:
        return None
    return get_plan_doc(state, state.active_plan_key)


def revise_draft(doc: PlanDoc, markdown: str) -> None:
    """Replace the full text of a draft plan; frozen steps are handled later."""
    if doc.status != "draft":
        raise PlanBookError(
            f"Plan {doc.key} is {doc.status}; only draft plans can be revised. "
            "Use replace_pending to change the unexecuted steps of an approved plan."
        )
    doc.markdown = normalize_plan_markdown(markdown)


def approve(doc: PlanDoc, *, by: Sequence[str], at: Optional[datetime] = None) -> None:
    """Approve a draft plan, freezing its text and step list."""
    if doc.status != "draft":
        raise PlanBookError(
            f"Plan {doc.key} is {doc.status}; only draft plans can be approved."
        )
    doc.status = "approved"
    doc.approved_at = at or datetime.now()
    doc.approved_by = list(by)


def open_side_plan(
    state: AnalysisState,
    markdown: str,
    *,
    stage: Literal["chat", "supp"],
    at: datetime | None = None,
) -> PlanDoc:
    """Create the approved-but-inactive checklist for one side run.

    Chat requests and user-requested supplementary analyses run outside the
    workflow's planning loop. Their document is approved but never activated:
    ``state.active_plan_key`` keeps naming the workflow plan it is executing.
    """
    if not markdown_has_steps(markdown):
        raise PlanBookError(
            "A Chat or supplementary plan needs at least one checklist step."
        )
    doc = create_plan_doc(
        state,
        round_number=state.current_round,
        stage=stage,
        markdown=markdown,
        at=at,
        activate=False,
    )
    approve(doc, by=["pi"], at=at)
    return doc


def finish_orphan_side_plans(state: AnalysisState) -> list[PlanDoc]:
    """Finish every Chat or supplementary plan a previous run left open.

    Only call this when this process cannot own a live Chat run or
    supplementary analysis for ``state``: right after loading it from disk or
    right after an import. Finishing a live side plan would cut its executor
    off from the document it is ticking.

    Returns the documents this call finished, in ``state.plan_docs`` order.
    """
    finished: list[PlanDoc] = []
    for doc in state.plan_docs:
        if doc.stage not in ("chat", "supp"):
            continue
        if doc.status not in ("approved", "executing"):
            continue
        finish(doc)
        finished.append(doc)
    return finished


def _require_plan_in_progress(doc: PlanDoc, reason: str) -> None:
    """Reject step edits on plans whose execution is not active."""
    if doc.status not in ("approved", "executing"):
        raise PlanBookError(
            f"Plan {doc.key} is {doc.status}; {reason}"
        )


def _step_view(doc: PlanDoc, step: int) -> PlanStepView:
    """Return the parsed view of one step number from ``doc``."""
    return next(
        view for view in parse_steps(doc.markdown) if view.number == step
    )


def _locate_step(
    doc: PlanDoc, lines: List[str], step: int
) -> Optional[Tuple[int, int, re.Match[str]]]:
    """Locate one step in already-split ``lines`` and return its range + match."""
    for start, end in _step_line_ranges_in(lines):
        match = _STEP_LINE_RE.match(lines[start])
        if match is not None and int(match.group(2)) == step:
            return start, end, match
    return None


def tick(
    doc: PlanDoc,
    step: int,
    outcome: Literal["done", "partial", "failed"],
    summary: str,
    *,
    at: Optional[datetime] = None,
    cells: Sequence[int] = (),
) -> PlanStepView:
    """Append one result line to ``step`` and check it off.

    Re-ticking an already checked step appends another result line; existing
    lines are never rewritten. The plan moves from ``approved`` to
    ``executing`` on the first tick.
    """
    _require_plan_in_progress(
        doc,
        "steps can only be ticked on an approved or executing plan.",
    )
    if outcome not in _OUTCOME_LABELS:
        raise PlanBookError(
            f"Invalid outcome {outcome!r}; use 'done', 'partial' or 'failed'."
        )

    at = at or datetime.now()
    lines = _as_lines(doc.markdown)
    located = _locate_step(doc, lines, step)
    if located is None:
        pending = [str(view.number) for view in parse_steps(doc.markdown) if not view.checked]
        raise PlanBookError(
            f"Step {step} does not exist in plan {doc.key}. "
            f"Pending steps: {', '.join(pending) or 'none'}."
        )

    start, end, _ = located
    lines[start] = re.sub(r"^- \[ \]", "- [x]", lines[start], count=1)
    parts = [f"**{_OUTCOME_LABELS[outcome]}**", at.strftime("%H:%M")]
    if cells:
        parts.append(_cells_text(cells))
    result = "  - " + " · ".join(parts)
    if summary.strip():
        result += f" — {_one_line_summary(summary, MAX_SUMMARY_CHARS)}"
    lines.insert(end, result)
    doc.markdown = _join_markdown(lines)
    doc.status = "executing"
    doc.step_ticks.append(
        PlanStepTick(step=step, at=at.astimezone(timezone.utc))
    )
    return _step_view(doc, step)


def finish(doc: PlanDoc, *, at: Optional[datetime] = None) -> None:
    """Mark every unrun step as skipped and finish the plan (idempotent).

    Only approved or executing plans can be finished; a draft was never
    approved and a superseded plan is already retired.
    """
    if doc.status == "finished":
        return
    if doc.status not in ("approved", "executing"):
        raise PlanBookError(
            f"Plan {doc.key} is {doc.status}; only approved or executing plans "
            "can be finished."
        )

    at = at or datetime.now()
    lines = _as_lines(doc.markdown)
    stamp = f"  - Not run — execution ended {at.strftime('%H:%M')}"
    for start, end in reversed(_step_line_ranges_in(lines)):
        match = _STEP_LINE_RE.match(lines[start])
        if match is None or match.group(1).lower() == "x":
            continue
        lines.insert(end, stamp)
    doc.markdown = _join_markdown(lines)
    doc.status = "finished"
    doc.finished_at = at


def reopen(
    doc: PlanDoc,
    step: int,
    *,
    revision: int,
) -> PlanStepView:
    """Reopen one ticked step whose execution a runtime rollback discarded.

    Recover keeps the decisions the user made after the saved runtime revision
    but restores the kernel from before them.  A step ticked after that
    revision describes work the restored kernel never did, so it is planned
    again; the reason is left on the step so the plan still explains itself.
    """
    _require_plan_in_progress(
        doc, "only an in-progress plan's steps can be reopened."
    )

    lines = _as_lines(doc.markdown)
    located = _locate_step(doc, lines, step)
    if located is None:
        raise PlanBookError(f"Step {step} does not exist in plan {doc.key}.")

    start, end, match = located
    if match.group(1).lower() != "x":
        return _step_view(doc, step)

    lines[start] = re.sub(r"^- \[[xX]\]", "- [ ]", lines[start], count=1)
    lines.insert(end, f"  - Rolled back on recover (runtime revision {revision})")
    doc.markdown = _join_markdown(lines)
    doc.step_ticks = [tick for tick in doc.step_ticks if tick.step != step]
    return _step_view(doc, step)


def supersede(doc: PlanDoc) -> None:
    """Retire a plan that never executed.

    Only draft and approved plans can be superseded; an executing plan must be
    finished instead, and finished/superseded plans are already retired. The
    plan text is not changed: the status alone records the retirement.
    """
    if doc.status not in ("draft", "approved"):
        raise PlanBookError(
            f"Plan {doc.key} is {doc.status}; only draft or approved plans "
            "can be superseded."
        )
    doc.status = "superseded"


def _splice_pending(
    doc: PlanDoc, new_pending_markdown: str
) -> Tuple[List[str], List[PlanStepView], List[PlanStepView]]:
    """Rebuild the steps section with frozen steps plus normalized new steps.

    Returns ``(assembled lines, old pending steps, new steps)``; the document is
    never mutated here. Checked steps are kept verbatim and in document order,
    never renumbered or rewritten, and new steps are normalized starting after
    the highest frozen step number so they can never reuse a frozen number. A
    non-empty proposal that normalizes to no steps raises before anything is
    assembled, while an empty proposal removes every pending step.
    """
    lines = _as_lines(doc.markdown)
    section = _steps_section(lines)
    if section is None:
        raise PlanBookError(
            f"Plan {doc.key} has no '## Steps' section; re-read the plan and retry."
        )
    _header, section_end = section
    ranges = _step_line_ranges_in(lines)
    old_steps = parse_steps(doc.markdown)
    frozen_blocks = [view.lines for view in old_steps if view.checked]
    old_pending = [view for view in old_steps if not view.checked]

    start = max((view.number for view in old_steps if view.checked), default=0) + 1
    new_markdown = normalize_plan_markdown(new_pending_markdown, start=start)
    new_steps = parse_steps(new_markdown)
    if new_pending_markdown.strip() and not new_steps:
        # A non-empty proposal that normalizes to zero steps would silently
        # wipe the pending steps; refuse it before mutating the document.
        raise PlanBookError(
            "The proposal contains no checklist steps. Send the new pending "
            "steps as a Markdown list (for example '1. Run DE'), or an empty "
            "string to remove all pending steps."
        )

    if ranges:
        prefix = lines[: ranges[0][0]]
        between = lines[ranges[-1][1] : section_end]
    else:
        prefix = lines[:section_end]
        while prefix and not prefix[-1].strip():
            prefix.pop()
        between = []

    rebuilt: List[str] = list(prefix)
    for block in frozen_blocks + [view.lines for view in new_steps]:
        rebuilt.extend(block)
    rebuilt.extend(between)
    rebuilt.extend(lines[section_end:])
    return rebuilt, old_pending, new_steps


def preview_with_pending(doc: PlanDoc, new_pending_markdown: str) -> str:
    """Return the plan text with ``new_pending_markdown`` spliced into place.

    Frozen steps are kept, the pending steps are replaced by the normalized new
    steps, and the existing revisions section (if any) is left untouched. This
    is a pure projection: no revision row is appended and ``doc`` is not
    mutated. Proposals that parse to no steps are rejected exactly like
    ``replace_pending``.
    """
    rebuilt, _old_pending, _new_steps = _splice_pending(doc, new_pending_markdown)
    return _join_markdown(rebuilt)


def replace_pending(
    doc: PlanDoc,
    new_pending_markdown: str,
    *,
    reason: str,
    proposed_by: Literal["bioinformatics", "pi", "user"],
    decided_by: Literal["pi", "user"],
    decision: Literal["accepted", "edited"] = "accepted",
    at: Optional[datetime] = None,
) -> PlanRevision:
    """Replace the unrun steps of an approved or executing plan.

    Checked steps are frozen: their lines are kept verbatim and in document
    order, never renumbered or rewritten. New steps are normalized starting
    after the highest frozen step number, so they can never reuse a frozen
    number. The steps section is rebuilt by splicing line ranges; the rest of
    the document is untouched. A non-empty proposal that normalizes to no
    steps is rejected before the document changes, while an empty proposal
    removes every pending step. The revision is appended to ``doc.revisions``
    and rendered in the revisions section.
    """
    if decision not in ("accepted", "edited"):
        raise PlanBookError(
            f"Invalid decision {decision!r}; use 'accepted' or 'edited'."
        )
    _validate_revision_actors(proposed_by=proposed_by, decided_by=decided_by)
    _require_revisable(doc)

    at = at or datetime.now()
    rebuilt, old_pending, new_steps = _splice_pending(doc, new_pending_markdown)

    revision = PlanRevision(
        number=len(doc.revisions) + 1,
        at=at,
        proposed_by=proposed_by,
        decided_by=decided_by,
        decision=decision,
        reason=_one_line_summary(reason, MAX_SUMMARY_CHARS),
        removed_pending="\n".join(
            line for view in old_pending for line in view.lines
        ),
        added_pending="\n".join(
            line for view in new_steps for line in view.lines
        ),
    )
    revision_lines = [_revision_line(revision)]
    if old_pending:
        replaced = _one_line_summary(
            ", ".join(f"{view.number}. {view.title}" for view in old_pending),
            MAX_SUMMARY_CHARS,
        )
        revision_lines.append(f"  - Replaced pending steps: {replaced}")

    doc.markdown = _join_markdown(_with_revision_lines(rebuilt, revision_lines))
    doc.revisions.append(revision)
    return revision


def record_change_decision(
    doc: PlanDoc,
    *,
    reason: str,
    proposed_by: Literal["bioinformatics", "pi", "user"],
    decided_by: Literal["pi", "user"],
    decision: Literal["rejected", "escalated"],
    proposal: str = "",
    at: Optional[datetime] = None,
) -> PlanRevision:
    """Record a rejected or escalated step-change proposal without editing steps.

    The plan text is left alone; only a revision row (no child line) is added,
    carrying the proposal's first ``MAX_PLAN_CHARS`` characters as context.
    """
    if decision not in ("rejected", "escalated"):
        raise PlanBookError(
            f"Invalid decision {decision!r}; use 'rejected' or 'escalated'."
        )
    _validate_revision_actors(proposed_by=proposed_by, decided_by=decided_by)
    _require_revisable(doc)

    at = at or datetime.now()
    revision = PlanRevision(
        number=len(doc.revisions) + 1,
        at=at,
        proposed_by=proposed_by,
        decided_by=decided_by,
        decision=decision,
        reason=_one_line_summary(reason, MAX_SUMMARY_CHARS),
        added_pending=proposal[:MAX_PLAN_CHARS],
    )
    doc.markdown = _join_markdown(
        _with_revision_lines(_as_lines(doc.markdown), [_revision_line(revision)])
    )
    doc.revisions.append(revision)
    return revision


def pending_markdown(doc: PlanDoc) -> str:
    """Return the lines of every unrun step, or ``""`` when all are checked."""
    blocks = [
        "\n".join(view.lines)
        for view in parse_steps(doc.markdown)
        if not view.checked
    ]
    return "\n".join(blocks)


def progress(doc: PlanDoc) -> tuple[int, int]:
    """Return ``(checked steps, total steps)`` for ``doc``."""
    steps = parse_steps(doc.markdown)
    return sum(1 for view in steps if view.checked), len(steps)


# ---------------------------------------------------------------------------
# API payload projections (session payload and plan-update events)
# ---------------------------------------------------------------------------

def _plan_doc_payload(doc: PlanDoc) -> Dict[str, Any]:
    """Return the public fields of one plan document as a JSON-safe dict.

    Host-internal fields (planning notes, AnnData source, pending proposals)
    stay out of the payload; timestamps are ISO strings so the dict can be
    serialized directly.
    """
    done, total = progress(doc)
    return {
        "key": doc.key,
        "round_number": doc.round_number,
        "stage": doc.stage,
        "direction": doc.direction,
        "status": doc.status,
        "markdown": doc.markdown,
        "done": done,
        "total": total,
        "revision_count": len(doc.revisions),
        "created_at": doc.created_at.isoformat(),
        "approved_at": (
            doc.approved_at.isoformat() if doc.approved_at is not None else None
        ),
        "finished_at": (
            doc.finished_at.isoformat() if doc.finished_at is not None else None
        ),
    }


def visible_lineages(
    state: AnalysisState, lineage_id: Optional[str] = None
) -> Tuple[str, ...]:
    """Return the lineages whose plans this session may see, own lineage first.

    A session sees its own lineage (``restore_branch_id or "main"``) and every
    recorded ancestor, deduplicated in order. Asking for another lineage
    explicitly (a download of a different branch) does not inherit ancestors,
    which keeps that projection scoped to the requested lineage. A branch
    restored before ``plan_ancestor_lineages`` existed falls back to the
    immediate source lineage recorded by the restore.
    """
    own = state.restore_branch_id or "main"
    if lineage_id is not None and lineage_id != own:
        return (lineage_id,)
    ancestors = list(state.plan_ancestor_lineages or [])
    if not ancestors and state.restore_branch_id:
        ancestors = [state.restore_source_lineage_id or "main"]
    return tuple(dict.fromkeys(
        lineage for lineage in (own, *ancestors) if lineage
    ))


def adopt_plans_for_branch(
    state: AnalysisState, *, source_lineage_id: str, branch_id: str
) -> None:
    """Attach a restored branch's plan view before its branch id changes.

    The branch inherits the previously visible ancestors, with the restored
    source first, and takes over the source's open workflow plans (draft,
    approved, executing; chat and supplementary side plans are left to the
    orphan closer). Call this before ``state.restore_branch_id`` becomes
    ``branch_id`` so the previous lineage and ancestors are still readable.
    """
    prior_ancestors = visible_lineages(state)[1:]
    ancestors: List[str] = list(dict.fromkeys(
        (source_lineage_id, *prior_ancestors)
    ))
    state.plan_ancestor_lineages = ancestors
    for doc in state.plan_docs:
        if (
            doc.lineage_id == source_lineage_id
            and doc.status in ("draft", "approved", "executing")
            and doc.stage not in ("chat", "supp")
        ):
            doc.lineage_id = branch_id


def api_plan_docs(state: AnalysisState) -> List[Dict[str, Any]]:
    """Return the public payload of the visible plans, oldest first."""
    lineages = set(visible_lineages(state))
    docs = [doc for doc in state.plan_docs if doc.lineage_id in lineages]
    docs.sort(key=lambda doc: doc.created_at)
    return [_plan_doc_payload(doc) for doc in docs]


def plan_doc_event(doc: PlanDoc, change: str) -> Dict[str, Any]:
    """Return the payload of one plan-update event.

    Fields match one ``api_plan_docs`` item; ``change`` names what happened
    (``created``, ``approved``, ``finished``, ...) for the client.
    """
    payload = _plan_doc_payload(doc)
    payload["change"] = change
    return payload


#: Entry tiers used by ``history_for_prompt`` and how each one downgrades.
_HISTORY_DOWNGRADE = {
    "full": ("full", "compressed", "title"),
    "compressed": ("compressed", "title"),
    "title": ("title",),
}
#: Separator between history entries in the prompt projection.
_HISTORY_SEPARATOR = "\n\n"


def _plan_title(doc: PlanDoc) -> str:
    """Return the text of the plan's first top-level heading, else its key."""
    for line in _as_lines(doc.markdown):
        if line.startswith("# "):
            return line[2:].strip() or doc.key
    return doc.key


def _plan_heading(doc: PlanDoc) -> str:
    """Return the one-line history heading for ``doc``."""
    done, total = progress(doc)
    return f"### {doc.key} — {_plan_title(doc)} ({done}/{total} done)"


def _history_result(view: PlanStepView) -> Optional[str]:
    """Return the single-line result of ``view`` when it has one.

    The step's last child line counts as a result only when, trimmed, it
    starts with a tick result (``- **...``) or the finish stamp
    (``- Not run``); the host is the only writer of those lines. The leading
    ``- `` is dropped and the rest is collapsed to one line capped at
    ``HISTORY_RESULT_CHARS``.
    """
    if len(view.lines) < 2:
        return None
    last = view.lines[-1].strip()
    if not (last.startswith("- **") or last.startswith("- Not run")):
        return None
    return _one_line_summary(last[2:], HISTORY_RESULT_CHARS)


def _compressed_plan_text(doc: PlanDoc) -> str:
    """Return the heading plus one line per step for an older plan."""
    lines = [_plan_heading(doc)]
    for view in parse_steps(doc.markdown):
        line = f"- [{'x' if view.checked else ' '}] {view.number}. {view.title}"
        result = _history_result(view)
        if result:
            line += f" — {result}"
        lines.append(line)
    return "\n".join(lines)


def _full_plan_text(doc: PlanDoc) -> str:
    """Return the heading plus the full plan body."""
    return _plan_heading(doc) + "\n" + doc.markdown.strip()


def _plan_text_for_tier(doc: PlanDoc, tier: str) -> str:
    """Return ``doc`` rendered at the requested history ``tier``."""
    if tier == "full":
        return _full_plan_text(doc)
    if tier == "compressed":
        return _compressed_plan_text(doc)
    return _plan_heading(doc)


def _visible_plans(
    state: AnalysisState,
    *,
    exclude_key: Optional[str] = None,
    exclude_keys: Collection[str] = (),
    lineage_id: Optional[str] = None,
) -> List[PlanDoc]:
    """Return the plans a prompt may see, oldest first.

    Only non-draft plans on the visible lineages (see ``visible_lineages``;
    the state's own lineage and its ancestors when ``lineage_id`` is None) are
    visible; ``exclude_key`` and ``exclude_keys`` drop the plans an operation
    is currently working on or has already injected elsewhere. The stable sort
    by ``created_at`` keeps the recorded order of plans created at the same
    time.
    """
    excluded = set(exclude_keys)
    if exclude_key is not None:
        excluded.add(exclude_key)
    lineages = set(visible_lineages(state, lineage_id))
    visible = [
        doc
        for doc in state.plan_docs
        if doc.lineage_id in lineages
        and doc.status != "draft"
        and doc.key not in excluded
    ]
    visible.sort(key=lambda doc: doc.created_at)
    return visible


def _default_history_tier(rank: int) -> str:
    """Return the default tier for a plan ``rank`` positions from the newest."""
    if rank == 0:
        return "full"
    if rank <= 3:
        return "compressed"
    return "title"


def history_for_prompt(
    state: AnalysisState,
    *,
    budget_chars: int,
    exclude_key: Optional[str] = None,
    exclude_keys: Collection[str] = (),
) -> str:
    """Return a deterministic prompt projection of the recorded plans.

    The newest visible plan gets its full text, the next three are compressed
    to a heading plus one line per step, and older plans keep only their
    heading. Plans are processed newest first: an entry that would exceed
    ``budget_chars`` (including the ``"\\n\\n"`` separator before it) is
    downgraded one tier, and selection stops when even its heading no longer
    fits, so older plans are omitted entirely. Selected entries are returned
    oldest first, joined with ``"\\n\\n"``, so the prompt reads chronologically.
    The projection is pure: no state is mutated and nothing is written to disk.
    """
    if budget_chars <= 0:
        return ""
    visible = _visible_plans(state, exclude_key=exclude_key, exclude_keys=exclude_keys)
    if not visible:
        return ""

    selected: List[str] = []
    used = 0
    for rank, doc in enumerate(reversed(visible)):
        for tier in _HISTORY_DOWNGRADE[_default_history_tier(rank)]:
            entry = _plan_text_for_tier(doc, tier)
            extra = len(entry) + (len(_HISTORY_SEPARATOR) if selected else 0)
            if used + extra <= budget_chars:
                selected.append(entry)
                used += extra
                break
        else:
            break
    selected.reverse()
    return _HISTORY_SEPARATOR.join(selected)


def history_prompt_section(
    state: AnalysisState,
    *,
    budget_chars: int,
    exclude_key: Optional[str] = None,
    exclude_keys: Collection[str] = (),
    heading: str = "## Recorded analysis plans",
) -> str:
    """Return the recorded-plan history as a ready-to-inject prompt section.

    The section carries its own heading and read-only note so every injection
    point renders identically; it is empty exactly when the history is empty,
    which lets callers concatenate it unconditionally.
    """
    history = history_for_prompt(
        state, budget_chars=budget_chars, exclude_key=exclude_key,
        exclude_keys=exclude_keys,
    )
    if not history:
        return ""
    return f"\n{heading}\n{PLAN_HISTORY_NOTE}\n\n{history}\n"


# ---------------------------------------------------------------------------
# Rendering to <session>/plans/ (write-only projections, never read back)
# ---------------------------------------------------------------------------

def render_plan_file(doc: PlanDoc) -> str:
    """Render one plan document as a standalone Markdown file.

    The status header is generated from ``PlanDoc`` fields, never stored in
    ``doc.markdown``, so a status or timestamp change re-renders the header
    without rewriting the plan body. The rendered text is a projection only.
    """
    header = (
        f"> Plan {doc.key} · Round {doc.round_number} · {doc.stage} · "
        f"Status: {doc.status}\n"
    )
    stamps = f"> Created {doc.created_at:%Y-%m-%d %H:%M}"
    if doc.approved_at is not None:
        stamps += f" · Approved {doc.approved_at:%Y-%m-%d %H:%M}"
        if doc.approved_by:
            stamps += f" by {', '.join(doc.approved_by)}"
    if doc.finished_at is not None:
        stamps += f" · Finished {doc.finished_at:%Y-%m-%d %H:%M}"
    return header + stamps + "\n\n" + doc.markdown


def analysis_record_markdown(
    state: AnalysisState, *, lineage_id: Optional[str] = None
) -> str:
    """Render the merged, chronological record of every visible plan.

    The record uses the same plan selection as the prompt history (same
    lineage, no drafts) but includes the full rendered file for each plan,
    oldest first; it is the human-readable running log of the session.
    """
    docs = _visible_plans(state, lineage_id=lineage_id)
    if not docs:
        return "# Analysis record\n\nNo approved plans yet.\n"
    entries = "\n\n---\n\n".join(render_plan_file(doc).strip() for doc in docs)
    return "# Analysis record\n\n" + entries + "\n"


def render_plan_files(plans_dir: Path, state: AnalysisState) -> None:
    """Render all plan projections, the index and the analysis record.

    This is a best-effort sync of ``state.plan_docs`` to ``plans_dir``: the
    whole body is wrapped in ``try/except OSError`` because a projection
    failure must never fail the state change that triggered it. Plans whose
    persisted key is not ``is_safe_plan_key`` are skipped with a warning so a
    hand-edited session file can never write outside ``plans_dir`` or
    overwrite ``index.md`` / ``analysis-record.md``. After writing, ``*.md``
    files directly under ``plans_dir`` that this render did not write are
    deleted (stale keys, e.g. after a rollback); subdirectories and
    non-Markdown files are left alone.
    """
    try:
        plans_dir.mkdir(parents=True, exist_ok=True)
        written: Set[str] = set()
        index_lines: List[str] = []
        for doc in state.plan_docs:
            if not is_safe_plan_key(doc.key):
                logger.warning("Skipping plan with unsafe key %r", doc.key)
                continue
            atomic_write_text(plans_dir / f"{doc.key}.md", render_plan_file(doc))
            written.add(f"{doc.key}.md")
            done, total = progress(doc)
            index_lines.append(
                f"- [{doc.key}]({doc.key}.md) · Round {doc.round_number} · "
                f"{doc.stage} · {doc.status} · {done}/{total} done"
            )
        if index_lines:
            index_text = "# Plans\n\n" + "\n".join(index_lines) + "\n"
        else:
            index_text = "# Plans\n\nNo plans yet.\n"
        atomic_write_text(plans_dir / "index.md", index_text)
        written.add("index.md")
        atomic_write_text(
            plans_dir / "analysis-record.md", analysis_record_markdown(state)
        )
        written.add("analysis-record.md")
        for path in plans_dir.iterdir():
            if path.is_file() and path.suffix == ".md" and path.name not in written:
                path.unlink()
    except OSError:
        logger.warning(
            "Could not render plan files to %s", plans_dir, exc_info=True
        )
        return


def render_session_plan_files(session_id: str, state: AnalysisState) -> None:
    """Render the plan projections of ``state`` into ``session_id``'s plans dir."""
    render_plan_files(get_session_plans(session_id), state)


def try_render_session_plan_files(session_id: str, state: AnalysisState) -> None:
    """Render plan projections, warning instead of raising when the write fails.

    Rendered files are projections of ``state``; a save, load, restore, or
    broadcast must not fail because a projection could not be written.
    """
    try:
        render_session_plan_files(session_id, state)
    except Exception:
        logger.warning(
            "Failed to render plan files for session %s", session_id, exc_info=True
        )


# ---------------------------------------------------------------------------
# Report/package projections (read-only file list for downloads and zips)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanFile:
    """One rendered Markdown member of a session's plan document set."""

    name: str
    label: str
    text: str
    plan_key: Optional[str]


def plan_files(state: AnalysisState, *, lineage_id: str) -> List[PlanFile]:
    """Return the downloadable plan files of ``lineage_id``.

    Only non-draft plans whose key is ``is_safe_plan_key`` are projected,
    oldest first, each rendered like ``<session>/plans/<key>.md``; a trailing
    ``analysis-record.md`` combines every visible plan into one running record.
    The list is empty when the lineage has no qualifying plan, so callers serve
    no plan items instead of an empty bundle. The projection is pure: no state
    is mutated and nothing is written to disk.
    """
    docs = [
        doc
        for doc in _visible_plans(state, lineage_id=lineage_id)
        if is_safe_plan_key(doc.key)
    ]
    if not docs:
        return []
    files = [
        PlanFile(
            name=f"{doc.key}.md",
            label=(
                f"Analysis Plan — Round {doc.round_number} · {doc.key} "
                f"({doc.status})"
            ),
            text=render_plan_file(doc),
            plan_key=doc.key,
        )
        for doc in docs
    ]
    files.append(
        PlanFile(
            name="analysis-record.md",
            label="Analysis Record — all plans",
            text=analysis_record_markdown(state, lineage_id=lineage_id),
            plan_key=None,
        )
    )
    return files
