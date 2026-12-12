"""PI end-of-run check and executor-result merging (0.69.x).

The execution node no longer re-plans mid-run on its own: a finished run is
checked once by the PI, who may either accept it or append a bounded set of
pending steps to the same Markdown plan. This module owns that check and the
merge of a continuation pass back into the first result.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ...services.plan_book import (
    PlanBookError,
    markdown_has_steps,
    pending_markdown,
    replace_pending,
)
from ...utils.formatting import truncate_for_llm

logger = logging.getLogger(__name__)

# The continuation instruction is a prompt, not a report: bound the findings
# carried into it so a long run cannot push the pending plan out of context.
_MAX_END_CHECK_FINDINGS_CHARS = 8_000

# Result lists with their own merge rule below. Every other key takes the
# continuation pass's value.
_MERGED_LISTS = frozenset({
    "findings",
    "finding_records",
    "figures",
    "mechanism_programs",
    "code_history",
    "analysis_log",
    "agent_suggestions",
    "evidence_gate_findings",
})

_CONTINUATION_INSTRUCTION = (
    "Continue the approved plan. PI end-of-run note: {note}\n\n"
    "Previous findings:\n{findings}\n\n"
    "Run only the pending steps; tick each with update_plan; "
    "then call report_findings."
)


def _append_in_order(
    first: Optional[List[Any]],
    second: Optional[List[Any]],
) -> List[Any]:
    """Return ``first + second`` with malformed inputs treated as empty."""
    return list(first or []) + list(second or [])


def _append_findings(
    first: Optional[List[Any]],
    second: Optional[List[Any]],
) -> List[Any]:
    """Append findings, de-duplicating identical report text."""
    merged: List[Any] = []
    seen: set = set()
    for item in _append_in_order(first, second):
        text = str(item).strip()
        key = text if text else f"__object__{id(item)}"
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged


def _finding_record_key(record: Dict[str, Any]) -> tuple:
    """Identity of a finding record: its report text and modality."""
    return (
        str(record.get("text") or "").strip(),
        record.get("modality"),
    )


def _append_finding_records(
    first: Optional[List[Any]],
    second: Optional[List[Any]],
) -> List[Any]:
    """Append finding records, replacing a restatement from the first pass.

    A continuation pass may report a finding the first pass already recorded
    (same text modulo surrounding whitespace, same modality). It is the same
    finding, so the continuation's record replaces the first pass's record in
    place instead of inflating the evidence denominator. Records unique to the
    continuation pass are appended, and duplicates inside one pass are kept:
    each carries its own occurrence. Non-dict entries are kept verbatim.
    """
    merged: List[Any] = list(first or [])
    positions: Dict[tuple, int] = {}
    for position, record in enumerate(merged):
        if isinstance(record, dict):
            positions.setdefault(_finding_record_key(record), position)
    for record in second or []:
        if not isinstance(record, dict):
            merged.append(record)
            continue
        key = _finding_record_key(record)
        position = positions.get(key)
        if position is None:
            positions[key] = len(merged)
            merged.append(record)
        else:
            merged[position] = record
    return merged


def _append_code_history(
    first: Optional[List[Any]],
    second: Optional[List[Any]],
) -> List[Any]:
    """Append code executions, de-duplicating by execution id."""
    merged: List[Any] = []
    seen: set = set()
    for item in _append_in_order(first, second):
        execution_id = str(getattr(item, "id", "") or "")
        if execution_id:
            if execution_id in seen:
                continue
            seen.add(execution_id)
        merged.append(item)
    return merged


def _gate_finding_key(item: Dict[str, Any]) -> tuple:
    """Identity of a gate finding: the gate, its detail and its subject."""
    return (
        str(item.get("gate") or ""),
        str(item.get("detail") or ""),
        str(item.get("subject") or ""),
    )


def _append_gate_findings(
    first: Optional[List[Any]],
    second: Optional[List[Any]],
) -> List[Any]:
    """Append gate findings, de-duplicating dicts by their gate identity.

    Non-dict entries are kept verbatim: older results may carry prose
    observations that have no identity keys to compare.
    """
    merged: List[Any] = []
    seen: set = set()
    for item in _append_in_order(first, second):
        if isinstance(item, dict):
            key = _gate_finding_key(item)
            if key in seen:
                continue
            seen.add(key)
        merged.append(item)
    return merged


def _checkpoint_names(result: Dict[str, Any]) -> List[str]:
    names = [
        str(name)
        for name in (result.get("executor_checkpoint_names") or [])
        if str(name or "")
    ]
    single = str(result.get("executor_checkpoint_name") or "")
    if single and single not in names:
        names.append(single)
    return names


def merge_executor_results(
    first: Dict[str, Any],
    second: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge a continuation execution pass into the first pass's result.

    Execution identity keys are merged by ``id``; findings by report text;
    finding records by ``(text, modality)`` with a continuation restatement
    replacing the first pass's record; gate findings by their
    ``(gate, detail, subject)`` identity; everything else is appended in order. ``steps_executed`` sums because both passes
    executed work, and ``evidence_gate_degraded`` is the logical OR of the two
    passes because a degradation in either one still taints the run. The
    remaining scalar keys describe the state the run ended in and therefore
    take the continuation pass's value.
    """
    merged = dict(first)
    merged["findings"] = _append_findings(
        first.get("findings"), second.get("findings")
    )
    merged["finding_records"] = _append_finding_records(
        first.get("finding_records"), second.get("finding_records")
    )
    merged["figures"] = _append_in_order(
        first.get("figures"), second.get("figures")
    )
    merged["mechanism_programs"] = _append_in_order(
        first.get("mechanism_programs"), second.get("mechanism_programs")
    )
    merged["agent_suggestions"] = _append_in_order(
        first.get("agent_suggestions"), second.get("agent_suggestions")
    )
    merged["code_history"] = _append_code_history(
        first.get("code_history"), second.get("code_history")
    )
    merged["analysis_log"] = _append_in_order(
        first.get("analysis_log"), second.get("analysis_log")
    )
    merged["evidence_gate_findings"] = _append_gate_findings(
        first.get("evidence_gate_findings"),
        second.get("evidence_gate_findings"),
    )
    merged["steps_executed"] = int(first.get("steps_executed") or 0) + int(
        second.get("steps_executed") or 0
    )

    for key, value in second.items():
        if key in _MERGED_LISTS or key == "steps_executed":
            continue
        if key == "executor_checkpoint_names":
            continue
        merged[key] = value

    # A degraded pass is a property of the whole run, not of the pass that
    # ended last: either pass's degradation must survive the merge.
    if (
        "evidence_gate_degraded" in first
        or "evidence_gate_degraded" in second
    ):
        merged["evidence_gate_degraded"] = bool(
            first.get("evidence_gate_degraded")
            or second.get("evidence_gate_degraded")
        )

    checkpoint_names = _checkpoint_names(first)
    for name in _checkpoint_names(second):
        if name not in checkpoint_names:
            checkpoint_names.append(name)
    merged["executor_checkpoint_names"] = checkpoint_names
    return merged


async def run_end_of_run_check(
    self,
    analysis_state,
    doc,
    result: Dict[str, Any],
) -> Optional[str]:
    """Ask the PI whether the finished run still needs pending work executed.

    Returns ``None`` to accept the run as final, or the bounded continuation
    instruction. A failed or skipped PI call accepts the run: scheduling another
    model request on an infrastructure failure would be an unbounded retry, not
    a plan decision.
    """
    observations = [
        {
            "gate": str(item.get("gate") or ""),
            "detail": str(item.get("detail") or ""),
        }
        for item in (result.get("evidence_gate_findings") or [])
        if isinstance(item, dict)
    ]
    try:
        decision = await self.pi_agent.end_of_run_check(
            analysis_state,
            plan_markdown=doc.markdown,
            findings=[
                str(item) for item in (result.get("findings") or []) if str(item)
            ],
            observations=observations,
        )
    except Exception as exc:
        logger.warning(
            "[%s] End-of-run check skipped: %r", self.session_id, exc
        )
        return None
    if not isinstance(decision, dict) or decision.get("decision") != "continue":
        return None

    note = str(decision.get("note") or "").strip()
    new_steps = str(decision.get("new_steps") or "").strip()
    if new_steps and not markdown_has_steps(new_steps):
        # The PI answered in prose (or with a JSON list held as text): appending
        # it verbatim would write step-less pending work, so drop the proposal
        # and let the existing pending steps decide whether to continue.
        logger.warning(
            "[%s] End-of-run check new_steps had no checklist steps; ignoring.",
            self.session_id,
        )
        new_steps = ""
    if new_steps:
        try:
            replace_pending(
                doc,
                pending_markdown(doc) + "\n" + new_steps,
                reason="End-of-run check: " + note,
                proposed_by="pi",
                decided_by="pi",
            )
        except PlanBookError as exc:
            logger.warning(
                "[%s] End-of-run check proposal rejected: %s",
                self.session_id,
                exc,
            )
            return None
        await self._publish_plan_update(analysis_state, doc, "revised")

    # A "continue" with nothing pending (no new steps and no unchecked step)
    # cannot schedule work; treating it as accept keeps the node from looping
    # on an empty continuation.
    if "[ ]" not in pending_markdown(doc):
        return None

    bounded_findings = truncate_for_llm(
        "\n".join(
            f"- {item}" for item in (result.get("findings") or []) if str(item)
        ),
        max_chars=_MAX_END_CHECK_FINDINGS_CHARS,
    ) or "None recorded."
    return _CONTINUATION_INSTRUCTION.format(
        note=note or "no additional note",
        findings=bounded_findings,
    )
