"""Bounded, read-only recall over retained session records."""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List

from .context import collect_prior_findings
from .visibility import MemoryVisibility

MAX_RESULTS = 5
MAX_CHARS = 8000
VALID_KINDS = {
    "receipt", "finding", "method_decision", "score", "figure", "journal",
}


def _bounded(text: Any, limit: int = 4000) -> str:
    value = str(text or "")
    return value if len(value) <= limit else value[:limit] + "\n[...truncated]"


def _matches(query: str, *values: Any) -> bool:
    q = str(query or "").casefold().strip()
    if not q:
        return False
    return any(q in str(value or "").casefold() for value in values)


def _find_description(state: Any, execution_id: str, visibility: MemoryVisibility) -> str:
    for step in getattr(state, "analysis_log", None) or []:
        if str(getattr(step, "execution_id", "") or "") == execution_id and visibility.visible(step):
            return str(getattr(step, "code_description", "") or "")
    return ""


def _receipt_lines(state: Any, visibility: MemoryVisibility, identifier: str, query: str) -> List[str]:
    lines = []
    for receipt in reversed(visibility.receipts.values()):
        rid = str(getattr(receipt, "id", "") or "")
        description = _find_description(state, rid, visibility)
        error_tail = str(getattr(receipt, "error", "") or "")[-600:]
        if identifier:
            if rid != identifier:
                continue
        elif not _matches(
            query, rid, getattr(receipt, "code", ""), description,
            getattr(receipt, "output", ""), error_tail,
        ):
            continue
        diff = getattr(receipt, "kernel_diff", None)
        diff_text = ""
        if diff is not None:
            diff_text = (
                f"kernel_diff={diff.status}; created={diff.created[:8]}; "
                f"replaced={diff.replaced[:8]}; deleted={diff.deleted[:8]}"
            )
        lines.append(
            f"### receipt {rid}\n"
            f"status={getattr(receipt, 'execution_status', '')}; "
            f"purpose={getattr(receipt, 'execution_purpose', '')}; "
            f"round={getattr(receipt, 'round_number', 0)}\n"
            f"description={description[:300]}\n"
            f"{diff_text}\n"
            f"code:\n{_bounded(getattr(receipt, 'code', ''), 4000)}\n"
            f"output tail:\n{_bounded((getattr(receipt, 'output', '') or '')[-1500:], 1500)}"
            + (f"\nerror tail:\n{error_tail}" if error_tail else "")
        )
        if len(lines) >= MAX_RESULTS:
            break
    return lines


def _finding_lines(state: Any, visibility: MemoryVisibility, identifier: str, query: str) -> List[str]:
    lines = []
    for record in reversed(collect_prior_findings(state, visibility)):
        rid = str(record.get("id") or "")
        text = str(record.get("text") or "")
        if identifier:
            if rid != identifier:
                continue
        elif not _matches(query, rid, text):
            continue
        lines.append(
            f"### finding {rid}\n"
            f"status={record.get('evidence_status') or 'unverified'}; "
            f"round={record.get('round_number', 0)}\n"
            f"text={text[:1200]}\n"
            f"execution_ids={', '.join(str(v) for v in (record.get('evidence_execution_ids') or [])[:20])}"
        )
        if len(lines) >= MAX_RESULTS:
            break
    return lines


def _method_lines(state: Any, visibility: MemoryVisibility, identifier: str, query: str) -> List[str]:
    lines = []
    for item in reversed(getattr(state, "method_decisions", None) or []):
        if not visibility.visible(item):
            continue
        rid = str(getattr(item, "id", "") or "")
        if identifier:
            if rid != identifier:
                continue
        elif not _matches(
            query, rid, getattr(item, "method", ""), getattr(item, "rationale", ""),
            getattr(item, "execution_id", ""),
        ):
            continue
        lines.append(
            f"### method_decision {rid}\n"
            f"method={getattr(item, 'method', '')}; "
            f"status={getattr(item, 'decision_status', '')}; "
            f"claim={getattr(item, 'claim_level', '')}; "
            f"execution_id={getattr(item, 'execution_id', '')}\n"
            f"rationale={_bounded(getattr(item, 'rationale', ''), 1000)}"
        )
        if len(lines) >= MAX_RESULTS:
            break
    return lines


def _score_lines(state: Any, visibility: MemoryVisibility, identifier: str, query: str) -> List[str]:
    lines = []
    for item in reversed(getattr(state, "score_definitions", None) or []):
        if not visibility.visible(item):
            continue
        rid = str(getattr(item, "id", "") or "")
        if identifier:
            if rid != identifier:
                continue
        elif not _matches(
            query, rid, getattr(item, "score_name", ""), getattr(item, "method", ""),
            getattr(item, "description", ""),
        ):
            continue
        parameters = json.dumps(
            getattr(item, "parameters", None) or {}, ensure_ascii=False,
        )[:1200]
        genes = ", ".join(str(gene) for gene in (getattr(item, "gene_list", None) or [])[:80])
        artifacts = "; ".join(
            f"{getattr(ref, 'role', '')}:{getattr(ref, 'table_id', '')}"
            for ref in (getattr(item, "definition_artifacts", None) or [])[:8]
        )
        provenance = json.dumps(
            getattr(item, "provenance", None) or {}, ensure_ascii=False,
        )[:1000]
        lines.append(
            f"### score {rid}\n"
            f"name={getattr(item, 'score_name', '')}; method={getattr(item, 'method', '')}; "
            f"definition_status={getattr(item, 'definition_status', '')}; "
            f"definition_kind={getattr(item, 'definition_kind', '')}; "
            f"n_genes={getattr(item, 'n_genes', 0)}; "
            f"n_genes_matched={getattr(item, 'n_genes_matched', None)}\n"
            f"parameters={parameters}\n"
            f"gene_list_source={getattr(item, 'gene_list_source', '')}; "
            f"background_source={getattr(item, 'background_source', '')}\n"
            f"genes={genes}\nartifacts={artifacts}\nprovenance={provenance}\n"
            f"description={_bounded(getattr(item, 'description', ''), 800)}"
        )
        if len(lines) >= MAX_RESULTS:
            break
    return lines


def _figure_lines(state: Any, visibility: MemoryVisibility, identifier: str, query: str) -> List[str]:
    lines = []
    for item in reversed(getattr(state, "publication_figures", None) or []):
        if not visibility.visible(item):
            continue
        rid = str(getattr(item, "id", "") or "")
        if identifier:
            if rid != identifier:
                continue
        elif not _matches(
            query, rid, getattr(item, "name", ""), getattr(item, "description", ""),
            getattr(item, "figure_type", ""),
        ):
            continue
        lines.append(
            f"### figure {rid}\n"
            f"name={getattr(item, 'name', '')}; type={getattr(item, 'figure_type', '')}; "
            f"review={getattr(getattr(item, 'review_status', ''), 'value', getattr(item, 'review_status', ''))}\n"
            f"description={_bounded(getattr(item, 'description', ''), 800)}\n"
            f"png_path={getattr(item, 'png_path', '')}; pdf_path={getattr(item, 'pdf_path', '')}"
        )
        if len(lines) >= MAX_RESULTS:
            break
    return lines


def _journal_lines(state: Any, visibility: MemoryVisibility, identifier: str, query: str) -> List[str]:
    lines = []
    journal = getattr(state, "analysis_journal", None)
    for handoff in reversed(getattr(journal, "handoffs", None) or []):
        visible_items = visibility.handoff_items(handoff)
        if visible_items is None:
            continue
        if identifier:
            if handoff.id != identifier:
                continue
        elif not _matches(
            query, handoff.id, handoff.run_kind,
            " ".join(item.text for item in visible_items),
        ):
            continue
        items = "; ".join(
            f"[{item.kind}] {item.text[:180]} ({', '.join(item.execution_ids[:6])})"
            for item in visible_items[:12]
        )
        lines.append(
            f"### handoff {handoff.id}\nrun={handoff.run_kind}; "
            f"round={handoff.round_number}; stage={handoff.planning_stage}\n{items}"
        )
        if len(lines) >= MAX_RESULTS:
            break
    for attempt in reversed(
        list(getattr(journal, "rejected_attempts", None) or [])
    ):
        if not isinstance(attempt, dict) or not visibility.visible(attempt):
            continue
        if identifier:
            if str(attempt.get("review_id") or "") != identifier:
                continue
        elif not _matches(
            query, attempt.get("review_id"), attempt.get("requested_change"),
            attempt.get("reasoning"), attempt.get("dispatch_id"),
        ):
            continue
        lines.append(
            f"### rejected attempt {attempt.get('review_id') or 'attempt'}\n"
            f"dispatch={attempt.get('dispatch_id', '')}; "
            f"round={attempt.get('round_number', 0)}; "
            f"plan={attempt.get('plan_id', '')}\n"
            f"requested_change={_bounded(attempt.get('requested_change'), 800)}\n"
            f"reasoning={_bounded(attempt.get('reasoning'), 800)}\n"
            "execution_ids="
            + ", ".join(str(value) for value in (attempt.get("execution_ids") or [])[:20])
        )
        if len(lines) >= MAX_RESULTS:
            break
    # An execution ID also resolves its lineage events.
    for object_name, lineage in (getattr(journal, "objects", None) or {}).items():
        for event in reversed(lineage.events or []):
            if not visibility.visible(event):
                continue
            if identifier:
                if event.execution_id != identifier:
                    continue
            elif not _matches(query, event.execution_id, object_name, *event.changes):
                continue
            lines.append(
                f"### journal event {event.execution_id} on {object_name}\n"
                f"observed={event.observed}; targets={', '.join(event.targets[:12])}\n"
                f"changes={'; '.join(event.changes[:20])}"
            )
            if len(lines) >= MAX_RESULTS:
                break
        if len(lines) >= MAX_RESULTS:
            break
    return lines


def recall_text(
    state: Any,
    *,
    kind: str,
    identifier: str = "",
    query: str = "",
    current_receipts: Iterable[Any] = (),
) -> str:
    kind = str(kind or "").strip()
    identifier = str(identifier or "").strip()
    query = str(query or "").strip()
    if kind not in VALID_KINDS:
        return f"recall_prior_work: unsupported kind {kind!r}. Use one of {sorted(VALID_KINDS)}."
    if not identifier and not query:
        return "recall_prior_work requires id or query."
    visibility = MemoryVisibility(state, current_receipts)
    if kind == "receipt":
        lines = _receipt_lines(state, visibility, identifier, query)
    elif kind == "finding":
        lines = _finding_lines(state, visibility, identifier, query)
    elif kind == "method_decision":
        lines = _method_lines(state, visibility, identifier, query)
    elif kind == "score":
        lines = _score_lines(state, visibility, identifier, query)
    elif kind == "figure":
        lines = _figure_lines(state, visibility, identifier, query)
    else:
        lines = _journal_lines(state, visibility, identifier, query)
    if not lines:
        return f"recall_prior_work: no {kind} record matched."
    text = "\n\n".join(lines)
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + "\n[...recall truncated]"
    return text
