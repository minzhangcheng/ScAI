"""One bounded Supervisor handoff per autonomous invocation."""
from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Dict, Iterable, List, Optional

from ...utils.context_budget import estimate_text_tokens
from ...utils.formatting import safe_parse_json
from ...models.schema_parts.working_memory import HandoffItem, HandoffRecord

logger = logging.getLogger(__name__)
MAX_HANDOFF_TOKENS = 1536
MAX_ITEMS = 12
MAX_ITEM_TEXT = 320
MAX_IDS = 12
ALLOWED_KINDS = {"done", "parameters", "not_done", "caution", "abandoned", "next"}


def new_handoff_attempt_id() -> str:
    return f"handoff_{uuid.uuid4().hex}"


def _receipt_lookup(state: Any, current_receipts: Iterable[Any], execution_id: str):
    from ...agents.bioinformatics.receipt_lookup import lookup_execution_receipt
    return lookup_execution_receipt(
        state, execution_id, current_receipts=current_receipts,
    )


def _bounded_text(text: Any) -> str:
    return str(text or "").replace("\n", " ").strip()[:MAX_ITEM_TEXT]


def _handoff_serialized_tokens(items: List[HandoffItem]) -> int:
    payload = [item.model_dump(mode="json") for item in items]
    return estimate_text_tokens(json.dumps(payload, ensure_ascii=False))


def _shorten_to_tokens(items: List[HandoffItem], limit: int = MAX_HANDOFF_TOKENS) -> List[HandoffItem]:
    def cost() -> int:
        return _handoff_serialized_tokens(items)

    while items and cost() > limit:
        changed = False
        for item in items:
            if len(item.text) > 24:
                item.text = item.text[: max(24, len(item.text) - 48)]
                changed = True
                break
        if not changed:
            items.pop()
    return items


def validate_handoff_payload(
    raw: Any,
    *,
    state: Any,
    current_receipts: Iterable[Any],
) -> List[HandoffItem]:
    if isinstance(raw, str):
        parsed = safe_parse_json(raw, default={})
    else:
        parsed = raw
    if not isinstance(parsed, dict) or not isinstance(parsed.get("items"), list):
        return []
    items: List[HandoffItem] = []
    for entry in parsed["items"]:
        if not isinstance(entry, dict):
            continue
        kind = str(entry.get("kind") or "").strip()
        text = _bounded_text(entry.get("text"))
        citation_values = entry.get("execution_ids")
        if not isinstance(citation_values, (list, tuple)):
            continue
        all_ids = [
            str(value).strip()
            for value in citation_values
            if str(value).strip()
        ]
        ids = all_ids[:MAX_IDS]
        if kind not in ALLOWED_KINDS or not text or not ids:
            continue
        # Lead strictness: validate every supplied citation before bounding the
        # stored list; an invalid 13th ID invalidates the whole item.
        if any(_receipt_lookup(state, current_receipts, rid) is None for rid in all_ids):
            continue
        items.append(HandoffItem(kind=kind, text=text, execution_ids=ids))
        if len(items) >= MAX_ITEMS:
            break
    return _shorten_to_tokens(items)


def _bounded_receipts(state: Any, context: Any) -> List[Dict[str, Any]]:
    attempt_ids = set(str(v) for v in (getattr(context, "attempt_execution_ids", None) or []))
    step_ids = {
        str(getattr(step, "execution_id", "") or "")
        for step in (getattr(context, "analysis_log", None) or [])
        if str(getattr(step, "execution_id", "") or "")
    }
    scope_ids = attempt_ids | step_ids
    if not scope_ids:
        # A zero-execution invocation must not borrow copied figure-followup
        # history or an older ordinary run's receipts.
        return []
    receipts = []
    seen = set()
    candidates = [
        *(getattr(getattr(context, "agent", None), "code_history", None) or []),
        *(getattr(state, "code_history", None) or []),
    ]
    for receipt in reversed(candidates):
        rid = str(getattr(receipt, "id", "") or "")
        if not rid or rid in seen:
            continue
        if rid not in scope_ids:
            continue
        seen.add(rid)
        receipts.append({
            "id": rid,
            "status": str(getattr(receipt, "execution_status", "") or ""),
            "purpose": str(getattr(receipt, "execution_purpose", "") or ""),
            "output_tail": str(getattr(receipt, "output", "") or "")[-600:],
        })
        if len(receipts) >= 24:
            break
    return list(reversed(receipts))


def _bounded_findings(context: Any) -> List[Dict[str, Any]]:
    records = []
    for record in (getattr(context, "accepted_finding_records", None) or [])[:20]:
        if not isinstance(record, dict):
            continue
        records.append({
            "text": str(record.get("text") or "")[:500],
            "evidence_status": str(record.get("evidence_status") or "unverified"),
            "evidence_execution_ids": list(record.get("evidence_execution_ids") or [])[:12],
        })
    return records


def mark_handoff_attempt(state: Any, run_key: str) -> bool:
    """Durably remember the one attempt for this exact run key.

    Returns False when the attempt already exists (or was already started and
    failed); callers must persist the marker before invoking the callback.
    """
    key = str(run_key or "").strip()
    if not key:
        return False
    journal = getattr(state, "analysis_journal", None)
    if journal is None:
        return False
    if any(record.run_key == key for record in journal.handoffs):
        return False
    keys = list(getattr(journal, "handoff_attempt_keys", None) or [])
    if key in keys:
        return False
    keys.append(key)
    journal.handoff_attempt_keys = keys[-500:]
    return True


async def maybe_record_handoff(
    context: Any,
    *,
    attempt_marked: bool = False,
) -> Optional[HandoffRecord]:
    """Attempt exactly once for this ExecutorLoopContext."""
    if getattr(context, "handoff_attempted", False):
        return None
    context.handoff_attempted = True
    callback = getattr(context, "supervisor_handoff_callback", None)
    if callback is None:
        return None
    state = context.analysis_state
    journal = getattr(state, "analysis_journal", None)
    if journal is None:
        return None
    run_key = str(getattr(context, "handoff_attempt_id", "") or "")
    if not run_key:
        return None
    if any(record.run_key == run_key for record in journal.handoffs):
        return None
    if not attempt_marked and not mark_handoff_attempt(state, run_key):
        return None
    request = {
        "run_key": run_key,
        "run_kind": str(getattr(context, "executor_run_kind", "ordinary") or "ordinary"),
        "run_scope_id": getattr(context, "executor_run_scope_id", None),
        "settlement_scope_id": getattr(context, "executor_settlement_scope_id", None),
        "round_number": int(getattr(state, "current_round", 0) or 0),
        "planning_stage": str(getattr(context, "planning_stage", "full") or "full"),
        "step_ids": [str(step.id) for step in (context.analysis_log or [])],
        "receipts": _bounded_receipts(state, context),
        "findings": _bounded_findings(context),
    }
    try:
        raw = await callback(request)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Working memory] Supervisor handoff unavailable: %s", exc)
        return None
    items = validate_handoff_payload(
        raw,
        state=state,
        current_receipts=[
            *(getattr(context.agent, "code_history", None) or []),
            *(getattr(state, "code_history", None) or []),
        ],
    )
    if not items:
        return None
    record = HandoffRecord(
        run_key=run_key,
        run_kind=request["run_kind"],
        run_scope_id=request["run_scope_id"],
        settlement_scope_id=request["settlement_scope_id"],
        dispatch_id=getattr(context, "dispatch_id", None),
        round_number=request["round_number"],
        planning_stage=request["planning_stage"],
        items=items,
    )
    journal.handoffs.append(record)
    return record


def render_handoff_request_prompt(request: Dict[str, Any]) -> str:
    receipts = json.dumps(request.get("receipts") or [], ensure_ascii=False)[:12000]
    findings = json.dumps(request.get("findings") or [], ensure_ascii=False)[:8000]
    records = json.dumps(request.get("records") or [], ensure_ascii=False)[:16000]
    return (
        "Summarize this completed bioinformatics executor run for the next run. "
        "This is a handoff summary, not evidence. Return strict JSON only:\n"
        '{"items":[{"kind":"done|parameters|not_done|caution|abandoned|next",'
        '"text":"...", "execution_ids":["..."]}]}\n'
        "Every item MUST cite only execution IDs from the supplied receipts. "
        "Do not invent IDs or cite step numbers. At most 12 items and 1.5K tokens. "
        f"Run kind: {request.get('run_kind')}; round: {request.get('round_number')}.\n\n"
        f"Supervised steps:\n{records}\n\nReceipts:\n{receipts}\n\n"
        f"Run findings:\n{findings}"
    )
