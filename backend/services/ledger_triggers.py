"""Phase 4 host hard trigger: attributed contradiction on a core claim."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Iterable, List, Optional

from backend.models.schema_parts.review import LedgerTriggerRecord
from backend.services.claim_ledger import (
    LedgerContext,
    claim_visible_for_state,
    resolve_evidence,
)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        .encode()
    ).hexdigest()[:24]


def _triggers(state: Any) -> List[LedgerTriggerRecord]:
    return getattr(state, "ledger_triggers", None) or []


def attach_trigger_escalation(
    state: Any,
    escalation_id: str,
    *,
    round_number: int,
    lineage_id: str,
) -> None:
    for record in _triggers(state):
        if (
            int(getattr(record, "round_number", 0) or 0) == int(round_number)
            and str(getattr(record, "lineage_id", "main") or "main")
            == str(lineage_id)
            and not getattr(record, "escalation_id", None)
        ):
            record.escalation_id = str(escalation_id)


def find_core_claim_contradictions(
    state: Any,
    *,
    round_number: int,
    lineage_id: str,
    direction_key: str = "",
    target_claim_ids: Optional[Iterable[str]] = None,
    persist: bool = True,
) -> List[LedgerTriggerRecord]:
    """Return/persist deterministic core-contradiction trigger records.

    The trigger is the attributed ``contradicts`` stance, not a host scientific
    verdict.  ``source_valid`` is technical resolution only and is retained for
    disclosure, including False/None; it never suppresses the trigger.
    """
    exact_targets = target_claim_ids is not None
    target_ids = {
        str(value) for value in (target_claim_ids or []) if str(value)
    }
    if exact_targets and not target_ids:
        return []
    claims = {
        str(claim.id): claim
        for claim in (getattr(state, "claims", None) or [])
        if claim_visible_for_state(claim, state)
        and bool(getattr(claim, "core", False))
        and str(getattr(claim, "lifecycle", "active") or "active") == "active"
        and (not exact_targets or str(claim.id) in target_ids)
    }
    if not claims:
        return []
    from backend.services.lineage_visibility import (
        current_lineage_id, record_lineage,
    )

    links_by_claim: dict[str, list[Any]] = {}
    for link in getattr(state, "evidence_links", None) or []:
        claim_id = str(getattr(link, "claim_id", "") or "")
        if claim_id not in claims:
            continue
        if str(getattr(link, "stance", "") or "") != "contradicts":
            continue
        claim_lineage = record_lineage(claims[claim_id])
        link_lineage = record_lineage(link)
        if link_lineage not in {
            current_lineage_id(state), claim_lineage,
        }:
            continue
        links_by_claim.setdefault(claim_id, []).append(link)
    existing = {
        str(record.trigger_key): record
        for record in _triggers(state)
    }
    created: List[LedgerTriggerRecord] = []
    for claim_id, links in links_by_claim.items():
        claim = claims[claim_id]
        evidence_ids = sorted(str(getattr(link, "id", "") or "") for link in links)
        stored: List[Optional[bool]] = []
        resolved: List[Optional[bool]] = []
        notes: List[str] = []
        refs = []
        for link in links:
            stored.append(getattr(link, "source_valid", None))
            ref = dict(getattr(link, "ref", None) or {})
            refs.append(ref)
            context = LedgerContext(
                lineage_id=str(getattr(claim, "lineage_id", "main") or "main"),
                round_number=int(getattr(claim, "created_round", 0) or 0),
                stage=str(getattr(claim, "stage", "") or ""),
                scope=str(getattr(claim, "scope", "annotation") or "annotation"),
                dispatch_ids=list(getattr(claim, "dispatch_ids", None) or []),
                finding_records=[],
                assessment_by=str(getattr(link, "assessed_by", "co_pi") or "co_pi"),
                assessed_in=str(getattr(link, "assessed_in", "") or ""),
                source_kind=str(getattr(claim, "source_kind", "synthesis") or "synthesis"),
                source_id=str(getattr(claim, "source_id", "") or ""),
            )
            try:
                value, _ref, note = resolve_evidence(
                    state,
                    str(getattr(link, "kind", "") or ""),
                    ref,
                    context=context,
                )
            except Exception:
                value, note = None, "resolution_error"
            resolved.append(value)
            notes.append(str(note or getattr(link, "validation_note", "") or ""))
        key = "core-contradiction-" + _digest({
            "claim": claim_id,
            "evidence": evidence_ids,
            "stored": stored,
            "resolved": resolved,
            "notes": notes,
            "round": int(round_number),
            "lineage": str(lineage_id),
        })
        if key in existing:
            created.append(existing[key])
            continue
        record = LedgerTriggerRecord(
            id="ltrigger_" + _digest(key),
            trigger_key=key,
            claim_id=claim_id,
            evidence_link_ids=evidence_ids,
            source_refs=refs,
            stored_source_valid=stored,
            resolved_source_validity=resolved,
            validation_notes=notes,
            round_number=int(round_number),
            lineage_id=str(lineage_id),
            direction_key=str(direction_key or ""),
            fingerprint=_digest({
                "key": key,
                "stored": stored,
                "resolved": resolved,
                "notes": notes,
            }),
            created_at=datetime.now(timezone.utc),
        )
        if persist:
            if getattr(state, "ledger_triggers", None) is None:
                state.ledger_triggers = []
            state.ledger_triggers.append(record)
        existing[key] = record
        created.append(record)
    return created
