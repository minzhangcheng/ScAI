"""Execution-evidence linkage for reported findings (0.69.x).

A finding is "verified" only when it is bound to a current, successful
execution receipt of the same round, plan and branch. This module owns that
identity linkage, the receipt statistics derived from it, and the analysis-log
sync that carries the resolved records back to the persisted round. It has no
scientific verdict: whether an execution actually completes a plan step stays
a PI decision.

The figure/table half of the old post-execution reconciliation stays in the
review package; only the finding/execution half lives here.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, Optional, Tuple

from .execution_evidence import (
    execution_is_current_receipt,
    finding_record_has_current_receipt,
)


# One finding may nominate many execution receipts. This is a per-record
# candidate cap, not a cap on how many findings take part in reconciliation.
_MAX_CANDIDATE_EXECUTIONS = 40

# Transient result keys written by earlier builds. The canonical pair is
# ``evidence_linked_count``/``evidence_total_count``.
_RECEIPT_STAT_ALIASES = (
    "bioinformatics_evidence_linked_count",
    "bioinformatics_evidence_total_count",
    "linked_finding_count",
    "valid_finding_count",
)


def clear_receipt_statistics(result: Dict[str, Any]) -> None:
    """Record that receipt statistics were not measurable in this pass."""
    result["evidence_verified"] = None
    result["evidence_linked_count"] = None
    result["evidence_total_count"] = None
    for alias in _RECEIPT_STAT_ALIASES:
        result.pop(alias, None)
    # A stale linkage gate would contradict the unknown verdict above. Other
    # (semantic) gates are independent and stay untouched.
    result["evidence_gate_findings"] = [
        item
        for item in (result.get("evidence_gate_findings") or [])
        if not (
            isinstance(item, dict)
            and item.get("gate") == "execution-evidence-linkage"
        )
    ]


def finding_records_present(result: Dict[str, Any]) -> bool:
    """Whether this result explicitly carries a finding-record collection.

    ``None`` and ``[]`` are different evidence states: the former is an older
    result with no linkage data (unknown), the latter is an explicit empty
    collection (0/0, also unknown but visibly measured).
    """
    return isinstance(result.get("finding_records"), list)


def finding_fingerprint(record: Dict[str, Any]) -> str:
    return json.dumps(
        {
            "text": str(record.get("text") or "").strip(),
            "modality": record.get("modality"),
            "candidates": sorted(
                candidate_id
                for value in (
                    record.get("candidate_evidence_execution_ids")
                    or record.get("evidence_execution_ids")
                    or []
                )
                if value is not None
                and (candidate_id := str(value).strip())
            )[:_MAX_CANDIDATE_EXECUTIONS],
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def stable_finding_id(
    record: Dict[str, Any],
    identity: Dict[str, Any],
    occurrence: int,
) -> str:
    """Return a deterministic id, preserving any producer-assigned id.

    Replays must update the same finding rather than appending a new one. A
    content hash (plus an ordinal for genuinely duplicated records) is stable
    across process restarts, unlike a time-, random-, or UUID-derived value.
    """
    existing = str(record.get("id") or "").strip()
    if existing:
        return existing
    payload = json.dumps(
        {
            "round_number": identity.get("round_number"),
            "lineage_id": identity.get("lineage_id"),
            "plan_id": identity.get("plan_id"),
            "adata_source_preparation_id": identity.get(
                "adata_source_preparation_id"
            ),
            "record": json.loads(finding_fingerprint(record)),
            "occurrence": int(occurrence),
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"finding-{digest[:32]}"


def record_identity_mismatch(
    record: Dict[str, Any],
    identity: Dict[str, Any],
) -> Optional[str]:
    """Return why a finding's own identity differs from the current round."""
    lineage = record.get("lineage_id")
    if lineage and str(lineage) != identity["lineage_id"]:
        return (
            f"finding lineage {str(lineage)!r} does not match current lineage "
            f"{identity['lineage_id']!r}"
        )
    plan_id = record.get("plan_id")
    if plan_id and str(plan_id) != identity["plan_id"]:
        return (
            f"finding plan {str(plan_id)!r} does not match current plan "
            f"{identity['plan_id']!r}"
        )
    source_id = record.get("adata_source_preparation_id")
    current_source = identity.get("adata_source_preparation_id")
    if (
        current_source is not None
        and source_id
        and str(source_id) != str(current_source)
    ):
        return (
            f"finding source preparation {str(source_id)!r} does not match "
            f"current source preparation {str(current_source)!r}"
        )
    return None


def execution_identity_mismatch(
    execution: Any,
    identity: Dict[str, Any],
) -> str:
    """Explain why a nominated execution is not a current receipt."""
    if int(getattr(execution, "round_number", 0) or 0) != identity["round_number"]:
        return (
            "execution belongs to round "
            f"{int(getattr(execution, 'round_number', 0) or 0)}, not "
            f"{identity['round_number']}"
        )
    execution_lineage = getattr(execution, "lineage_id", None) or "main"
    if execution_lineage != identity["lineage_id"]:
        return (
            "execution belongs to lineage "
            f"{execution_lineage!r}, not {identity['lineage_id']!r}"
        )
    if str(getattr(execution, "plan_id", "") or "") != identity["plan_id"]:
        return (
            "execution belongs to plan "
            f"{str(getattr(execution, 'plan_id', '') or '')!r}, not "
            f"{identity['plan_id']!r}"
        )
    current_source = identity.get("adata_source_preparation_id")
    if current_source is not None and str(
        getattr(execution, "adata_source_preparation_id", "") or ""
    ) != str(current_source):
        return (
            "execution used source preparation "
            f"{str(getattr(execution, 'adata_source_preparation_id', '') or '')!r}, "
            f"not {str(current_source)!r}"
        )
    return "execution is not a current successful evidence receipt"


def receipt_counts(
    finding_records: Iterable[Dict[str, Any]],
) -> Tuple[int, int]:
    total = linked = 0
    for record in finding_records:
        total += 1
        linked += finding_record_has_current_receipt(record)
    return linked, total


def apply_receipt_counts(
    result: Dict[str, Any],
    finding_records: Iterable[Dict[str, Any]],
    *,
    present: bool,
) -> Optional[bool]:
    """Record linked/total counts and the receipt-only verified verdict.

    Returns ``None`` when there was no finding collection or no valid finding
    to check; an explicit empty collection records ``0/0`` but still has an
    unknown verdict. Scientific/semantic review remains on its own fields.
    """
    if not present:
        linked = total = None
    else:
        linked, total = receipt_counts(finding_records)
    result["evidence_linked_count"] = linked
    result["evidence_total_count"] = total
    if total is None or total == 0:
        return None
    return linked == total


def identity_context(
    analysis_state: Any,
    plan_key: str,
    plan: Any = None,
) -> Dict[str, Any]:
    """Return the receipt identity a finding/execution must match."""
    return {
        "round_number": int(getattr(analysis_state, "current_round", 0) or 0),
        "lineage_id": getattr(analysis_state, "restore_branch_id", None) or "main",
        "plan_id": str(plan_key or ""),
        "adata_source_preparation_id": (
            str(getattr(plan, "adata_source_preparation_id", "") or "") or None
        ),
    }


def current_executions(
    analysis_state: Any,
    identity: Dict[str, Any],
) -> list:
    """Return the code history entries that are current successful receipts."""
    return [
        item
        for item in (getattr(analysis_state, "code_history", None) or [])
        if execution_is_current_receipt(
            item,
            round_number=identity["round_number"],
            plan_id=identity["plan_id"],
            lineage_id=identity["lineage_id"],
        )
        and (
            identity.get("adata_source_preparation_id") is None
            or str(
                getattr(item, "adata_source_preparation_id", "") or ""
            ) == identity["adata_source_preparation_id"]
        )
    ]


def collect_finding_records(
    result: Dict[str, Any],
    identity: Dict[str, Any],
) -> Tuple[list, bool]:
    """Normalise this result's finding records and stamp stable identities."""
    present = finding_records_present(result)
    finding_records = []
    occurrence_by_fingerprint: Dict[str, int] = {}
    if not present:
        return finding_records, present

    # One pass over the whole current round. A slice would make the
    # denominator depend on report order: an early finding that lacked a
    # receipt disappeared instead of making the round unverified.
    for raw in result.get("finding_records") or []:
        if not isinstance(raw, dict) or not str(raw.get("text") or "").strip():
            continue
        record = raw
        fingerprint = finding_fingerprint(record)
        occurrence = occurrence_by_fingerprint.get(fingerprint, 0)
        occurrence_by_fingerprint[fingerprint] = occurrence + 1
        record["id"] = stable_finding_id(record, identity, occurrence)
        # An explicit positive round that differs from the current one is an
        # older row, not a finding of this round. It cannot enter this
        # denominator, but is marked in place rather than silently
        # disappearing. Malformed or non-positive round markers are not
        # evidence of an older round: keep them in the denominator as
        # identity conflicts, exactly like a wrong lineage or plan.
        raw_round = record.get("round_number")
        if raw_round is not None:
            try:
                record_round = (
                    None if isinstance(raw_round, bool) else int(raw_round)
                )
            except (TypeError, ValueError, OverflowError):
                record_round = None
            if record_round is not None and record_round == identity["round_number"]:
                mismatch_reason = record_identity_mismatch(record, identity)
            elif record_round is not None and record_round > 0:
                record["identity_status"] = "foreign_round"
                record["identity_reason"] = (
                    f"finding belongs to round {record_round}, not "
                    f"{identity['round_number']}"
                )
                continue
            else:
                mismatch_reason = (
                    "finding round number "
                    f"{raw_round!r} is not a current positive round"
                )
        else:
            mismatch_reason = record_identity_mismatch(record, identity)

        if mismatch_reason:
            record["identity_status"] = "mismatch"
            record["identity_reason"] = mismatch_reason
        else:
            record.pop("identity_status", None)
            record.pop("identity_reason", None)
        finding_records.append(record)
    return finding_records, present


def apply_execution_links(
    analysis_state: Any,
    result: Dict[str, Any],
    *,
    identity: Dict[str, Any],
    executions: Iterable[Any],
    finding_records: list,
    finding_records_present: bool,
) -> None:
    """Verify finding-to-execution identity without making a scientific verdict."""
    eligible_ids = {
        str(item.id) for item in executions if str(item.id)
    }
    all_executions_by_id = {
        str(item.id): item
        for item in (getattr(analysis_state, "code_history", None) or [])
        if str(getattr(item, "id", "") or "")
    }
    plan_id = str(identity.get("plan_id") or "")

    for record in finding_records:
        nominated = {
            candidate_id
            for value in (
                record.get("candidate_evidence_execution_ids")
                or record.get("evidence_execution_ids")
                or []
            )
            if value is not None
            and (candidate_id := str(value).strip())
        }
        identity_mismatch = record.get("identity_status") in {
            "mismatch", "foreign_round"
        }
        if identity_mismatch:
            linked_ids = []
            reasons = [str(record.get("identity_reason") or "finding identity mismatch")]
        else:
            linked_ids = sorted(nominated & eligible_ids)[:_MAX_CANDIDATE_EXECUTIONS]
            reasons = []
            if not linked_ids:
                if not nominated:
                    reasons.append("no execution receipt was nominated")
                for execution_id in sorted(nominated):
                    execution = all_executions_by_id.get(execution_id)
                    if execution is None:
                        reasons.append(
                            f"{execution_id}: no current execution receipt"
                        )
                    else:
                        reasons.append(
                            f"{execution_id}: "
                            + execution_identity_mismatch(execution, identity)
                        )
        record.update({
            # Keep the producer's nominations separate from the host-verified
            # receipt ids. Overwriting them with ``linked_ids`` erased the only
            # evidence a later replay could use to bind a recovered receipt.
            "candidate_evidence_execution_ids": sorted(nominated)[
                :_MAX_CANDIDATE_EXECUTIONS
            ],
            "evidence_execution_ids": linked_ids,
            "evidence_status": "verified" if linked_ids else "unverified",
            # Execution identity is objective. Whether the execution
            # scientifically completes a plan step remains a PI decision.
            "confirmed_plan_step_ids": [],
            "semantic_status": "unverified",
        })
        if reasons and not linked_ids:
            record["evidence_link_reason"] = "; ".join(reasons)[:2000]
        else:
            record.pop("evidence_link_reason", None)

    verified_ids = sorted({
        str(value)
        for record in finding_records
        if finding_record_has_current_receipt(record)
        for value in (record.get("evidence_execution_ids") or [])
        if str(value)
    })
    result["evidence_execution_ids"] = verified_ids
    result["candidate_evidence_execution_ids"] = sorted({
        str(value)
        for record in finding_records
        for value in (record.get("candidate_evidence_execution_ids") or [])
        if str(value)
    })
    sync_analysis_log(analysis_state, finding_records)

    records_verified = apply_receipt_counts(
        result,
        finding_records,
        present=finding_records_present,
    )
    result["evidence_verified"] = records_verified

    gates = [
        item for item in (result.get("evidence_gate_findings") or [])
        if not (
            isinstance(item, dict)
            and item.get("gate") in {
                "supervisor-plan-evidence",
                "execution-evidence-linkage",
            }
        )
    ]
    if finding_records and records_verified is False:
        gates.append({
            "gate": "execution-evidence-linkage",
            "rule_id": "scai-native/execution-evidence-linkage",
            "detail": (
                "One or more findings lacked a valid current successful execution "
                "receipt. They remain retained as technically unlinked observations "
                "for PI review."
            ),
            "subject": plan_id,
            "severity": "advise",
            "rejection_count": 0,
            "rejection_limit": 0,
            "forced_release": False,
        })
    result["evidence_gate_findings"] = gates
    result["evidence_gate_degraded"] = bool(
        result.get("evidence_gate_degraded")
        or any(
            item.get("forced_release")
            for item in gates
            if isinstance(item, dict)
        )
    )


def sync_analysis_log(analysis_state: Any, finding_records: list[dict]) -> None:
    reconciled = {
        str(record.get("id") or ""): record for record in finding_records
    }
    # Older report_findings steps may not have stamped ids on their raw copies.
    # Match those by their stable content tuple so the same deterministic id
    # reaches the persisted analysis log without guessing across duplicates.
    by_content: Dict[Tuple[str, Tuple[str, ...]], list[Dict[str, Any]]] = {}
    by_text: Dict[str, list[Dict[str, Any]]] = {}
    for record in finding_records:
        text = str(record.get("text") or "").strip()
        key = (
            text,
            tuple(sorted(
                candidate_id
                for value in (
                    record.get("candidate_evidence_execution_ids")
                    or record.get("evidence_execution_ids")
                    or []
                )
                if value is not None
                and (candidate_id := str(value).strip())
            )),
        )
        by_content.setdefault(key, []).append(record)
        by_text.setdefault(text, []).append(record)
    for step in getattr(analysis_state, "analysis_log", None) or []:
        if getattr(step, "step_type", "") != "report_findings":
            continue
        updated_records = []
        for raw in (getattr(step, "finding_records", None) or []):
            if not isinstance(raw, dict):
                continue
            resolved = reconciled.get(str(raw.get("id") or ""))
            if resolved is None:
                key = (
                    str(raw.get("text") or "").strip(),
                    tuple(sorted(
                        candidate_id
                        for value in (
                            raw.get("candidate_evidence_execution_ids")
                            or raw.get("evidence_execution_ids")
                            or []
                        )
                        if value is not None
                        and (candidate_id := str(value).strip())
                    )),
                )
                matches = by_content.get(key) or []
                if not matches:
                    text_matches = by_text.get(key[0]) or []
                    if len(text_matches) == 1:
                        matches = text_matches
                if len(matches) == 1:
                    resolved = matches[0]
                    raw["id"] = resolved.get("id")
            updated_records.append(resolved or raw)
        if not updated_records:
            continue
        step.finding_records = updated_records
        step.evidence_execution_ids = sorted({
            str(value)
            for record in updated_records
            if record.get("evidence_status") == "verified"
            for value in (record.get("evidence_execution_ids") or [])
            if str(value)
        })


def link_finding_evidence(
    analysis_state: Any,
    result: Dict[str, Any],
    *,
    plan_key: str,
) -> None:
    """Bind this result's findings to current successful execution receipts.

    An empty ``plan_key`` means no executable plan was active: the receipt
    statistics are cleared (unknown) rather than carried over from an earlier
    pass. There is deliberately no "plan must have steps" requirement -- a plan
    with every step already ticked still owns the round's evidence identity.
    """
    key = str(plan_key or "").strip()
    if not key:
        clear_receipt_statistics(result)
        return
    plan = getattr(analysis_state, "current_plan", None)
    identity = identity_context(analysis_state, key, plan)
    executions = current_executions(analysis_state, identity)
    finding_records, present = collect_finding_records(result, identity)
    apply_execution_links(
        analysis_state,
        result,
        identity=identity,
        executions=executions,
        finding_records=finding_records,
        finding_records_present=present,
    )
