"""Technical finding-to-receipt linkage; scientific support remains co-PI-owned."""
from __future__ import annotations

from typing import Any

from .execution_evidence import (
    execution_supports_evidence,
    summarize_round_finding_linkage,
)


def is_successful_finding_receipt(execution: Any) -> bool:
    return bool(
        execution is not None
        and getattr(execution, "id", None)
        and getattr(execution, "evidence_schema_version", None) == 2
        and getattr(execution, "execution_status", None) == "succeeded"
        and str(getattr(execution, "code", "") or "").strip()
        and not getattr(execution, "error", None)
        and getattr(execution, "evidence_eligible", True)
        and execution_supports_evidence(execution)
    )


def finding_receipt_matches(record: dict, execution: Any) -> bool:
    if not is_successful_finding_receipt(execution):
        return False
    if int(record.get("round_number") or 0) != int(
        getattr(execution, "round_number", 0) or 0
    ):
        return False
    if str(record.get("lineage_id") or "main") != str(
        getattr(execution, "lineage_id", None) or "main"
    ):
        return False
    if str(record.get("plan_id") or "") != str(
        getattr(execution, "plan_id", None) or ""
    ):
        return False
    for field in ("analysis_generation", "cohort_generation"):
        if record.get(field) and int(record[field]) != int(
            getattr(execution, field, 0) or 0
        ):
            return False
    if record.get("cohort_digest") and str(record["cohort_digest"]) != str(
        getattr(execution, "cohort_digest", None) or ""
    ):
        return False
    preparation = record.get("adata_source_preparation_id")
    return not preparation or str(preparation) == str(
        getattr(execution, "adata_source_preparation_id", None) or ""
    )


def bind_finding_evidence(record: dict, receipts: dict[str, Any]) -> dict:
    bound = dict(record)
    claimed = {
        str(value) for value in (
            record.get("claimed_evidence_execution_ids")
            or record.get("candidate_evidence_execution_ids")
            or record.get("evidence_execution_ids")
            or []
        ) if str(value)
    }
    valid = sorted(
        execution_id for execution_id in claimed
        if finding_receipt_matches(record, receipts.get(execution_id))
    )
    bound["evidence_execution_ids"] = valid
    bound["evidence_status"] = (
        "verified" if claimed and claimed == set(valid) else "unverified"
    )
    # Technical linkage never upgrades scientific/semantic status.  A model or
    # historical reader may have written another value; the host owns this one.
    bound["semantic_status"] = "unverified"
    return bound


def finding_evidence_summary(records: list[dict]) -> tuple[bool, list[str]]:
    verified = bool(records) and all(
        record.get("evidence_status") == "verified"
        and bool(record.get("evidence_execution_ids"))
        for record in records
    )
    execution_ids = sorted({
        str(value) for record in records
        for value in record.get("evidence_execution_ids") or [] if str(value)
    })
    return verified, execution_ids


def bind_result_finding_evidence(state: Any, result: dict) -> None:
    raw_records = result.get("finding_records")
    if not isinstance(raw_records, list):
        # Older results carry no linkage data at all; leaving the counts
        # unset records "unknown", never a fabricated 0.
        return
    records = [record for record in raw_records if isinstance(record, dict)]
    result["evidence_total_count"] = len(records)
    result["evidence_linked_count"] = 0
    if not records:
        result["evidence_verified"] = None
        result["evidence_execution_ids"] = []
        return
    receipts = {execution.id: execution for execution in state.code_history}
    bound = [bind_finding_evidence(record, receipts) for record in records]
    current_round = int(getattr(state, "current_round", 0) or 0)
    for record in bound:
        raw_round = record.get("round_number")
        try:
            record_round = (
                None
                if raw_round is None or isinstance(raw_round, bool)
                else int(raw_round)
            )
        except (TypeError, ValueError, OverflowError):
            record_round = None
        if (
            record_round is not None
            and record_round > 0
            and record_round != current_round
        ):
            record["identity_status"] = "foreign_round"
    result["finding_records"] = bound
    summary = summarize_round_finding_linkage(
        bound, round_number=current_round,
    )
    result["evidence_linked_count"] = summary["linked_count"]
    result["evidence_total_count"] = summary["total_count"]
    result["evidence_verified"] = summary["verified"]
    result["evidence_execution_ids"] = summary["execution_ids"]
    by_id = {record["id"]: record for record in bound if record.get("id")}
    for step in state.analysis_log:
        if step.step_type != "report_findings":
            continue
        stored = step.finding_records or []
        if not any(record.get("id") in by_id for record in stored):
            continue
        step.finding_records = [
            dict(by_id.get(record.get("id"), record)) for record in stored
        ]
        _, step.evidence_execution_ids = finding_evidence_summary(
            step.finding_records
        )
